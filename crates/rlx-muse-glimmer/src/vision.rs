// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! The perception encoder: a 50-layer ViT whose layers attend within windows of 32 x 32 patches or
//! to the whole picture, and the projector into the language model.
//!
//! Every pair of video frames is encoded like a picture of its own, since no layer attends across
//! time.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_gguf::GgufFile;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::RopeStyle;
use rlx_runtime::{CompiledGraph, Device};
use rlx_z_image::Checkpoint;

use crate::config::{MERGE, VisionConfig, from_json, read_json};
use crate::graph::{Builder, scope, transpose};
use crate::preprocess::Patches;
use crate::weights;

const TABLE: &str = "vision_tower.patch_embedder.position_embedding_table.weight";
const EMBED: &str = "vision_tower.patch_embedder.patch_embedding.weight";
/// The two frames of the patch embedding in GGUF files.
const SLABS: [&str; 2] = ["v.patch_embd.weight", "v.patch_embd.weight.1"];

/// Patches of equal windows that lie next to each other in the encoder's order.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Windows {
    count: usize,
    size: usize,
}

/// The encoder's order of the patches of a `height` x `width` grid: window by window, with
/// windows of the same shape next to each other so that they make one batch.
fn window_order(height: usize, width: usize, side: usize) -> (Vec<usize>, Vec<Windows>) {
    let mut order = Vec::with_capacity(height * width);
    let mut groups = Vec::new();
    // Whole windows and the rest, along each axis.
    let parts = |n: usize| [(0, n / side, side), (n / side * side, 1, n % side)];
    for (top, down, h) in parts(height) {
        for (left, across, w) in parts(width) {
            if h * w * down * across == 0 {
                continue;
            }
            for i in 0..down * across {
                let (y0, x0) = (top + i / across * h, left + i % across * w);
                order.extend((0..h * w).map(|k| (y0 + k / w) * width + x0 + k % w));
            }
            groups.push(Windows {
                count: down * across,
                size: h * w,
            });
        }
    }
    (order, groups)
}

/// The patches in the order the projector takes them: the four patches of a token next to each
/// other, each of them `pool` x `pool` patches that are averaged.
fn token_order(height: usize, width: usize, pool: usize) -> Vec<usize> {
    let side = MERGE * pool;
    let mut order = Vec::with_capacity(height * width);
    for token in 0..(height / side) * (width / side) {
        let (y0, x0) = (token / (width / side) * side, token % (width / side) * side);
        for cell in 0..MERGE * MERGE {
            let (y1, x1) = (y0 + cell / MERGE * pool, x0 + cell % MERGE * pool);
            order.extend((0..pool * pool).map(|k| (y1 + k / pool) * width + x1 + k % pool));
        }
    }
    order
}

/// Positions and weights on a learned axis of `grid` places for place `i` of `size`: linear
/// interpolation with zeros outside, as grid_sample with align_corners=False.
fn taps(i: usize, size: usize, grid: usize) -> [(usize, f32); 2] {
    let at = (i as f64 + 0.5) * grid as f64 / size as f64 - 0.5;
    let low = at.floor();
    let part = (at - low) as f32;
    let tap = |p: f64, w: f32| {
        if p < 0.0 || p >= grid as f64 {
            (0, 0.0)
        } else {
            (p as usize, w)
        }
    };
    [tap(low, 1.0 - part), tap(low + 1.0, part)]
}

struct Compiled {
    height: usize,
    width: usize,
    pool: usize,
    graph: CompiledGraph,
}

/// The encoder with its projector.
pub struct Vision {
    config: VisionConfig,
    ck: Checkpoint,
    device: Device,
    scope: String,
    /// Learned positions, `[grid², hidden]`.
    table: Vec<f32>,
    /// Patch embedding, `[patch, hidden]`.
    embed: Vec<f32>,
    /// Whether two different frames can be told apart; some GGUF files hold the sum only.
    two_frames: bool,
    style: RopeStyle,
    compiled: Option<Compiled>,
}

impl Vision {
    /// Open a repository, or an mmproj GGUF file.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let config = if weights::is_gguf(path) {
            let file = GgufFile::header_from_path(path);
            let file = file.with_context(|| format!("reading {}", path.display()))?;
            VisionConfig::from_gguf(&file)?
        } else {
            ensure!(
                path.is_dir(),
                "{} is neither a directory nor a GGUF file",
                path.display()
            );
            from_json(&read_json(&path.join("config.json"))?)?.1
        };
        Self::new(weights::open(path)?, config, device)
    }

    /// With the weights of `ck`.
    fn new(ck: Checkpoint, config: VisionConfig, device: Device) -> Result<Self> {
        let (d, p, len) = (config.hidden, config.patch, config.patch_len());
        let table = ck.floats(TABLE, &[config.grid * config.grid, d])?;
        let layers = ck.count("vision_tower.layers");
        ensure!(
            layers == config.full.len(),
            "the file has {layers} encoder layers, its configuration {}",
            config.full.len()
        );
        let gguf = ck.has(SLABS[0]);
        let mut two_frames = true;
        let embed = if gguf {
            let first = ck.floats(SLABS[0], &[d, 3, p, p])?;
            two_frames = ck.has(SLABS[1]);
            let second = if two_frames {
                ck.floats(SLABS[1], &[d, 3, p, p])?
            } else {
                vec![0.0; first.len()]
            };
            let frame = len / 2;
            let rows = first.chunks(frame).zip(second.chunks(frame));
            rows.flat_map(|(a, b)| [a, b].concat()).collect()
        } else {
            ck.floats(EMBED, &[d, len])?
        };
        Ok(Self {
            embed: transpose(&embed, d, len),
            table,
            two_frames,
            style: if gguf {
                RopeStyle::GptJ
            } else {
                RopeStyle::NeoX
            },
            config,
            ck,
            device,
            scope: scope(),
            compiled: None,
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Whether the weights can tell the two frames of a patch apart.
    pub fn takes_videos(&self) -> bool {
        self.two_frames
    }

    /// Tokens of one picture, or of one pair of frames.
    pub fn tokens(&self, patches: &Patches) -> usize {
        let pool = self.pool(patches);
        patches.height * patches.width / (MERGE * MERGE * pool * pool)
    }

    fn pool(&self, patches: &Patches) -> usize {
        if patches.video {
            self.config.video_pool
        } else {
            1
        }
    }

    /// The projected tokens `[tokens, out]` of a picture or a pair of frames, as they take the
    /// place of normed token embeddings.
    pub fn encode(&mut self, patches: &Patches) -> Result<Vec<f32>> {
        let c = &self.config;
        let (h, w, len) = (patches.height, patches.width, c.patch_len());
        let pool = self.pool(patches);
        let side = MERGE * pool;
        ensure!(
            h > 0 && w > 0 && h.is_multiple_of(side) && w.is_multiple_of(side),
            "a grid of {h} x {w} patches is not made of {side} x {side} blocks"
        );
        ensure!(
            patches.data.len() == h * w * len,
            "{} values for {h} x {w} patches of {len}",
            patches.data.len()
        );
        ensure!(
            !patches.video || self.two_frames,
            "this mmproj file holds the sum of the two frames of the patch embedding, which is \
             enough for pictures but not for videos"
        );
        let same = |g: &Compiled| (g.height, g.width, g.pool) == (h, w, pool);
        if !self.compiled.as_ref().is_some_and(same) {
            // The old graph goes after the new one has its weights, which they share.
            let graph = self.graph(h, w, pool)?;
            self.compiled = Some(Compiled {
                height: h,
                width: w,
                pool,
                graph,
            });
        }
        let (order, _) = window_order(h, w, self.config.grid);
        let pick = |data: &[f32], n: usize| -> Vec<f32> {
            order
                .iter()
                .flat_map(|&i| &data[i * n..][..n])
                .copied()
                .collect()
        };
        let x = pick(&patches.data, len);
        let places = pick(&self.places(h, w), self.config.hidden);
        let (cos, sin) = self.rope(&order, w);
        let mut at = vec![0usize; order.len()];
        for (i, &patch) in order.iter().enumerate() {
            at[patch] = i;
        }
        let back: Vec<f32> = token_order(h, w, pool)
            .iter()
            .map(|&p| at[p] as f32)
            .collect();
        let want = self.tokens(patches) * self.config.out;
        let compiled = self.compiled.as_mut().context("no graph")?;
        let out = compiled.graph.run(&[
            ("x", &x),
            ("places", &places),
            ("cos", &cos),
            ("sin", &sin),
            ("back", &back),
        ]);
        let out = out
            .into_iter()
            .next()
            .context("the graph returned nothing")?;
        ensure!(
            out.len() == want && out.iter().all(|v| v.is_finite()),
            "the encoder returned {} values, some of them not finite, expected {want}",
            out.len()
        );
        Ok(out)
    }

    /// The learned positions of a `height` x `width` grid, row by row.
    fn places(&self, height: usize, width: usize) -> Vec<f32> {
        let (d, grid) = (self.config.hidden, self.config.grid);
        let (rows, columns) = if self.config.row_column {
            (height, width)
        } else {
            (width, height)
        };
        let mut out = vec![0f32; height * width * d];
        for (k, out) in out.chunks_exact_mut(d).enumerate() {
            for (y, a) in taps(k / columns, rows, grid) {
                for (x, b) in taps(k % columns, columns, grid) {
                    let row = &self.table[(y * grid + x) * d..][..d];
                    out.iter_mut().zip(row).for_each(|(o, v)| *o += a * b * v);
                }
            }
        }
        out
    }

    /// Rotary tables of the patches `order`: half of the angles follow the column, half the row,
    /// both counted from 1.
    fn rope(&self, order: &[usize], width: usize) -> (Vec<f32>, Vec<f32>) {
        let head = self.config.hidden / self.config.heads;
        let quarter = head / 4;
        let angles = |p: usize| {
            [p % width + 1, p / width + 1]
                .into_iter()
                .flat_map(move |at| {
                    (0..quarter)
                        .map(move |i| at as f64 / self.config.theta.powf(i as f64 / quarter as f64))
                })
        };
        let all = || order.iter().flat_map(|&p| angles(p));
        (
            all().map(|a| a.cos() as f32).collect(),
            all().map(|a| a.sin() as f32).collect(),
        )
    }

    fn graph(&self, height: usize, width: usize, pool: usize) -> Result<CompiledGraph> {
        let c = &self.config;
        let (n, d, len) = (height * width, c.hidden, c.patch_len());
        let head = d / c.heads;
        let (_, windows) = window_order(height, width, c.grid);
        let whole = [Windows { count: 1, size: n }];
        let mut b = Builder::new("muse-glimmer-vision", &self.ck);
        let x = b.input("x", &[1, n, len]);
        let places = b.input("places", &[1, n, d]);
        let cos = b.input("cos", &[n, head / 2]);
        let sin = b.input("sin", &[n, head / 2]);
        let back = b.input("back", &[n]);
        let embed = b.values(self.embed.clone(), &[len, d]);
        let x = b.g.mm(x, embed);
        let x = b.g.add(x, places);
        let mut x = b.layer_norm(x, "vision_tower.ln_pre", c.eps)?;
        for (i, &full) in c.full.iter().enumerate() {
            let name = |part: &str| format!("vision_tower.layers.{i}.{part}");
            let y = b.layer_norm(x, &name("norm1"), c.eps)?;
            let q = b.linear(y, &name("attn.q_proj"), d, true)?;
            let k = b.linear(y, &name("attn.k_proj"), d, true)?;
            let v = b.linear(y, &name("attn.v_proj"), d, true)?;
            let [q, k] = [q, k].map(|x| b.g.rope_styled(x, cos, sin, head, self.style));
            let mut parts = Vec::new();
            let mut start = 0;
            for w in if full { &whole[..] } else { &windows[..] } {
                let part = [q, k, v].map(|x| {
                    let x = b.g.narrow_(x, 1, start, w.count * w.size);
                    b.reshape(x, &[w.count, w.size, d])
                });
                let y = b.attention(part, c.heads, head, None);
                parts.push(b.reshape(y, &[1, w.count * w.size, d]));
                start += w.count * w.size;
            }
            let y = match parts[..] {
                [y] => y,
                _ => b.g.concat_(parts, 1),
            };
            let y = b.linear(y, &name("attn.proj"), d, true)?;
            x = b.g.add(x, y);
            let y = b.layer_norm(x, &name("norm2"), c.eps)?;
            let y = b.linear(y, &name("mlp.fc1"), c.ffn, true)?;
            let y = b.g.gelu(y);
            let y = b.linear(y, &name("mlp.fc2"), d, true)?;
            x = b.g.add(x, y);
        }
        let x = b.layer_norm(x, "vision_tower.ln_post", c.eps)?;
        let x = b.reshape(x, &[n, d]);
        let mut x = b.g.gather_(x, back, 0);
        let (cells, merged) = (MERGE * MERGE, pool * pool);
        let tokens = n / (cells * merged);
        if merged > 1 {
            x = b.reshape(x, &[tokens * cells, merged, d]);
            x = b.g.mean(x, vec![1], false);
        }
        let x = b.reshape(x, &[tokens, cells, d]);
        let x = b.g.transpose_(x, vec![0, 2, 1]);
        let x = b.reshape(x, &[1, tokens, cells * d]);
        let x = b.linear(x, "vision_adapter.fc1", c.projector, false)?;
        let x = b.g.gelu(x);
        let x = b.linear(x, "vision_adapter.fc2", c.projector, false)?;
        let x = b.g.gelu(x);
        let x = b.linear(x, "vision_projection", c.out, false)?;
        let x = b.rms_norm(x, vec![1.0], c.out_eps);
        let out = b.own(x);
        b.compile(self.device, &self.scope, vec![out])
    }

    /// The tensors of the file the encoder did not use, each with the reason. To be asked after
    /// [`Self::encode`]. A tensor without a known reason is an error.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| {
            let text = name.starts_with("language_model.") || name == "lm_head.weight";
            text.then_some("of the language model")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_each_patch_once() {
        for (h, w) in [(4, 4), (32, 32), (34, 32), (6, 70), (66, 70)] {
            let (mut order, groups) = window_order(h, w, 32);
            let covered: usize = groups.iter().map(|g| g.count * g.size).sum();
            assert_eq!(covered, h * w);
            order.sort_unstable();
            assert!(order.into_iter().eq(0..h * w));
        }
        let (order, groups) = window_order(3, 5, 2);
        assert_eq!(&order[..8], [0, 1, 5, 6, 2, 3, 7, 8]);
        assert_eq!(&order[8..], [4, 9, 10, 11, 12, 13, 14]);
        let sizes: Vec<_> = groups.iter().map(|g| (g.count, g.size)).collect();
        assert_eq!(sizes, [(2, 4), (1, 2), (2, 2), (1, 1)]);
    }

    #[test]
    fn tokens_are_blocks() {
        assert_eq!(token_order(2, 4, 1), [0, 1, 4, 5, 2, 3, 6, 7]);
        let pooled = token_order(4, 4, 2);
        assert_eq!(&pooled[..8], [0, 1, 4, 5, 2, 3, 6, 7]);
    }
}
