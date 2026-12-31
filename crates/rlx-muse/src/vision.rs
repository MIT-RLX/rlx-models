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

//! The Muse vision tower (one design for Glimmer 1.0, 1.5 and Spark).
//!
//! ```text
//! 2 × 14×14 patches → linear + learned 32×32 table, resampled → LayerNorm
//! 50 pre-LN layers, 2-D rotary: attention inside 32×32-patch windows, every
//!   4th and the last layer over the whole frame
//! LayerNorm → (1.5, video: 2×2 mean) → 2×2 patches folded into channels
//!   → fc GELU fc GELU → linear to the text width → RMS norm
//! ```
//!
//! Patches enter the graph already sorted by window, equal-sized windows next
//! to each other, so window attention is a batched matmul and needs no mask.
//! Attention scores are computed in pieces of at most `MAX_SCORES` values: a
//! full 4096-token image has 16 384 patches, whose score matrix would be 17 GB.

use crate::builder::{Built, Gb, Packing, Profile, compile, rotate};
use crate::media::Patches;
use crate::source::{Meta, MuseSource, rms_normalize};
use anyhow::{Result, anyhow, bail};
use rlx_gguf::MetaValue;
use rlx_runtime::{CompiledGraph, Device};
use rlx_tensor::{Tensor, cat, rlx_expr};

const MAX_SCORES: usize = 1 << 26;

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub patch: usize,
    pub merge: usize,
    /// Side of the position table and of an attention window, in patches.
    pub grid: usize,
    /// Per layer: attention over the whole frame.
    pub global: Vec<bool>,
    pub eps: f32,
    pub theta: f64,
    /// Muse Glimmer 1.0 and Muse Spark read the position table with rows and
    /// columns exchanged; Glimmer 1.5 does not.
    pub swapped_table: bool,
    /// Side of the mean pooling of video frames (1 = none).
    pub video_pool: usize,
    pub max_image_tokens: usize,
    pub max_frame_tokens: usize,
    pub max_frames: usize,
    pub fps: f64,
}

impl VisionConfig {
    pub fn from_source(src: &MuseSource) -> Result<Self> {
        // Limits from the released processor configs.
        let limits = |v15: bool| if v15 { (256, 600) } else { (144, 96) };
        match src.meta() {
            Meta::Hf(root) => {
                let c = root
                    .get("vision_config")
                    .ok_or_else(|| anyhow!("muse: config has no vision_config"))?;
                let u = |k: &str| {
                    c.get(k)
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .ok_or_else(|| anyhow!("muse: vision_config has no `{k}`"))
                };
                let layers = u("num_hidden_layers")?;
                let global = match c.get("layer_types").and_then(|v| v.as_array()) {
                    Some(t) => t
                        .iter()
                        .map(|t| match t.as_str() {
                            Some("full_attention") => Ok(true),
                            Some("window_attention") => Ok(false),
                            other => bail!("muse: vision layer type {other:?}"),
                        })
                        .collect::<Result<_>>()?,
                    None => every_fourth(layers),
                };
                let grid = u("pos_emb_height")?;
                if grid != u("pos_emb_width")? || u("patch_temporal")? != 2 {
                    bail!("muse: vision table must be square and patches two frames deep");
                }
                let v15 = c.get("use_ij_pos_encoding").and_then(|v| v.as_bool()) == Some(true);
                let ratio = u("video_compression_ratio").unwrap_or(1);
                let video_pool = ratio.isqrt();
                if video_pool * video_pool != ratio {
                    bail!("muse: video_compression_ratio {ratio} is not a square");
                }
                let (max_frame_tokens, max_frames) = limits(v15);
                Ok(Self {
                    hidden: u("hidden_size")?,
                    layers,
                    heads: u("num_attention_heads")?,
                    patch: u("patch_size")?,
                    merge: u("merge_size")?,
                    grid,
                    global,
                    eps: c
                        .get("layer_norm_eps")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1e-5) as f32,
                    theta: c
                        .pointer("/rope_parameters/rope_theta")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1e4),
                    swapped_table: !v15,
                    video_pool,
                    max_image_tokens: 4096,
                    max_frame_tokens,
                    max_frames,
                    fps: 2.0,
                })
            }
            Meta::Gguf(m) => {
                let kind = m
                    .get("clip.vision.projector_type")
                    .or_else(|| m.get("clip.projector_type"))
                    .and_then(MetaValue::as_str)
                    .unwrap_or("");
                let v15 = match kind {
                    "muse-glimmer" => false,
                    "muse-glimmer-1.5" => true,
                    other => bail!(
                        "muse: {} has projector `{other}`, not a Muse vision tower",
                        src.path().display()
                    ),
                };
                let u = |k: &str| {
                    m.get(&format!("clip.vision.{k}"))
                        .and_then(MetaValue::as_u32)
                        .map(|v| v as usize)
                        .ok_or_else(|| anyhow!("muse: mmproj has no clip.vision.{k}"))
                };
                let (layers, patch) = (u("block_count")?, u("patch_size")?);
                let rows = src.info("v.position_embd.weight")?.shape[0];
                let grid = rows.isqrt();
                if grid * grid != rows {
                    bail!("muse: position table of {rows} rows is not square");
                }
                let (max_frame_tokens, max_frames) = limits(v15);
                Ok(Self {
                    hidden: u("embedding_length")?,
                    layers,
                    heads: u("attention.head_count")?,
                    patch,
                    merge: u("spatial_merge_size")?,
                    grid,
                    global: every_fourth(layers),
                    eps: match m.get("clip.vision.attention.layer_norm_epsilon") {
                        Some(MetaValue::F32(e)) => *e,
                        _ => 1e-5,
                    },
                    theta: 1e4,
                    swapped_table: !v15,
                    video_pool: if v15 { 2 } else { 1 },
                    max_image_tokens: 4096,
                    max_frame_tokens,
                    max_frames,
                    fps: 2.0,
                })
            }
        }
    }

    /// Pixels per output token, per side.
    pub fn cell(&self, video: bool) -> usize {
        self.patch * self.merge * if video { self.video_pool } else { 1 }
    }

    /// Every canonical tensor with its shape (`projector` = its inner width,
    /// `out` = the text width), patch embedding aside.
    pub fn expected_tensors(
        &self,
        inter: usize,
        projector: usize,
        out: usize,
    ) -> Vec<(String, Vec<usize>)> {
        let d = self.hidden;
        let mut v = vec![
            (
                "v.position_embd.weight".to_string(),
                vec![self.grid * self.grid, d],
            ),
            (
                "mm.0.weight".into(),
                vec![projector, d * self.merge * self.merge],
            ),
            ("mm.1.weight".into(), vec![projector, projector]),
            ("mm.2.weight".into(), vec![out, projector]),
        ];
        let mut both = |k: String, w: Vec<usize>| {
            v.push((format!("{k}.bias"), vec![w[0]]));
            v.push((format!("{k}.weight"), w));
        };
        both("v.pre_ln".into(), vec![d]);
        both("v.post_ln".into(), vec![d]);
        for l in 0..self.layers {
            for s in ["ln1", "ln2"] {
                both(format!("v.blk.{l}.{s}"), vec![d]);
            }
            for s in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                both(format!("v.blk.{l}.{s}"), vec![d, d]);
            }
            both(format!("v.blk.{l}.ffn_up"), vec![inter, d]);
            both(format!("v.blk.{l}.ffn_down"), vec![d, inter]);
        }
        v
    }
}

fn every_fourth(layers: usize) -> Vec<bool> {
    (0..layers)
        .map(|l| (l + 1) % 4 == 0 || l + 1 == layers)
        .collect()
}

/// Host-side view of a patch grid: the order patches enter the graph in and
/// everything indexed by it.
struct Layout {
    /// Raster index of each graph row.
    order: Vec<usize>,
    /// `(windows, patches per window)` of consecutive equal windows.
    groups: Vec<(usize, usize)>,
    /// Graph rows in output order: pool block by pool block inside merge block
    /// by merge block.
    out: Vec<f32>,
}

fn layout(cfg: &VisionConfig, gh: usize, gw: usize, pool: usize) -> Layout {
    let g = cfg.grid;
    let mut windows: Vec<Vec<usize>> = Vec::new();
    for r0 in (0..gh).step_by(g) {
        for c0 in (0..gw).step_by(g) {
            let mut w = Vec::new();
            for r in r0..(r0 + g).min(gh) {
                w.extend((c0..(c0 + g).min(gw)).map(|c| r * gw + c));
            }
            windows.push(w);
        }
    }
    windows.sort_by_key(|w| std::cmp::Reverse(w.len()));
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for w in &windows {
        match groups.last_mut() {
            Some((n, l)) if *l == w.len() => *n += 1,
            _ => groups.push((1, w.len())),
        }
    }
    let order = windows.concat();
    let mut at = vec![0usize; order.len()];
    for (i, &r) in order.iter().enumerate() {
        at[r] = i;
    }
    let (m, mut out) = (cfg.merge, Vec::with_capacity(order.len()));
    let cell = m * pool;
    for r0 in (0..gh).step_by(cell) {
        for c0 in (0..gw).step_by(cell) {
            for k in 0..m * m {
                let (r1, c1) = (r0 + k / m * pool, c0 + k % m * pool);
                for p in 0..pool * pool {
                    out.push(at[(r1 + p / pool) * gw + c1 + p % pool] as f32);
                }
            }
        }
    }
    Layout { order, groups, out }
}

/// Bilinear taps of `grid_sample(align_corners=False, padding="zeros")`.
fn taps(i: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let x = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let f = x.floor();
    [f, f + 1.0].map(|t| {
        if t < 0.0 || t >= side as f32 {
            (0, 0.0)
        } else {
            (t as usize, 1.0 - (x - t).abs())
        }
    })
}

/// Resampled position table for raster patch `i` of a `gh × gw` grid.
fn position_row(
    cfg: &VisionConfig,
    table: &[f32],
    gh: usize,
    gw: usize,
    i: usize,
    out: &mut [f32],
) {
    let (g, d) = (cfg.grid, cfg.hidden);
    let (row, col) = if cfg.swapped_table {
        // The release enumerates the grid as if it were `gw × gh`: patch `i`
        // reads the `i`-th point of the transposed raster.
        (taps(i / gh, gw, g), taps(i % gh, gh, g))
    } else {
        (taps(i / gw, gh, g), taps(i % gw, gw, g))
    };
    for (r, wr) in row {
        for (c, wc) in col {
            let w = wr * wc;
            if w != 0.0 {
                let t = &table[(r * g + c) * d..][..d];
                out.iter_mut().zip(t).for_each(|(o, t)| *o += w * t);
            }
        }
    }
}

const PATCHES: &str = "patches";
const POS: &str = "pos";
const COS: &str = "cos";
const SIN: &str = "sin";
const OUT_IDX: &str = "out_idx";

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    groups: Vec<(usize, usize)>,
    pool: usize,
}

/// `softmax(q kᵀ / √d) v` for `w` windows of `l` rows starting at `at`.
fn attend(b: &mut Gb<'_>, qkv: [&Tensor; 3], at: usize, w: usize, l: usize) -> Tensor {
    let d = crate::builder::dims(qkv[0]);
    let (h, hd) = (d[1], d[2]);
    let (p_split, p_swap) = ([0usize, 2, 1, 3], [0usize, 2, 1]);
    let [q, k, v] = qkv.map(|t| {
        t.narrow(0, at, w * l)
            .reshape([w as i64, l as i64, h as i64, hd as i64])
            .transpose(p_split)
            .reshape([(w * h) as i64, l as i64, hd as i64])
    });
    let kt = k.transpose(p_swap);
    let s = b.c(1.0 / (hd as f32).sqrt());
    let step = (MAX_SCORES / (w * h * l)).clamp(1, l);
    let parts: Vec<Tensor> = (0..l)
        .step_by(step)
        .map(|i| {
            let q = q.narrow(1, i, step.min(l - i));
            rlx_expr!((q @ kt * s).softmax(-1) @ v)
        })
        .collect();
    cat(&parts.iter().collect::<Vec<_>>(), 1)
        .reshape([w as i64, h as i64, l as i64, hd as i64])
        .transpose(p_split)
        .reshape([(w * l) as i64, (h * hd) as i64])
}

/// The patch embedding `[hidden, 2 · 3 · patch²]`: one matrix in the released
/// safetensors, one convolution per frame in an mmproj — or a single folded
/// one, the sum of both.
fn patch_weight(src: &MuseSource, d: usize) -> Result<Vec<f32>> {
    let (a, shape) = src.tensor("v.patch_embd.weight")?;
    if shape.len() == 2 {
        return Ok(a);
    }
    let per = a.len() / d;
    let (a, c) = if src.has("v.patch_embd.weight.1") {
        (a, src.tensor("v.patch_embd.weight.1")?.0)
    } else {
        let half: Vec<f32> = a.iter().map(|x| x * 0.5).collect();
        (half.clone(), half)
    };
    Ok(a.chunks(per)
        .zip(c.chunks(per))
        .flat_map(|(a, c)| a.iter().chain(c).copied())
        .collect())
}

fn build(cfg: &VisionConfig, src: &MuseSource, packing: Packing, key: &Key) -> Result<Built> {
    let n: usize = key.groups.iter().map(|(w, l)| w * l).sum();
    let (d, h, hd) = (cfg.hidden, cfg.heads, cfg.hidden / cfg.heads);
    let mut b = Gb::new("muse_vision", src, packing);
    let patch_dim = 6 * cfg.patch * cfg.patch;
    let patches = b.declare(PATCHES, &[n, patch_dim]);
    let pos = b.declare(POS, &[n, d]);
    let cos = b.declare(COS, &[n, 1, hd]);
    let sin = b.declare(SIN, &[n, 1, hd]);
    let idx = b.declare(OUT_IDX, &[n]);
    let ln = |b: &mut Gb<'_>, key: &str, x: &Tensor| -> Result<Tensor> {
        let (g, z) = (b.w(&format!("{key}.weight"))?, b.w(&format!("{key}.bias"))?);
        Ok(rlx_expr!(x.layer_norm(g, z, ~cfg.eps)))
    };
    let lin = |b: &mut Gb<'_>, key: &str, x: &Tensor| -> Result<Tensor> {
        let y = b.lin(&format!("{key}.weight"), x)?;
        let z = b.w(&format!("{key}.bias"))?;
        Ok(rlx_expr!(y + z))
    };
    let wp = patch_weight(src, d)?;
    let wp = b.synth(
        "v.patch_embd#t",
        crate::builder::transpose(&wp, d, patch_dim),
        &[patch_dim, d],
    );
    let x = rlx_expr!(patches @ wp + pos);
    let mut x = ln(&mut b, "v.pre_ln", &x)?;
    let heads = [n as i64, h as i64, hd as i64];
    for l in 0..cfg.layers {
        let k_ = |s: &str| format!("v.blk.{l}.{s}");
        let y = ln(&mut b, &k_("ln1"), &x)?;
        let q = rotate(&lin(&mut b, &k_("attn_q"), &y)?.reshape(heads), &cos, &sin);
        let k = rotate(&lin(&mut b, &k_("attn_k"), &y)?.reshape(heads), &cos, &sin);
        let v = lin(&mut b, &k_("attn_v"), &y)?.reshape(heads);
        let mut parts = Vec::new();
        if cfg.global[l] {
            parts.push(attend(&mut b, [&q, &k, &v], 0, 1, n));
        } else {
            let mut at = 0;
            for &(count, len) in &key.groups {
                let per = (MAX_SCORES / (h * len * len)).clamp(1, count);
                for i in (0..count).step_by(per) {
                    let w = per.min(count - i);
                    parts.push(attend(&mut b, [&q, &k, &v], at, w, len));
                    at += w * len;
                }
            }
        }
        let a = cat(&parts.iter().collect::<Vec<_>>(), 0);
        let a = lin(&mut b, &k_("attn_out"), &a)?;
        x = rlx_expr!(x + a);
        let y = ln(&mut b, &k_("ln2"), &x)?;
        let y = lin(&mut b, &k_("ffn_up"), &y)?;
        let y = lin(&mut b, &k_("ffn_down"), &rlx_expr!(gelu(y)))?;
        x = rlx_expr!(x + y);
    }
    let mut x = ln(&mut b, "v.post_ln", &x)?.gather(&idx, 0);
    let (mut rows, dl) = (n, d as i64);
    if key.pool > 1 {
        let p = key.pool * key.pool;
        rows /= p;
        x = {
            let s = b.c(1.0 / p as f32);
            let y = x.reshape([rows as i64, p as i64, dl]).sum([1usize], false);
            rlx_expr!(y * s)
        };
    }
    let m = cfg.merge * cfg.merge;
    let toks = (rows / m) as i64;
    let swap = [0usize, 2, 1];
    let x = x
        .reshape([toks, m as i64, dl])
        .transpose(swap)
        .reshape([toks, m as i64 * dl]);
    let x = b.lin("mm.0.weight", &x)?;
    let x = b.lin("mm.1.weight", &rlx_expr!(gelu(x)))?;
    let x = b.lin("mm.2.weight", &rlx_expr!(gelu(x)))?;
    Ok(b.finish(&[&x]))
}

pub struct VisionTower {
    pub cfg: VisionConfig,
    device: Device,
    packing: Packing,
    table: Vec<f32>,
    /// The most recently used grids; a graph per image size would otherwise
    /// keep every arena of a long conversation.
    graphs: Vec<(Key, CompiledGraph)>,
}

const KEPT_GRAPHS: usize = 2;

impl VisionTower {
    /// The tower in `src`: an mmproj GGUF, or an HF checkpoint directory.
    pub fn new(src: &MuseSource, device: Device) -> Result<Self> {
        let cfg = VisionConfig::from_source(src)?;
        let (table, shape) = src.tensor("v.position_embd.weight")?;
        if shape != [cfg.grid * cfg.grid, cfg.hidden] {
            bail!("muse: position table is {shape:?}");
        }
        Ok(Self {
            packing: Packing::for_device(device),
            cfg,
            device,
            table,
            graphs: Vec::new(),
        })
    }

    /// One text-model row per output token of a frame (pair).
    pub fn encode(&mut self, src: &MuseSource, p: &Patches, video: bool) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let pool = if video { cfg.video_pool } else { 1 };
        let cell = cfg.merge * pool;
        if !p.gh.is_multiple_of(cell) || !p.gw.is_multiple_of(cell) || p.gh * p.gw == 0 {
            bail!(
                "muse: a {}×{} patch grid does not fold by {cell}",
                p.gh,
                p.gw
            );
        }
        let lay = layout(cfg, p.gh, p.gw, pool);
        let (n, d, hd) = (lay.order.len(), cfg.hidden, cfg.hidden / cfg.heads);
        let pd = p.data.len() / n;
        let mut patches = Vec::with_capacity(p.data.len());
        let mut pos = vec![0f32; n * d];
        let (mut cos, mut sin) = (Vec::with_capacity(n * hd), Vec::with_capacity(n * hd));
        for (j, &i) in lay.order.iter().enumerate() {
            patches.extend_from_slice(&p.data[i * pd..][..pd]);
            position_row(cfg, &self.table, p.gh, p.gw, i, &mut pos[j * d..][..d]);
            // Half of each head turns with the column, half with the row;
            // positions count from one.
            for at in [i % p.gw + 1, i / p.gw + 1] {
                for f in 0..hd / 4 {
                    let a = at as f64 * cfg.theta.powf(-((4 * f) as f64) / hd as f64);
                    cos.extend([a.cos() as f32; 2]);
                    sin.extend([a.sin() as f32; 2]);
                }
            }
        }
        let key = Key {
            groups: lay.groups,
            pool,
        };
        match self.graphs.iter().position(|(k, _)| *k == key) {
            Some(i) => {
                let g = self.graphs.remove(i);
                self.graphs.push(g);
            }
            None => {
                let g = compile(
                    build(cfg, src, self.packing, &key)?,
                    src,
                    self.device,
                    Profile::Encoder,
                )?;
                // Added before the oldest leaves, so shared weights stay alive.
                self.graphs.push((key, g));
                if self.graphs.len() > KEPT_GRAPHS {
                    self.graphs.remove(0);
                }
            }
        }
        let g = &mut self.graphs.last_mut().unwrap().1;
        let mut out = g
            .run(&[
                (PATCHES, &patches),
                (POS, &pos),
                (COS, &cos),
                (SIN, &sin),
                (OUT_IDX, &lay.out),
            ])
            .remove(0);
        let rows = n / (cell * cell);
        let w = out.len() / rows;
        for r in out.chunks_mut(w) {
            rms_normalize(r, 1e-5);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> VisionConfig {
        VisionConfig {
            hidden: 1,
            layers: 1,
            heads: 1,
            patch: 14,
            merge: 2,
            grid: 4,
            global: vec![true],
            eps: 1e-5,
            theta: 1e4,
            swapped_table: false,
            video_pool: 2,
            max_image_tokens: 4096,
            max_frame_tokens: 256,
            max_frames: 600,
            fps: 2.0,
        }
    }

    #[test]
    fn windows_group_by_size_and_output_folds_in_raster_order() {
        let l = layout(&cfg(), 6, 10, 1);
        assert_eq!(l.groups, [(2, 16), (3, 8), (1, 4)]);
        let mut o = l.order.clone();
        o.sort_unstable();
        assert_eq!(o, (0..60).collect::<Vec<_>>());
        let first: Vec<usize> = l.out[..8].iter().map(|&i| l.order[i as usize]).collect();
        assert_eq!(first, [0, 1, 10, 11, 2, 3, 12, 13]);
    }

    #[test]
    fn pooled_layout_lists_pool_blocks_inside_merge_blocks() {
        let l = layout(&cfg(), 4, 8, 2);
        let first: Vec<usize> = l.out[..8].iter().map(|&i| l.order[i as usize]).collect();
        assert_eq!(first, [0, 1, 8, 9, 2, 3, 10, 11]);
    }

    #[test]
    fn table_is_read_whole_at_its_own_size() {
        let mut c = cfg();
        let table: Vec<f32> = (0..16).map(|v| v as f32).collect();
        for i in 0..16 {
            let mut o = [0.0];
            position_row(&c, &table, 4, 4, i, &mut o);
            assert_eq!(o[0], i as f32);
        }
        // Exchanged axes agree on a square grid and scramble any other.
        c.swapped_table = true;
        let mut o = [0.0];
        position_row(&c, &table, 4, 4, 6, &mut o);
        assert_eq!(o[0], 6.0);
    }
}
