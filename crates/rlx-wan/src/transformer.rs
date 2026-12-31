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

//! `WanTransformer3DModel`: the denoiser of every Wan 2.1 and 2.2 model.
//!
//! Blocks: self-attention with three-axis rotary positions and cross-attention
//! to the text, both with RMS-normalized queries and keys, then a GELU MLP;
//! the timestep shifts, scales and gates the first and last. TI2V-5B gives
//! every latent frame its own timestep, so modulation is computed per frame.
//!
//! The blocks are compiled in groups bounded by their weight bytes: the host
//! copy of a group is freed before the next one is read.

use anyhow::{Context, Result, ensure};
use rlx_ir::HirGraphExt;
use rlx_ir::op::RopeStyle;
use rlx_runtime::{CompiledGraph, Device};
use std::ops::Range;

use crate::config::{MAX_POSITIONS, PATCH, TEXT_LEN, TransformerConfig};
use crate::graph::{Builder, Node, run};
use crate::weights::Store;

/// Latent sizes a transformer is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub frames: usize,
    /// Latent height and width.
    pub height: usize,
    pub width: usize,
    /// Timesteps a step passes: 1, or one per latent frame.
    pub timesteps: usize,
}

impl Geometry {
    pub fn tokens(&self) -> usize {
        self.frames * (self.height / PATCH) * (self.width / PATCH)
    }

    pub(crate) fn check(&self) -> Result<()> {
        let (h, w) = (self.height / PATCH, self.width / PATCH);
        ensure!(
            self.frames > 0 && h > 0 && w > 0,
            "empty latent {}x{}x{}",
            self.frames,
            self.height,
            self.width
        );
        ensure!(
            self.height.is_multiple_of(PATCH) && self.width.is_multiple_of(PATCH),
            "latent size {}x{} is not even",
            self.height,
            self.width
        );
        ensure!(
            self.frames.max(h).max(w) <= MAX_POSITIONS,
            "{}x{h}x{w} tokens exceed the {MAX_POSITIONS} positions of an axis",
            self.frames
        );
        ensure!(
            self.timesteps == 1 || self.timesteps == self.frames,
            "{} timesteps for {} latent frames",
            self.timesteps,
            self.frames
        );
        Ok(())
    }
}

/// Rotary tables `[tokens, head_dim / 2]`: time, height and width channels in
/// that order, theta 10000, computed in f64.
pub fn rope_tables(head_dim: usize, frames: usize, h: usize, w: usize) -> (Vec<f32>, Vec<f32>) {
    let side = 2 * (head_dim / 6);
    let time = head_dim - 2 * side;
    let axis = |dim: usize, len: usize| -> Vec<Vec<(f32, f32)>> {
        (0..len)
            .map(|pos| {
                (0..dim / 2)
                    .map(|i| {
                        let freq = 1.0 / 10000f64.powf(2.0 * i as f64 / dim as f64);
                        let a = pos as f64 * freq;
                        (a.cos() as f32, a.sin() as f32)
                    })
                    .collect()
            })
            .collect()
    };
    let (t, y, x) = (axis(time, frames), axis(side, h), axis(side, w));
    let mut cos = Vec::with_capacity(frames * h * w * head_dim / 2);
    let mut sin = Vec::with_capacity(cos.capacity());
    for a in &t {
        for b in &y {
            for c in &x {
                for &(co, si) in a.iter().chain(b).chain(c) {
                    cos.push(co);
                    sin.push(si);
                }
            }
        }
    }
    (cos, sin)
}

/// Sinusoidal embedding of a timestep in 0..1000: cosines, then sines.
pub fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let freq = |i: usize| (-(10000f32.ln()) * i as f32 / half as f32).exp();
    let cos = (0..half).map(|i| (t * freq(i)).cos());
    let sin = (0..half).map(|i| (t * freq(i)).sin());
    cos.chain(sin).collect()
}

/// `[C, F, H, W]` to one row of `C * 2 * 2` values per token.
pub fn patchify(x: &[f32], channels: usize, geo: &Geometry) -> Vec<f32> {
    let (f, h, w) = (geo.frames, geo.height, geo.width);
    let mut out = Vec::with_capacity(x.len());
    for t in 0..f {
        for y in (0..h).step_by(PATCH) {
            for z in (0..w).step_by(PATCH) {
                for c in 0..channels {
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            out.push(x[((c * f + t) * h + y + dy) * w + z + dx]);
                        }
                    }
                }
            }
        }
    }
    out
}

/// The transformer's output rows (`2 * 2 * C` per token) to `[C, F, H, W]`.
pub fn unpatchify(rows: &[f32], channels: usize, geo: &Geometry) -> Vec<f32> {
    let (f, h, w) = (geo.frames, geo.height, geo.width);
    let mut out = vec![0.0; rows.len()];
    let mut it = rows.iter();
    for t in 0..f {
        for y in (0..h).step_by(PATCH) {
            for z in (0..w).step_by(PATCH) {
                for dy in 0..PATCH {
                    for dx in 0..PATCH {
                        for c in 0..channels {
                            out[((c * f + t) * h + y + dy) * w + z + dx] =
                                *it.next().expect("rows hold every latent value");
                        }
                    }
                }
            }
        }
    }
    out
}

/// Block ranges whose stored weights stay under `max_bytes` each (one block at
/// least).
fn plan(store: &Store, cfg: &TransformerConfig, max_bytes: usize) -> Vec<Range<usize>> {
    let size = |i: usize| -> usize {
        let prefix = format!("blocks.{i}.");
        store
            .index()
            .tensors
            .range(prefix.clone()..)
            .take_while(|(k, _)| k.starts_with(&prefix))
            .map(|(k, _)| store.stored_bytes(k))
            .sum()
    };
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut used = 0;
    for i in 0..cfg.layers {
        let n = size(i);
        match out.last_mut() {
            Some(r) if used + n <= max_bytes => {
                r.end = i + 1;
                used += n;
            }
            _ => {
                out.push(i..i + 1);
                used = n;
            }
        }
    }
    out
}

struct Net<'a, 'c> {
    b: Builder<'a>,
    cfg: &'c TransformerConfig,
    geo: Geometry,
    one: Node,
    zero: Node,
}

impl<'a, 'c> Net<'a, 'c> {
    fn new(name: &str, store: &'a Store, cfg: &'c TransformerConfig, geo: Geometry) -> Self {
        let mut b = Builder::new(name, store);
        let d = cfg.dim();
        let one = b.value("one", vec![1.0; d], &[d]);
        let zero = b.value("zero", vec![0.0; d], &[d]);
        Self {
            b,
            cfg,
            geo,
            one,
            zero,
        }
    }

    /// `LayerNorm(x) * (1 + scale) + shift` on `[timesteps, tokens, dim]`.
    fn modulate(&mut self, x: Node, shift: Node, scale: Node) -> Node {
        let (one, zero, eps) = (self.one, self.zero, self.cfg.eps);
        let mut g = self.b.g();
        let n = g.ln(x, one, zero, eps);
        let s = g.mul(n, scale);
        let n = g.add(n, s);
        g.add(n, shift)
    }

    fn qk(&mut self, x: Node, prefix: &str, which: &str) -> Result<Node> {
        let d = self.cfg.dim();
        let key = format!("{prefix}.to_{which}");
        let q = self.b.matmul(x, &key)?;
        let shape = self.b.dims(q);
        let bias = self.b.weight(&format!("{key}.bias"), &[d])?;
        // rlx folds an addition into the RMS norm after it and then reads both
        // operands at full size, so the bias is broadcast before it is added.
        let q = {
            let mut g = self.b.g();
            let bias = g.expand_(bias, shape.iter().map(|&n| n as i64).collect());
            g.add(q, bias)
        };
        let gamma = self
            .b
            .weight(&format!("{prefix}.norm_{which}.weight"), &[d])?;
        let (zero, eps) = (self.zero, self.cfg.eps);
        Ok(self.b.g().rms_norm(q, gamma, zero, eps))
    }

    fn attention(
        &mut self,
        x: Node,
        kv: Node,
        prefix: &str,
        rope: Option<(Node, Node)>,
    ) -> Result<Node> {
        let mut q = self.qk(x, prefix, "q")?;
        let mut k = self.qk(kv, prefix, "k")?;
        let v = self.b.linear(kv, &format!("{prefix}.to_v"))?;
        let (heads, hd) = (self.cfg.heads, self.cfg.head_dim);
        if let Some((cos, sin)) = rope {
            let mut g = self.b.g();
            q = g.rope_styled(q, cos, sin, hd, RopeStyle::GptJ);
            k = g.rope_styled(k, cos, sin, hd, RopeStyle::GptJ);
        }
        let y = self.b.attention(q, k, v, heads, hd);
        self.b.linear(y, &format!("{prefix}.to_out.0"))
    }

    /// Block `i` on `x` `[1, S, D]`, with `e` `[timesteps, 6, D]`.
    fn block(
        &mut self,
        i: usize,
        x: Node,
        e: Node,
        text: Node,
        rope: (Node, Node),
    ) -> Result<Node> {
        let (d, s, t) = (self.cfg.dim(), self.geo.tokens(), self.geo.timesteps);
        let p = format!("blocks.{i}");
        let table = self
            .b
            .weight(&format!("{p}.scale_shift_table"), &[1, 6, d])?;
        let m: Vec<Node> = {
            let mut g = self.b.g();
            let e = g.add(e, table);
            (0..6).map(|k| g.narrow_(e, 1, k, 1)).collect()
        };
        let by_time = [t, s / t, d];
        let flat = [1, s, d];
        let gated = |net: &mut Self, x: Node, y: Node, gate: Node| {
            let y = net.b.reshape(y, &by_time);
            let y = net.b.g().mul(y, gate);
            let y = net.b.reshape(y, &flat);
            net.b.g().add(x, y)
        };

        let h = self.b.reshape(x, &by_time);
        let h = self.modulate(h, m[0], m[1]);
        let h = self.b.reshape(h, &flat);
        let y = self.attention(h, h, &format!("{p}.attn1"), Some(rope))?;
        let x = gated(self, x, y, m[2]);

        let gamma = self.b.weight(&format!("{p}.norm2.weight"), &[d])?;
        let beta = self.b.weight(&format!("{p}.norm2.bias"), &[d])?;
        let eps = self.cfg.eps;
        let h = self.b.g().ln(x, gamma, beta, eps);
        let y = self.attention(h, text, &format!("{p}.attn2"), None)?;
        let x = self.b.g().add(x, y);

        let h = self.b.reshape(x, &by_time);
        let h = self.modulate(h, m[3], m[4]);
        let h = self.b.reshape(h, &flat);
        let h = self.b.linear(h, &format!("{p}.ffn.net.0.proj"))?;
        let h = self.b.g().gelu_approx(h);
        let y = self.b.linear(h, &format!("{p}.ffn.net.2"))?;
        Ok(gated(self, x, y, m[5]))
    }

    fn embed(&mut self) -> Result<Node> {
        let (d, s) = (self.cfg.dim(), self.geo.tokens());
        let n = self.cfg.in_channels * PATCH * PATCH;
        let x = self.b.input("patches", &[1, s, n]);
        // The convolution's stride is its kernel: a matrix product per patch.
        let v = self.b.store.load("patch_embedding.weight")?;
        let mut w = vec![0.0; v.len()];
        crate::weights::transpose(&v, &mut w, d, n);
        let w = self.b.value("patch_embedding.weight", w, &[n, d]);
        let bias = self.b.weight("patch_embedding.bias", &[d])?;
        let mut g = self.b.g();
        let y = g.mm(x, w);
        Ok(g.add(y, bias))
    }

    fn head(&mut self, x: Node) -> Result<Node> {
        let (d, s, t) = (self.cfg.dim(), self.geo.tokens(), self.geo.timesteps);
        let temb = self.b.input("temb", &[t, 1, d]);
        let table = self.b.weight("scale_shift_table", &[1, 2, d])?;
        let (shift, scale) = {
            let mut g = self.b.g();
            let (shift, scale) = (g.narrow_(table, 1, 0, 1), g.narrow_(table, 1, 1, 1));
            (g.add(temb, shift), g.add(temb, scale))
        };
        let h = self.b.reshape(x, &[t, s / t, d]);
        let h = self.modulate(h, shift, scale);
        let h = self.b.reshape(h, &[1, s, d]);
        self.b.linear(h, "proj_out")
    }
}

/// A transformer compiled for one [`Geometry`].
pub struct WanTransformer {
    cfg: TransformerConfig,
    geo: Geometry,
    time: CompiledGraph,
    text: CompiledGraph,
    blocks: Vec<CompiledGraph>,
}

/// Default bound on the weights of one graph.
pub const GRAPH_BYTES: usize = 2 << 30;

impl WanTransformer {
    /// Read and compile every part. `max_bytes` bounds the weights compiled at
    /// once ([`GRAPH_BYTES`]).
    pub fn compile(
        store: &Store,
        cfg: &TransformerConfig,
        geo: Geometry,
        device: Device,
        max_bytes: usize,
    ) -> Result<Self> {
        geo.check()?;
        store.index().expect(&cfg.tensors())?;
        let (d, t) = (cfg.dim(), geo.timesteps);

        let time = {
            let mut b = Builder::new("wan_time", store);
            let x = b.input("t", &[t, cfg.freq_dim]);
            let p = "condition_embedder";
            let h = b.linear(x, &format!("{p}.time_embedder.linear_1"))?;
            let h = b.g().silu(h);
            let temb = b.linear(h, &format!("{p}.time_embedder.linear_2"))?;
            let h = b.g().silu(temb);
            let proj = b.linear(h, &format!("{p}.time_proj"))?;
            b.compile(vec![temb, proj], device)?
        };
        let text = {
            let mut b = Builder::new("wan_text", store);
            let x = b.input("text", &[1, TEXT_LEN, cfg.text_dim]);
            let p = "condition_embedder.text_embedder";
            let h = b.linear(x, &format!("{p}.linear_1"))?;
            let h = b.g().gelu_approx(h);
            let y = b.linear(h, &format!("{p}.linear_2"))?;
            b.compile(vec![y], device)?
        };

        let (gh, gw) = (geo.height / PATCH, geo.width / PATCH);
        let (cos, sin) = rope_tables(cfg.head_dim, geo.frames, gh, gw);
        let s = geo.tokens();
        let groups = plan(store, cfg, max_bytes);
        let mut blocks = Vec::new();
        for range in groups {
            let mut n = Net::new("wan_blocks", store, cfg, geo);
            let mut x = if range.start == 0 {
                n.embed()?
            } else {
                n.b.input("x", &[1, s, d])
            };
            let e = n.b.input("e", &[t, 6, d]);
            let text = n.b.input("text", &[1, TEXT_LEN, d]);
            let half = cfg.head_dim / 2;
            let rope = (
                n.b.value("rope_cos", cos.clone(), &[s, half]),
                n.b.value("rope_sin", sin.clone(), &[s, half]),
            );
            for i in range.clone() {
                x = n.block(i, x, e, text, rope)?;
            }
            if range.end == cfg.layers {
                x = n.head(x)?;
            }
            blocks.push(n.b.compile(vec![x], device)?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            geo,
            time,
            text,
            blocks,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    pub fn geometry(&self) -> Geometry {
        self.geo
    }

    /// Graphs the blocks were split into.
    pub fn graphs(&self) -> usize {
        self.blocks.len()
    }

    /// Project UMT5 states `[512, text_dim]` (zero past the prompt) to the
    /// transformer's width. Constant over a generation.
    pub fn embed_text(&mut self, states: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            states.len() == TEXT_LEN * self.cfg.text_dim,
            "text states have {} values, expected {TEXT_LEN} x {}",
            states.len(),
            self.cfg.text_dim
        );
        let out = run(&mut self.text, &[("text", states)])?;
        out.into_iter().next().context("no text output")
    }

    /// The velocity `[C, F, H, W]` for `latents` `[C_in, F, H, W]` at `timesteps`
    /// (0..1000, one or one per latent frame) under `text` from
    /// [`Self::embed_text`].
    pub fn forward(
        &mut self,
        latents: &[f32],
        timesteps: &[f32],
        text: &[f32],
    ) -> Result<Vec<f32>> {
        let (geo, cfg) = (self.geo, &self.cfg);
        let want = cfg.in_channels * geo.frames * geo.height * geo.width;
        ensure!(
            latents.len() == want,
            "latents have {} values, expected {want}",
            latents.len()
        );
        ensure!(
            timesteps.len() == geo.timesteps,
            "{} timesteps, compiled for {}",
            timesteps.len(),
            geo.timesteps
        );
        ensure!(
            text.len() == TEXT_LEN * cfg.dim(),
            "text has {} values, expected {TEXT_LEN} x {}",
            text.len(),
            cfg.dim()
        );
        let t: Vec<f32> = timesteps
            .iter()
            .flat_map(|&t| timestep_embedding(t, cfg.freq_dim))
            .collect();
        let mut cond = run(&mut self.time, &[("t", &t)])?.into_iter();
        let temb = cond.next().context("no timestep output")?;
        let e = cond.next().context("no modulation output")?;

        let mut x = patchify(latents, cfg.in_channels, &geo);
        let last = self.blocks.len() - 1;
        for (n, graph) in self.blocks.iter_mut().enumerate() {
            let name = if n == 0 { "patches" } else { "x" };
            let mut inputs = vec![(name, x.as_slice()), ("e", &e), ("text", text)];
            if n == last {
                inputs.push(("temb", &temb));
            }
            x = run(graph, &inputs)?
                .into_iter()
                .next()
                .context("no block output")?;
        }
        Ok(unpatchify(&x, cfg.out_channels, &geo))
    }
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::common::{Fixture, TempDir, close, data, write_component};
    use super::*;
    use crate::graph::SCORE_BYTES;
    use crate::weights::Family;

    /// Block 0 of the tiny model on inputs `x`, `e` and `text`.
    fn block<'a, 'c>(
        store: &'a Store,
        cfg: &'c TransformerConfig,
        geo: Geometry,
        score_bytes: usize,
    ) -> (Net<'a, 'c>, Node) {
        let (d, s) = (cfg.dim(), geo.tokens());
        let mut n = Net::new("block", store, cfg, geo);
        n.b.score_bytes = score_bytes;
        let x = n.b.input("x", &[1, s, d]);
        let e = n.b.input("e", &[geo.timesteps, 6, d]);
        let text = n.b.input("text", &[1, TEXT_LEN, d]);
        let (h, w) = (geo.height / PATCH, geo.width / PATCH);
        let (cos, sin) = rope_tables(cfg.head_dim, geo.frames, h, w);
        let table = [s, cfg.head_dim / 2];
        let rope = (n.b.value("cos", cos, &table), n.b.value("sin", sin, &table));
        let y = n.block(0, x, e, text, rope).unwrap();
        (n, y)
    }

    /// Bytes of the scores of each attention op.
    fn scores(n: &Net) -> Vec<usize> {
        let nodes = n.b.hir.nodes().iter();
        nodes
            .filter(|node| format!("{:?}", node.op).contains("Attention"))
            .map(|node| {
                let len = |i: usize| n.b.dims(node.inputs[i])[1];
                4 * n.cfg.heads * len(0) * len(1)
            })
            .collect()
    }

    #[test]
    fn attention_scores_are_bounded() {
        let f = Fixture::tiny("transformer_t2v");
        let dir = TempDir::new("scores");
        write_component(&dir.path("t"), &f.config(), &f.shapes(), "");
        let store = Store::open(&dir.path("t"), Family::Transformer).unwrap();
        let cfg = TransformerConfig::from_json(&f.config()).unwrap();

        // The default request: 832x480, 81 frames.
        let mut geo = Geometry {
            frames: 21,
            height: 60,
            width: 104,
            timesteps: 1,
        };
        let sizes = scores(&block(&store, &cfg, geo, SCORE_BYTES).0);
        assert!(sizes.iter().all(|n| *n <= SCORE_BYTES), "{sizes:?}");
        let all = 4 * cfg.heads * geo.tokens() * (geo.tokens() + TEXT_LEN);
        assert_eq!(sizes.iter().sum::<usize>(), all);

        // Runs of 7, 7 and 4 queries compute what 18 together do.
        (geo.frames, geo.height, geo.width) = (3, 4, 6);
        let (d, s) = (cfg.dim(), geo.tokens());
        let (x, e, text) = (
            data("x", s * d),
            data("e", 6 * d),
            data("text", TEXT_LEN * d),
        );
        let y = [(usize::MAX, 2), (4 * cfg.heads * s * 7, 3 + s)].map(|(bytes, ops)| {
            let (n, y) = block(&store, &cfg, geo, bytes);
            assert_eq!(scores(&n).len(), ops);
            let mut graph = n.b.compile(vec![y], Device::Cpu).unwrap();
            run(&mut graph, &[("x", &x), ("e", &e), ("text", &text)]).unwrap()
        });
        close("runs of queries", &y[1][0], &y[0][0], 1e-6);
    }

    #[test]
    fn patches_go_back_to_their_place() {
        let geo = Geometry {
            frames: 2,
            height: 4,
            width: 6,
            timesteps: 1,
        };
        let x: Vec<f32> = (0..3 * 2 * 4 * 6).map(|i| i as f32).collect();
        let rows = patchify(&x, 3, &geo);
        // First token: channel 0 at (0,0) (0,1) (1,0) (1,1), then channel 1.
        assert_eq!(rows[..5], [0.0, 1.0, 6.0, 7.0, 48.0]);
        // The output keeps channels last in a patch.
        let by_channel: Vec<f32> = rows
            .chunks(12)
            .flat_map(|r| (0..4).flat_map(move |p| (0..3).map(move |c| r[c * 4 + p])))
            .collect();
        assert_eq!(unpatchify(&by_channel, 3, &geo), x);
    }

    #[test]
    fn rotary_axes_split_the_head() {
        let (cos, sin) = rope_tables(128, 2, 3, 4);
        assert_eq!(cos.len(), 24 * 64);
        // Token (1, 0, 0) turns only the 22 time pairs.
        let row = &sin[12 * 64..13 * 64];
        assert!((row[0] - 1f32.sin()).abs() < 1e-7 && row[21] > 0.0);
        assert!(row[22..].iter().all(|s| *s == 0.0));
        // Token (0, 0, 1) turns only the last 21.
        let row = &sin[64..128];
        assert!(row[..43].iter().all(|s| *s == 0.0) && row[43] > 0.8);
    }
}
