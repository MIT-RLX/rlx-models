// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! RLX graphs of FlexGlue (Lindenberger et al., MIT License, CVG ETH Zurich):
//! the DINOv3-ConvNeXt descriptor with its stride-8 feature head, the
//! 9-layer self/cross transformer, and the correspondence-head layers.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use rlx_ir::hir::HirNodeId;
use rlx_ir::op::Activation;
use rlx_ir::{Graph, HirGraphExt};

use crate::nn::{Builder, Weights, f32s};

pub const DIM: usize = 512;
pub const HEADS: usize = 8;
pub const HEAD_DIM: usize = DIM / HEADS;
pub const FEATURE_DIM: usize = 256;
pub const SEARCH_DIM: usize = 64;
pub const LAYERS: usize = 9;
pub const STRIDE: usize = 8;

const DEPTHS: [usize; 4] = [3, 3, 27, 3];
const DIMS: [usize; 4] = [128, 256, 512, 1024];

/// FlexGlue blocks on the shared builder.
impl Builder<'_> {
    /// `Linear -> LayerNorm -> GELU -> Linear` (FlexGlue `ffn`) on `[n, 2 DIM]`.
    fn ffn(&mut self, x: HirNodeId, prefix: &str, n: usize) -> Result<HirNodeId> {
        let (h, d) = self.linear(x, &format!("{prefix}.0"), true)?;
        let h = self.ln(h, &format!("{prefix}.1"), d, 1e-5)?;
        let h = self.g().activation(Activation::Gelu, h, f32s(&[n, d]));
        Ok(self.linear(h, &format!("{prefix}.3"), true)?.0)
    }

    /// Interleaved rotary encoding `t cos + rotate_half(t) sin` on `[n, H, D]`.
    fn rotary(&mut self, t: HirNodeId, cos: HirNodeId, sin: HirNodeId, n: usize) -> HirNodeId {
        let half = HEAD_DIM / 2;
        let mut g = self.g();
        let pairs = g.reshape_(t, vec![n as i64, HEADS as i64, half as i64, 2]);
        let x1 = g.narrow_(pairs, 3, 0, 1);
        let x2 = g.narrow_(pairs, 3, 1, 1);
        let nx2 = g.neg(x2);
        let rot = g.concat_(vec![nx2, x1], 3);
        let rot = g.reshape_(rot, vec![n as i64, HEADS as i64, HEAD_DIM as i64]);
        let a = g.mul(t, cos);
        let b = g.mul(rot, sin);
        g.add(a, b)
    }

    fn fg_attention(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        n: usize,
        m: usize,
    ) -> HirNodeId {
        self.attention(q, k, v, n, m, HEADS, HEAD_DIM)
    }

    fn self_block(
        &mut self,
        x: HirNodeId,
        prefix: &str,
        n: usize,
        cos: HirNodeId,
        sin: HirNodeId,
    ) -> Result<HirNodeId> {
        // Wqkv rows are (H, D, 3) in the checkpoint; split them into blocks.
        let key = format!("{prefix}.Wqkv");
        let (wq, bq) = super::weights::qkv_blocks(self.w, &key)?;
        let mut proj = Vec::new();
        for (part, (w, b)) in ["q", "k", "v"].iter().zip(wq.into_iter().zip(bq)) {
            let wt = self.param(&format!("{key}.{part}.T"), w, &[DIM, DIM]);
            let bb = self.param(&format!("{key}.{part}.bias"), b, &[DIM]);
            let y = self.g().mm(x, wt);
            proj.push(self.g().add(y, bb));
        }
        let shape3 = vec![n as i64, HEADS as i64, HEAD_DIM as i64];
        let q = self.g().reshape_(proj[0], shape3.clone());
        let k = self.g().reshape_(proj[1], shape3);
        let q = self.ln(q, &format!("{prefix}.q_norm"), HEAD_DIM, 1e-5)?;
        let k = self.ln(k, &format!("{prefix}.k_norm"), HEAD_DIM, 1e-5)?;
        let q = self.rotary(q, cos, sin, n);
        let k = self.rotary(k, cos, sin, n);
        let msg = self.fg_attention(q, k, proj[2], n, n);
        let (msg, _) = self.linear(msg, &format!("{prefix}.out_proj"), true)?;
        let msg = self.ln(msg, &format!("{prefix}.message_norm"), DIM, 1e-5)?;
        let cat = self.g().concat_(vec![x, msg], 1);
        let f = self.ffn(cat, &format!("{prefix}.ffn"), n)?;
        Ok(self.g().add(x, f))
    }

    fn cross_block(
        &mut self,
        x0: HirNodeId,
        x1: HirNodeId,
        prefix: &str,
        n0: usize,
        n1: usize,
    ) -> Result<(HirNodeId, HirNodeId)> {
        let (qk0, _) = self.linear(x0, &format!("{prefix}.to_qk"), true)?;
        let (qk1, _) = self.linear(x1, &format!("{prefix}.to_qk"), true)?;
        let (v0, _) = self.linear(x0, &format!("{prefix}.to_v"), true)?;
        let (v1, _) = self.linear(x1, &format!("{prefix}.to_v"), true)?;
        let qk0 = self
            .g()
            .reshape_(qk0, vec![n0 as i64, HEADS as i64, HEAD_DIM as i64]);
        let qk1 = self
            .g()
            .reshape_(qk1, vec![n1 as i64, HEADS as i64, HEAD_DIM as i64]);
        let qk0 = self.ln(qk0, &format!("{prefix}.qk_norm"), HEAD_DIM, 1e-5)?;
        let qk1 = self.ln(qk1, &format!("{prefix}.qk_norm"), HEAD_DIM, 1e-5)?;
        let m0 = self.fg_attention(qk0, qk1, v1, n0, n1);
        let m1 = self.fg_attention(qk1, qk0, v0, n1, n0);
        let mut out = Vec::new();
        for (x, m, n) in [(x0, m0, n0), (x1, m1, n1)] {
            let (m, _) = self.linear(m, &format!("{prefix}.to_out"), true)?;
            let m = self.ln(m, &format!("{prefix}.message_norm"), DIM, 1e-5)?;
            let cat = self.g().concat_(vec![x, m], 1);
            let f = self.ffn(cat, &format!("{prefix}.ffn"), n)?;
            out.push(self.g().add(x, f));
        }
        Ok((out[0], out[1]))
    }
}

pub use crate::nn::interp_matrix;

/// Descriptor: `"image"` `[1, 3, s, s]` (normalized) -> `"features"`
/// `[1, 256, s/8, s/8]`.
pub fn descriptor_graph(w: &Weights, size: usize) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    ensure!(
        size.is_multiple_of(32),
        "descriptor input must be divisible by 32, got {size}"
    );
    let mut b = Builder::new("flexglue_descriptor", w);
    let mut x = b.input("image", &[1, 3, size, size]);
    let mut s = (3, size, size);
    let mut stages = Vec::new();
    for (i, (&depth, &dim)) in DEPTHS.iter().zip(&DIMS).enumerate() {
        let p = format!("extractor.backbone.downsample_layers.{i}");
        if i == 0 {
            (x, s) = b.conv(x, &format!("{p}.0"), s, dim, 4, 4, 0, 1, true)?;
            x = b.ln2d(x, &format!("{p}.1"), dim, 1e-6)?;
        } else {
            x = b.ln2d(x, &format!("{p}.0"), s.0, 1e-6)?;
            (x, s) = b.conv(x, &format!("{p}.1"), s, dim, 2, 2, 0, 1, true)?;
        }
        for j in 0..depth {
            let p = format!("extractor.backbone.stages.{i}.{j}");
            let (y, _) = b.conv(x, &format!("{p}.dwconv"), s, dim, 7, 1, 3, dim, true)?;
            let y = b.ln2d(y, &format!("{p}.norm"), dim, 1e-6)?;
            let y = pointwise(&mut b, y, &format!("{p}.pwconv1"), s, 4 * dim)?;
            let y = b
                .g()
                .activation(Activation::Gelu, y, f32s(&[1, 4 * dim, s.1, s.2]));
            let y = pointwise(&mut b, y, &format!("{p}.pwconv2"), (4 * dim, s.1, s.2), dim)?;
            let gamma = b.weight(&format!("{p}.gamma"), &[1, dim, 1, 1])?;
            let y = b.g().mul(y, gamma);
            x = b.g().add(x, y);
        }
        stages.push((x, s));
    }
    // LinearConvHead
    let h = "extractor.head";
    let (fine, fs) = stages[0];
    let y = b.ln2d(fine, &format!("{h}.stem.0"), fs.0, 1e-5)?;
    let (y, ys) = b.conv(y, &format!("{h}.stem.1"), fs, 128, 3, 1, 1, 1, true)?;
    let y = b.ln2d(y, &format!("{h}.stem.2"), 128, 1e-5)?;
    let y = b
        .g()
        .activation(Activation::Gelu, y, f32s(&[1, 128, ys.1, ys.2]));
    // pixel_unshuffle(2)
    let (oh, ow) = (ys.1 / 2, ys.2 / 2);
    let y = {
        let mut g = b.g();
        let y = g.reshape_(y, vec![1, 128, oh as i64, 2, ow as i64, 2]);
        let y = g.transpose_(y, vec![0, 1, 3, 5, 2, 4]);
        g.reshape_(y, vec![1, 512, oh as i64, ow as i64])
    };
    let (mut acc, _) = b.conv(
        y,
        &format!("{h}.fine_proj"),
        (512, oh, ow),
        DIM,
        1,
        1,
        0,
        1,
        true,
    )?;
    for (k, &(c, cs)) in stages[1..].iter().enumerate() {
        let n = b.ln2d(c, &format!("{h}.norms.{k}"), cs.0, 1e-5)?;
        let (p, ps) = b.conv(n, &format!("{h}.projs.{k}"), cs, DIM, 1, 1, 0, 1, false)?;
        let p = if (ps.1, ps.2) != (oh, ow) {
            b.upsample(p, ps, (oh, ow))
        } else {
            p
        };
        acc = b.g().add(acc, p);
    }
    let m = b.ln2d(acc, &format!("{h}.mlp.0"), DIM, 1e-5)?;
    let (m, _) = b.conv(
        m,
        &format!("{h}.mlp.1"),
        (DIM, oh, ow),
        DIM,
        1,
        1,
        0,
        1,
        true,
    )?;
    let m = b
        .g()
        .activation(Activation::Gelu, m, f32s(&[1, DIM, oh, ow]));
    let (m, _) = b.conv(
        m,
        &format!("{h}.mlp.3"),
        (DIM, oh, ow),
        DIM,
        1,
        1,
        0,
        1,
        true,
    )?;
    let x = b.g().add(acc, m);
    let (x, _) = b.conv(
        x,
        &format!("{h}.down"),
        (DIM, oh, ow),
        FEATURE_DIM,
        1,
        1,
        0,
        1,
        true,
    )?;
    let x = b.ln2d(x, &format!("{h}.out_norm"), FEATURE_DIM, 1e-5)?;
    b.g().set_outputs(vec![x]);
    b.finish()
}

/// A `Linear` of a ConvNeXt block applied per pixel as a 1x1 convolution.
fn pointwise(
    b: &mut Builder<'_>,
    x: HirNodeId,
    prefix: &str,
    (c, h, w): (usize, usize, usize),
    out: usize,
) -> Result<HirNodeId> {
    let wid = b.weight(&format!("{prefix}.weight"), &[out, c, 1, 1])?;
    let y = b
        .g()
        .conv2d(x, wid, [1, 1], [1, 1], [0, 0], 1, f32s(&[1, out, h, w]));
    let bias = b.weight(&format!("{prefix}.bias"), &[out])?;
    let b4 = b.g().reshape_(bias, vec![1, out as i64, 1, 1]);
    Ok(b.g().add(y, b4))
}

/// Transformer: `"f0"` `[n0, 256]`, `"f1"` `[n1, 256]` and the rotary tables
/// `"cos0"`, `"sin0"` `[n0, 1, 64]` (and `1`) -> refined tokens `[n, 512]`.
pub fn transformer_graph(
    w: &Weights,
    n0: usize,
    n1: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    transformer_graph_partial(w, n0, n1, LAYERS, false)
}

/// The first `layers` transformer layers; with `self_only` the last one stops
/// after its self-attention blocks (layer-by-layer parity checks).
pub fn transformer_graph_partial(
    w: &Weights,
    n0: usize,
    n1: usize,
    layers: usize,
    self_only: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let mut b = Builder::new("flexglue_transformer", w);
    let f0 = b.input("f0", &[n0, FEATURE_DIM]);
    let f1 = b.input("f1", &[n1, FEATURE_DIM]);
    let cos0 = b.input("cos0", &[n0, 1, HEAD_DIM]);
    let sin0 = b.input("sin0", &[n0, 1, HEAD_DIM]);
    let cos1 = b.input("cos1", &[n1, 1, HEAD_DIM]);
    let sin1 = b.input("sin1", &[n1, 1, HEAD_DIM]);
    let (mut x0, _) = b.linear(f0, "matcher.input_proj", true)?;
    let (mut x1, _) = b.linear(f1, "matcher.input_proj", true)?;
    for l in 0..layers {
        let p = format!("matcher.transformers.{l}");
        x0 = b.self_block(x0, &format!("{p}.self_attn"), n0, cos0, sin0)?;
        x1 = b.self_block(x1, &format!("{p}.self_attn"), n1, cos1, sin1)?;
        if self_only && l + 1 == layers {
            break;
        }
        (x0, x1) = b.cross_block(x0, x1, &format!("{p}.cross_attn"), n0, n1)?;
    }
    b.g().set_outputs(vec![x0, x1]);
    b.finish()
}

/// Search logits of the head of `layer`: `"query"` `[ni, 512]`, `"target"`
/// `[nj, 512]` -> `temperature * normalize(to_search q) normalize(to_search t)^T`.
pub fn logits_graph(
    w: &Weights,
    layer: usize,
    ni: usize,
    nj: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let mut b = Builder::new("flexglue_logits", w);
    let q = b.input("query", &[ni, DIM]);
    let t = b.input("target", &[nj, DIM]);
    let p = format!("matcher.heads.{layer}");
    let mut outs = Vec::new();
    for (x, n) in [(q, ni), (t, nj)] {
        let (s, _) = b.linear(x, &format!("{p}.to_search"), true)?;
        let sq = b.g().mul(s, s);
        let ss = b.g().sum(sq, vec![1], true);
        let eps = b.constant("eps", vec![1e-24], &[1]);
        let ss = b.g().add(ss, eps);
        let inv = b.g().activation(Activation::Rsqrt, ss, f32s(&[n, 1]));
        outs.push(b.g().mul(s, inv));
    }
    let st = b.g().transpose_(outs[1], vec![1, 0]);
    let logits = b.g().mm(outs[0], st);
    let temp = b.weight(&format!("{p}.temperature"), &[1])?;
    let logits = b.g().mul(logits, temp);
    b.g().set_outputs(vec![logits]);
    b.finish()
}

/// Offset head of `layer`: `"f_query"`, `"f_match"` `[n, 512]` -> bin logits
/// `[n, 36]` and the matchability logit `[n, 1]` (zeros for layer 0).
pub fn offset_graph(
    w: &Weights,
    layer: usize,
    n: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let mut b = Builder::new("flexglue_offset", w);
    let fq = b.input("f_query", &[n, DIM]);
    let fm = b.input("f_match", &[n, DIM]);
    let p = format!("matcher.heads.{layer}.offset_head");
    let mut enc = Vec::new();
    for (x, name) in [(fq, "query_encoder"), (fm, "match_encoder")] {
        let (h, d) = b.linear(x, &format!("{p}.{name}.0"), true)?;
        let h = b.ln(h, &format!("{p}.{name}.1"), d, 1e-5)?;
        let h = b.g().relu(h);
        enc.push(b.linear(h, &format!("{p}.{name}.3"), true)?.0);
    }
    let cat = b.g().concat_(enc, 1);
    let (h, d) = b.linear(cat, &format!("{p}.head.0"), true)?;
    let h = b.ln(h, &format!("{p}.head.1"), d, 1e-5)?;
    let h = b.g().relu(h);
    let (bins, _) = b.linear(h, &format!("{p}.head.3"), true)?;
    let key = format!("matcher.heads.{layer}.matchability");
    let m = if w.contains(&format!("{key}.weight")) {
        b.linear(fq, &key, true)?.0
    } else {
        // Layer-0 heads have no matchability: a large logit makes it 1.
        b.constant("matchability", vec![30.0; n], &[n, 1])
    };
    b.g().set_outputs(vec![bins, m]);
    b.finish()
}

/// Checkpoint layout check: the head of the last layer must be present.
pub fn check_weights(w: &Weights) -> Result<()> {
    w.get(&format!("matcher.heads.{LAYERS}.to_search.weight"))
        .with_context(|| format!("FlexGlue checkpoint without the layer-{LAYERS} head"))?;
    w.get("extractor.backbone.downsample_layers.0.0.weight")
        .context("FlexGlue checkpoint without the descriptor (extractor.*)")?;
    Ok(())
}
