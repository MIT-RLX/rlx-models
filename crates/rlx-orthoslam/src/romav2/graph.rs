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

//! RLX graphs of RoMa v2 (Edstedt et al., MIT License): the multi-view
//! matcher (alternating global / per-view attention, cosine-softmax match
//! embedding, DPT head), the VGG19-BN fine features with the refiners' input
//! projections, and the convolutional refiners.

use std::collections::HashMap;

use anyhow::Result;
use rlx_ir::Op;
use rlx_ir::hir::HirNodeId;
use rlx_ir::op::{MaskKind, ReduceOp};
use rlx_ir::{Graph, HirGraphExt};

use crate::nn::{Builder, Weights, f32s};

/// Multi-view ViT-B of the matcher.
pub const MV_DIM: usize = 768;
pub const MV_HEADS: usize = 12;
pub const MV_HEAD_DIM: usize = MV_DIM / MV_HEADS;
pub const MV_DEPTH: usize = 12;
/// Descriptor (DINOv3 ViT-L/16) feature width and the matcher's output width.
pub const FEAT: usize = 1024;

/// Refiner of one patch size: (feature width, projection, displacement
/// embedding, local-correlation radius).
#[derive(Debug, Clone, Copy)]
pub struct RefinerSpec {
    pub patch: usize,
    pub feat: usize,
    pub proj: usize,
    pub disp: usize,
    pub radius: Option<usize>,
}

impl RefinerSpec {
    pub fn hidden(&self) -> usize {
        2 * self.proj + self.disp + self.corr()
    }

    pub fn corr(&self) -> usize {
        self.radius.map_or(0, |r| (2 * r + 1).pow(2))
    }
}

/// `roma-4-pow2`, coarse to fine.
pub const REFINERS: [RefinerSpec; 3] = [
    RefinerSpec {
        patch: 4,
        feat: 256,
        proj: 192,
        disp: 79,
        radius: Some(3),
    },
    RefinerSpec {
        patch: 2,
        feat: 128,
        proj: 48,
        disp: 23,
        radius: Some(1),
    },
    RefinerSpec {
        patch: 1,
        feat: 64,
        proj: 12,
        disp: 8,
        radius: None,
    },
];

const HIDDEN_BLOCKS: usize = 8;
const KERNEL: usize = 5;
const DPT_CHANNELS: [usize; 4] = [256, 512, 1024, 1024];
const DPT_FEATURES: usize = 256;

impl Builder<'_> {
    /// One `SelfAttentionBlock` of the multi-view ViT on `[2n, 768]`
    /// (views stacked): global attention over both views, or per-view
    /// attention with RoPE (`cos`, `sin` `[2n, 1, 64]`).
    fn mv_block(
        &mut self,
        x: HirNodeId,
        p: &str,
        n: usize,
        rope: Option<(HirNodeId, HirNodeId)>,
    ) -> Result<HirNodeId> {
        let rows = 2 * n;
        let h = self.ln(x, &format!("{p}.norm1"), MV_DIM, 1e-6)?;
        let (qkv, _) = self.linear(h, &format!("{p}.attn.qkv"), true)?;
        let (mut q, mut k, v) = {
            let mut g = self.g();
            (
                g.narrow_(qkv, 1, 0, MV_DIM),
                g.narrow_(qkv, 1, MV_DIM, MV_DIM),
                g.narrow_(qkv, 1, 2 * MV_DIM, MV_DIM),
            )
        };
        let o = if let Some((cos, sin)) = rope {
            q = self.rope_half_bf16(q, cos, sin, rows, MV_HEADS, MV_HEAD_DIM);
            k = self.rope_half_bf16(k, cos, sin, rows, MV_HEADS, MV_HEAD_DIM);
            let mut g = self.g();
            let shape = vec![2, n as i64, MV_HEADS as i64, MV_HEAD_DIM as i64];
            let (q, k, v) = (
                g.reshape_(q, shape.clone()),
                g.reshape_(k, shape.clone()),
                g.reshape_(v, shape),
            );
            let o = g.attention_kind(
                q,
                k,
                v,
                MV_HEADS,
                MV_HEAD_DIM,
                MaskKind::None,
                f32s(&[2, n, MV_HEADS, MV_HEAD_DIM]),
            );
            g.reshape_(o, vec![rows as i64, MV_DIM as i64])
        } else {
            self.attention(q, k, v, rows, rows, MV_HEADS, MV_HEAD_DIM)
        };
        let (o, _) = self.linear(o, &format!("{p}.attn.proj"), true)?;
        let x = self.g().add(x, o);
        let h = self.ln(x, &format!("{p}.norm2"), MV_DIM, 1e-6)?;
        let (h, d) = self.linear(h, &format!("{p}.mlp.fc1"), true)?;
        let h = self
            .g()
            .activation(rlx_ir::op::Activation::Gelu, h, f32s(&[rows, d]));
        let (h, _) = self.linear(h, &format!("{p}.mlp.fc2"), true)?;
        Ok(self.g().add(x, h))
    }

    /// Row-wise `x / ||x||` of `[n, d]`.
    fn l2_rows(&mut self, x: HirNodeId, n: usize) -> HirNodeId {
        let sq = self.g().mul(x, x);
        let ss = self.g().sum(sq, vec![1], true);
        let r = self
            .g()
            .activation(rlx_ir::op::Activation::Rsqrt, ss, f32s(&[n, 1]));
        self.g().mul(x, r)
    }

    /// DPT `ResidualConvUnit`; its in-place ReLU makes the skip `relu(x)`.
    fn rcu(&mut self, x: HirNodeId, p: &str, s: (usize, usize, usize)) -> Result<HirNodeId> {
        let r = self.g().relu(x);
        let (y, _) = self.conv(r, &format!("{p}.conv1"), s, s.0, 3, 1, 1, 1, true)?;
        let y = self.g().relu(y);
        let (y, _) = self.conv(y, &format!("{p}.conv2"), s, s.0, 3, 1, 1, 1, true)?;
        Ok(self.g().add(y, r))
    }

    /// DPT `FeatureFusionBlock` to `size` (bilinear, `align_corners=True`).
    fn fusion(
        &mut self,
        x: HirNodeId,
        skip: Option<HirNodeId>,
        p: &str,
        s: (usize, usize, usize),
        size: (usize, usize),
    ) -> Result<(HirNodeId, (usize, usize, usize))> {
        let mut out = x;
        if let Some(sk) = skip {
            let res = self.rcu(sk, &format!("{p}.resConfUnit1"), s)?;
            out = self.g().add(out, res);
        }
        let out = self.rcu(out, &format!("{p}.resConfUnit2"), s)?;
        let out = self.resize(out, s, size, true);
        let s2 = (s.0, size.0, size.1);
        let (out, _) = self.conv(out, &format!("{p}.out_conv"), s2, s.0, 1, 1, 0, 1, true)?;
        Ok((out, s2))
    }

    /// `ConvTranspose2d` with `kernel == stride` (non-overlapping) of tokens
    /// `[h * w, cin]` -> `[1, cout, h k, w k]`.
    fn conv_transpose_tokens(
        &mut self,
        x: HirNodeId,
        p: &str,
        (cin, h, w): (usize, usize, usize),
        cout: usize,
        k: usize,
    ) -> Result<HirNodeId> {
        let wm = self.weight(&format!("{p}.weight"), &[cin, cout * k * k])?;
        let b = self.weight(&format!("{p}.bias"), &[cout])?;
        let mut g = self.g();
        let y = g.mm(x, wm);
        let y = g.reshape_(y, vec![h as i64, w as i64, cout as i64, k as i64, k as i64]);
        let y = g.transpose_(y, vec![2, 0, 3, 1, 4]);
        let y = g.reshape_(y, vec![1, cout as i64, (h * k) as i64, (w * k) as i64]);
        let b4 = g.reshape_(b, vec![1, cout as i64, 1, 1]);
        Ok(g.add(y, b4))
    }
}

/// Matcher: `"a11"`, `"a17"`, `"b11"`, `"b17"` (descriptor layers, `[hw, 1024]`),
/// `"cos"`, `"sin"` (`[2 hw, 1, 64]`, both views) and `"pos"` (the Fourier
/// grid embedding of view B, `[hw, 1024]`) -> the DPT output `[1, 3, 4h, 4w]`
/// (warp x, y and the overlap logit of A -> B) and the multi-view features
/// `[2 hw, 1024]`.
pub fn matcher_graph(
    w: &Weights,
    (h, wd): (usize, usize),
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let n = h * wd;
    let mut b = Builder::new("romav2_matcher", w);
    let a11 = b.input("a11", &[n, FEAT]);
    let a17 = b.input("a17", &[n, FEAT]);
    let b11 = b.input("b11", &[n, FEAT]);
    let b17 = b.input("b17", &[n, FEAT]);
    let cos = b.input("cos", &[2 * n, 1, MV_HEAD_DIM]);
    let sin = b.input("sin", &[2 * n, 1, MV_HEAD_DIM]);
    let pos = b.input("pos", &[n, FEAT]);
    let fa = b.g().concat_(vec![a11, a17], 1);
    let fb = b.g().concat_(vec![b11, b17], 1);
    let x = b.g().concat_(vec![fa, fb], 0);
    let (mut x, _) = b.linear(x, "matcher.mv_vit.projector", true)?;
    for i in 0..MV_DEPTH {
        let rope = (i % 2 == 1).then_some((cos, sin));
        x = b.mv_block(x, &format!("matcher.mv_vit.blocks.{i}"), n, rope)?;
    }
    let x = b.ln(x, "matcher.mv_vit.norm", MV_DIM, 1e-6)?;
    let (x, _) = b.linear(x, "matcher.mv_vit.output_projector", true)?;
    let mva = b.g().narrow_(x, 0, 0, n);
    let mvb = b.g().narrow_(x, 0, n, n);
    // softmax(cos(A, B) / temp) @ pos
    let na = b.l2_rows(mva, n);
    let nb = b.l2_rows(mvb, n);
    let nbt = b.g().transpose_(nb, vec![1, 0]);
    let sim = b.g().mm(na, nbt);
    let temp = w.scalar("matcher.temp")?;
    let inv = b.scalar("inv_temp", 1.0 / temp);
    let sim = b.g().mul(sim, inv);
    let attn = b.g().sm(sim, 1);
    let emb = b.g().mm(attn, pos);
    let t1 = b.g().add(a17, mva);
    let t1 = b.g().add(t1, emb);
    // DPT head on [a11, a11, t1, t1]
    let tokens = [a11, a11, t1, t1];
    let mut layers = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        let t = b.ln(t, "matcher.head.norm", FEAT, 1e-5)?;
        let oc = DPT_CHANNELS[i];
        let (t, _) = b.linear(t, &format!("matcher.head.projects.{i}"), true)?;
        let rl = format!("matcher.head.resize_layers.{i}");
        let (y, s) = match i {
            0 => (
                b.conv_transpose_tokens(t, &rl, (oc, h, wd), oc, 4)?,
                (oc, 4 * h, 4 * wd),
            ),
            1 => (
                b.conv_transpose_tokens(t, &rl, (oc, h, wd), oc, 2)?,
                (oc, 2 * h, 2 * wd),
            ),
            2 => (b.tokens_to_nchw(t, (oc, h, wd)), (oc, h, wd)),
            _ => {
                let y = b.tokens_to_nchw(t, (oc, h, wd));
                b.conv(y, &rl, (oc, h, wd), oc, 3, 2, 1, 1, true)?
            }
        };
        let (y, s) = b.conv(
            y,
            &format!("matcher.head.scratch.layer{}_rn", i + 1),
            s,
            DPT_FEATURES,
            3,
            1,
            1,
            1,
            false,
        )?;
        layers.push((y, s));
    }
    let sc = "matcher.head.scratch";
    let (l1, l2, l3, l4) = (layers[0], layers[1], layers[2], layers[3]);
    let (out, s) = b.fusion(
        l4.0,
        None,
        &format!("{sc}.refinenet4"),
        l4.1,
        (l3.1.1, l3.1.2),
    )?;
    let (out, s) = b.fusion(
        out,
        Some(l3.0),
        &format!("{sc}.refinenet3"),
        s,
        (l2.1.1, l2.1.2),
    )?;
    let (out, s) = b.fusion(
        out,
        Some(l2.0),
        &format!("{sc}.refinenet2"),
        s,
        (l1.1.1, l1.1.2),
    )?;
    let (out, s) = b.fusion(
        out,
        Some(l1.0),
        &format!("{sc}.refinenet1"),
        s,
        (2 * l1.1.1, 2 * l1.1.2),
    )?;
    let (out, s) = b.conv(
        out,
        &format!("{sc}.output_conv1"),
        s,
        DPT_FEATURES / 2,
        3,
        1,
        1,
        1,
        true,
    )?;
    let out = b.resize(out, s, (4 * h, 4 * wd), true);
    let s = (s.0, 4 * h, 4 * wd);
    let (out, s) = b.conv(
        out,
        &format!("{sc}.output_conv2.0"),
        s,
        32,
        3,
        1,
        1,
        1,
        true,
    )?;
    let out = b.g().relu(out);
    let (out, _) = b.conv(out, &format!("{sc}.output_conv2.2"), s, 3, 1, 1, 0, 1, true)?;
    b.g().set_outputs(vec![out, x]);
    b.finish()
}

/// Fine features: `"image"` `[1, 3, H, W]` (ImageNet-normalized) -> the
/// refiners' projected features `[H/p * W/p, proj]` for p = 4, 2, 1
/// (VGG19-BN through its third block, then `refiners.{p}.proj`).
pub fn features_graph(
    w: &Weights,
    (h, wd): (usize, usize),
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let mut b = Builder::new("romav2_features", w);
    let img = b.input("image", &[1, 3, h, wd]);
    let p = "refiner_features.layers";
    // (conv index, out channels); a max pool follows indices 3 and 10
    let convs = [
        (0, 64),
        (3, 64),
        (7, 128),
        (10, 128),
        (14, 256),
        (17, 256),
        (20, 256),
        (23, 256),
    ];
    let mut x = img;
    let mut s = (3, h, wd);
    let mut feats = HashMap::new();
    for (ci, oc) in convs {
        (x, s) = b.conv_bn(
            x,
            &format!("{p}.{ci}"),
            &format!("{p}.{}", ci + 1),
            s,
            oc,
            3,
            1,
            1,
            1,
            1e-5,
        )?;
        x = b.g().relu(x);
        match ci {
            3 | 10 => {
                feats.insert(if ci == 3 { 1 } else { 2 }, (x, s));
                s = (s.0, s.1 / 2, s.2 / 2);
                x = b.g().add_node(
                    Op::Pool {
                        kind: ReduceOp::Max,
                        kernel_size: vec![2, 2],
                        stride: vec![2, 2],
                        padding: vec![0, 0],
                    },
                    vec![x],
                    f32s(&[1, s.0, s.1, s.2]),
                );
            }
            23 => {
                feats.insert(4, (x, s));
            }
            _ => {}
        }
    }
    let mut outs = Vec::new();
    for spec in REFINERS {
        let (f, fs) = feats[&spec.patch];
        let t = b.nchw_to_tokens(f, fs);
        let (t, _) = b.linear(t, &format!("refiners.{}.proj", spec.patch), true)?;
        outs.push(t);
    }
    b.g().set_outputs(outs);
    b.finish()
}

/// Refiner of `spec` on an `h x w` grid: `"fa"`, `"fba"` `[hw, proj]`,
/// `"disp"` `[hw, 2]` (scaled displacement) and `"corr"` `[hw, K]` ->
/// `[1, 6, h, w]` (warp displacement x, y; confidence deltas).
pub fn refiner_graph(
    w: &Weights,
    spec: &RefinerSpec,
    (h, wd): (usize, usize),
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let n = h * wd;
    let p = format!("refiners.{}", spec.patch);
    let mut b = Builder::new("romav2_refiner", w);
    let fa = b.input("fa", &[n, spec.proj]);
    let fba = b.input("fba", &[n, spec.proj]);
    let disp = b.input("disp", &[n, 2]);
    let (emb, _) = b.linear(disp, &format!("{p}.disp_emb"), true)?;
    let mut parts = vec![fa, fba, emb];
    if spec.radius.is_some() {
        parts.push(b.input("corr", &[n, spec.corr()]));
    }
    let d = b.g().concat_(parts, 1);
    let c = spec.hidden();
    let mut x = b.tokens_to_nchw(d, (c, h, wd));
    let s = (c, h, wd);
    let blocks = std::iter::once(format!("{p}.block1"))
        .chain((0..HIDDEN_BLOCKS).map(|i| format!("{p}.hidden_blocks.{i}")));
    for bp in blocks {
        (x, _) = b.conv_bn(
            x,
            &format!("{bp}.conv_depthwise"),
            &format!("{bp}.norm"),
            s,
            c,
            KERNEL,
            1,
            KERNEL / 2,
            c,
            1e-5,
        )?;
        x = b.g().relu(x);
        (x, _) = b.conv(x, &format!("{bp}.conv_pointwise"), s, c, 1, 1, 0, 1, true)?;
    }
    let (warp, _) = b.conv(x, &format!("{p}.warp_head"), s, 2, 1, 1, 0, 1, true)?;
    let (conf, _) = b.conv(x, &format!("{p}.confidence_head"), s, 4, 1, 1, 0, 1, true)?;
    let out = b.g().concat_(vec![warp, conf], 1);
    b.g().set_outputs(vec![out]);
    b.finish()
}
