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

//! Command line.
//! The network for one batch and image size: `pixels` `[B, 3, H, W]` to `logits`,
//! `[B, classes, H/4, W/4]` for a segmentation model and `[B, classes]` for a classifier.

use anyhow::Result;
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_flow::{BuiltModel, CompileProfile};
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::shape::attention_shape;
use rlx_ir::{DType, HirGraphExt, Shape};

use crate::config::{Head, LAYER_NORM_EPS, SegformerConfig, Stage};
use crate::weights::Params;

/// Build the graph over parameters from [`crate::weights::prepare`].
pub fn build(
    cfg: &SegformerConfig,
    params: Params,
    batch: usize,
    input: [usize; 2],
) -> Result<BuiltModel> {
    let grids = cfg.grids(input)?;
    let mut hir = HirModule::new("rlx_segformer");
    let mut net = Net {
        g: HirMut::new(&mut hir),
        batch,
    };
    let shape = Shape::new(&[batch, 3, input[0], input[1]], DType::F32);
    let mut x = net.g.input("pixels", shape);
    let mut before = 3;
    let mut maps = vec![];
    for (s, st) in cfg.stages.iter().enumerate() {
        let y = net.stage(x, s, st, before, grids[s]);
        maps.push(y);
        before = st.width;
        if s + 1 < cfg.stages.len() {
            x = net.map_of(y, before, grids[s]);
        }
    }
    let logits = match cfg.head {
        Head::Classification => {
            let y = net.g.mean(maps[maps.len() - 1], vec![1], false);
            net.linear(y, "classifier", before, cfg.num_classes)
        }
        Head::Segmentation { width } => net.decode(cfg, &maps, &grids, width),
    };
    net.g.set_outputs(vec![logits]);
    built_from_hir_with_profile(hir, params, CompileProfile::encoder())
}

struct Net<'a> {
    g: HirMut<'a>,
    batch: usize,
}

impl Net<'_> {
    fn param(&mut self, name: &str, shape: &[usize]) -> HirNodeId {
        self.g.param(name, Shape::new(shape, DType::F32))
    }

    fn linear(&mut self, x: HirNodeId, key: &str, i: usize, o: usize) -> HirNodeId {
        let w = self.param(&format!("{key}.weight"), &[i, o]);
        let b = self.param(&format!("{key}.bias"), &[o]);
        let y = self.g.mm(x, w);
        self.g.add(y, b)
    }

    fn norm(&mut self, x: HirNodeId, key: &str, d: usize) -> HirNodeId {
        let w = self.param(&format!("{key}.weight"), &[d]);
        let b = self.param(&format!("{key}.bias"), &[d]);
        self.g.ln(x, w, b, LAYER_NORM_EPS)
    }

    /// Tokens `[B, H W, C]` to a map `[B, C, H, W]`.
    fn map_of(&mut self, x: HirNodeId, c: usize, [h, w]: [usize; 2]) -> HirNodeId {
        let x = self.g.transpose_(x, vec![0, 2, 1]);
        let dims = [self.batch, c, h, w].map(|n| n as i64);
        self.g.reshape_(x, dims.to_vec())
    }

    /// Tokens `[B, h w, C]` of a map.
    fn tokens_of(&mut self, x: HirNodeId, c: usize, [h, w]: [usize; 2]) -> HirNodeId {
        let dims = [self.batch, c, h * w].map(|n| n as i64);
        let x = self.g.reshape_(x, dims.to_vec());
        self.g.transpose_(x, vec![0, 2, 1])
    }

    /// Convolution of a map with a bias, out as tokens of the grid `out`.
    fn conv(&mut self, x: HirNodeId, key: &str, c: Conv, out: [usize; 2]) -> HirNodeId {
        let [i, o] = c.channels;
        let k = [c.kernel; 2];
        let w = self.param(&format!("{key}.weight"), &[o, i / c.groups, k[0], k[1]]);
        let b = self.param(&format!("{key}.bias"), &[o]);
        let shape = Shape::new(&[self.batch, o, out[0], out[1]], DType::F32);
        let (stride, pad) = ([c.stride; 2], [c.pad; 2]);
        let y = self.g.conv2d(x, w, k, stride, pad, c.groups, shape);
        let y = self.tokens_of(y, o, out);
        self.g.add(y, b)
    }

    fn stage(
        &mut self,
        x: HirNodeId,
        s: usize,
        st: &Stage,
        before: usize,
        grid: [usize; 2],
    ) -> HirNodeId {
        let d = st.width;
        let enc = "segformer.encoder";
        let key = format!("{enc}.patch_embeddings.{s}");
        let conv = Conv {
            channels: [before, d],
            kernel: st.patch,
            stride: st.stride,
            pad: st.patch / 2,
            groups: 1,
        };
        let x = self.conv(x, &format!("{key}.proj"), conv, grid);
        let mut h = self.norm(x, &format!("{key}.layer_norm"), d);
        for b in 0..st.depth {
            let key = format!("{enc}.block.{s}.{b}");
            let y = self.norm(h, &format!("{key}.layer_norm_1"), d);
            let y = self.attention(y, &format!("{key}.attention"), st, grid);
            h = self.g.add(h, y);
            let y = self.norm(h, &format!("{key}.layer_norm_2"), d);
            let y = self.mix_ffn(y, &format!("{key}.mlp"), st, grid);
            h = self.g.add(h, y);
        }
        self.norm(h, &format!("{enc}.layer_norm.{s}"), d)
    }

    /// Self-attention with keys and values from a strided convolution of the tokens.
    fn attention(&mut self, x: HirNodeId, key: &str, st: &Stage, grid: [usize; 2]) -> HirNodeId {
        let (d, r) = (st.width, st.reduction);
        let mut kv = x;
        if r > 1 {
            let conv = Conv {
                channels: [d, d],
                kernel: r,
                stride: r,
                pad: 0,
                groups: 1,
            };
            let y = self.map_of(x, d, grid);
            let y = self.conv(y, &format!("{key}.self.sr"), conv, grid.map(|n| n / r));
            kv = self.norm(y, &format!("{key}.self.layer_norm"), d);
        }
        let q = self.linear(x, &format!("{key}.self.query"), d, d);
        let k = self.linear(kv, &format!("{key}.self.key"), d, d);
        let v = self.linear(kv, &format!("{key}.self.value"), d, d);
        let shape = attention_shape(self.g.shape(q));
        let y = self
            .g
            .attention_kind(q, k, v, st.heads, d / st.heads, MaskKind::None, shape);
        self.linear(y, &format!("{key}.output.dense"), d, d)
    }

    /// Linear, 3x3 depthwise convolution, GELU, linear. The convolution is the only
    /// place the network learns where a token is.
    fn mix_ffn(&mut self, x: HirNodeId, key: &str, st: &Stage, grid: [usize; 2]) -> HirNodeId {
        let (d, m) = (st.width, st.mlp);
        let y = self.linear(x, &format!("{key}.dense1"), d, m);
        let y = self.map_of(y, m, grid);
        let conv = Conv {
            channels: [m, m],
            kernel: 3,
            stride: 1,
            pad: 1,
            groups: m,
        };
        let y = self.conv(y, &format!("{key}.dwconv.dwconv"), conv, grid);
        let y = self.g.gelu(y);
        self.linear(y, &format!("{key}.dense2"), m, d)
    }

    /// The decode head, folded by [`crate::weights::prepare`].
    fn decode(
        &mut self,
        cfg: &SegformerConfig,
        maps: &[HirNodeId],
        grids: &[[usize; 2]],
        d: usize,
    ) -> HirNodeId {
        let top = grids[0];
        let mut sum = None;
        for (s, st) in cfg.stages.iter().enumerate() {
            let w = self.param(&format!("decode_head.fused.{s}.weight"), &[st.width, d]);
            let mut y = self.g.mm(maps[s], w);
            if grids[s] != top {
                y = self.map_of(y, d, grids[s]);
                y = self.g.resize_bilinear2d(y, top[0], top[1], false);
                y = self.tokens_of(y, d, top);
            }
            sum = Some(match sum {
                None => y,
                Some(x) => self.g.add(x, y),
            });
        }
        let b = self.param("decode_head.fused.bias", &[d]);
        let y = self.g.add(sum.expect("a config has at least one stage"), b);
        let y = self.g.relu(y);
        let y = self.linear(y, "decode_head.classifier", d, cfg.num_classes);
        self.map_of(y, cfg.num_classes, top)
    }
}

struct Conv {
    /// In and out.
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
    pad: usize,
    groups: usize,
}
