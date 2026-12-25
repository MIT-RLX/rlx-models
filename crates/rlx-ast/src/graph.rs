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

//! The network as a graph, `features` `[B, T, M]` → `logits` `[B, classes]`:
//!
//! ```text
//!   features → [B, 1, M, T] → overlapping patches → [class | distillation | patches] + positions
//!     → layers → layer norm → mean of the first two tokens → layer norm → linear
//!
//!   layer: x += attention(ln x); x += fc2(act(fc1(ln x)))
//! ```

use std::collections::HashMap;

use anyhow::{Result, ensure};
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_core::weight_map::{WeightMap, transpose_2d};
use rlx_flow::{BuiltModel, CompileProfile};
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::shape::attention_shape;
use rlx_ir::{DType, HirGraphExt, Shape};

use crate::config::{Activation, AstConfig};

pub const INPUT: &str = "features";

/// Build the graph for `batch` spectrograms, consuming `weights`. A tensor that is
/// missing, misshapen or unknown is an error: the model reads all of its checkpoint.
pub fn build(cfg: &AstConfig, weights: &mut WeightMap, batch: usize) -> Result<BuiltModel> {
    cfg.validate()?;
    let mut net = Net::new(Source::Map(weights));
    net.model(cfg, batch)?;
    let Net { hir, params, src } = net;
    if let Source::Map(w) = src {
        let mut extra: Vec<&str> = w.keys().collect();
        extra.sort_unstable();
        ensure!(
            extra.is_empty(),
            "{} tensors do not belong to this model, e.g. {:?}",
            extra.len(),
            &extra[..extra.len().min(4)]
        );
    }
    built_from_hir_with_profile(hir, params, CompileProfile::encoder())
}

/// Every tensor [`build`] reads, with its shape, sorted by name.
pub fn tensors(cfg: &AstConfig) -> Result<Vec<(String, Vec<usize>)>> {
    cfg.validate()?;
    let mut net = Net::new(Source::Names(vec![]));
    net.model(cfg, 1)?;
    let Source::Names(mut names) = net.src else {
        unreachable!("the source was given above")
    };
    names.sort();
    Ok(names)
}

enum Source<'a> {
    Map(&'a mut WeightMap),
    /// Records what is asked for and hands out empty tensors.
    Names(Vec<(String, Vec<usize>)>),
}

struct Net<'a> {
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    src: Source<'a>,
}

impl<'a> Net<'a> {
    fn new(src: Source<'a>) -> Self {
        Self {
            hir: HirModule::new("rlx_ast"),
            params: HashMap::new(),
            src,
        }
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn take(&mut self, key: &str, want: &[usize]) -> Result<Vec<f32>> {
        match &mut self.src {
            Source::Map(w) => {
                let (data, got) = w.take(key)?;
                ensure!(got == want, "{key}: expected shape {want:?}, got {got:?}");
                Ok(data)
            }
            Source::Names(n) => {
                n.push((key.to_string(), want.to_vec()));
                Ok(vec![])
            }
        }
    }

    fn param(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> HirNodeId {
        self.params.insert(name.to_string(), data);
        self.g().param(name, Shape::new(shape, DType::F32))
    }

    fn load(&mut self, key: &str, shape: &[usize]) -> Result<HirNodeId> {
        let data = self.take(key, shape)?;
        Ok(self.param(key, data, shape))
    }

    /// `x W^T + b` with PyTorch's `[out, in]` weight.
    fn linear(
        &mut self,
        x: HirNodeId,
        key: &str,
        [i, o]: [usize; 2],
        bias: bool,
    ) -> Result<HirNodeId> {
        let name = format!("{key}.weight");
        let mut w = self.take(&name, &[o, i])?;
        if !w.is_empty() {
            w = transpose_2d(&w, o, i);
        }
        let w = self.param(&name, w, &[i, o]);
        let y = self.g().mm(x, w);
        if !bias {
            return Ok(y);
        }
        let b = self.load(&format!("{key}.bias"), &[o])?;
        Ok(self.g().add(y, b))
    }

    fn layer_norm(&mut self, x: HirNodeId, key: &str, d: usize, eps: f32) -> Result<HirNodeId> {
        let w = self.load(&format!("{key}.weight"), &[d])?;
        let b = self.load(&format!("{key}.bias"), &[d])?;
        Ok(self.g().ln(x, w, b, eps))
    }

    fn embeddings(&mut self, c: &AstConfig, batch: usize) -> Result<HirNodeId> {
        const KEY: &str = "audio_spectrogram_transformer.embeddings";
        let (d, p, t, m) = (c.hidden_size, c.patch_size, c.max_length, c.num_mel_bins);
        let [gf, gt] = c.grid();
        let proj = format!("{KEY}.patch_embeddings.projection");
        let w = self.load(&format!("{proj}.weight"), &[d, 1, p, p])?;
        let b = self.load(&format!("{proj}.bias"), &[d])?;
        let cls = self.load(&format!("{KEY}.cls_token"), &[1, 1, d])?;
        let dist = self.load(&format!("{KEY}.distillation_token"), &[1, 1, d])?;
        let pos = format!("{KEY}.position_embeddings");
        let pos = self.load(&pos, &[1, c.seq_len(), d])?;
        let mut g = self.g();
        let x = g.input(INPUT, Shape::new(&[batch, t, m], DType::F32));
        let x = g.transpose_(x, vec![0, 2, 1]);
        let x = g.reshape_(x, vec![batch as i64, 1, m as i64, t as i64]);
        let out = Shape::new(&[batch, d, gf, gt], DType::F32);
        let stride = [c.frequency_stride, c.time_stride];
        let x = g.conv2d(x, w, [p, p], stride, [0, 0], 1, out);
        let x = g.reshape_(x, vec![batch as i64, d as i64, (gf * gt) as i64]);
        let x = g.transpose_(x, vec![0, 2, 1]);
        let x = g.add(x, b);
        let cls = g.concat_(vec![cls; batch], 0);
        let dist = g.concat_(vec![dist; batch], 0);
        let x = g.concat_(vec![cls, dist, x], 1);
        Ok(g.add(x, pos))
    }

    fn layer(&mut self, c: &AstConfig, x: HirNodeId, i: usize) -> Result<HirNodeId> {
        let key = format!("audio_spectrogram_transformer.encoder.layer.{i}");
        let (d, h, mlp) = (c.hidden_size, c.num_attention_heads, c.intermediate_size);
        let eps = c.layer_norm_eps;
        let n = self.layer_norm(x, &format!("{key}.layernorm_before"), d, eps)?;
        let mut qkv = |name: &str| {
            let key = format!("{key}.attention.attention.{name}");
            self.linear(n, &key, [d, d], c.qkv_bias)
        };
        let (q, k, v) = (qkv("query")?, qkv("key")?, qkv("value")?);
        let y = {
            let mut g = self.g();
            let shape = attention_shape(g.shape(q));
            g.attention_kind(q, k, v, h, d / h, MaskKind::None, shape)
        };
        let y = self.linear(y, &format!("{key}.attention.output.dense"), [d, d], true)?;
        let x = self.g().add(x, y);
        let y = self.layer_norm(x, &format!("{key}.layernorm_after"), d, eps)?;
        let y = self.linear(y, &format!("{key}.intermediate.dense"), [d, mlp], true)?;
        let y = {
            let mut g = self.g();
            match c.hidden_act {
                Activation::Gelu => g.gelu(y),
                Activation::GeluTanh => g.gelu_approx(y),
                Activation::Relu => g.relu(y),
                Activation::Silu => g.silu(y),
            }
        };
        let y = self.linear(y, &format!("{key}.output.dense"), [mlp, d], true)?;
        Ok(self.g().add(x, y))
    }

    fn model(&mut self, c: &AstConfig, batch: usize) -> Result<()> {
        let (d, eps) = (c.hidden_size, c.layer_norm_eps);
        let mut x = self.embeddings(c, batch)?;
        for i in 0..c.num_hidden_layers {
            x = self.layer(c, x, i)?;
        }
        // only the first two tokens are read, so only they are normalised
        let x = self.g().narrow_(x, 1, 0, 2);
        let x = self.layer_norm(x, "audio_spectrogram_transformer.layernorm", d, eps)?;
        let x = self.g().mean(x, vec![1], false);
        let x = self.layer_norm(x, "classifier.layernorm", d, eps)?;
        let y = self.linear(x, "classifier.dense", [d, c.labels.len()], true)?;
        self.g().set_outputs(vec![y]);
        Ok(())
    }
}
