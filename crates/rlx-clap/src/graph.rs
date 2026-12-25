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

//! The two towers as graphs.
//!
//! ```text
//!   mel [B, C, T, M] → batch norm per bin → stretch time → fold into a square
//!     → patches → stages of window attention, each but the last ending in patch merging
//!     → layer norm → mean → projection → [B, projection_dim]
//!   ids, attention mask, positions [B, S] → RoBERTa → tanh(linear) of the first token
//!     → projection → [B, projection_dim]
//! ```
//!
//! The embeddings are not normalised here. A fusion model makes patches of the first
//! spectrogram (the whole clip) and, with patches three times as wide, of the three
//! crops put side by side, and mixes the two with learned weights.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use rlx_bert::BertFlow;
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_core::weight_map::{WeightMap, transpose_2d};
use rlx_flow::{BuiltModel, CompileProfile};
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::{Activation as Act, PadMode};
use rlx_ir::shape::attention_shape;
use rlx_ir::{DType, HirGraphExt, Shape};

use crate::config::{Activation, AudioConfig, ClapConfig};
use crate::weights::{AUDIO, audio_tensors, text_tensors};

/// Audio input `[B, channels, frames, mel bins]`.
pub const MEL: &str = "mel";
/// Audio input `[B, 1, 1]` of a fusion model: 1 to mix the crops in, 0 not to.
pub const LONGER: &str = "longer";
/// Text inputs `[B, S]`.
pub const IDS: &str = "input_ids";
pub const MASK: &str = "attention_mask";
pub const TYPES: &str = "token_type_ids";
pub const POSITIONS: &str = "position_ids";

/// Epsilon of the norms that do not follow the config: PyTorch's default.
const EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f64 = 1e-5;

/// The audio tower for `batch` clips of `frames` frames. Takes its tensors out of
/// `weights`.
pub fn build_audio(
    cfg: &ClapConfig,
    weights: &mut WeightMap,
    batch: usize,
    frames: usize,
) -> Result<BuiltModel> {
    let c = &cfg.audio;
    ensure!(
        frames > 0 && frames <= c.frames(),
        "spectrograms of {frames} frames: the model takes at most {}",
        c.frames()
    );
    let shapes = audio_tensors(c, cfg.projection_dim);
    let mut net = Net::new(HirModule::new("rlx_clap_audio"), HashMap::new());
    net.fetch(weights, shapes)?;
    let x = net.image(c, batch, frames)?;
    let mut x = net.patches(c, x, batch)?;
    for (s, &depth) in c.depths.iter().enumerate() {
        for i in 0..depth {
            x = net.block(c, x, batch, s, i)?;
        }
        if s + 1 < c.depths.len() {
            x = net.merge(c, x, batch, s)?;
        }
    }
    let last = c.hidden_size();
    let x = net.layer_norm(x, &format!("{AUDIO}.norm"), last, EPS)?;
    let x = net.g().mean(x, vec![1], false);
    let y = net.projection(x, "audio_projection", last, cfg)?;
    net.finish(y)
}

/// The text tower for `batch` sequences of `len` tokens. Takes its tensors out of
/// `weights`.
pub fn build_text(
    cfg: &ClapConfig,
    weights: &mut WeightMap,
    batch: usize,
    len: usize,
) -> Result<BuiltModel> {
    ensure!(
        len > 0 && len <= cfg.text.max_tokens(),
        "sequences of {len} tokens: the model takes at most {}",
        cfg.text.max_tokens()
    );
    let mut own = vec![];
    let mut encoder = HashMap::new();
    for (key, shape) in text_tensors(&cfg.text, cfg.projection_dim) {
        match key.strip_prefix("text_model.") {
            Some(k) if !k.starts_with("pooler.") => {
                encoder.insert(k.to_string(), weights.take(&key)?);
            }
            _ => own.push((key, shape)),
        }
    }
    let built = BertFlow::new(&cfg.text.bert, batch, len)
        .build(&mut WeightMap::from_tensors(encoder))
        .context("text encoder")?;
    let (hir, params) = built.into_parts()?;
    let hidden = *hir
        .outputs
        .first()
        .context("the text encoder has no output")?;
    let mut net = Net::new(hir, params);
    net.fetch(weights, own)?;
    let d = cfg.text.bert.hidden_size;
    let x = net.g().narrow_(hidden, 1, 0, 1);
    let x = net.g().reshape_(x, vec![batch as i64, d as i64]);
    let x = net.linear(x, "text_model.pooler.dense", [d, d], true)?;
    let x = net.g().tanh(x);
    let y = net.projection(x, "text_projection", d, cfg)?;
    net.finish(y)
}

/// Batch norm at inference as `x · scale + offset`.
struct Affine {
    scale: Vec<f64>,
    offset: Vec<f64>,
}

struct Net {
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    tensors: HashMap<String, Vec<f32>>,
}

impl Net {
    fn new(hir: HirModule, params: HashMap<String, Vec<f32>>) -> Self {
        Self {
            hir,
            params,
            tensors: HashMap::new(),
        }
    }

    fn fetch(&mut self, w: &mut WeightMap, shapes: Vec<(String, Vec<usize>)>) -> Result<()> {
        for (key, want) in shapes {
            let (data, got) = w.take(&key)?;
            ensure!(got == want, "{key}: expected shape {want:?}, got {got:?}");
            self.tensors.insert(key, data);
        }
        Ok(())
    }

    fn finish(mut self, y: HirNodeId) -> Result<BuiltModel> {
        ensure!(
            self.tensors.is_empty(),
            "tensors read but not used: {:?}",
            self.tensors.keys()
        );
        self.g().set_outputs(vec![y]);
        built_from_hir_with_profile(self.hir, self.params, CompileProfile::encoder())
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn take(&mut self, key: &str) -> Result<Vec<f32>> {
        let t = self.tensors.remove(key);
        t.with_context(|| format!("{key} was not fetched"))
    }

    fn param(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> HirNodeId {
        self.params.insert(name.to_string(), data);
        self.g().param(name, Shape::new(shape, DType::F32))
    }

    fn load(&mut self, key: &str, shape: &[usize]) -> Result<HirNodeId> {
        let data = self.take(key)?;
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
        let w = transpose_2d(&self.take(&name)?, o, i);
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

    fn act(&mut self, x: HirNodeId, a: Activation) -> HirNodeId {
        let mut g = self.g();
        match a {
            Activation::Gelu => g.gelu(x),
            Activation::Relu => g.relu(x),
            Activation::Silu => g.silu(x),
        }
    }

    fn projection(
        &mut self,
        x: HirNodeId,
        key: &str,
        d: usize,
        c: &ClapConfig,
    ) -> Result<HirNodeId> {
        let o = c.projection_dim;
        let x = self.linear(x, &format!("{key}.linear1"), [d, o], true)?;
        let x = self.act(x, c.projection_act);
        self.linear(x, &format!("{key}.linear2"), [o, o], true)
    }

    fn batch_norm(&mut self, key: &str) -> Result<Affine> {
        let [w, b, mean, var] = ["weight", "bias", "running_mean", "running_var"]
            .map(|k| self.take(&format!("{key}.{k}")));
        let scale: Vec<f64> = (w?.iter().zip(&var?))
            .map(|(w, v)| *w as f64 / (*v as f64 + BATCH_NORM_EPS).sqrt())
            .collect();
        let offset = (b?.iter().zip(&mean?).zip(&scale))
            .map(|((b, m), s)| *b as f64 - *m as f64 * s)
            .collect();
        Ok(Affine { scale, offset })
    }

    /// Spectrograms → squares `[B, C, S, S]`: time stretched to `S * ratio` frames, cut
    /// in `ratio` pieces, stacked along frequency.
    fn image(&mut self, c: &AudioConfig, batch: usize, frames: usize) -> Result<HirNodeId> {
        let (s, m, ch) = (c.spec_size, c.num_mel_bins, c.channels());
        let key = format!("{AUDIO}.batch_norm");
        let n = self.batch_norm(&key)?;
        let f32s = |v: Vec<f64>| v.into_iter().map(|v| v as f32).collect();
        let scale = self.param(&format!("{key}.scale"), f32s(n.scale), &[m]);
        let offset = self.param(&format!("{key}.offset"), f32s(n.offset), &[m]);
        let mut g = self.g();
        let x = g.input(MEL, Shape::new(&[batch, ch, frames, m], DType::F32));
        let x = g.mul(x, scale);
        let mut x = g.add(x, offset);
        if frames < c.frames() {
            x = g.resize_bicubic2d(x, c.frames(), m, true);
        }
        let (n, r) = ((batch * ch) as i64, c.freq_ratio() as i64);
        let x = g.reshape_(x, vec![n, r, s as i64, m as i64]);
        let x = g.transpose_(x, vec![0, 1, 3, 2]);
        Ok(g.reshape_(x, vec![batch as i64, ch as i64, s as i64, s as i64]))
    }

    /// Patches `widen` times as wide as high: `[N, 1, S, S]` → `[N, rows, columns, d]`.
    fn conv(
        &mut self,
        c: &AudioConfig,
        x: HirNodeId,
        n: usize,
        key: &str,
        widen: usize,
    ) -> Result<(HirNodeId, usize)> {
        let (d, p, s) = (c.width(0), c.patch_size, c.patch_stride);
        let pad = (p - s) / 2;
        let w = self.load(&format!("{key}.weight"), &[d, 1, p, widen * p])?;
        let b = self.load(&format!("{key}.bias"), &[d])?;
        let rows = c.grid(0);
        let columns = (c.spec_size + 2 * pad - widen * p) / (widen * s) + 1;
        let out = Shape::new(&[n, d, rows, columns], DType::F32);
        let mut g = self.g();
        let x = g.conv2d(x, w, [p, widen * p], [s, widen * s], [pad, pad], 1, out);
        let x = g.transpose_(x, vec![0, 2, 3, 1]);
        Ok((g.add(x, b), columns))
    }

    /// Squares → tokens `[B, grid², d]`.
    fn patches(&mut self, c: &AudioConfig, x: HirNodeId, batch: usize) -> Result<HirNodeId> {
        let key = format!("{AUDIO}.patch_embed");
        let (d, side, s) = (c.width(0), c.grid(0), c.spec_size as i64);
        let tokens = vec![batch as i64, (side * side) as i64, d as i64];
        let whole = self.g().narrow_(x, 1, 0, 1);
        let (whole, _) = self.conv(c, whole, batch, &format!("{key}.proj"), 1)?;
        let mut y = self.g().reshape_(whole, tokens.clone());
        if c.enable_fusion {
            let crops = self.g().narrow_(x, 1, 1, 3);
            let crops = self.g().reshape_(crops, vec![3 * batch as i64, 1, s, s]);
            let mel_conv = format!("{key}.mel_conv2d");
            let (crops, w) = self.conv(c, crops, 3 * batch, &mel_conv, 3)?;
            let mut g = self.g();
            let dims = [batch, 3, side, w, d].map(|v| v as i64);
            let crops = g.reshape_(crops, dims.to_vec());
            let crops = g.transpose_(crops, vec![0, 2, 1, 3, 4]);
            let dims = [batch, side, 3 * w, d].map(|v| v as i64);
            let mut crops = g.reshape_(crops, dims.to_vec());
            if 3 * w < side {
                let pads = vec![[0, 0], [0, 0], [0, side - 3 * w], [0, 0]];
                crops = g.pad_(crops, pads, PadMode::Constant(0.0));
            }
            let crops = g.reshape_(crops, tokens);
            y = self.fuse(c, y, crops, batch, &format!("{key}.fusion_model"))?;
        }
        if c.patch_layer_norm {
            y = self.layer_norm(y, &format!("{key}.norm"), d, EPS)?;
        }
        Ok(y)
    }

    /// `2 g w + 2 l (1 - w)`, `w = sigmoid(local(g + l) + global(mean(g + l)))`, for the
    /// clips marked as longer; `g` for the others.
    fn fuse(
        &mut self,
        c: &AudioConfig,
        whole: HirNodeId,
        crops: HirNodeId,
        batch: usize,
        key: &str,
    ) -> Result<HirNodeId> {
        let sum = self.g().add(whole, crops);
        let mean = self.g().mean(sum, vec![1], true);
        let a = self.fusion_branch(c, sum, &format!("{key}.local_att"), 0)?;
        let b = self.fusion_branch(c, mean, &format!("{key}.global_att"), 1)?;
        let mut g = self.g();
        let w = g.add(a, b);
        let shape = g.shape(w).clone();
        let w = g.activation(Act::Sigmoid, w, shape);
        // whole + longer * (2 crops - whole + 2 w (whole - crops))
        let longer = g.input(LONGER, Shape::new(&[batch, 1, 1], DType::F32));
        let gap = g.sub(whole, crops);
        let gap = g.mul(gap, w);
        let gap = g.add(gap, crops);
        let twice = g.add(gap, gap);
        let change = g.sub(twice, whole);
        let change = g.mul(change, longer);
        Ok(g.add(whole, change))
    }

    /// 1x1 convolution, batch norm, ReLU, 1x1 convolution, batch norm, over tokens; the
    /// batch norms are folded into the weights.
    fn fusion_branch(
        &mut self,
        c: &AudioConfig,
        x: HirNodeId,
        key: &str,
        first: usize,
    ) -> Result<HirNodeId> {
        let d = c.width(0);
        let mid = d / c.aff_block_r;
        for (conv, i, o) in [(first, d, mid), (first + 3, mid, d)] {
            let n = self.batch_norm(&format!("{key}.{}", conv + 1))?;
            let (w, b) = (format!("{key}.{conv}.weight"), format!("{key}.{conv}.bias"));
            let weight = self.tensors.get_mut(&w).context("fusion weight")?;
            for (row, s) in weight.chunks_exact_mut(i).zip(&n.scale) {
                row.iter_mut().for_each(|v| *v = (*v as f64 * s) as f32);
            }
            let bias = self.tensors.get_mut(&b).context("fusion bias")?;
            for (v, (s, t)) in bias.iter_mut().zip(n.scale.iter().zip(&n.offset)) {
                *v = (*v as f64 * s + t) as f32;
            }
            debug_assert_eq!(bias.len(), o);
        }
        let x = self.linear(x, &format!("{key}.{first}"), [d, mid], true)?;
        let x = self.g().relu(x);
        self.linear(x, &format!("{key}.{}", first + 3), [mid, d], true)
    }

    /// Block `i` of stage `s`; odd ones shift their windows by half, unless one window
    /// covers the grid.
    fn block(
        &mut self,
        c: &AudioConfig,
        x: HirNodeId,
        batch: usize,
        s: usize,
        i: usize,
    ) -> Result<HirNodeId> {
        let key = format!("{AUDIO}.layers.{s}.blocks.{i}");
        let (d, heads, side, w) = (
            c.width(s),
            c.num_attention_heads[s],
            c.grid(s),
            c.window_size,
        );
        let shift = if i % 2 == 1 && side > w { w / 2 } else { 0 };
        let (per_side, mlp) = (side / w, c.mlp(d));
        let windows = batch * per_side * per_side;

        let y = self.layer_norm(x, &format!("{key}.layernorm_before"), d, c.layer_norm_eps)?;
        let y = {
            let mut g = self.g();
            let grid = [batch, side, side, d].map(|v| v as i64);
            let mut y = g.reshape_(y, grid.to_vec());
            for axis in [1, 2] {
                y = roll(&mut g, y, axis, shift, side);
            }
            let split = [batch, per_side, w, per_side, w, d].map(|v| v as i64);
            let y = g.reshape_(y, split.to_vec());
            let y = g.transpose_(y, vec![0, 1, 3, 2, 4, 5]);
            g.reshape_(y, vec![windows as i64, (w * w) as i64, d as i64])
        };

        let at = format!("{key}.attention.self");
        let mut qkv = |name: &str| self.linear(y, &format!("{at}.{name}"), [d, d], c.qkv_bias);
        let (q, k, v) = (qkv("query")?, qkv("key")?, qkv("value")?);
        let table = format!("{at}.relative_position_bias_table");
        let bias = position_bias(&self.take(&table)?, heads, w);
        let bias = if shift == 0 {
            self.param(&table, bias, &[1, heads, w * w, w * w])
        } else {
            let mask = shift_mask(side, w, shift);
            let n = w * w * w * w;
            let all: Vec<f32> = (mask.chunks_exact(n))
                .flat_map(|m| {
                    let one = move |b| std::iter::zip(b, m).map(|(b, m): (&f32, &f32)| b + m);
                    bias.chunks_exact(n).flat_map(one)
                })
                .collect();
            let bias = self.param(&table, all, &[per_side * per_side, heads, w * w, w * w]);
            self.g().concat_(vec![bias; batch], 0)
        };
        let y = {
            let mut g = self.g();
            let shape = attention_shape(g.shape(q));
            g.attention_bias(q, k, v, bias, heads, d / heads, shape)
        };
        let y = self.linear(y, &format!("{key}.attention.output.dense"), [d, d], true)?;

        let x = {
            let mut g = self.g();
            let split = [batch, per_side, per_side, w, w, d].map(|v| v as i64);
            let y = g.reshape_(y, split.to_vec());
            let y = g.transpose_(y, vec![0, 1, 3, 2, 4, 5]);
            let grid = [batch, side, side, d].map(|v| v as i64);
            let mut y = g.reshape_(y, grid.to_vec());
            for axis in [1, 2] {
                y = roll(&mut g, y, axis, side - shift, side);
            }
            let y = g.reshape_(y, vec![batch as i64, (side * side) as i64, d as i64]);
            g.add(x, y)
        };
        let y = self.layer_norm(x, &format!("{key}.layernorm_after"), d, c.layer_norm_eps)?;
        let y = self.linear(y, &format!("{key}.intermediate.dense"), [d, mlp], true)?;
        let y = self.act(y, c.hidden_act);
        let y = self.linear(y, &format!("{key}.output.dense"), [mlp, d], true)?;
        Ok(self.g().add(x, y))
    }

    /// Every 2x2 tokens to one, with twice the channels.
    fn merge(
        &mut self,
        c: &AudioConfig,
        x: HirNodeId,
        batch: usize,
        s: usize,
    ) -> Result<HirNodeId> {
        let key = format!("{AUDIO}.layers.{s}.downsample");
        let (d, half) = (c.width(s), c.grid(s) / 2);
        let x = {
            let mut g = self.g();
            let split = [batch, half, 2, half, 2, d].map(|v| v as i64);
            let x = g.reshape_(x, split.to_vec());
            // the rows of a square vary fastest
            let x = g.transpose_(x, vec![0, 1, 3, 4, 2, 5]);
            g.reshape_(x, [batch, half * half, 4 * d].map(|v| v as i64).to_vec())
        };
        let x = self.layer_norm(x, &format!("{key}.norm"), 4 * d, EPS)?;
        self.linear(x, &format!("{key}.reduction"), [4 * d, 2 * d], false)
    }
}

/// Element `shift` of `axis` comes first.
fn roll(g: &mut HirMut<'_>, x: HirNodeId, axis: usize, shift: usize, len: usize) -> HirNodeId {
    if shift.is_multiple_of(len) {
        return x;
    }
    let a = g.narrow_(x, axis, shift, len - shift);
    let b = g.narrow_(x, axis, 0, shift);
    g.concat_(vec![a, b], axis)
}

/// `[heads, w², w²]` from the table `[(2w-1)², heads]`, indexed by query minus key.
fn position_bias(table: &[f32], heads: usize, w: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(heads * w * w * w * w);
    for h in 0..heads {
        for q in 0..w * w {
            for k in 0..w * w {
                let dy = q / w + w - 1 - k / w;
                let dx = q % w + w - 1 - k % w;
                out.push(table[(dy * (2 * w - 1) + dx) * heads + h]);
            }
        }
    }
    out
}

/// `[windows, w², w²]`: -100 between tokens of a shifted window that are not neighbours
/// in the grid.
fn shift_mask(side: usize, w: usize, shift: usize) -> Vec<f32> {
    let part = |i: usize| usize::from(i >= side - w) + usize::from(i >= side - shift);
    let n = side / w;
    let mut out = Vec::with_capacity(side * side * w * w);
    for win in 0..n * n {
        let (top, left) = (win / n * w, win % n * w);
        let region = |t: usize| (part(top + t / w), part(left + t % w));
        for q in 0..w * w {
            out.extend((0..w * w).map(|k| if region(q) == region(k) { 0.0 } else { -100.0 }));
        }
    }
    out
}
