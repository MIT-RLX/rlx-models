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

//! Graphs, matching transformers' `modeling_cohere_asr_v2.py`.
//!
//! * [`build_encoder`] — subsampler, Conformer blocks, final norm, then the
//!   encoder bridge and every decoder layer's cross-attention K / V (they are
//!   fixed for a whole utterance), plus any block outputs the alignment heads
//!   read.
//! * [`build_decode_step`] — one KV-cached decoder token.
//! * [`build_decoder_full`] — the teacher-forced causal decoder over a whole
//!   prefix, computing its own bridge and cross K / V: the independent spelling
//!   tests hold the step path to.
//! * [`build_alignment`] — the word timestamp (CTC) and word boundary heads.
//!
//! Everything is batch 1. Padded encoder frames are masked exactly as the HF
//! model masks a padded batch row, so a bucket-padded utterance gives the same
//! encoder states on its real frames as an unpadded one.

use std::collections::HashMap;

use anyhow::{Result, anyhow};
use rlx_core::weight_storage::{WeightStorage, encode_f32};
use rlx_flow::{BuiltModel, CompileProfile, WeightSource};
use rlx_ir::hir::{FusionPolicy, HirGraphExt, HirModule, HirMut, HirNodeId};
use rlx_ir::op::{Activation, MaskKind, Op, PadMode};
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, Shape};

use crate::config::{CohereAsrConfig, DecoderConfig, EncoderConfig};
use crate::keys;

/// `nn.BatchNorm1d` default.
const BN_EPS: f32 = 1e-5;
/// `nn.GroupNorm` default.
const GN_EPS: f32 = 1e-5;

/// Names of the decode step's cross-attention parameters, per decoder layer.
pub fn cross_kv_param_names(layers: usize) -> Vec<String> {
    (0..layers)
        .flat_map(|i| [format!("@cross_k_{i}"), format!("@cross_v_{i}")])
        .collect()
}

/// The decode step's encoder-frame keep mask parameter, `[1, src]`.
pub const SRC_MASK_PARAM: &str = "@src_mask";

/// Rotary tables `[seq, head_dim / 2]` (positions `start..start + seq`) for
/// NeoX-style (`rotate_half`) RoPE.
pub fn rope_tables(theta: f64, head_dim: usize, start: usize, seq: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0f32; seq * half];
    let mut sin = vec![0f32; seq * half];
    for p in 0..seq {
        for i in 0..half {
            // HF: inv_freq in f32, position · inv_freq in f32, then cos/sin.
            let inv = (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32;
            let angle = ((start + p) as f32 * inv) as f64;
            cos[p * half + i] = angle.cos() as f32;
            sin[p * half + i] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

struct Builder<'a> {
    hir: &'a mut HirModule,
    params: &'a mut HashMap<String, Vec<f32>>,
    w: &'a mut dyn WeightSource,
    storage: WeightStorage,
    /// Matmul weights kept at a half width (`storage`): name, bytes, dtype.
    typed: Vec<(String, Vec<u8>, DType)>,
    /// One node per distinct scalar and per zero-bias width: the 48-layer
    /// encoder must stay under MLX's compile limit (5000 nodes).
    scalars: HashMap<u32, HirNodeId>,
    zero_betas: HashMap<usize, HirNodeId>,
}

impl Builder<'_> {
    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(self.hir)
    }

    fn register(&mut self, key: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        let id = self.hir.param(key, Shape::new(dims, DType::F32));
        self.params.insert(key.to_string(), data);
        id
    }

    fn load(&mut self, key: &str, transpose: bool) -> Result<HirNodeId> {
        let (data, shape) = self.w.take(key, transpose)?;
        Ok(self.register(key, data, &shape))
    }

    fn dims(&self, id: HirNodeId) -> Vec<usize> {
        self.hir
            .node(id)
            .shape
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect()
    }

    /// A matmul weight, transposed to `[in, out]`, at the width `storage`
    /// picks for it (a bf16 checkpoint stays bf16 under `Auto`: lossless,
    /// half the memory; every backend's matmul widens it and computes in f32).
    fn load_matmul(&mut self, key: &str) -> Result<HirNodeId> {
        let (data, shape) = self.w.take(key, true)?;
        let dt = self.storage.resolve(self.w.stored_dtype(key));
        if matches!(dt, DType::F16 | DType::BF16) {
            let id = self.hir.param(key, Shape::new(&shape, dt));
            self.typed
                .push((key.to_string(), encode_f32(&data, dt), dt));
            return Ok(id);
        }
        Ok(self.register(key, data, &shape))
    }

    /// `x · Wᵀ (+ b)` for an `nn.Linear` weight `[out, in]`.
    fn linear(&mut self, x: HirNodeId, pfx: &str, bias: bool) -> Result<HirNodeId> {
        let wt = self.load_matmul(&format!("{pfx}.weight"))?;
        let y = self.g().mm(x, wt);
        if !bias {
            return Ok(y);
        }
        let b = self.load(&format!("{pfx}.bias"), false)?;
        Ok(self.g().add(y, b))
    }

    /// A kernel-1 `Conv1d` (`[out, in, 1]`) over channels-last `x`, as a
    /// linear (the source transposes it as the 2-D `[out, in]`).
    fn pointwise(&mut self, x: HirNodeId, pfx: &str, bias: bool) -> Result<HirNodeId> {
        let wt = self.load_matmul(&format!("{pfx}.weight"))?;
        let y = self.g().mm(x, wt);
        if !bias {
            return Ok(y);
        }
        let b = self.load(&format!("{pfx}.bias"), false)?;
        Ok(self.g().add(y, b))
    }

    /// RMSNorm over the last axis, `weight` key `[width]`.
    fn rms(&mut self, x: HirNodeId, key: &str, eps: f32) -> Result<HirNodeId> {
        let gamma = self.load(key, false)?;
        let width = self.dims(gamma)[0];
        let beta = match self.zero_betas.get(&width) {
            Some(&b) => b,
            None => {
                let b = self.register(&format!("_zero_beta.{width}"), vec![0.0; width], &[width]);
                self.zero_betas.insert(width, b);
                b
            }
        };
        Ok(self.g().rms_norm(x, gamma, beta, eps))
    }

    /// Per-head RMSNorm of `[1, s, heads · hd]`.
    fn head_rms(
        &mut self,
        x: HirNodeId,
        key: &str,
        s: usize,
        heads: usize,
        hd: usize,
        eps: f32,
    ) -> Result<HirNodeId> {
        let x = self
            .g()
            .reshape_(x, vec![1, s as i64, heads as i64, hd as i64]);
        let x = self.rms(x, key, eps)?;
        Ok(self.g().reshape_(x, vec![1, s as i64, (heads * hd) as i64]))
    }

    /// `x · σ(gate)` halves of the last axis (`nn.functional.glu`).
    fn glu(&mut self, x: HirNodeId, d: usize) -> HirNodeId {
        let a = self.g().narrow_(x, 2, 0, d);
        let b = self.g().narrow_(x, 2, d, d);
        let shape = self.hir.node(b).shape.clone();
        let gate = self.g().activation(Activation::Sigmoid, b, shape);
        self.g().mul(a, gate)
    }

    fn scalar(&mut self, v: f32) -> HirNodeId {
        if let Some(&id) = self.scalars.get(&v.to_bits()) {
            return id;
        }
        let id = self.register(&format!("_scalar.{v:?}"), vec![v], &[1]);
        self.scalars.insert(v.to_bits(), id);
        id
    }

    /// `Conv` over `[1, c_in, h, w]` with explicit zero padding
    /// `[[top, bottom], [left, right]]`, weight `[c_out, c_in / groups, kh, kw]`.
    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &mut self,
        x: HirNodeId,
        weight: (Vec<f32>, [usize; 4]),
        key: &str,
        stride: [usize; 2],
        dilation: [usize; 2],
        pad: [[usize; 2]; 2],
        groups: usize,
    ) -> HirNodeId {
        let (wd, wshape) = weight;
        let [c_out, _, kh, kw] = wshape;
        let x = if pad.iter().flatten().any(|&p| p > 0) {
            self.g().pad_(
                x,
                vec![[0, 0], [0, 0], pad[0], pad[1]],
                PadMode::Constant(0.0),
            )
        } else {
            x
        };
        let xs = self.dims(x);
        let out_len = |n: usize, k: usize, s: usize, d: usize| (n - d * (k - 1) - 1) / s + 1;
        let h = out_len(xs[2], kh, stride[0], dilation[0]);
        let wo = out_len(xs[3], kw, stride[1], dilation[1]);
        let w = self.register(key, wd, &wshape);
        self.g().add_node(
            Op::Conv {
                kernel_size: vec![kh, kw],
                stride: stride.to_vec(),
                padding: vec![0, 0],
                dilation: dilation.to_vec(),
                groups,
            },
            vec![x, w],
            Shape::new(&[1, c_out, h, wo], DType::F32),
        )
    }

    /// Conv weight as `[c_out, c_in, kh, kw]` (a 1-D `[c_out, c_in, k]` kernel
    /// becomes `kh = 1`).
    fn conv_weight(&mut self, key: &str) -> Result<(Vec<f32>, [usize; 4])> {
        let (d, s) = self.w.take(key, false)?;
        let shape = match s.as_slice() {
            &[o, i, k] => [o, i, 1, k],
            &[o, i, kh, kw] => [o, i, kh, kw],
            other => return Err(anyhow!("{key}: unexpected conv weight shape {other:?}")),
        };
        Ok((d, shape))
    }

    /// Bias `[c]` as `[1, c, 1, 1]` for an NCHW tensor.
    fn bias4(&mut self, key: &str) -> Result<HirNodeId> {
        let (d, s) = self.w.take(key, false)?;
        Ok(self.register(key, d, &[1, s[0], 1, 1]))
    }
}

/// Output layout of [`build_encoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderOutputs {
    /// Encoder frames of the graph.
    pub frames: usize,
    /// Index of the encoder output (after the final norm, `[1, T, d_enc]`).
    pub hidden: usize,
    /// Index of decoder layer `i`'s cross K is `cross + 2i`, its V `cross + 2i + 1`
    /// (`[1, T, q_dim]`).
    pub cross: usize,
    /// Indices of the requested block outputs, in request order.
    pub taps: Vec<usize>,
}

/// Input names of the subsampler masks, one per stage boundary.
pub fn subsampling_mask_name(stage: usize) -> String {
    format!("mask_{stage}")
}

/// Encoder over `mel` `[1, mel_frames, n_mels]` (time-major, as
/// `input_features`). Inputs besides `mel`: `mask_0..=mask_S` `[1, 1, n, 1]`
/// (frame validity before the subsampler and after each of its stages),
/// `key_mask` `[1, T]` and `frame_mask` `[1, T, 1]` (encoder frame validity),
/// `rope_cos` / `rope_sin` `[T, head_dim / 2]` ([`rope_tables`] from 0). The
/// rotary tables are inputs, not params, so every bucket's graph has the same
/// params and a new one can share a resident one's weights. `taps` are
/// encoder blocks whose outputs (before the final norm) are
/// returned too.
pub fn build_encoder(
    cfg: &CohereAsrConfig,
    w: &mut dyn WeightSource,
    storage: WeightStorage,
    mel_frames: usize,
    taps: &[usize],
) -> Result<(BuiltModel, EncoderOutputs)> {
    let e = &cfg.encoder;
    let f = DType::F32;
    let mut hir = HirModule::new("cohere_asr_encoder").with_fusion_policy(FusionPolicy::Direct);
    let mut params = HashMap::new();
    let mel = hir.input("mel", Shape::new(&[1, mel_frames, e.num_mel_bins], f));
    let stages = e.subsampling_stages();
    let mut lens = vec![mel_frames];
    for _ in 0..stages {
        lens.push(e.conv_out_len(*lens.last().unwrap()));
    }
    let t = lens[stages];
    let masks: Vec<HirNodeId> = lens
        .iter()
        .enumerate()
        .map(|(s, &n)| hir.input(subsampling_mask_name(s), Shape::new(&[1, 1, n, 1], f)))
        .collect();
    let key_mask = hir.input("key_mask", Shape::new(&[1, t], f));
    let frame_mask = hir.input("frame_mask", Shape::new(&[1, t, 1], f));
    let half = e.head_dim / 2;
    let cos = hir.input("rope_cos", Shape::new(&[t, half], f));
    let sin = hir.input("rope_sin", Shape::new(&[t, half], f));

    let mut b = Builder {
        hir: &mut hir,
        params: &mut params,
        w,
        storage,
        typed: Vec::new(),
        scalars: HashMap::new(),
        zero_betas: HashMap::new(),
    };
    let x = subsample(&mut b, e, mel, &masks, &lens)?;

    let mut x = x;
    let mut tapped = Vec::new();
    for layer in 0..e.num_hidden_layers {
        x = conformer_block(&mut b, e, layer, x, t, (cos, sin), key_mask, frame_mask)?;
        if taps.contains(&layer) {
            tapped.push((layer, x));
        }
    }
    let hidden = b.rms(x, keys::ENC_FINAL_NORM, e.rms_norm_eps)?;
    let states = b.linear(hidden, keys::DEC_BRIDGE, false)?;
    let cross = cross_kv(&mut b, &cfg.decoder, states, t)?;

    let typed = std::mem::take(&mut b.typed);
    hir.outputs = vec![hidden];
    for (k, v) in cross {
        hir.outputs.push(k);
        hir.outputs.push(v);
    }
    let first_tap = hir.outputs.len();
    let mut tap_idx = Vec::new();
    for &want in taps {
        let (_, id) = tapped
            .iter()
            .find(|(l, _)| *l == want)
            .ok_or_else(|| anyhow!("cohere-asr: no encoder block {want} to tap"))?;
        tap_idx.push(first_tap + tap_idx.len());
        hir.outputs.push(*id);
    }
    let mut built =
        rlx_core::flow_util::built_from_hir_with_profile(hir, params, CompileProfile::encoder())?;
    built.typed_params = typed;
    Ok((
        built,
        EncoderOutputs {
            frames: t,
            hidden: 0,
            cross: 1,
            taps: tap_idx,
        },
    ))
}

/// Conv2D subsampler: `[1, F, n_mels]` → `[1, T, d]`.
fn subsample(
    b: &mut Builder<'_>,
    e: &EncoderConfig,
    mel: HirNodeId,
    masks: &[HirNodeId],
    lens: &[usize],
) -> Result<HirNodeId> {
    let k = e.subsampling_conv_kernel_size;
    let s = e.subsampling_conv_stride;
    let p = (k - 1) / 2;
    let c = e.subsampling_conv_channels;
    // NeMo masks the padded mel frames before the first conv.
    let x = b
        .g()
        .reshape_(mel, vec![1, 1, lens[0] as i64, e.num_mel_bins as i64]);
    let mut x = b.g().mul(x, masks[0]);
    for stage in 0..e.subsampling_stages() {
        let (conv_idx, groups) = if stage == 0 {
            (0, 1)
        } else {
            (2 + 3 * (stage - 1), c)
        };
        let wkey = keys::pre_encode_conv(conv_idx, "weight");
        let weight = b.conv_weight(&wkey)?;
        x = b.conv2d(x, weight, &wkey, [s, s], [1, 1], [[p, p], [p, p]], groups);
        let bias = b.bias4(&keys::pre_encode_conv(conv_idx, "bias"))?;
        x = b.g().add(x, bias);
        x = b.g().mul(x, masks[stage + 1]);
        if stage > 0 {
            let pkey = keys::pre_encode_conv(conv_idx + 1, "weight");
            let weight = b.conv_weight(&pkey)?;
            x = b.conv2d(x, weight, &pkey, [1, 1], [1, 1], [[0, 0], [0, 0]], 1);
            let bias = b.bias4(&keys::pre_encode_conv(conv_idx + 1, "bias"))?;
            x = b.g().add(x, bias);
            x = b.g().mul(x, masks[stage + 1]);
        }
        x = b.g().silu(x);
    }
    // [1, C, T, F'] → [1, T, C · F'] → linear.
    let t = lens[e.subsampling_stages()];
    let fr = e.subsampled_mel_bins();
    let x = b.g().transpose_(x, vec![0, 2, 1, 3]);
    let x = b.g().reshape_(x, vec![1, t as i64, (c * fr) as i64]);
    b.linear(x, keys::PRE_ENCODE_OUT, true)
}

/// SwiGLU feed-forward `down(silu(gate(x)) · up(x))`.
fn swiglu(b: &mut Builder<'_>, x: HirNodeId, pfx: &str, bias: bool) -> Result<HirNodeId> {
    let g = b.linear(x, &format!("{pfx}.gate_proj"), bias)?;
    let g = b.g().silu(g);
    let u = b.linear(x, &format!("{pfx}.up_proj"), bias)?;
    let h = b.g().mul(g, u);
    b.linear(h, &format!("{pfx}.down_proj"), bias)
}

/// One Macaron Conformer block (pre-RMSNorm, no per-block output norm).
#[allow(clippy::too_many_arguments)]
fn conformer_block(
    b: &mut Builder<'_>,
    e: &EncoderConfig,
    layer: usize,
    x: HirNodeId,
    t: usize,
    (cos, sin): (HirNodeId, HirNodeId),
    key_mask: HirNodeId,
    frame_mask: HirNodeId,
) -> Result<HirNodeId> {
    let p = |s: &str| keys::enc_layer(layer, s);
    let eps = e.rms_norm_eps;
    let (d, nh, hd) = (e.hidden_size, e.num_attention_heads, e.head_dim);

    // ½ · FFN1
    let h = b.rms(x, &p("norm_feed_forward1.weight"), eps)?;
    let h = swiglu(b, h, &p("feed_forward1"), e.mlp_bias)?;
    let half = b.scalar(0.5);
    let h = b.g().mul(h, half);
    let x = b.g().add(x, h);

    // Self-attention: per-head QK RMSNorm, then RoPE.
    let h = b.rms(x, &p("norm_self_att.weight"), eps)?;
    let q = b.linear(h, &p("self_attn.linear_q"), e.attention_bias)?;
    let k = b.linear(h, &p("self_attn.linear_k"), e.attention_bias)?;
    let v = b.linear(h, &p("self_attn.linear_v"), e.attention_bias)?;
    let q = b.head_rms(q, &p("self_attn.q_norm.weight"), t, nh, hd, eps)?;
    let k = b.head_rms(k, &p("self_attn.k_norm.weight"), t, nh, hd, eps)?;
    let q = b.g().rope(q, cos, sin, hd);
    let k = b.g().rope(k, cos, sin, hd);
    let a = b.g().add_node(
        attention_kind_op(nh, hd, None, MaskKind::Custom, None, None),
        vec![q, k, v, key_mask],
        Shape::new(&[1, t, d], DType::F32),
    );
    let o = b.linear(a, &p("self_attn.linear_out"), true)?;
    let x = b.g().add(x, o);

    // Convolution module.
    let h = b.rms(x, &p("norm_conv.weight"), eps)?;
    let h = b.pointwise(h, &p("conv.pointwise_conv1"), e.convolution_bias)?;
    let h = b.glu(h, d);
    let h = b.g().mul(h, frame_mask);
    let h = depthwise(b, e, layer, h, t)?;
    let h = batch_norm(b, layer, h, d)?;
    let h = b.g().silu(h);
    let h = b.pointwise(h, &p("conv.pointwise_conv2"), e.convolution_bias)?;
    let x = b.g().add(x, h);

    // ½ · FFN2
    let h = b.rms(x, &p("norm_feed_forward2.weight"), eps)?;
    let h = swiglu(b, h, &p("feed_forward2"), e.mlp_bias)?;
    let half = b.scalar(0.5);
    let h = b.g().mul(h, half);
    Ok(b.g().add(x, h))
}

/// Depthwise `Conv1d(d, d, k, padding = (k − 1) / 2, groups = d)` over
/// channels-last `[1, T, d]`.
fn depthwise(
    b: &mut Builder<'_>,
    e: &EncoderConfig,
    layer: usize,
    x: HirNodeId,
    t: usize,
) -> Result<HirNodeId> {
    let d = e.hidden_size;
    let k = e.conv_kernel_size;
    let pad = (k - 1) / 2;
    // Time on the last axis: [1, d, 1, T].
    let x = b.g().transpose_(x, vec![0, 2, 1]);
    let x = b.g().reshape_(x, vec![1, d as i64, 1, t as i64]);
    let wkey = keys::enc_layer(layer, "conv.depthwise_conv.weight");
    let weight = b.conv_weight(&wkey)?;
    let mut y = b.conv2d(x, weight, &wkey, [1, 1], [1, 1], [[0, 0], [pad, pad]], d);
    if e.convolution_bias {
        let bias = b.bias4(&keys::enc_layer(layer, "conv.depthwise_conv.bias"))?;
        y = b.g().add(y, bias);
    }
    let y = b.g().reshape_(y, vec![1, d as i64, t as i64]);
    Ok(b.g().transpose_(y, vec![0, 2, 1]))
}

/// Inference `BatchNorm1d` over the channels of `[1, T, d]`, folded into a
/// per-channel scale and shift.
fn batch_norm(b: &mut Builder<'_>, layer: usize, x: HirNodeId, d: usize) -> Result<HirNodeId> {
    let p = |s: &str| keys::enc_layer(layer, &format!("conv.batch_norm.{s}"));
    let (w, _) = b.w.take(&p("weight"), false)?;
    let (bias, _) = b.w.take(&p("bias"), false)?;
    let (mean, _) = b.w.take(&p("running_mean"), false)?;
    let (var, _) = b.w.take(&p("running_var"), false)?;
    let scale: Vec<f32> = (0..d).map(|i| w[i] / (var[i] + BN_EPS).sqrt()).collect();
    let shift: Vec<f32> = (0..d).map(|i| bias[i] - mean[i] * scale[i]).collect();
    let s = b.register(&p("folded_scale"), scale, &[d]);
    let h = b.register(&p("folded_shift"), shift, &[d]);
    let y = b.g().mul(x, s);
    Ok(b.g().add(y, h))
}

/// Per decoder layer, the cross-attention K (`k_norm` applied) and V of the
/// bridged encoder states `[1, T, d_dec]`.
fn cross_kv(
    b: &mut Builder<'_>,
    dcfg: &DecoderConfig,
    states: HirNodeId,
    t: usize,
) -> Result<Vec<(HirNodeId, HirNodeId)>> {
    (0..dcfg.num_hidden_layers)
        .map(|l| {
            let p = |s: &str| keys::dec_layer(l, s);
            let k = b.linear(states, &p("cross_attention.k_proj"), false)?;
            let k = b.head_rms(
                k,
                &p("cross_attention.k_norm.weight"),
                t,
                dcfg.num_attention_heads,
                dcfg.head_dim,
                dcfg.rms_norm_eps,
            )?;
            let v = b.linear(states, &p("cross_attention.v_proj"), false)?;
            Ok((k, v))
        })
        .collect()
}

/// Self-attention inputs of one decoder step / prefix.
struct SelfAttn {
    /// `[1, s, q_dim]`, normed and rotated.
    q: HirNodeId,
    /// `[1, s, kv_dim]`, normed and rotated.
    k: HirNodeId,
    v: HirNodeId,
}

fn decoder_qkv(
    b: &mut Builder<'_>,
    dcfg: &DecoderConfig,
    layer: usize,
    h: HirNodeId,
    s: usize,
    (cos, sin): (HirNodeId, HirNodeId),
) -> Result<SelfAttn> {
    let p = |x: &str| keys::dec_layer(layer, x);
    let (hd, eps) = (dcfg.head_dim, dcfg.rms_norm_eps);
    let q = b.linear(h, &p("self_attention.q_proj"), false)?;
    let k = b.linear(h, &p("self_attention.k_proj"), false)?;
    let v = b.linear(h, &p("self_attention.v_proj"), false)?;
    let q = b.head_rms(
        q,
        &p("self_attention.q_norm.weight"),
        s,
        dcfg.num_attention_heads,
        hd,
        eps,
    )?;
    let k = b.head_rms(
        k,
        &p("self_attention.k_norm.weight"),
        s,
        dcfg.num_key_value_heads,
        hd,
        eps,
    )?;
    let q = b.g().rope(q, cos, sin, hd);
    let k = b.g().rope(k, cos, sin, hd);
    Ok(SelfAttn { q, k, v })
}

/// The rest of a decoder layer after self-attention's K / V are fixed:
/// attention, cross-attention, FFN.
#[allow(clippy::too_many_arguments)]
fn decoder_layer_tail(
    b: &mut Builder<'_>,
    dcfg: &DecoderConfig,
    layer: usize,
    x: HirNodeId,
    s: usize,
    sa: (HirNodeId, HirNodeId, HirNodeId, MaskKind, Option<HirNodeId>),
    cross: (HirNodeId, HirNodeId),
    src_mask: HirNodeId,
) -> Result<HirNodeId> {
    let p = |x: &str| keys::dec_layer(layer, x);
    let (nh, hd, eps) = (dcfg.num_attention_heads, dcfg.head_dim, dcfg.rms_norm_eps);
    let qd = dcfg.q_dim();
    let (q, k, v, mask_kind, mask) = sa;
    let mut inputs = vec![q, k, v];
    inputs.extend(mask);
    let a = b.g().add_node(
        attention_kind_op(nh, hd, None, mask_kind, None, None),
        inputs,
        Shape::new(&[1, s, qd], DType::F32),
    );
    let o = b.linear(a, &p("self_attention.o_proj"), false)?;
    let x = b.g().add(x, o);

    let h = b.rms(x, &p("cross_norm.weight"), eps)?;
    let q = b.linear(h, &p("cross_attention.q_proj"), false)?;
    let q = b.head_rms(q, &p("cross_attention.q_norm.weight"), s, nh, hd, eps)?;
    let a = b.g().add_node(
        attention_kind_op(nh, hd, None, MaskKind::Custom, None, None),
        vec![q, cross.0, cross.1, src_mask],
        Shape::new(&[1, s, qd], DType::F32),
    );
    let o = b.linear(a, &p("cross_attention.o_proj"), false)?;
    let x = b.g().add(x, o);

    let h = b.rms(x, &p("ffn_norm.weight"), eps)?;
    let h = swiglu(b, h, &p("ffn"), false)?;
    Ok(b.g().add(x, h))
}

/// One decoder token against `past` cached positions and a `src`-frame
/// encoder.
///
/// Inputs: `x` `[1, 1, d]` (the token's embedding), `cos` / `sin`
/// `[1, head_dim / 2]` (its position's rotary row), `mask` `[1, past + 1]`
/// ([`rlx_runtime::attn_mask::bucket_decode_mask`]) and `past_k_i` /
/// `past_v_i` `[1, past, kv_dim]`. [`SRC_MASK_PARAM`] and the cross K / V
/// ([`cross_kv_param_names`]) are parameters set once per utterance.
/// Outputs: next-token logits `[1, 1, vocab]` (tied LM head), then per layer
/// `concat(past, new)` K and V.
pub fn build_decode_step(
    cfg: &CohereAsrConfig,
    w: &mut dyn WeightSource,
    storage: WeightStorage,
    past: usize,
    src: usize,
) -> Result<BuiltModel> {
    let dc = &cfg.decoder;
    let f = DType::F32;
    let (d, kv, qd, n) = (
        dc.hidden_size,
        dc.kv_dim(),
        dc.q_dim(),
        dc.num_hidden_layers,
    );
    let half = dc.head_dim / 2;
    let mut hir = HirModule::new("cohere_asr_decode_step").with_fusion_policy(FusionPolicy::Direct);
    let mut params = HashMap::new();
    let x = hir.input("x", Shape::new(&[1, 1, d], f));
    let cos = hir.input("cos", Shape::new(&[1, half], f));
    let sin = hir.input("sin", Shape::new(&[1, half], f));
    let self_mask = hir.input("mask", Shape::new(&[1, past + 1], f));
    let src_mask = hir.param(SRC_MASK_PARAM, Shape::new(&[1, src], f));
    let cross_names = cross_kv_param_names(n);
    let past_names = rlx_core::autoregressive::past_kv_input_names(n);
    let mut layers = Vec::with_capacity(n);
    for i in 0..n {
        layers.push((
            hir.param(&cross_names[2 * i], Shape::new(&[1, src, qd], f)),
            hir.param(&cross_names[2 * i + 1], Shape::new(&[1, src, qd], f)),
            hir.input(&past_names[2 * i], Shape::new(&[1, past, kv], f)),
            hir.input(&past_names[2 * i + 1], Shape::new(&[1, past, kv], f)),
        ));
    }

    let mut b = Builder {
        hir: &mut hir,
        params: &mut params,
        w,
        storage,
        typed: Vec::new(),
        scalars: HashMap::new(),
        zero_betas: HashMap::new(),
    };
    let mut x = x;
    let mut new_kv = Vec::with_capacity(n);
    for (layer, &(ck, cv, pk, pv)) in layers.iter().enumerate() {
        let h = b.rms(
            x,
            &keys::dec_layer(layer, "self_norm.weight"),
            dc.rms_norm_eps,
        )?;
        let sa = decoder_qkv(&mut b, dc, layer, h, 1, (cos, sin))?;
        let k = b.g().concat_(vec![pk, sa.k], 1);
        let v = b.g().concat_(vec![pv, sa.v], 1);
        new_kv.push((k, v));
        x = decoder_layer_tail(
            &mut b,
            dc,
            layer,
            x,
            1,
            (sa.q, k, v, MaskKind::Custom, Some(self_mask)),
            (ck, cv),
            src_mask,
        )?;
    }
    let hidden = b.rms(x, keys::DEC_FINAL_NORM, dc.rms_norm_eps)?;
    // The tied LM head on the device: the host would read the whole
    // `[vocab, d]` table every token.
    let head = b.load_matmul(keys::DEC_EMBED)?;
    let logits = b.g().mm(hidden, head);
    let typed = std::mem::take(&mut b.typed);
    hir.outputs = vec![logits];
    for (k, v) in new_kv {
        hir.outputs.push(k);
        hir.outputs.push(v);
    }
    let mut built =
        rlx_core::flow_util::built_from_hir_with_profile(hir, params, CompileProfile::encoder())?;
    built.typed_params = typed;
    Ok(built)
}

/// Teacher-forced causal decoder over a whole prefix.
///
/// Inputs: `embeds` `[1, len, d]`, `encoder_hidden` `[1, src, d_enc]` (the
/// encoder output before the bridge) and `src_mask` `[1, src]`. Bridge,
/// cross K / V and rotary tables are computed here, independently of
/// [`build_encoder`] and [`build_decode_step`]. Output: hidden `[1, len, d]`.
pub fn build_decoder_full(
    cfg: &CohereAsrConfig,
    w: &mut dyn WeightSource,
    storage: WeightStorage,
    len: usize,
    src: usize,
) -> Result<BuiltModel> {
    let dc = &cfg.decoder;
    let f = DType::F32;
    let mut hir =
        HirModule::new("cohere_asr_decoder_full").with_fusion_policy(FusionPolicy::Direct);
    let mut params = HashMap::new();
    let embeds = hir.input("embeds", Shape::new(&[1, len, dc.hidden_size], f));
    let enc = hir.input(
        "encoder_hidden",
        Shape::new(&[1, src, cfg.encoder.hidden_size], f),
    );
    let src_mask = hir.input("src_mask", Shape::new(&[1, src], f));
    let mut b = Builder {
        hir: &mut hir,
        params: &mut params,
        w,
        storage,
        typed: Vec::new(),
        scalars: HashMap::new(),
        zero_betas: HashMap::new(),
    };
    let states = b.linear(enc, keys::DEC_BRIDGE, false)?;
    let cross = cross_kv(&mut b, dc, states, src)?;
    let (cos, sin) = rope_tables(dc.rope_theta, dc.head_dim, 0, len);
    let half = dc.head_dim / 2;
    let cos = b.register("_dec.rope_cos", cos, &[len, half]);
    let sin = b.register("_dec.rope_sin", sin, &[len, half]);
    let mut x = embeds;
    for (layer, &ckv) in cross.iter().enumerate() {
        let h = b.rms(
            x,
            &keys::dec_layer(layer, "self_norm.weight"),
            dc.rms_norm_eps,
        )?;
        let sa = decoder_qkv(&mut b, dc, layer, h, len, (cos, sin))?;
        x = decoder_layer_tail(
            &mut b,
            dc,
            layer,
            x,
            len,
            (sa.q, sa.k, sa.v, MaskKind::Causal, None),
            ckv,
            src_mask,
        )?;
    }
    let hidden = b.rms(x, keys::DEC_FINAL_NORM, dc.rms_norm_eps)?;
    let typed = std::mem::take(&mut b.typed);
    hir.outputs = vec![hidden];
    let mut built =
        rlx_core::flow_util::built_from_hir_with_profile(hir, params, CompileProfile::encoder())?;
    built.typed_params = typed;
    Ok(built)
}

/// The word timestamp (CTC) head and the word boundary head.
///
/// Inputs: `timestamp_hidden` and `boundary_hidden` `[1, T, d_enc]` (outputs
/// of encoder blocks `word_timestamp_layer` / `word_boundary_layer`), `mel`
/// `[1, F, n_mels]` (the features) and `mel_mask` `[1, 1, F]` (their
/// validity). Outputs: CTC logits `[1, T, ctc_vocab]` and word-start /
/// word-end logits `[1, F, 2]` (zero on padding frames).
pub fn build_alignment(
    cfg: &CohereAsrConfig,
    w: &mut dyn WeightSource,
    storage: WeightStorage,
    t: usize,
    mel_frames: usize,
) -> Result<BuiltModel> {
    let a = &cfg.alignment;
    let e = &cfg.encoder;
    let f = DType::F32;
    let c = a.hidden_size;
    let mut hir = HirModule::new("cohere_asr_alignment").with_fusion_policy(FusionPolicy::Direct);
    let mut params = HashMap::new();
    let ts = hir.input("timestamp_hidden", Shape::new(&[1, t, e.hidden_size], f));
    let wb = hir.input("boundary_hidden", Shape::new(&[1, t, e.hidden_size], f));
    let mel = hir.input("mel", Shape::new(&[1, mel_frames, e.num_mel_bins], f));
    let mask = hir.input("mel_mask", Shape::new(&[1, 1, mel_frames], f));
    let mut b = Builder {
        hir: &mut hir,
        params: &mut params,
        w,
        storage,
        typed: Vec::new(),
        scalars: HashMap::new(),
        zero_betas: HashMap::new(),
    };

    let ctc = b.pointwise(ts, &keys::ctc_head(a.word_timestamp_layer), true)?;

    // Projector: each encoder frame's projection + a learned offset per
    // spectrogram sub-frame, cut / padded to the spectrogram's length.
    let sub = e.subsampling_factor;
    let h = b.linear(wb, keys::WB_ENC_PROJ, true)?;
    let h = b.g().reshape_(h, vec![1, t as i64, 1, c as i64]);
    let (sd, _) = b.w.take(keys::WB_SUB, false)?;
    // Same rank as `h`: rlx-cpu ≤ 0.2.19 took its BiasAdd fast path for
    // `[1, T, 1, c] + [sub, c]` and read the broadcasting lhs as if it were
    // output-shaped (fixed in ../rlx `compile_dispatch.rs`, not yet published).
    let sub_emb = b.register(keys::WB_SUB, sd, &[1, 1, sub, c]);
    let h = b.g().add(h, sub_emb); // [1, T, sub, c]
    let h = b.g().reshape_(h, vec![1, (t * sub) as i64, c as i64]);
    let h = if t * sub < mel_frames {
        b.g().pad_(
            h,
            vec![[0, 0], [0, mel_frames - t * sub], [0, 0]],
            PadMode::Constant(0.0),
        )
    } else {
        b.g().narrow_(h, 1, 0, mel_frames)
    };
    let h = b.g().transpose_(h, vec![0, 2, 1]); // [1, c, F]
    let m = b.g().transpose_(mel, vec![0, 2, 1]);
    let m = b
        .g()
        .reshape_(m, vec![1, e.num_mel_bins as i64, 1, mel_frames as i64]);
    let wk = format!("{}.weight", keys::WB_MEL_PROJ);
    let weight = b.conv_weight(&wk)?;
    let kp = weight.1[3];
    let m = b.conv2d(
        m,
        weight,
        &wk,
        [1, 1],
        [1, 1],
        [[0, 0], [kp / 2, kp / 2]],
        1,
    );
    let mb = b.bias4(&format!("{}.bias", keys::WB_MEL_PROJ))?;
    let m = b.g().add(m, mb);
    let m = b.g().reshape_(m, vec![1, c as i64, mel_frames as i64]);
    let mut x = b.g().add(h, m); // [1, c, F]

    // Masked GroupNorm(1 group) statistics: over channels and valid frames.
    let count = b.g().sum(mask, vec![2], true); // [1, 1, 1]
    let cc = b.scalar(c as f32);
    let count = b.g().mul(count, cc);
    let inv_count = b.g().recip(count);
    for (i, &dil) in a.word_boundary_dilations.iter().enumerate() {
        let p = |s: &str| keys::wb_block(i, s);
        let xm = b.g().mul(x, mask);
        let s = b.g().sum(xm, vec![1, 2], true);
        let mean = b.g().mul(s, inv_count);
        let cen = b.g().sub(x, mean);
        let cm = b.g().mul(cen, mask);
        let sq = b.g().mul(cm, cm);
        let s = b.g().sum(sq, vec![1, 2], true);
        let var = b.g().mul(s, inv_count);
        let eps = b.scalar(GN_EPS);
        let var = b.g().add(var, eps);
        let sd = b.g().sqrt(var);
        let n = b.g().div(cen, sd);
        let (gw, _) = b.w.take(&p("norm.weight"), false)?;
        let gw = b.register(&p("norm.weight"), gw, &[1, c, 1]);
        let (gb, _) = b.w.take(&p("norm.bias"), false)?;
        let gb = b.register(&p("norm.bias"), gb, &[1, c, 1]);
        let n = b.g().mul(n, gw);
        let n = b.g().add(n, gb);
        let n = b.g().mul(n, mask);

        let n = b.g().reshape_(n, vec![1, c as i64, 1, mel_frames as i64]);
        let wk = p("conv.weight");
        let weight = b.conv_weight(&wk)?;
        let k = weight.1[3];
        let pad = dil * (k / 2);
        let y = b.conv2d(n, weight, &wk, [1, 1], [1, dil], [[0, 0], [pad, pad]], 1);
        let cb = b.bias4(&p("conv.bias"))?;
        let y = b.g().add(y, cb);
        let y = b.g().gelu(y);
        let pk = p("pw.weight");
        let weight = b.conv_weight(&pk)?;
        let y = b.conv2d(y, weight, &pk, [1, 1], [1, 1], [[0, 0], [0, 0]], 1);
        let pb = b.bias4(&p("pw.bias"))?;
        let y = b.g().add(y, pb);
        let y = b.g().reshape_(y, vec![1, c as i64, mel_frames as i64]);
        x = b.g().add(x, y);
    }
    let x = b.g().reshape_(x, vec![1, c as i64, 1, mel_frames as i64]);
    let ok = format!("{}.weight", keys::WB_OUT);
    let weight = b.conv_weight(&ok)?;
    let y = b.conv2d(x, weight, &ok, [1, 1], [1, 1], [[0, 0], [0, 0]], 1);
    let ob = b.bias4(&format!("{}.bias", keys::WB_OUT))?;
    let y = b.g().add(y, ob);
    let y = b.g().reshape_(y, vec![1, 2, mel_frames as i64]);
    let y = b.g().mul(y, mask);
    let boundary = b.g().transpose_(y, vec![0, 2, 1]);

    let typed = std::mem::take(&mut b.typed);
    hir.outputs = vec![ctc, boundary];
    let mut built =
        rlx_core::flow_util::built_from_hir_with_profile(hir, params, CompileProfile::encoder())?;
    built.typed_params = typed;
    Ok(built)
}
