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

//! The NMFP fingerprinter (`nmfp/model/nnfp.py`, Chang et al.'s NAFP
//! architecture) as one RLX graph, NCHW with H = mel band, W = frame:
//!
//! ```text
//! mel [B,1,F,T] → ConvBlock × N → flatten (NHWC order) → divide-and-encode → L2 normalize
//! ConvBlock: conv 1×3 → ELU → LayerNorm(F,T,C) → conv 3×1 → ELU → LayerNorm(F,T,C)
//! divide-and-encode: Q slices of S features, each Dense(S→U) → ELU → LayerNorm(U) → Dense(U→1)
//! ```
//!
//! TensorFlow details that matter for parity:
//! - `padding="SAME"` puts the odd padding pixel *after* (`[0, 1]` for an even
//!   input at stride 2), so those convolutions get an explicit pad first.
//! - `LayerNormalization(axis=(1,2,3))` normalizes each example over all of
//!   `F × T × C` and has a separate `gamma` / `beta` per element; Keras'
//!   epsilon is 1e-3.
//! - `tf.math.l2_normalize` divides by `sqrt(max(Σx², 1e-12))`.
//!
//! Once the frequency axis reaches 1 (after four blocks with 16 mel bands;
//! never in the released 256-band models) the 3×1 convs run on a one-row
//! input; that is a plain conv over the size-1 axis on every backend since
//! `rlxmodel` opset 2 (`rlx_ir::conv_layout`).

use rlx_ir::op::{Activation, PadMode};
use rlx_ir::{DType, Graph, GraphExt, NodeId, Shape};

use crate::config::NmfpConfig;
use crate::weights::{Arch, ConvBlock, same_pad};

/// Keras `LayerNormalization`'s default epsilon.
pub const LN_EPS: f32 = 1e-3;
/// `tf.math.l2_normalize`'s epsilon (on the squared norm).
pub const L2_EPS: f32 = 1e-12;

/// What the graph is fed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// `"audio"`: `[B, segment_len]` samples at the config's rate.
    Audio,
    /// `"mel"`: `[B, 1, n_mels, n_frames]`, the scaled log-mel.
    Mel,
}

/// Graph output names, in order: the fingerprints, then (with taps) the
/// mel-spectrogram (audio input only) and each conv block's output (NCHW).
pub fn output_names(arch: &Arch, input: Input, taps: bool) -> Vec<String> {
    let mut v = vec!["emb".to_string()];
    if taps {
        if input == Input::Audio {
            v.push("mel".into());
        }
        v.extend((0..arch.blocks.len()).map(|i| format!("conv{i}")));
    }
    v
}

/// The forward pass for `batch` segments. Params are the names in
/// [`crate::weights::Weights::tensors`].
pub fn build_graph(cfg: &NmfpConfig, arch: &Arch, batch: usize, input: Input, taps: bool) -> Graph {
    let mut g = Graph::new("nmfp");
    let [f, t] = arch.input_hw;
    let mel = match input {
        Input::Audio => {
            let a = g.input("audio", Shape::new(&[batch, cfg.segment_len], DType::F32));
            crate::frontend::log_mel(&mut g, cfg, a, batch)
        }
        Input::Mel => g.input("mel", Shape::new(&[batch, 1, f, t], DType::F32)),
    };
    let mut x = mel;
    let mut tapped = Vec::new();
    for (i, b) in arch.blocks.iter().enumerate() {
        x = conv_block(&mut g, x, i, b);
        tapped.push(x);
    }
    let emb = div_enc(&mut g, x, arch, batch);
    let mut outs = vec![emb];
    if taps {
        if input == Input::Audio {
            outs.push(mel);
        }
        outs.extend(tapped);
    }
    g.set_outputs(outs);
    g
}

fn param(g: &mut Graph, name: String, dims: &[usize]) -> NodeId {
    g.param(name, Shape::new(dims, DType::F32))
}

fn elu(g: &mut Graph, x: NodeId) -> NodeId {
    let s = g.shape(x).clone();
    g.activation(Activation::Elu, x, s)
}

/// TF-`SAME` conv with kernel `k` (H, W) and bias.
fn conv(
    g: &mut Graph,
    x: NodeId,
    name: &str,
    c: [usize; 2],
    k: [usize; 2],
    stride: [usize; 2],
    in_hw: [usize; 2],
) -> NodeId {
    let w = param(g, format!("{name}.weight"), &[c[1], c[0], k[0], k[1]]);
    let b = param(g, format!("{name}.bias"), &[c[1]]);
    let ph = same_pad(in_hw[0], k[0], stride[0]);
    let pw = same_pad(in_hw[1], k[1], stride[1]);
    let (x, pad) = if ph[0] == ph[1] && pw[0] == pw[1] {
        (x, [ph[0], pw[0]])
    } else {
        (
            g.pad_(x, vec![[0, 0], [0, 0], ph, pw], PadMode::Constant(0.0)),
            [0, 0],
        )
    };
    let y = g.conv2d(x, w, k, stride, pad, [1, 1], 1);
    let b = g.reshape_(b, vec![1, c[1] as i64, 1, 1]);
    g.add(y, b)
}

/// LayerNorm over every axis but the batch, with per-element affine `[C,H,W]`.
fn layer_norm_chw(g: &mut Graph, x: NodeId, name: &str, chw: [usize; 3]) -> NodeId {
    let gamma = param(g, format!("{name}.gamma"), &chw);
    let beta = param(g, format!("{name}.beta"), &chw);
    let dims = vec![1, chw[0] as i64, chw[1] as i64, chw[2] as i64];
    let gamma = g.reshape_(gamma, dims.clone());
    let beta = g.reshape_(beta, dims);
    let mean = g.mean(x, vec![1, 2, 3], true);
    let d = g.sub(x, mean);
    let d2 = g.mul(d, d);
    let var = g.mean(d2, vec![1, 2, 3], true);
    let eps = g.constant(LN_EPS as f64, DType::F32);
    let var = g.add(var, eps);
    let inv = g.rsqrt(var);
    let y = g.mul(d, inv);
    let y = g.mul(y, gamma);
    g.add(y, beta)
}

fn conv_block(g: &mut Graph, x: NodeId, i: usize, b: &ConvBlock) -> NodeId {
    let p = format!("front.{i}");
    let y = conv(
        g,
        x,
        &format!("{p}.conv1x3"),
        [b.c_in, b.c_out],
        [1, 3],
        b.stride_1x3,
        b.in_hw,
    );
    let y = elu(g, y);
    let [h, w] = b.out_1x3;
    let y = layer_norm_chw(g, y, &format!("{p}.norm1x3"), [b.c_out, h, w]);
    let y = conv(
        g,
        y,
        &format!("{p}.conv3x1"),
        [b.c_out, b.c_out],
        [3, 1],
        b.stride_3x1,
        b.out_1x3,
    );
    let y = elu(g, y);
    let [h, w] = b.out_3x1;
    layer_norm_chw(g, y, &format!("{p}.norm3x1"), [b.c_out, h, w])
}

/// Flatten (in TF's NHWC order), split into `q` slices, encode each with its
/// own two-layer head, L2-normalize: `[B, C, H, W]` → `[B, q]`.
fn div_enc(g: &mut Graph, x: NodeId, arch: &Arch, batch: usize) -> NodeId {
    let (q, s, u) = (arch.q as i64, arch.slice as i64, arch.unit as i64);
    let x = g.transpose_(x, vec![0, 2, 3, 1]);
    let x = g.reshape_(x, vec![batch as i64, q, s]);
    let x = g.transpose_(x, vec![1, 0, 2]); // [Q, B, S]

    let w1 = param(
        g,
        "div_enc.fc1.weight".into(),
        &[arch.q, arch.slice, arch.unit],
    );
    let b1 = param(g, "div_enc.fc1.bias".into(), &[arch.q, arch.unit]);
    let b1 = g.reshape_(b1, vec![q, 1, u]);
    let h = g.mm(x, w1); // [Q, B, U]
    let h = g.add(h, b1);
    let h = elu(g, h);

    let gamma = param(g, "div_enc.norm.gamma".into(), &[arch.q, arch.unit]);
    let beta = param(g, "div_enc.norm.beta".into(), &[arch.q, arch.unit]);
    let gamma = g.reshape_(gamma, vec![q, 1, u]);
    let beta = g.reshape_(beta, vec![q, 1, u]);
    let mean = g.mean(h, vec![2], true);
    let d = g.sub(h, mean);
    let d2 = g.mul(d, d);
    let var = g.mean(d2, vec![2], true);
    let eps = g.constant(LN_EPS as f64, DType::F32);
    let var = g.add(var, eps);
    let inv = g.rsqrt(var);
    let h = g.mul(d, inv);
    let h = g.mul(h, gamma);
    let h = g.add(h, beta);

    let w2 = param(g, "div_enc.fc2.weight".into(), &[arch.q, arch.unit]);
    let b2 = param(g, "div_enc.fc2.bias".into(), &[arch.q]);
    let w2 = g.reshape_(w2, vec![q, 1, u]);
    let b2 = g.reshape_(b2, vec![q, 1]);
    let y = g.mul(h, w2);
    let y = g.sum(y, vec![2], false); // [Q, B]
    let y = g.add(y, b2);
    let y = g.transpose_(y, vec![1, 0]); // [B, Q]

    let y2 = g.mul(y, y);
    let ss = g.sum(y2, vec![1], true);
    let ss = g.clamp_(ss, L2_EPS, f32::MAX);
    let inv = g.rsqrt(ss);
    g.mul(y, inv)
}
