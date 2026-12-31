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

//! The encoder, a step at a time. Convolutions are causal and attention sees 15 frames
//! back and at most 3 ahead, so a step recomputes only the frames whose window reaches
//! into the new audio. One graph of fixed shape serves every step, the first and the
//! last included: frames before the start or after the end are masked.
//!
//! With `e` new frames, a layer whose input lags the audio by `lag` frames gets
//! `e + lag + 3` recomputed frames (3 are what the convolutions make of silence after
//! the last sample) and the `ahead` final frames before them that could not be finished
//! last time. Keys and values of the 15 frames before those are carried over.

use anyhow::{Result, ensure};
use rlx_ir::hir::HirGraphExt;
use rlx_ir::op::{MaskKind, PadMode};
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{CONV_K, CONV_STRIDE, Config, FRAMES_PER_TOKEN};
use crate::graph::{MASKED, Net};
use crate::weights::Checkpoint;

/// Encoder frames after the last real one that still see audio.
pub(crate) const PAD: usize = 3;
/// `MoonshineStreamingFrameCMVN` default.
const CMVN_EPS: f32 = 1e-6;

/// What a stream carries from one encoder step to the next.
#[derive(Clone)]
pub(crate) struct EncoderState {
    /// In graph input order, see `Encoder::new`.
    carry: Vec<Vec<f32>>,
    /// Real feature frames (5 ms) taken so far.
    features: usize,
}

/// Cross-attention keys and values of the frames a step computed.
pub(crate) struct EncoderStep {
    /// Position of the first row; negative while the stream is shorter than the lag.
    pub first: isize,
    /// Frames of the stream so far, silence frames included.
    pub total: usize,
    /// `k` and `v` of each decoder layer, `[rows, heads · head_dim]`.
    pub kv: Vec<Vec<f32>>,
}

pub(crate) struct Encoder {
    graph: CompiledGraph,
    cfg: Config,
    /// New encoder frames per step.
    step: usize,
    /// Input names and lengths of the carried state.
    carry: Vec<(String, usize)>,
    /// `exp(log_k)` of the asinh compression.
    gain: f32,
}

impl Encoder {
    pub fn new(ck: &Checkpoint, cfg: &Config, step: usize, device: Device) -> Result<Self> {
        let (d, w) = (cfg.enc_hidden, cfg.enc_heads * cfg.enc_head_dim);
        let features = step * FRAMES_PER_TOKEN;
        let mut n = Net::new("earlybird_encoder");
        let mut carry = Vec::new();
        let mut state = |n: &mut Net, name: String, dims: &[usize]| {
            let id = n.input(&name, dims);
            carry.push((name, dims.iter().product()));
            id
        };
        let mut next = Vec::new();
        let pre = "model.encoder";

        let x = n.input("features", &[1, features, cfg.frame_len]);
        let x = n.linear(ck, x, features, &format!("{pre}.embedder.linear"), false)?;
        let x = n.g().silu(x);
        let mut x = n.g().transpose_(x, vec![0, 2, 1]);
        // Each conv: the last 4 inputs, the new ones, and 3 zeros for the silence frames.
        let mut len = features;
        let live = n.input("conv1_live", &[1, 1, features / CONV_STRIDE + 2]);
        for (i, c) in [(1, d), (2, 2 * d)] {
            let past = state(&mut n, format!("conv{i}_past"), &[1, c, CONV_K - 1]);
            let full = n.g().concat_(vec![past, x], 2);
            let pads = vec![[0, 0], [0, 0], [0, PAD]];
            let full = n.g().pad_(full, pads, PadMode::Constant(0.0));
            let real = if i == 1 {
                features
            } else {
                features / CONV_STRIDE
            };
            next.push(n.g().narrow_(full, 2, real, CONV_K - 1));
            let t = CONV_K - 1 + len + PAD;
            x = n.conv(ck, full, &format!("{pre}.embedder.conv{i}"), t)?;
            len = (t - CONV_K) / CONV_STRIDE + 1;
            if i == 1 {
                x = n.g().silu(x);
                x = n.g().mul(x, live);
            }
        }
        debug_assert_eq!(len, step + PAD);
        let mut x = n.g().transpose_(x, vec![0, 2, 1]);

        for (l, &(back, ahead)) in cfg.windows.iter().enumerate() {
            let p = format!("{pre}.layers.{l}");
            let queries = len + ahead;
            if ahead > 0 {
                let held = state(&mut n, format!("held{l}"), &[1, ahead, d]);
                x = n.g().concat_(vec![held, x], 1);
                next.push(n.g().narrow_(x, 1, step, ahead));
            }
            let h = n.norm(ck, x, &format!("{p}.input_layernorm.gamma"), 1.0)?;
            let new = n.g().narrow_(h, 1, ahead, len);
            let q = n.linear(ck, h, queries, &format!("{p}.self_attn.q_proj"), false)?;
            let kept = back - 1 + ahead;
            let mut kv = [q; 2];
            for (slot, name) in kv.iter_mut().zip(["k", "v"]) {
                let y = n.linear(ck, new, len, &format!("{p}.self_attn.{name}_proj"), false)?;
                let past = state(&mut n, format!("{name}{l}"), &[1, kept, w]);
                let full = n.g().concat_(vec![past, y], 1);
                next.push(n.g().narrow_(full, 1, step, kept));
                *slot = full;
            }
            let mask = n.input(
                &format!("mask{l}"),
                &[1, cfg.enc_heads, queries, kept + len],
            );
            let a = n.attention(
                [q, kv[0], kv[1], mask],
                MaskKind::Bias,
                cfg.enc_heads,
                cfg.enc_head_dim,
                queries,
            );
            let a = n.linear(ck, a, queries, &format!("{p}.self_attn.o_proj"), false)?;
            x = n.g().add(x, a);
            let h = n.norm(ck, x, &format!("{p}.post_attention_layernorm.gamma"), 1.0)?;
            let h = n.linear(ck, h, queries, &format!("{p}.mlp.fc1"), true)?;
            let h = n.g().gelu(h);
            let h = n.linear(ck, h, queries, &format!("{p}.mlp.fc2"), true)?;
            x = n.g().add(x, h);
            len = queries;
        }

        // What the decoder attends to: normed, with learned positions, as keys and values.
        let x = n.norm(ck, x, &format!("{pre}.final_norm.gamma"), 1.0)?;
        let pos = n.input("positions", &[1, len, d]);
        let mut x = n.g().add(x, pos);
        if ck.has("model.decoder.proj.weight") {
            x = n.linear(ck, x, len, "model.decoder.proj", false)?;
        }
        let mut out = Vec::new();
        for l in 0..cfg.layers {
            for name in ["k", "v"] {
                let p = format!("model.decoder.layers.{l}.encoder_attn.{name}_proj");
                out.push(n.linear(ck, x, len, &p, false)?);
            }
        }
        out.extend(next);
        Ok(Self {
            graph: n.compile(out, device)?,
            cfg: cfg.clone(),
            step,
            carry,
            gain: ck.tensor("model.encoder.embedder.comp.log_k")?.0[0].exp(),
        })
    }

    pub fn state(&self) -> EncoderState {
        EncoderState {
            carry: self.carry.iter().map(|(_, n)| vec![0.0; *n]).collect(),
            features: 0,
        }
    }

    /// Samples a full step takes.
    pub fn samples(&self) -> usize {
        self.step * FRAMES_PER_TOKEN * self.cfg.frame_len
    }

    /// Take up to [`Self::samples`] samples. Fewer end the stream: samples short of a
    /// 5 ms frame are dropped and no step may follow.
    pub fn run(
        &mut self,
        ck: &Checkpoint,
        state: &mut EncoderState,
        pcm: &[f32],
    ) -> Result<EncoderStep> {
        let c = &self.cfg;
        let per_step = self.step * FRAMES_PER_TOKEN;
        let new = pcm.len() / c.frame_len;
        ensure!(new <= per_step, "earlybird: {new} frames in one step");
        ensure!(
            state.features.is_multiple_of(FRAMES_PER_TOKEN),
            "earlybird: the stream has ended"
        );
        let before = state.features / FRAMES_PER_TOKEN;
        state.features += new;

        let mut features = vec![0.0; per_step * c.frame_len];
        for (x, y) in pcm
            .chunks_exact(c.frame_len)
            .zip(features.chunks_exact_mut(c.frame_len))
        {
            compress(x, self.gain, y);
        }
        // Outputs of each conv that see at least one real frame.
        let reach = |t: usize| {
            if t == 0 {
                0
            } else {
                (t + CONV_K - 2) / CONV_STRIDE + 1
            }
        };
        let conv1 = reach(state.features);
        let total = reach(conv1);
        ensure!(
            total <= c.max_positions,
            "earlybird: a stream holds at most {} encoder frames",
            c.max_positions
        );
        let live: Vec<f32> = (0..per_step / CONV_STRIDE + 2)
            .map(|i| f32::from(u8::from(before * CONV_STRIDE + i < conv1)))
            .collect();

        let mut masks = Vec::with_capacity(c.windows.len());
        let (mut lag, mut len) = (0, self.step + PAD);
        for &(back, ahead) in &c.windows {
            lag += ahead;
            let keys = back - 1 + ahead + len;
            len += ahead;
            // Positions of the first query and the first key.
            let q0 = before as isize - lag as isize;
            let k0 = q0 - (back as isize - 1);
            let mut one = vec![MASKED; len * keys];
            for (q, row) in one.chunks_exact_mut(keys).enumerate() {
                for (k, m) in row.iter_mut().enumerate() {
                    let at = k0 + k as isize;
                    let ago = q as isize + q0 - at;
                    if (0..total as isize).contains(&at)
                        && ago < back as isize
                        && ago >= -(ahead as isize)
                    {
                        *m = 0.0;
                    }
                }
            }
            masks.push(one.repeat(c.enc_heads));
        }
        let first = before as isize - lag as isize;
        let mut positions = vec![0.0; len * c.enc_hidden];
        for (i, row) in positions.chunks_exact_mut(c.enc_hidden).enumerate() {
            let at = first + i as isize;
            if (0..total as isize).contains(&at) {
                ck.row("model.decoder.pos_emb.weight", at as usize, row)?;
            }
        }

        let names: Vec<String> = (0..masks.len()).map(|l| format!("mask{l}")).collect();
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("features", &features),
            ("conv1_live", &live),
            ("positions", &positions),
        ];
        inputs.extend(
            names
                .iter()
                .map(String::as_str)
                .zip(masks.iter().map(Vec::as_slice)),
        );
        for ((name, _), data) in self.carry.iter().zip(&state.carry) {
            inputs.push((name, data));
        }
        let mut kv = self.graph.run(&inputs);
        ensure!(
            kv.len() == 2 * c.layers + self.carry.len(),
            "earlybird: encoder gave {} outputs",
            kv.len()
        );
        state.carry = kv.split_off(2 * c.layers);
        Ok(EncoderStep { first, total, kv })
    }
}

/// One frame: zero mean, unit variance, then `asinh(gain · x)`.
fn compress(x: &[f32], gain: f32, y: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let rms = (var + CMVN_EPS).sqrt();
    for (y, x) in y.iter_mut().zip(x) {
        *y = (gain * ((x - mean) / rms)).asinh();
    }
}
