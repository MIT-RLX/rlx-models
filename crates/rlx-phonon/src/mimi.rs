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

//! The Mimi decoder, a block of latent frames at a time.
//!
//! Every part is causal, so a stream carries: the last input steps of each convolution, the last
//! one of each transposed convolution, and the transformer's keys and values of the last
//! `context - 1` positions. The first block starts from zeros, which is the padding the
//! one-shot decoder uses.

use anyhow::{Result, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_pocket_tts::graph::rope_tables;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Config, Mimi};
use crate::flow_lm::first;
use crate::graph::{Builder, MASKED};
use crate::weights::{Data, Tensor, Weights};

const LN_EPS: f32 = 1e-5;

pub struct Decoder {
    cfg: Mimi,
    ldim: usize,
    frames: usize,
    graph: CompiledGraph,
    names: Vec<String>,
    state: Vec<Vec<f32>>,
    position: usize,
}

impl Decoder {
    /// Compile for blocks of `frames` latent frames.
    pub fn new(cfg: &Config, w: &Weights, frames: usize, device: Device) -> Result<Self> {
        let mut cx = Ctx {
            b: Builder::new("phonon_mimi").fast_on_wasm(),
            w,
            state: Vec::new(),
            next: Vec::new(),
        };
        let out = cx.decoder(cfg, frames)?;
        let mut outputs = vec![cx.b.own(out)];
        outputs.append(&mut cx.next);
        cx.b.g.set_outputs(outputs);
        Ok(Self {
            cfg: cfg.mimi.clone(),
            ldim: cfg.flow_lm.ldim,
            frames,
            graph: cx.b.compile(device)?,
            names: (0..cx.state.len()).map(|i| format!("state{i}")).collect(),
            state: cx.state.iter().map(|n| vec![0.0; *n]).collect(),
            position: 0,
        })
    }

    /// Latent frames per call.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Start a new stream.
    pub fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| s.fill(0.0));
        self.position = 0;
    }

    /// Decode up to [`Self::frames`] normalized latents, `[n, ldim]`. A shorter block ends the
    /// stream.
    pub fn decode(&mut self, latents: &[f32]) -> Result<Vec<f32>> {
        let n = latents.len() / self.ldim;
        if n == 0 || n > self.frames || !latents.len().is_multiple_of(self.ldim) {
            bail!(
                "{} values are not 1 to {} latents",
                latents.len(),
                self.frames
            );
        }
        let mut x = latents.to_vec();
        x.resize(self.frames * self.ldim, 0.0);
        let t = self.frames * self.cfg.steps_per_frame;
        let past = self.cfg.context - 1;
        let head_dim = self.cfg.d_model / self.cfg.num_heads;
        let positions = self.position..self.position + t;
        let (cos, sin) = rope_tables(positions, head_dim, self.cfg.max_period);
        let mut mask = vec![MASKED; t * (past + t)];
        for (i, row) in mask.chunks_exact_mut(past + t).enumerate() {
            // Column `j` is position `self.position + j - past`.
            let from = i.max(past.saturating_sub(self.position));
            row[from..=past + i].fill(0.0);
        }
        let mask = mask.repeat(self.cfg.num_heads);
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("x", &x),
            ("mask", &mask),
            ("rope_cos", &cos),
            ("rope_sin", &sin),
        ];
        for (name, state) in self.names.iter().zip(&self.state) {
            inputs.push((name, state));
        }
        let mut out = self.graph.run(&inputs);
        if out.len() != self.state.len() + 1 {
            bail!("the codec gave {} outputs", out.len());
        }
        self.state = out.split_off(1);
        self.position += t;
        let mut audio = first(out)?;
        audio.truncate(n * self.cfg.frame_size());
        Ok(audio)
    }
}

struct Ctx<'a> {
    b: Builder,
    w: &'a Weights,
    /// Values in each state input.
    state: Vec<usize>,
    /// The next block's state.
    next: Vec<NodeId>,
}

impl Ctx<'_> {
    fn state(&mut self, shape: &[usize]) -> NodeId {
        let id = self.b.input(&format!("state{}", self.state.len()), shape);
        self.state.push(shape.iter().product());
        id
    }

    fn set_next(&mut self, x: NodeId) {
        let x = self.b.own(x);
        self.next.push(x);
    }

    /// A causal convolution over `[T, C]`: each step's window laid out as one row, times the
    /// kernel. Several times faster here than the convolution op.
    fn conv(
        &mut self,
        x: NodeId,
        name: &str,
        c_out: usize,
        k: usize,
        dilation: usize,
    ) -> Result<NodeId> {
        let dims = self.b.dims(x);
        let (t, c_in) = (dims[0], dims[1]);
        let w = self.w.f32(&format!("{name}.weight"), &[c_out, c_in, k])?;
        let bias = self.w.f32(&format!("{name}.bias"), &[c_out])?;
        let context = (k - 1) * dilation;
        let x = if context > 0 {
            let past = self.state(&[context, c_in]);
            let x = self.b.g.concat_(vec![past, x], 0);
            let keep = self.b.g.narrow_(x, 0, t, context);
            self.set_next(keep);
            let taps = (0..k).map(|i| self.b.g.narrow_(x, 0, i * dilation, t));
            let taps = taps.collect();
            self.b.g.concat_(taps, 1)
        } else {
            x
        };
        // `[C_out, C_in, K]` to `[C_out, K·C_in]`.
        let mut rows = vec![0f32; w.len()];
        for (row, w) in rows
            .chunks_exact_mut(k * c_in)
            .zip(w.chunks_exact(k * c_in))
        {
            for (c, taps) in w.chunks_exact(k).enumerate() {
                for (i, v) in taps.iter().enumerate() {
                    row[i * c_in + c] = *v;
                }
            }
        }
        let w = Tensor {
            shape: vec![c_out, k * c_in],
            data: Data::F32(rows),
        };
        self.b.linear(x, &w, Some(bias))
    }

    /// The previous step of each step of `x`, `[T, C]`.
    fn delayed(&mut self, x: NodeId) -> NodeId {
        let dims = self.b.dims(x);
        let past = self.state(&[1, dims[1]]);
        let keep = self.b.g.narrow_(x, 0, dims[0] - 1, 1);
        self.set_next(keep);
        if dims[0] == 1 {
            return past;
        }
        let rest = self.b.g.narrow_(x, 0, 0, dims[0] - 1);
        self.b.g.concat_(vec![past, rest], 0)
    }

    /// A causal transposed convolution over `[T, C]` with a kernel of twice the stride, so
    /// that every output comes from one step and the one before it.
    fn upsample(&mut self, x: NodeId, name: &str, c_out: usize, stride: usize) -> Result<NodeId> {
        let dims = self.b.dims(x);
        let (t, c_in, k) = (dims[0], dims[1], 2 * stride);
        let w = self.w.f32(&format!("{name}.weight"), &[c_in, c_out, k])?;
        let bias = self.w.f32(&format!("{name}.bias"), &[c_out])?;
        let past = self.delayed(x);
        let x = self.b.g.concat_(vec![x, past], 1);
        // `[C_in, C_out, 2·S]` to `[S·C_out, 2·C_in]`.
        let mut rows = vec![0f32; w.len()];
        for (i, w) in w.chunks_exact(c_out * k).enumerate() {
            for (o, taps) in w.chunks_exact(k).enumerate() {
                for (j, v) in taps.iter().enumerate() {
                    let row = (j % stride) * c_out + o;
                    rows[row * 2 * c_in + (j / stride) * c_in + i] = *v;
                }
            }
        }
        let w = Tensor {
            shape: vec![stride * c_out, 2 * c_in],
            data: Data::F32(rows),
        };
        let y = self.b.linear(x, &w, Some(bias.repeat(stride)))?;
        Ok(self.b.reshape(y, &[t * stride, c_out]))
    }

    /// [`Self::upsample`] with a kernel per channel and no bias.
    fn upsample_channels(&mut self, x: NodeId, name: &str, stride: usize) -> Result<NodeId> {
        let dims = self.b.dims(x);
        let (t, c, k) = (dims[0], dims[1], 2 * stride);
        let w = self.w.f32(&format!("{name}.weight"), &[c, 1, k])?;
        let past = self.delayed(x);
        let halves = [(x, 0), (past, stride)].map(|(x, at)| {
            let taps = (0..stride).flat_map(|j| (0..c).map(move |i| i * k + at + j));
            let taps = self.b.param(taps.map(|i| w[i]).collect(), &[1, stride, c]);
            let x = self.b.reshape(x, &[t, 1, c]);
            self.b.g.mul(x, taps)
        });
        let y = self.b.g.add(halves[0], halves[1]);
        Ok(self.b.reshape(y, &[t * stride, c]))
    }

    fn decoder(&mut self, cfg: &Config, frames: usize) -> Result<NodeId> {
        let (m, ldim) = (&cfg.mimi, cfg.flow_lm.ldim);
        let latent = self.b.input("x", &[frames, ldim]);
        let std = self
            .b
            .param(self.w.f32("flow_lm.emb_std", &[ldim])?, &[ldim]);
        let mean = self
            .b
            .param(self.w.f32("flow_lm.emb_mean", &[ldim])?, &[ldim]);
        let latent = self.b.g.mul(latent, std);
        let latent = self.b.g.add(latent, mean);

        let name = "mimi.quantizer.output_proj.weight";
        let w = Tensor {
            shape: vec![m.dimension, ldim],
            data: Data::F32(self.w.f32(name, &[m.dimension, ldim, 1])?),
        };
        let x = self.b.linear(latent, &w, None)?;
        let x = self.upsample_channels(x, "mimi.upsample.convtr.convtr", m.steps_per_frame)?;
        let x = self.transformer(x, m)?;

        // Each step of the SEANet stack has its number, activations included.
        let name = |i: usize| format!("mimi.decoder.model.{i}");
        let mut channels = m.n_filters << m.ratios.len();
        let mut x = self.conv(x, &format!("{}.conv", name(0)), channels, m.kernel_size, 1)?;
        let mut i = 1;
        for &ratio in &m.ratios {
            channels /= 2;
            x = self.b.elu(x);
            x = self.upsample(x, &format!("{}.convtr", name(i + 1)), channels, ratio)?;
            i += 2;
            for j in 0..m.n_residual_layers {
                let hidden = channels / m.compress;
                let block = format!("{}.block", name(i));
                let dilation = m.dilation_base.pow(j as u32);
                let k = m.residual_kernel_size;
                let y = self.b.elu(x);
                let y = self.conv(y, &format!("{block}.1.conv"), hidden, k, dilation)?;
                let y = self.b.elu(y);
                let y = self.conv(y, &format!("{block}.3.conv"), channels, 1, 1)?;
                x = self.b.g.add(x, y);
                i += 1;
            }
        }
        let x = self.b.elu(x);
        let last = format!("{}.conv", name(i + 1));
        self.conv(x, &last, 1, m.last_kernel_size, 1)
    }

    /// The transformer over `[T, C]`, each position seeing `context` positions.
    fn transformer(&mut self, x: NodeId, m: &Mimi) -> Result<NodeId> {
        let t = self.b.dims(x)[0];
        let (d, nh, hd, past) = (
            m.d_model,
            m.num_heads,
            m.d_model / m.num_heads,
            m.context - 1,
        );
        let mask = self.b.input("mask", &[1, nh, t, past + t]);
        let cos = self.b.input("rope_cos", &[1, t, 1, hd / 2]);
        let sin = self.b.input("rope_sin", &[1, t, 1, hd / 2]);
        let mut x = self.b.reshape(x, &[1, t, m.dimension]);
        if m.dimension != d {
            let w = "mimi.decoder_transformer.input_proj.weight";
            x = self.b.linear(x, self.w.get(w, &[d, m.dimension])?, None)?;
        }
        for l in 0..m.num_layers {
            let pre = format!("mimi.decoder_transformer.transformer.layers.{l}");
            let n = self.norm(x, &format!("{pre}.norm1"), d)?;
            let in_proj = format!("{pre}.self_attn.in_proj.weight");
            let qkv = self.b.linear(n, self.w.get(&in_proj, &[3 * d, d])?, None)?;
            let [q, k, v] = [0, 1, 2].map(|i| {
                let part = self.b.g.narrow_(qkv, 2, i * d, d);
                self.b.reshape(part, &[1, t, nh, hd])
            });
            let q = self.b.rope(q, cos, sin);
            let k = self.b.rope(k, cos, sin);
            let [k, v] = [k, v].map(|x| {
                let before = self.state(&[1, past, nh, hd]);
                let all = self.b.g.concat_(vec![before, x], 1);
                let keep = self.b.g.narrow_(all, 1, t, past);
                self.set_next(keep);
                all
            });
            let y = self.b.attention(q, k, v, mask);
            let out_proj = format!("{pre}.self_attn.out_proj.weight");
            let y = self.b.linear(y, self.w.get(&out_proj, &[d, d])?, None)?;
            x = self.add_scaled(x, y, &format!("{pre}.layer_scale_1.scale"), d)?;

            let n = self.norm(x, &format!("{pre}.norm2"), d)?;
            let l1 = self
                .w
                .get(&format!("{pre}.linear1.weight"), &[m.ff_dim, d])?;
            let l2 = self
                .w
                .get(&format!("{pre}.linear2.weight"), &[d, m.ff_dim])?;
            let y = self.b.linear(n, l1, None)?;
            let y = self.b.gelu(y, m.gelu);
            let y = self.b.linear(y, l2, None)?;
            x = self.add_scaled(x, y, &format!("{pre}.layer_scale_2.scale"), d)?;
        }
        if m.decoder_dimension != d {
            let w = "mimi.decoder_transformer.output_proj.0.weight";
            x = self
                .b
                .linear(x, self.w.get(w, &[m.decoder_dimension, d])?, None)?;
        }
        Ok(self.b.reshape(x, &[t, m.decoder_dimension]))
    }

    fn norm(&mut self, x: NodeId, name: &str, d: usize) -> Result<NodeId> {
        let scale = self.w.f32(&format!("{name}.weight"), &[d])?;
        let bias = self.w.f32(&format!("{name}.bias"), &[d])?;
        Ok(self.b.layer_norm(x, Some((scale, bias)), LN_EPS))
    }

    fn add_scaled(&mut self, x: NodeId, y: NodeId, scale: &str, d: usize) -> Result<NodeId> {
        let scale = self.b.param(self.w.f32(scale, &[d])?, &[d]);
        let y = self.b.g.mul(y, scale);
        Ok(self.b.g.add(x, y))
    }
}
