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

//! Latent frames to 48 kHz sound, a block at a time.
//!
//! Every convolution looks back only, so a stream carries the last inputs of each. The first
//! block starts from zeros, which is the padding the published decoder uses for a whole take.
//! Convolutions over time are written as matrix products over windows, which run faster here.

use anyhow::{Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::Activation;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::Config;
use crate::graph::{Builder, new_scope, run};
use crate::weights::{Weights, transpose};

/// Taps of the wide convolutions.
const TAPS: usize = 7;

pub struct Vocoder {
    feat: usize,
    frames: usize,
    hop: usize,
    graph: CompiledGraph,
    names: Vec<String>,
    state: Vec<Vec<f32>>,
}

impl Vocoder {
    /// Compile for blocks of `frames` latent frames, taking in all of `w`.
    pub fn new(cfg: &Config, w: &Weights<'_>, frames: usize, device: Device) -> Result<Self> {
        let mut net = Net {
            b: Builder::new("caramel_vocoder", w),
            w,
            state: Vec::new(),
            next: Vec::new(),
        };
        let out = net.decoder(cfg, frames)?;
        let mut outputs = vec![net.b.own(out)];
        outputs.append(&mut net.next);
        let graph = net.b.compile(outputs, device, &new_scope())?;
        w.check_all_used()?;
        Ok(Self {
            feat: cfg.feat,
            frames,
            hop: cfg.hop(),
            graph,
            names: (0..net.state.len()).map(|i| format!("state{i}")).collect(),
            state: net.state.iter().map(|n| vec![0.0; *n]).collect(),
        })
    }

    /// Latent frames in a block.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Start a new stream.
    pub fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| s.fill(0.0));
    }

    /// Decode a block. One with fewer frames ends the stream.
    pub fn decode(&mut self, latents: &[f32]) -> Result<Vec<f32>> {
        let n = latents.len() / self.feat;
        ensure!(
            (1..=self.frames).contains(&n) && latents.len().is_multiple_of(self.feat),
            "{} values are not 1 to {} latent frames",
            latents.len(),
            self.frames
        );
        let mut x = latents.to_vec();
        x.resize(self.frames * self.feat, 0.0);
        let mut inputs: Vec<(&str, &[f32])> = vec![("x", &x)];
        for (name, state) in self.names.iter().zip(&self.state) {
            inputs.push((name, state));
        }
        let mut out = run(&mut self.graph, &inputs, 1 + self.names.len())?;
        self.state = out.split_off(1);
        let mut audio = out.swap_remove(0);
        audio.truncate(n * self.hop);
        Ok(audio)
    }
}

struct Net<'a, 'b> {
    b: Builder<'a, 'b>,
    w: &'a Weights<'b>,
    /// Values in each state input.
    state: Vec<usize>,
    /// The next block's state.
    next: Vec<NodeId>,
}

impl Net<'_, '_> {
    /// `x`, `[T, C]`, after the last `n` rows of the block before.
    fn extended(&mut self, x: NodeId, n: usize) -> NodeId {
        let dims = self.b.dims(x);
        let past = self
            .b
            .input(&format!("state{}", self.state.len()), &[n, dims[1]]);
        self.state.push(n * dims[1]);
        let all = self.b.g.concat_(vec![past, x], 0);
        let keep = self.b.g.narrow_(all, 0, dims[0], n);
        let keep = self.b.own(keep);
        self.next.push(keep);
        all
    }

    /// Times `rows`, one row for each output, plus a bias.
    fn product(&mut self, x: NodeId, name: &str, rows: &[f32], bias: Vec<f32>) -> NodeId {
        let (n, c) = (bias.len(), self.b.dims(x)[1]);
        let w = self
            .b
            .values(&format!("{name}.w"), transpose(rows, n, c), &[c, n]);
        let bias = self.b.values(&format!("{name}.b"), bias, &[n]);
        let y = self.b.g.mm(x, w);
        self.b.g.add(y, bias)
    }

    /// A convolution with one kernel for each channel.
    fn per_channel(&mut self, x: NodeId, w: &str, b: &str, dilation: usize) -> Result<NodeId> {
        let dims = self.b.dims(x);
        let (t, c) = (dims[0], dims[1]);
        let kernel = transpose(&self.w.f32(w, &[c, TAPS, 1])?, c, TAPS);
        let x = self.extended(x, (TAPS - 1) * dilation);
        let mut y = self.b.tensor(b, &[c], &[c])?;
        for (i, tap) in kernel.chunks_exact(c).enumerate() {
            let tap = self.b.values(&format!("{w}.{i}"), tap.to_vec(), &[c]);
            let part = self.b.g.narrow_(x, 0, i * dilation, t);
            let part = self.b.g.mul(part, tap);
            y = self.b.g.add(part, y);
        }
        Ok(y)
    }

    /// A convolution over one step.
    fn pointwise(&mut self, x: NodeId, w: &str, b: &str, out: usize) -> Result<NodeId> {
        let c = self.b.dims(x)[1];
        let rows = self.w.f32(w, &[out, 1, c])?;
        let bias = self.w.f32(b, &[out])?;
        Ok(self.product(x, w, &rows, bias))
    }

    /// `stride` steps from each. The kernel is twice as long, so each output comes from a step
    /// and the one before it.
    fn upsample(&mut self, x: NodeId, block: &str, out: usize, stride: usize) -> Result<NodeId> {
        let dims = self.b.dims(x);
        let (t, c) = (dims[0], dims[1]);
        let w = self
            .w
            .f32(&format!("{block}.up_w"), &[out, 2 * stride, c])?;
        let bias = self.w.f32(&format!("{block}.up_b"), &[out])?;
        let all = self.extended(x, 1);
        let (before, now) = (
            self.b.g.narrow_(all, 0, 0, t),
            self.b.g.narrow_(all, 0, 1, t),
        );
        let x = self.b.g.concat_(vec![now, before], 1);
        // `[out, 2 * stride, c]` to `[stride * out, 2 * c]`.
        let mut rows = Vec::with_capacity(w.len());
        for j in 0..stride {
            for o in 0..out {
                for j in [j, j + stride] {
                    let at = (o * 2 * stride + j) * c;
                    rows.extend_from_slice(&w[at..at + c]);
                }
            }
        }
        let y = self.product(x, &format!("{block}.up"), &rows, bias.repeat(stride));
        Ok(self.b.reshape(y, &[t * stride, out]))
    }

    /// `x + sin²(a x) / a`.
    fn snake(&mut self, x: NodeId, name: &str) -> Result<NodeId> {
        let c = self.b.dims(x)[1];
        let a = self.w.f32(name, &[1, 1, c])?;
        let over = a.iter().map(|a| 1.0 / (a + 1e-9)).collect();
        let a = self.b.values(name, a, &[c]);
        let over = self.b.values(&format!("{name}.over"), over, &[c]);
        let s = self.b.g.mul(x, a);
        let s = self.b.activation(s, Activation::Sin);
        let s = self.b.g.mul(s, s);
        let s = self.b.g.mul(s, over);
        Ok(self.b.g.add(x, s))
    }

    fn decoder(&mut self, cfg: &Config, frames: usize) -> Result<NodeId> {
        let x = self.b.input("x", &[frames, cfg.feat]);
        let x = self.per_channel(x, "in0.w", "in0.b", 1)?;
        let mut c = self.w.shape("in1.w")?.first().copied().unwrap_or(0);
        let mut x = self.pointwise(x, "in1.w", "in1.b", c)?;
        for (i, stride) in cfg.vocoder_rates.iter().enumerate() {
            let block = format!("b{i}");
            let scale = self
                .b
                .tensor(&format!("{block}.sr_scale"), &[1, 1, c], &[c])?;
            let shift = self
                .b
                .tensor(&format!("{block}.sr_bias"), &[1, 1, c], &[c])?;
            x = self.b.g.mul(x, scale);
            x = self.b.g.add(x, shift);
            x = self.snake(x, &format!("{block}.up_a"))?;
            c = self
                .w
                .shape(&format!("{block}.up_b"))?
                .first()
                .copied()
                .unwrap_or(0);
            x = self.upsample(x, &block, c, *stride)?;
            for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
                let r = format!("{block}.r{j}");
                let y = self.snake(x, &format!("{r}.a0"))?;
                let y = self.per_channel(y, &format!("{r}.w1"), &format!("{r}.b1"), dilation)?;
                let y = self.snake(y, &format!("{r}.a2"))?;
                let y = self.pointwise(y, &format!("{r}.w3"), &format!("{r}.b3"), c)?;
                x = self.b.g.add(x, y);
            }
        }
        let x = self.snake(x, "out.a")?;
        let t = self.b.dims(x)[0];
        let x = self.extended(x, TAPS - 1);
        let taps = (0..TAPS).map(|i| self.b.g.narrow_(x, 0, i, t)).collect();
        let x = self.b.g.concat_(taps, 1);
        let rows = self.w.f32("out.w", &[1, TAPS, c])?;
        let bias = self.w.f32("out.b", &[1])?;
        let x = self.product(x, "out", &rows, bias);
        Ok(self.b.g.tanh(x))
    }
}
