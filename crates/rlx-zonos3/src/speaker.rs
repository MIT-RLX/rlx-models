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

//! The speaker encoder: a clip to an embedding of the voice in it.
//!
//! It is only needed for clips, so it is built for one clip's length and not kept.

use std::f32::consts::PI;

use anyhow::{Context, Result, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_runtime::Device;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::config::{SpeakerBlock, SpeakerConfig};
use crate::dsp::resample;
use crate::graph::{Builder, run};
use crate::weights::Weights;

const LN_EPS: f32 = 1e-6;
const HEADS: usize = 4;
/// Taps of the convolution that gives a transformer the order of its rows.
const POSITION_TAPS: usize = 113;
/// Sample rates a clip may have.
const RATES: std::ops::RangeInclusive<u32> = 1_000..=768_000;

/// The embedding of a clip.
pub fn embed(
    cfg: &SpeakerConfig,
    w: &Weights,
    channels: &[&[f32]],
    sample_rate: u32,
    device: Device,
) -> Result<Vec<f32>> {
    let features = features(cfg, channels, sample_rate)?;
    let frames = features.len() / cfg.num_mel_bins;
    let mut graph = build(cfg, w, frames)?.compile(device)?;
    let out = run(&mut graph, &[("x", &features)], 1)?.remove(0);
    if out.iter().any(|x| !x.is_finite()) {
        bail!("the speaker encoder gave a value that is not finite");
    }
    Ok(out)
}

/// The log-mel spectrogram `[bins, frames]` of a clip, each bin without its mean.
fn features(cfg: &SpeakerConfig, channels: &[&[f32]], sample_rate: u32) -> Result<Vec<f32>> {
    if !RATES.contains(&sample_rate) {
        bail!("a clip at {sample_rate} Hz");
    }
    let first = channels.first().context("a clip without channels")?;
    if channels.iter().any(|c| c.len() != first.len()) {
        bail!("the clip's channels differ in length");
    }
    if channels.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        bail!("the clip has a sample that is not finite");
    }
    // No more than is used; the resampler looks a little further.
    let most = ((cfg.max_seconds + 1.0) * sample_rate as f32) as usize;
    let mono: Vec<f32> = (0..first.len().min(most))
        .map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / channels.len() as f32)
        .collect();
    let mut wav = resample(&mono, sample_rate as usize, cfg.sample_rate);
    wav.truncate((cfg.max_seconds * cfg.sample_rate as f32) as usize);
    for x in &mut wav {
        *x *= cfg.waveform_scale;
    }
    let mut out = fbank(cfg, &wav)?;
    let bins = cfg.num_mel_bins;
    let frames = out.len() / bins;
    let rows = out.clone();
    for (bin, row) in out.chunks_exact_mut(frames).enumerate() {
        let of = |t: usize| rows[t * bins + bin];
        let mean = (0..frames).map(|t| f64::from(of(t))).sum::<f64>() / frames as f64;
        for (t, x) in row.iter_mut().enumerate() {
            *x = of(t) - mean as f32;
        }
    }
    Ok(out)
}

/// Kaldi's log-mel filter banks `[frames, bins]`, without dither and with a Hamming window.
fn fbank(cfg: &SpeakerConfig, wav: &[f32]) -> Result<Vec<f32>> {
    let rate = cfg.sample_rate as f32;
    let shift = (rate * cfg.frame_shift_ms * 0.001) as usize;
    let size = (rate * cfg.frame_length_ms * 0.001) as usize;
    if size < 2 || shift == 0 {
        bail!("frames of {size} samples every {shift}");
    }
    if wav.len() < size {
        bail!(
            "the clip is too short: {} samples at {rate} Hz, at least {size}",
            wav.len()
        );
    }
    let padded = size.next_power_of_two();
    let window: Vec<f32> = (0..size)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f32 / (size - 1) as f32).cos())
        .collect();

    let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
    let (low, high) = (mel(20.0), mel(rate / 2.0));
    let delta = (high - low) / (cfg.num_mel_bins + 1) as f32;
    let banks: Vec<Vec<f32>> = (0..cfg.num_mel_bins)
        .map(|bin| {
            let left = low + bin as f32 * delta;
            let center = low + (bin as f32 + 1.0) * delta;
            let right = low + (bin as f32 + 2.0) * delta;
            (0..padded / 2)
                .map(|i| {
                    let m = mel(rate / padded as f32 * i as f32);
                    let (up, down) = ((m - left) / (center - left), (right - m) / (right - center));
                    up.min(down).max(0.0)
                })
                .collect()
        })
        .collect();

    let fft = FftPlanner::new().plan_fft_forward(padded);
    let mut out = Vec::new();
    for frame in wav.windows(size).step_by(shift) {
        let mean = (frame.iter().map(|&x| f64::from(x)).sum::<f64>() / size as f64) as f32;
        let mut last = frame[0] - mean;
        let mut spectrum = vec![Complex::default(); padded];
        for ((s, x), w) in spectrum.iter_mut().zip(frame).zip(&window) {
            let x = x - mean;
            s.re = (x - 0.97 * last) * w;
            last = x;
        }
        fft.process(&mut spectrum);
        out.extend(banks.iter().map(|bank| {
            let power = spectrum.iter().map(Complex::norm_sqr);
            let sum: f32 = power.zip(bank).map(|(p, b)| p * b).sum();
            sum.max(f32::EPSILON).ln()
        }));
    }
    Ok(out)
}

/// The network for a clip of `frames`.
fn build<'w, 'a>(
    cfg: &SpeakerConfig,
    w: &'w Weights<'a>,
    frames: usize,
) -> Result<Builder<'w, 'a>> {
    let mut b = Builder::new("zonos3_speaker", w);
    let x = b.input("x", &[1, 1, cfg.num_mel_bins, frames]);
    let x = conv(&mut b, x, "spk.fe.head.conv", cfg.in_channels, 3)?;
    let mut x = norm(&mut b, x, "spk.fe.head.bn")?;
    let mut stages = Vec::new();
    for (s, blocks) in cfg.stages.iter().enumerate() {
        for (i, spec) in blocks.iter().enumerate() {
            let name = format!("spk.fe.b{}.{i}", s + 1);
            x = block(&mut b, x, &name, spec, cfg)?;
        }
        stages.push(flat(&mut b, x));
    }

    // The stages' outputs, in shares learned for each feature.
    let (n, d) = (stages.len(), cfg.in_channels * cfg.feat_dim);
    let shares = w.f32("spk.fe.dense_w", &[n, d])?;
    let mut sum = None;
    for (&x, share) in stages.iter().zip(shares.chunks_exact(d)) {
        let share = b.constant(share, &[d]);
        let part = b.g.mul(x, share);
        sum = Some(match sum {
            Some(s) => b.g.add(s, part),
            None => part,
        });
    }
    let x = sum.context("a speaker encoder without stages")?;

    // Mean and deviation over time, weighted by attention.
    let a = b.affine(x, "spk.pool.l1", cfg.bottleneck_dim)?;
    let a = b.g.tanh(a);
    let a = b.affine(a, "spk.pool.l2", d)?;
    let a = b.g.transpose_(a, vec![1, 0]);
    let a = b.g.sm(a, -1);
    let x = b.g.transpose_(x, vec![1, 0]);
    let weighted = b.g.mul(a, x);
    let mean = b.g.sum(weighted, vec![1], false);
    let square = b.g.mul(weighted, x);
    let square = b.g.sum(square, vec![1], false);
    let mean_square = b.g.mul(mean, mean);
    let var = b.g.sub(square, mean_square);
    // At least 1e-7.
    let floor = b.scalar(1e-7);
    let above = b.g.sub(var, floor);
    let above = b.g.relu(above);
    let var = b.g.add(above, floor);
    let deviation = b.g.sqrt(var);
    let x = b.g.concat_(vec![mean, deviation], 0);
    let scale = b.param("spk.bn.scale", &[2 * d])?;
    let shift = b.param("spk.bn.shift", &[2 * d])?;
    let x = b.g.mul(x, scale);
    let x = b.g.add(x, shift);
    let x = b.reshape(x, &[1, 2 * d]);
    let x = b.linear(x, "spk.linear.weight", cfg.embed_dim)?;
    b.g.set_outputs(vec![x]);
    Ok(b)
}

/// `[1, C, F, T]` as rows `[T, F·C]`.
fn flat(b: &mut Builder, x: NodeId) -> NodeId {
    let d = b.dims(x);
    let x = b.g.transpose_(x, vec![0, 3, 2, 1]);
    b.reshape(x, &[d[3], d[2] * d[1]])
}

/// A convolution with a bias over a square kernel, keeping the size.
fn conv(b: &mut Builder, x: NodeId, name: &str, out: usize, kernel: usize) -> Result<NodeId> {
    let c = b.dims(x)[1];
    let w = b.param(&format!("{name}.weight"), &[out, c, kernel, kernel])?;
    let (k, pad) = ([kernel, kernel], [kernel / 2, kernel / 2]);
    let y = b.g.conv2d(x, w, k, [1, 1], pad, [1, 1], 1);
    let bias = b.values(&format!("{name}.bias"), &[out])?;
    let bias = b.constant(&bias, &[1, out, 1, 1]);
    Ok(b.g.add(y, bias))
}

/// A batch norm folded into a scale and a shift for each channel.
fn norm(b: &mut Builder, x: NodeId, name: &str) -> Result<NodeId> {
    let c = b.dims(x)[1];
    let scale = b.values(&format!("{name}.scale"), &[c])?;
    let scale = b.constant(&scale, &[1, c, 1, 1]);
    let shift = b.values(&format!("{name}.shift"), &[c])?;
    let shift = b.constant(&shift, &[1, c, 1, 1]);
    let y = b.g.mul(x, scale);
    Ok(b.g.add(y, shift))
}

/// Two grouped convolutions with a residual connection.
fn res_block(
    b: &mut Builder,
    x: NodeId,
    name: &str,
    out: usize,
    stride: [usize; 2],
) -> Result<NodeId> {
    let c = b.dims(x)[1];
    let mut y = x;
    for (i, stride) in [(1, stride), (2, [1, 1])] {
        // Each group's input channels are separate tensors.
        let inputs = b.dims(y)[1] / c;
        let parts = (0..inputs)
            .map(|j| b.values(&format!("{name}.conv{i}.w{j}"), &[out, 1, 3, 3]))
            .collect::<Result<Vec<_>>>()?;
        let mut w = Vec::with_capacity(out * inputs * 9);
        for o in 0..out {
            for part in &parts {
                w.extend_from_slice(&part[9 * o..9 * (o + 1)]);
            }
        }
        let w = b.constant(&w, &[out, inputs, 3, 3]);
        y = b.g.conv2d(y, w, [3, 3], stride, [1, 1], [1, 1], c);
        y = conv(b, y, &format!("{name}.pw{i}"), out, 1)?;
        y = norm(b, y, &format!("{name}.bn{i}"))?;
        y = b.g.relu(y);
    }
    if stride == [1, 1] && c == out {
        return Ok(b.g.add(y, x));
    }
    let w = b.param(&format!("{name}.sc.weight"), &[out, c, 1, 1])?;
    let short = b.g.conv2d(x, w, [1, 1], stride, [0, 0], [1, 1], 1);
    let short = norm(b, short, &format!("{name}.sc.bn"))?;
    Ok(b.g.add(y, short))
}

/// Convolutions over time and frequency, then a transformer over time, around a residual.
fn block(
    b: &mut Builder,
    x: NodeId,
    name: &str,
    spec: &SpeakerBlock,
    cfg: &SpeakerConfig,
) -> Result<NodeId> {
    let (d, h) = (b.dims(x), cfg.hidden_dim);
    let frames = d[3];
    let mut y = x;
    for i in 0..spec.convs {
        let stride = match i {
            0 => [spec.stride_f, spec.stride_t],
            _ => [1, 1],
        };
        let out = spec.channels * spec.expansion;
        y = res_block(b, y, &format!("{name}.cnn.{i}"), out, stride)?;
    }
    if spec.expansion > 1 {
        y = conv(b, y, &format!("{name}.reduce"), d[1] * spec.stride_f, 1)?;
        y = norm(b, y, &format!("{name}.reduce.bn"))?;
    }
    let (channels, bins) = (b.dims(y)[1], b.dims(y)[2]);
    let inner = flat(b, y);
    let (t, width) = (b.dims(inner)[0], channels * bins);

    let y = b.affine(inner, &format!("{name}.rproj"), h)?;
    let y = b.layer_norm(y, &format!("{name}.rproj.ln"), LN_EPS)?;
    let place = position(b, y, &format!("{name}.pos"))?;
    let y = b.g.add(y, place);
    let y = transformer(b, y, name, cfg)?;
    let y = b.affine(y, &format!("{name}.eproj"), width)?;
    let y = b.g.add(y, inner);

    // Back to the input's rate, each row repeated.
    let y = b.reshape(y, &[t, 1, width]);
    let y = b.expand(y, &[t, spec.stride_t, width]);
    let y = b.reshape(y, &[t * spec.stride_t, width]);
    let y = b.g.narrow_(y, 0, 0, frames);
    let x = flat(b, x);
    let y = b.g.add(y, x);
    let y = b.reshape(y, &[1, frames, bins, channels]);
    Ok(b.g.transpose_(y, vec![0, 3, 2, 1]))
}

fn position(b: &mut Builder, x: NodeId, name: &str) -> Result<NodeId> {
    let (t, h) = (b.dims(x)[0], b.dims(x)[1]);
    let y = b.g.transpose_(x, vec![1, 0]);
    let y = b.reshape(y, &[1, h, 1, t]);
    let w = b.values(&format!("{name}.dw.weight"), &[h, POSITION_TAPS])?;
    let w = b.constant(&w, &[h, 1, 1, POSITION_TAPS]);
    let (k, pad) = ([1, POSITION_TAPS], [0, POSITION_TAPS / 2]);
    let y = b.g.conv2d(y, w, k, [1, 1], pad, [1, 1], h);
    let y = b.reshape(y, &[h, t]);
    let y = b.g.transpose_(y, vec![1, 0]);
    let bias = b.param(&format!("{name}.dw.bias"), &[h])?;
    let y = b.g.add(y, bias);
    let scale = b.param(&format!("{name}.bn.scale"), &[h])?;
    let shift = b.param(&format!("{name}.bn.shift"), &[h])?;
    let y = b.g.mul(y, scale);
    let y = b.g.add(y, shift);
    let y = b.g.gelu(y);
    b.affine(y, &format!("{name}.pw"), h)
}

/// A post-norm transformer layer over `[rows, width]`.
fn transformer(b: &mut Builder, x: NodeId, name: &str, cfg: &SpeakerConfig) -> Result<NodeId> {
    let (t, h, n) = (b.dims(x)[0], cfg.hidden_dim, cfg.num_experts);
    let q = b.affine(x, &format!("{name}.attn.q"), h)?;
    let k = b.affine(x, &format!("{name}.attn.k"), h)?;
    let v = b.affine(x, &format!("{name}.attn.v"), h)?;
    let y = b.attention_all(q, k, v, HEADS);
    let y = b.affine(y, &format!("{name}.attn.o"), h)?;
    let x = b.g.add(x, y);
    let x = b.layer_norm(x, &format!("{name}.ln1"), LN_EPS)?;

    // Every expert answers; the gate weighs the answers.
    let gate = b.linear(x, &format!("{name}.moe.gate.weight"), n)?;
    let gate = b.g.sm(gate, -1);
    let gate = b.reshape(gate, &[t, n, 1]);
    let y = b.linear(x, &format!("{name}.moe.experts.weight"), h * n)?;
    let y = b.g.gelu_approx(y);
    let y = b.reshape(y, &[t, n, h]);
    let y = b.g.mul(y, gate);
    let y = b.g.sum(y, vec![1], false);
    let y = b.g.gelu_approx(y);
    let y = b.affine(y, &format!("{name}.ffn_out"), h)?;
    let x = b.g.add(x, y);
    b.layer_norm(x, &format!("{name}.ln2"), LN_EPS)
}
