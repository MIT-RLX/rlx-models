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

//! SpectroStream: 48 kHz stereo ↔ 25 Hz frames of 64-level RVQ codes
//! (`stft_spectrostream_40ms_generic_48khz_stereo`), as `magenta_rt.mlx`
//! runs it in layer mode (a whole clip at once).
//!
//! ```text
//! wave [N, 2] → STFT (960 / hop 480, periodic Hann, frames padded on the right)
//!   → [T, 480, 4]  (L re, L im, R re, R im; Nyquist bin dropped)
//! encoder: per stereo channel (shared weights): 7×7 conv, 6 residual units
//!   → concat [T/2, 5, 512] → unit ↓2 in time → bottleneck → flatten [F, 1280]
//!   → 1×1 residual head → embeddings [F, 256]            F = T/4 (25 Hz)
//! RVQ: 64 levels of 1024 × 256 codebooks (nearest, residual)
//! decoder: [F, 256] → 1×1 residual → [F, 5, 512] → units ↑2 in time → split
//!   per channel, 6 transposed units → 7×7 conv → [T, 480, 4] → drop 4 frames
//! iSTFT: Griffin–Lim window, overlap-add, first 480·T samples kept
//! ```
//!
//! Every convolution is pre-activated (ELU), time-semicausal (left pad
//! `max(k − s, 0)`, the rest on the right), frequency-centered; residual
//! shortcuts are average pooling / nearest upsampling plus a 1×1 conv when
//! the width changes. Transposed convolutions run uncropped, then drop
//! `k − s` frames on the right (causal) and center in frequency (`same`).

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{PadMode, ReduceOp};
use rlx_lfm3_audio::graph::{self, Gb, WeightStorage};
use rlx_runtime::{CompiledGraph, Device};
use std::path::{Path, PathBuf};

pub const SAMPLE_RATE: usize = 48_000;
/// Samples per codec frame (40 ms).
pub const FRAME_SAMPLES: usize = 1920;
const FFT: usize = 960;
const HOP: usize = 480;
const BINS: usize = 480;
/// STFT frames per codec frame.
const STFT_PER_FRAME: usize = 4;
pub const LEVELS: usize = 64;
pub const CODEBOOK: usize = 1024;
pub const DIM: usize = 256;
/// Decoder lookahead, in STFT frames.
const LOOKAHEAD: usize = 4;

/// The SpectroStream codec: encoder and decoder graphs per frame count, the
/// RVQ codebooks on the host.
pub struct SpectroStream {
    dir: PathBuf,
    device: Device,
    /// `[LEVELS, CODEBOOK, DIM]`.
    codebooks: Vec<f32>,
    encoders: Vec<(usize, CompiledGraph)>,
    decoders: Vec<(usize, CompiledGraph)>,
}

impl SpectroStream {
    /// `dir` holds `encoder.safetensors` and `decoder.safetensors`
    /// (`resources/spectrostream` of the release).
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        let mut w = loader(&dir.join("decoder.safetensors"))?;
        let (codebooks, shape) = w.take("params/quantizer/embedding")?;
        if shape != [LEVELS, CODEBOOK, DIM] {
            bail!("spectrostream: quantizer embedding is {shape:?}");
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            device,
            codebooks,
            encoders: Vec::new(),
            decoders: Vec::new(),
        })
    }

    /// STFT of a stereo clip (`[N, 2]` interleaved, `N` a multiple of
    /// [`FRAME_SAMPLES`]): `[T, 480, 4]`.
    pub fn stft(wave: &[f32]) -> Vec<f32> {
        let n = wave.len() / 2;
        let frames = n.div_ceil(HOP);
        let win = hann(FFT);
        let (cos, sin) = twiddles();
        let mut out = vec![0f32; frames * BINS * 4];
        let mut buf = vec![0f64; FFT];
        for t in 0..frames {
            for ch in 0..2 {
                for (j, b) in buf.iter_mut().enumerate() {
                    let i = t * HOP + j;
                    *b = if i < n {
                        wave[i * 2 + ch] as f64 * win[j]
                    } else {
                        0.0
                    };
                }
                for k in 0..BINS {
                    let (mut re, mut im) = (0f64, 0f64);
                    for (j, &b) in buf.iter().enumerate() {
                        let p = (k * j) % FFT;
                        re += b * cos[p];
                        im -= b * sin[p];
                    }
                    let o = (t * BINS + k) * 4 + ch * 2;
                    out[o] = re as f32;
                    out[o + 1] = im as f32;
                }
            }
        }
        out
    }

    /// Inverse STFT of `[T, 480, 4]`: `[480·T, 2]` interleaved.
    pub fn istft(spec: &[f32]) -> Vec<f32> {
        let frames = spec.len() / (BINS * 4);
        let win = inverse_window();
        let (cos, sin) = twiddles();
        let total = (frames - 1) * HOP + FFT;
        let mut ola = vec![0f64; total * 2];
        let mut frame = vec![0f64; FFT];
        for t in 0..frames {
            for ch in 0..2 {
                // irfft of bins 0..480 (bin 480, Nyquist, is zero), 1/N scale.
                for (j, f) in frame.iter_mut().enumerate() {
                    let mut acc = 0f64;
                    for k in 0..BINS {
                        let o = (t * BINS + k) * 4 + ch * 2;
                        let (re, im) = (spec[o] as f64, spec[o + 1] as f64);
                        let p = (k * j) % FFT;
                        let term = re * cos[p] - im * sin[p];
                        acc += if k == 0 { re } else { 2.0 * term };
                    }
                    *f = acc / FFT as f64;
                }
                for (j, &f) in frame.iter().enumerate() {
                    ola[(t * HOP + j) * 2 + ch] += f * win[j];
                }
            }
        }
        ola[..frames * HOP * 2].iter().map(|&x| x as f32).collect()
    }

    /// Embeddings `[F, 256]` of a stereo clip (`N` = `F` · 1920 samples).
    pub fn embed(&mut self, wave: &[f32]) -> Result<Vec<f32>> {
        let n = wave.len() / 2;
        if !wave.len().is_multiple_of(2) || n == 0 || !n.is_multiple_of(FRAME_SAMPLES) {
            bail!("spectrostream: clip of {n} samples is not whole 40 ms stereo frames");
        }
        let frames = n / FRAME_SAMPLES;
        let spec = Self::stft(wave);
        let gi = self.ensure(true, frames)?;
        // [T, 480, 4] → NCHW [2, 2, T, 480]: one batch row per stereo channel.
        let t = frames * STFT_PER_FRAME;
        let mut x = vec![0f32; 2 * 2 * t * BINS];
        for ti in 0..t {
            for f in 0..BINS {
                for c in 0..4 {
                    let (g, ri) = (c / 2, c % 2);
                    x[((g * 2 + ri) * t + ti) * BINS + f] = spec[(ti * BINS + f) * 4 + c];
                }
            }
        }
        let out = self.encoders[gi].1.run(&[("spec", &x)]);
        out.into_iter()
            .next()
            .ok_or_else(|| anyhow!("spectrostream: encoder produced nothing"))
    }

    /// RVQ codes `[F, levels]` of embeddings `[F, 256]`.
    pub fn quantize(&self, emb: &[f32], levels: usize) -> Vec<u32> {
        let frames = emb.len() / DIM;
        let mut codes = Vec::with_capacity(frames * levels);
        for row in emb.chunks(DIM) {
            let mut r: Vec<f32> = row.to_vec();
            for l in 0..levels {
                let book = &self.codebooks[l * CODEBOOK * DIM..][..CODEBOOK * DIM];
                let mut best = (f32::INFINITY, 0usize);
                for (i, e) in book.chunks(DIM).enumerate() {
                    let d: f32 = r.iter().zip(e).map(|(a, b)| (a - b) * (a - b)).sum();
                    if d < best.0 {
                        best = (d, i);
                    }
                }
                let e = &book[best.1 * DIM..][..DIM];
                r.iter_mut().zip(e).for_each(|(a, b)| *a -= b);
                codes.push(best.1 as u32);
            }
        }
        codes
    }

    /// Embeddings of codes `[F, levels]`: the sum of each level's codebook row.
    pub fn dequantize(&self, codes: &[u32], levels: usize) -> Vec<f32> {
        let frames = codes.len() / levels;
        let mut out = vec![0f32; frames * DIM];
        for (f, row) in codes.chunks(levels).enumerate() {
            for (l, &c) in row.iter().enumerate() {
                let e = &self.codebooks[(l * CODEBOOK + c as usize) * DIM..][..DIM];
                out[f * DIM..(f + 1) * DIM]
                    .iter_mut()
                    .zip(e)
                    .for_each(|(a, b)| *a += b);
            }
        }
        out
    }

    /// Decoder spectrum `[4·F − 4, 480, 4]` of embeddings `[F, 256]`.
    pub fn decode_spectrum(&mut self, emb: &[f32]) -> Result<Vec<f32>> {
        let frames = emb.len() / DIM;
        let gi = self.ensure(false, frames)?;
        let out = self.decoders[gi].1.run(&[("emb", emb)]);
        let y = out
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("spectrostream: decoder produced nothing"))?;
        // NCHW [2, 2, T, 480] → [T, 480, 4], minus the lookahead frames.
        let t = frames * STFT_PER_FRAME;
        let keep = t - LOOKAHEAD;
        let mut spec = vec![0f32; keep * BINS * 4];
        for ti in 0..keep {
            for f in 0..BINS {
                for c in 0..4 {
                    let (g, ri) = (c / 2, c % 2);
                    spec[(ti * BINS + f) * 4 + c] =
                        y[((g * 2 + ri) * t + ti + LOOKAHEAD) * BINS + f];
                }
            }
        }
        Ok(spec)
    }

    /// Stereo audio `[1920·F − 1920, 2]` of codes `[F, levels]`.
    pub fn decode(&mut self, codes: &[u32], levels: usize) -> Result<Vec<f32>> {
        let emb = self.dequantize(codes, levels);
        let spec = self.decode_spectrum(&emb)?;
        Ok(Self::istft(&spec))
    }

    fn ensure(&mut self, encoder: bool, frames: usize) -> Result<usize> {
        let list = if encoder {
            &self.encoders
        } else {
            &self.decoders
        };
        if let Some(i) = list.iter().position(|(f, _)| *f == frames) {
            return Ok(i);
        }
        let file = self.dir.join(if encoder {
            "encoder.safetensors"
        } else {
            "decoder.safetensors"
        });
        let mut w = loader(&file)?;
        let mut gb = Gb::new("spectrostream", &mut w, WeightStorage::F32)
            .dense_only(graph::dense_only(self.device));
        if encoder {
            build_encoder(&mut gb, frames)?;
        } else {
            build_decoder(&mut gb, frames)?;
        }
        let compiled = graph::compile(gb, self.device, &file)?;
        let list = if encoder {
            &mut self.encoders
        } else {
            &mut self.decoders
        };
        list.push((frames, compiled));
        Ok(list.len() - 1)
    }
}

fn loader(path: &Path) -> Result<Box<dyn rlx_core::weight_loader::WeightLoader>> {
    rlx_core::weight_loader::load_from_path(
        path.to_str()
            .ok_or_else(|| anyhow!("spectrostream: non-UTF-8 path"))?,
    )
    .with_context(|| format!("opening {}", path.display()))
}

fn hann(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
        .collect()
}

/// Griffin–Lim synthesis window: Hann / Σ overlapping Hann².
fn inverse_window() -> Vec<f64> {
    let w = hann(FFT);
    let mut denom = vec![0f64; HOP];
    for (i, x) in w.iter().enumerate() {
        denom[i % HOP] += x * x;
    }
    w.iter()
        .enumerate()
        .map(|(i, x)| {
            if denom[i % HOP] == 0.0 {
                0.0
            } else {
                x / denom[i % HOP]
            }
        })
        .collect()
}

fn twiddles() -> (Vec<f64>, Vec<f64>) {
    (0..FFT)
        .map(|p| {
            let a = std::f64::consts::TAU * p as f64 / FFT as f64;
            (a.cos(), a.sin())
        })
        .unzip()
}

// ── Graph pieces (NCHW: batch = stereo channel inside the per-channel part) ──

/// A conv layer of the checkpoint (`{key}/conv/kernel` `[kh, kw, in, out]`
/// and `bias`), time-semicausal, frequency padded `fpad`.
struct Conv {
    w: NodeId,
    b: NodeId,
    k: [usize; 2],
    out: usize,
}

fn conv_params(gb: &mut Gb, key: &str, transpose: bool) -> Result<Conv> {
    let (k, s) = gb.take(&format!("{key}/conv/kernel"))?;
    let (kh, kw, cin, cout) = (s[0], s[1], s[2], s[3]);
    // conv: OIHW; transpose: IOHW with the kernel flipped in both axes.
    let mut w = vec![0f32; k.len()];
    for y in 0..kh {
        for x in 0..kw {
            for i in 0..cin {
                for o in 0..cout {
                    let v = k[((y * kw + x) * cin + i) * cout + o];
                    let idx = if transpose {
                        ((i * cout + o) * kh + (kh - 1 - y)) * kw + (kw - 1 - x)
                    } else {
                        ((o * cin + i) * kh + y) * kw + x
                    };
                    w[idx] = v;
                }
            }
        }
    }
    let shape = if transpose {
        [cin, cout, kh, kw]
    } else {
        [cout, cin, kh, kw]
    };
    let w = gb.constant(&format!("{key}/w"), w, &shape);
    let (b, _) = gb.take(&format!("{key}/conv/bias"))?;
    let b = gb.constant(&format!("{key}/b"), b, &[1, cout, 1, 1]);
    Ok(Conv {
        w,
        b,
        k: [kh, kw],
        out: cout,
    })
}

fn elu(gb: &mut Gb, x: NodeId) -> NodeId {
    let pos = gb.g.relu(x);
    let nx = gb.g.neg(x);
    let r = gb.g.relu(nx);
    let neg = gb.g.neg(r);
    let e = gb.g.exp(neg);
    let one = gb.shared("ss.one", &[1], || vec![1.0]);
    let e = gb.g.sub(e, one);
    gb.g.add(pos, e)
}

/// Strided conv, time-semicausal, frequency padding `(fl, fr)`.
fn conv(gb: &mut Gb, x: NodeId, c: &Conv, s: [usize; 2], f: (usize, usize)) -> NodeId {
    let tl = c.k[0].saturating_sub(s[0]);
    let tr = c.k[0] - 1 - tl;
    let x = if tl + tr + f.0 + f.1 > 0 {
        gb.g.pad_(
            x,
            vec![[0, 0], [0, 0], [tl, tr], [f.0, f.1]],
            PadMode::Constant(0.0),
        )
    } else {
        x
    };
    let y = gb.g.conv2d(x, c.w, c.k, s, [0, 0], [1, 1], 1);
    gb.g.add(y, c.b)
}

/// Transposed conv: time-causal (crop `k − s` on the right), frequency `same`.
fn conv_t(gb: &mut Gb, x: NodeId, c: &Conv, s: [usize; 2]) -> NodeId {
    let y =
        gb.g.conv_transpose2d(x, c.w, c.k, s, [0, 0], [1, 1], [0, 0], 1);
    let shape = gb.g.shape(y).dims().to_vec();
    let (h, w) = (shape[2].unwrap_static(), shape[3].unwrap_static());
    let th = h - (c.k[0] - s[0]);
    let pad = c.k[1] + s[1] - 2;
    let pl = if s[1] > c.k[1] - 1 {
        c.k[1] - 1
    } else {
        pad.div_ceil(2)
    };
    let crop_l = c.k[1] - 1 - pl;
    let crop_r = c.k[1] - 1 - (pad - pl);
    let y = gb.g.narrow_(y, 2, 0, th);
    let y = gb.g.narrow_(y, 3, crop_l, w - crop_l - crop_r);
    gb.g.add(y, c.b)
}

/// Frequency padding sequence_layers derives for a conv: `k − s` centered.
fn fpad(k: usize, s: usize) -> (usize, usize) {
    let p = k.saturating_sub(s);
    (p / 2, p - p / 2)
}

fn avg_pool(gb: &mut Gb, x: NodeId, s: [usize; 2]) -> NodeId {
    if s == [1, 1] {
        return x;
    }
    gb.g.pool2d(x, ReduceOp::Mean, s, s, [0, 0])
}

/// Nearest upsampling by `r` (time, frequency).
fn upsample(gb: &mut Gb, x: NodeId, r: [usize; 2]) -> NodeId {
    if r == [1, 1] {
        return x;
    }
    let d: Vec<i64> =
        gb.g.shape(x)
            .dims()
            .iter()
            .map(|d| d.unwrap_static() as i64)
            .collect();
    let x6 = gb.g.reshape_(x, vec![d[0], d[1], d[2], 1, d[3], 1]);
    let t = gb.g.tile_(x6, vec![1, 1, 1, r[0], 1, r[1]]);
    gb.g.reshape_(t, vec![d[0], d[1], d[2] * r[0] as i64, d[3] * r[1] as i64])
}

/// Encoder residual unit: `elu → conv3×3 → elu → conv(stride)`, shortcut
/// `avgpool(stride) → [1×1 conv]`.
fn enc_unit(gb: &mut Gb, x: NodeId, key: &str, s: [usize; 2]) -> Result<NodeId> {
    let k = [3.max(2 * s[0]), 3.max(2 * s[1])];
    let c3 = conv_params(gb, &format!("{key}/conv2d_3x3"), false)?;
    let cr = conv_params(gb, &format!("{key}/conv2d_{}x{}_a", k[0], k[1]), false)?;
    let a = elu(gb, x);
    let a = conv(gb, a, &c3, [1, 1], fpad(3, 1));
    let a = elu(gb, a);
    let a = conv(gb, a, &cr, s, fpad(k[1], s[1]));
    let mut sc = avg_pool(gb, x, s);
    let cin = gb.g.shape(x).dims()[1].unwrap_static();
    if cin != cr.out {
        let c1 = conv_params(gb, &format!("{key}/shortcut_layer/conv1x1"), false)?;
        sc = conv(gb, sc, &c1, [1, 1], (0, 0));
    }
    Ok(gb.g.add(a, sc))
}

/// Decoder residual unit: `elu → convT(stride)` (or 3×3 at stride 1) `→ elu →
/// conv3×3`, shortcut `[1×1 conv] → upsample(stride)`.
fn dec_unit(gb: &mut Gb, x: NodeId, key: &str, s: [usize; 2]) -> Result<NodeId> {
    let a = elu(gb, x);
    let (a, out) = if s == [1, 1] {
        let c = conv_params(gb, &format!("{key}/conv2d_3x3_a"), false)?;
        (conv(gb, a, &c, [1, 1], fpad(3, 1)), c.out)
    } else {
        let k = [3.max(2 * s[0]), 3.max(2 * s[1])];
        let c = conv_params(
            gb,
            &format!("{key}/conv2dtranspose_{}x{}", k[0], k[1]),
            true,
        )?;
        (conv_t(gb, a, &c, s), c.out)
    };
    let c3 = conv_params(gb, &format!("{key}/conv2d_3x3"), false)?;
    let a = elu(gb, a);
    let a = conv(gb, a, &c3, [1, 1], fpad(3, 1));
    let mut sc = x;
    let cin = gb.g.shape(x).dims()[1].unwrap_static();
    if cin != out {
        let c1 = conv_params(gb, &format!("{key}/shortcut_layer/conv1x1"), false)?;
        sc = conv(gb, sc, &c1, [1, 1], (0, 0));
    }
    let sc = upsample(gb, sc, s);
    Ok(gb.g.add(a, sc))
}

/// `[rows, cin] @ W + b` for a 1×1 conv of the checkpoint.
fn dense(gb: &mut Gb, x: NodeId, key: &str) -> Result<NodeId> {
    let (k, s) = gb.take(&format!("{key}/conv/kernel"))?;
    let (cin, cout) = (s[2], s[3]);
    let w = gb.constant(&format!("{key}/w"), k, &[cin, cout]);
    let (b, _) = gb.take(&format!("{key}/conv/bias"))?;
    let b = gb.constant(&format!("{key}/b"), b, &[1, cout]);
    let y = gb.g.mm(x, w);
    Ok(gb.g.add(y, b))
}

/// Strides per level (time, frequency), as `ratios` of the config.
const RATIOS: [[usize; 2]; 7] = [[1, 2], [1, 2], [1, 3], [1, 2], [1, 2], [2, 2], [2, 1]];

fn build_encoder(gb: &mut Gb, frames: usize) -> Result<()> {
    let t = frames * STFT_PER_FRAME;
    let p = "params/encoder";
    let x = gb.input("spec", &[2, 2, t, BINS]);
    let c0 = conv_params(gb, &format!("{p}/base_conv_first"), false)?;
    let mut h = conv(gb, x, &c0, [1, 1], fpad(7, 1));
    for (i, s) in RATIOS.iter().enumerate().take(6) {
        h = enc_unit(gb, h, &format!("{p}/encoder_{i}"), *s)?;
    }
    // [2, 256, T/2, 5] → concat channels per position: [1, 512, T/2, 5].
    let l = gb.g.narrow_(h, 0, 0, 1);
    let r = gb.g.narrow_(h, 0, 1, 1);
    let h = gb.g.concat_(vec![l, r], 1);
    let h = enc_unit(gb, h, &format!("{p}/encoder_6"), RATIOS[6])?;
    let h = enc_unit(gb, h, &format!("{p}/bottleneck"), [1, 1])?;
    // Flatten [1, 256, F, 5] → [F, 5·256] (frequency-major).
    let h = gb.g.transpose_(h, vec![0, 2, 3, 1]);
    let h = gb.g.reshape_(h, vec![frames as i64, 1280]);
    let main = dense(gb, h, &format!("{p}/output_convs/conv1x1_last"))?;
    let s = elu(gb, h);
    let s = dense(
        gb,
        s,
        &format!("{p}/output_convs/shortcut_layer/conv1x1_b1"),
    )?;
    let s = elu(gb, s);
    let s = dense(
        gb,
        s,
        &format!("{p}/output_convs/shortcut_layer/conv1x1_b2"),
    )?;
    let out = gb.g.add(main, s);
    gb.g.set_outputs(vec![out]);
    Ok(())
}

fn build_decoder(gb: &mut Gb, frames: usize) -> Result<()> {
    let p = "params/decoder";
    let x = gb.input("emb", &[frames, DIM]);
    let main = dense(gb, x, &format!("{p}/input_layer/conv1x1_first"))?;
    let s = dense(gb, x, &format!("{p}/input_layer/shortcut_layer/conv1x1_b1"))?;
    let s = elu(gb, s);
    let s = dense(gb, s, &format!("{p}/input_layer/shortcut_layer/conv1x1_b2"))?;
    let h = gb.g.add(main, s);
    // [F, 2560] → [F, 5, 512] → NCHW [1, 512, F, 5].
    let h = gb.g.reshape_(h, vec![1, frames as i64, 5, 512]);
    let h = gb.g.transpose_(h, vec![0, 3, 1, 2]);
    let h = dec_unit(gb, h, &format!("{p}/input_layers_residual_unit"), [1, 1])?;
    let h = dec_unit(gb, h, &format!("{p}/decoder_0"), RATIOS[6])?;
    // Split the 1024 channels per stereo channel: [2, 512, T/2, 5].
    let l = gb.g.narrow_(h, 1, 0, 512);
    let r = gb.g.narrow_(h, 1, 512, 512);
    let mut h = gb.g.concat_(vec![l, r], 0);
    for i in 1..=6 {
        h = dec_unit(gb, h, &format!("{p}/decoder_{i}"), RATIOS[6 - i])?;
    }
    let c = conv_params(gb, &format!("{p}/output_layer/base_conv_last"), false)?;
    let a = elu(gb, h);
    let out = conv(gb, a, &c, [1, 1], fpad(7, 1));
    gb.g.set_outputs(vec![out]);
    Ok(())
}
