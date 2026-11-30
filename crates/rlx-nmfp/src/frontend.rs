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

//! The mel-spectrogram NMFP is trained on, as graph ops.
//!
//! The reference (`nmfp/audio_processing/melspectrogram.py`) computes it with
//! essentia per segment:
//!
//! 1. `FrameGenerator(startFromZero=False)`: frame `k` covers samples
//!    `k·hop − n_fft/2 ..` (zeros outside the segment), `ceil(len/hop) + 1` frames.
//! 2. `Windowing(type="hann", normalized=False)`: the periodic Hann window.
//! 3. `Spectrum`: magnitude of the real FFT.
//! 4. `MelBands(warpingFormula="slaneyMel", weighting="linear",
//!    normalize="unit_tri", type="magnitude")`: triangles evenly spaced on the
//!    Slaney mel scale, linear in Hz, each scaled to unit area
//!    (`2 / (f_hi − f_lo)`), applied to the magnitude. Built in f32 the way
//!    essentia builds it ([`mel_filterbank`]).
//! 5. `max(mel, 1e-5)`, `20·log10(mel / max over the segment)`, clipped at
//!    `−dynamic_range`, then `1 + dB / (dynamic_range / 2)`.
//!
//! In the graph, framing is a pad and a reshape: with `n_fft = r·hop` the
//! padded segment is `[rows, hop]`, and frame `k` is rows `k .. k + r`, so the
//! frames are `r` shifted row windows concatenated. The FFT is an exact DFT
//! matmul (`rfft_exact`), which every backend lowers.

use rlx_ir::fft::FftNorm;
use rlx_ir::op::{Op, PadMode, ReduceOp};
use rlx_ir::{DType, Graph, GraphExt, NodeId, Shape};

use crate::config::NmfpConfig;

/// Magnitudes below this are clipped before the log (the reference's `amin`).
pub const AMIN: f32 = 1e-5;

// Essentia computes the filterbank in single precision, and its band edges
// by *accumulating* a mel increment (`MelBands::calculateFilterFrequencies`).
// Spelling it out in f64 instead moves the edges by ~1e-4 relative, which is
// 3e-4 of the scaled log-mel — ten times the rest of the frontend's error.

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let lin = 3.0f32 / 200.0;
    let min_log_hz = 1000.0f32;
    if hz < min_log_hz {
        hz * lin
    } else {
        min_log_hz * lin + (hz / min_log_hz).ln() * 27.0 / 6.4f32.ln()
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let lin = 3.0f32 / 200.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz * lin;
    if mel < min_log_mel {
        mel / lin
    } else {
        min_log_hz * ((mel - min_log_mel) * 6.4f32.ln() / 27.0).exp()
    }
}

/// Essentia's `MelBands` matrix for these settings, `[n_mels, n_fft/2 + 1]`
/// row-major (slaneyMel, linear weighting, unit_tri normalization).
pub fn mel_filterbank(cfg: &NmfpConfig) -> Vec<f32> {
    let n_bins = cfg.n_bins();
    let lo = hz_to_mel_slaney(cfg.f_min as f32);
    let hi = hz_to_mel_slaney(cfg.f_max as f32);
    let step = (hi - lo) / (cfg.n_mels + 1) as f32;
    let mut mel = lo;
    let edges: Vec<f32> = (0..cfg.n_mels + 2)
        .map(|_| {
            let e = mel_to_hz_slaney(mel);
            mel += step;
            e
        })
        .collect();
    let bin_hz = (cfg.sample_rate as f32 / 2.0) / (n_bins - 1) as f32;
    let mut fb = vec![0f32; cfg.n_mels * n_bins];
    for m in 0..cfg.n_mels {
        let (f0, f1, f2) = (edges[m], edges[m + 1], edges[m + 2]);
        let norm = 2.0 / (f2 - f0);
        for k in 0..n_bins {
            let f = k as f32 * bin_hz;
            let w = if f0 <= f && f < f1 {
                (f - f0) / (f1 - f0)
            } else if f1 <= f && f < f2 {
                (f2 - f) / (f2 - f1)
            } else {
                0.0
            };
            fb[m * n_bins + k] = w * norm;
        }
    }
    fb
}

/// Essentia's `hann` window (periodic, peak 1).
pub fn hann_window(n: usize) -> Vec<f32> {
    rlx_ir::filterbank::hann_window(n)
}

fn const_tensor(g: &mut Graph, data: &[f32], dims: &[usize]) -> NodeId {
    debug_assert_eq!(data.len(), dims.iter().product::<usize>());
    let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.add_node(
        Op::Constant { data: bytes },
        vec![],
        Shape::new(dims, DType::F32),
    )
}

/// Append the frontend to `g`: `audio [B, segment_len]` → the model input
/// `[B, 1, n_mels, n_frames]` (NCHW: one channel, frequency × time).
pub fn log_mel(g: &mut Graph, cfg: &NmfpConfig, audio: NodeId, batch: usize) -> NodeId {
    let (hop, n_fft, len) = (cfg.stft_hop, cfg.n_fft, cfg.segment_len);
    let frames = cfg.n_frames();
    let r = n_fft / hop;
    let rows = frames + r - 1;
    let before = n_fft / 2;
    let after = rows * hop - before - len;
    let x = g.pad_(audio, vec![[0, 0], [before, after]], PadMode::Constant(0.0));
    let x = g.reshape_(x, vec![batch as i64, rows as i64, hop as i64]);
    let parts: Vec<NodeId> = (0..r).map(|j| g.narrow_(x, 1, j, frames)).collect();
    let x = g.concat_(parts, 2); // [B, frames, n_fft]
    let window = const_tensor(g, &hann_window(n_fft), &[n_fft]);
    let x = g.mul(x, window);

    let (re, im) = g.rfft_exact(x, n_fft, FftNorm::Backward); // [B, frames, bins]
    let re2 = g.mul(re, re);
    let im2 = g.mul(im, im);
    let p = g.add(re2, im2);
    let mag = g.sqrt(p);

    let n_bins = cfg.n_bins();
    let fb = rlx_ir::filterbank::transpose(&mel_filterbank(cfg), cfg.n_mels, n_bins);
    let fb = const_tensor(g, &fb, &[n_bins, cfg.n_mels]);
    let mel = g.mm(mag, fb); // [B, frames, n_mels]
    let mel = g.clamp_(mel, AMIN, f32::MAX);

    // 20·log10(mel / max) = (20 / ln 10)·(ln mel − ln max).
    let ln = g.log(mel);
    let max_shape = rlx_ir::shape::reduce_shape(g.shape(ln), &[1, 2], true).expect("reduce shape");
    let ln_max = g.reduce(ln, ReduceOp::Max, vec![1, 2], true, max_shape);
    let d = g.sub(ln, ln_max);
    let k = g.constant(20.0 / std::f64::consts::LN_10, DType::F32);
    let db = g.mul(d, k);
    let db = g.clamp_(db, -cfg.dynamic_range, f32::MAX);
    let out = if cfg.scale {
        let s = g.constant(2.0 / cfg.dynamic_range as f64, DType::F32);
        let one = g.constant(1.0, DType::F32);
        let y = g.mul(db, s);
        g.add(y, one)
    } else {
        db
    };
    let out = g.transpose_(out, vec![0, 2, 1]); // [B, n_mels, frames]
    g.reshape_(out, vec![batch as i64, 1, cfg.n_mels as i64, frames as i64])
}
