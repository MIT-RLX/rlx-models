// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! Host-side signal processing around the network: the Vorbis-window STFT (50% overlap,
//! sized by the [`Layout`]), the ERB / spectral input features with their running
//! normalizers, and the streaming 8 ↔ 16 kHz half-band resampler.
//!
//! The feature arithmetic follows the export's ops in their order (`log(x) / ln 10 · 10`,
//! `(x − μ) / 40`, `x / sqrt(μ + 1e-12)`), all in f32; the FFTs run in f64 and round once,
//! like the reference's `numpy.fft`.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::layout::{ErbPath, Layout};

const ALPHA: f32 = 0.98;
const ONE_MINUS_ALPHA: f32 = 0.02;

/// `sin(π/2 · sin²(π (n + ½) / N))`.
pub fn vorbis_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let s = (std::f32::consts::PI * (i as f32 + 0.5) / n as f32).sin();
            (0.5 * std::f32::consts::PI * s * s).sin()
        })
        .collect()
}

/// Forward and inverse `n`-point real FFTs with the Vorbis window applied.
pub struct Stft {
    n: usize,
    window: Vec<f32>,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    buf: Vec<Complex<f64>>,
}

impl Stft {
    pub fn new(n: usize) -> Self {
        let mut p = FftPlanner::new();
        Self {
            n,
            window: vorbis_window(n),
            fwd: p.plan_fft_forward(n),
            inv: p.plan_fft_inverse(n),
            buf: vec![Complex::default(); n],
        }
    }

    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// One analysis frame (`n` samples) → `[n/2 + 1, 2]` (re, im).
    pub fn analyze(&mut self, frame: &[f32], out: &mut [f32]) {
        for (b, (&x, &w)) in self.buf.iter_mut().zip(frame.iter().zip(&self.window)) {
            *b = Complex::new(f64::from(x * w), 0.0);
        }
        self.fwd.process(&mut self.buf);
        for (k, o) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *o = [self.buf[k].re as f32, self.buf[k].im as f32];
        }
    }

    /// `[n/2 + 1, 2]` → one windowed synthesis frame (`n` samples), added into `out`.
    pub fn synthesize_add(&mut self, spec: &[f32], out: &mut [f32]) {
        let (n, freqs) = (self.n, self.n / 2 + 1);
        let s = spec.as_chunks::<2>().0;
        for k in 0..freqs {
            self.buf[k] = Complex::new(f64::from(s[k][0]), f64::from(s[k][1]));
        }
        // irfft drops the imaginary parts of DC and Nyquist.
        self.buf[0].im = 0.0;
        self.buf[freqs - 1].im = 0.0;
        for k in freqs..n {
            self.buf[k] = self.buf[n - k].conj();
        }
        self.inv.process(&mut self.buf);
        let scale = 1.0 / n as f64;
        for (o, (b, &w)) in out.iter_mut().zip(self.buf.iter().zip(&self.window)) {
            *o += (b.re * scale) as f32 * w;
        }
    }
}

/// The ERB and spectral running means, one per stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Normalizers {
    pub erb: Vec<f32>,
    pub spec: Vec<f32>,
}

/// Features of one frame from its scaled spectrum `spec` (`[freqs, 2]`, already ×
/// [`Layout::wnorm`]): writes the normalized ERB-branch features (`[erb_bins]`: the
/// filterbank's band powers in dB, or every bin's magnitude in dB) and the normalized low
/// band as `[2, df_bins]` (real plane, then imaginary), advancing the running means.
#[allow(clippy::too_many_arguments)]
pub fn frame_features(
    layout: &Layout,
    spec: &[f32],
    erb_fb: Option<&[f32]>,
    norm: &mut Normalizers,
    erb_out: &mut [f32],
    df_re: &mut [f32],
    df_im: &mut [f32],
) {
    let s = spec.as_chunks::<2>().0;
    let pwr: Vec<f32> = s.iter().map(|[r, i]| r * r + i * i).collect();
    for (j, o) in erb_out.iter_mut().enumerate() {
        // As the export: `log(x + 1e-10) / ln 10 · 10` of a band's power, or of a bin's
        // magnitude.
        let x = match (layout.erb_path, erb_fb) {
            (ErbPath::Filterbank, Some(fb)) => {
                let mut acc = 0f32;
                for (k, p) in pwr.iter().enumerate() {
                    acc += p * fb[k * layout.erb_bins + j];
                }
                acc
            }
            (ErbPath::Learned, _) => pwr[j].sqrt(),
            (ErbPath::Filterbank, None) => panic!("a filterbank layout needs erb_fb"),
        };
        let db = (x + 1e-10).ln() / std::f32::consts::LN_10 * 10.0;
        let mu = norm.erb[j] * ALPHA + db * ONE_MINUS_ALPHA;
        norm.erb[j] = mu;
        *o = (db - mu) / 40.0;
    }
    for k in 0..layout.df_bins {
        let mag = pwr[k].sqrt();
        let mu = norm.spec[k] * ALPHA + mag * ONE_MINUS_ALPHA;
        norm.spec[k] = mu;
        let d = (mu + 1e-12).sqrt();
        df_re[k] = s[k][0] / d;
        df_im[k] = s[k][1] / d;
    }
}

/// Zeroth-order modified Bessel function of the first kind (series).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..64 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The 31-tap Kaiser (β = 7.85) half-band low-pass, unity DC gain. Every even tap but the
/// centre is zero.
pub fn halfband_taps() -> [f32; 31] {
    let beta = 7.85f64;
    let m = 30.0f64;
    let mut h = [0f32; 31];
    for (i, t) in h.iter_mut().enumerate() {
        let n = i as f64 - 15.0;
        let x = 0.5 * n;
        let sinc = if x == 0.0 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        };
        let r = 2.0 * i as f64 / m - 1.0;
        let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta);
        *t = (sinc * 0.5 * win) as f32;
    }
    let sum: f32 = h.iter().sum();
    for t in &mut h {
        *t /= sum;
    }
    h
}

/// Streaming 8 kHz ↔ 16 kHz conversion with the [`halfband_taps`] filter. Each direction
/// keeps its own history, so a stream can be fed in pieces of any size.
#[derive(Debug, Clone)]
pub struct HalfBand {
    taps: [f32; 31],
    odd: [f32; 16],
    up_hist: [f32; 15],
    dn_hist: [f32; 30],
}

impl Default for HalfBand {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfBand {
    pub fn new() -> Self {
        let taps = halfband_taps();
        let mut odd = [0f32; 16];
        for (i, o) in odd.iter_mut().enumerate() {
            *o = taps[2 * i] * 2.0;
        }
        Self {
            taps,
            odd,
            up_hist: [0.0; 15],
            dn_hist: [0.0; 30],
        }
    }

    pub fn reset(&mut self) {
        self.up_hist = [0.0; 15];
        self.dn_hist = [0.0; 30];
    }

    /// `N` samples at 8 kHz → `2N` at 16 kHz (7 input samples of delay).
    pub fn upsample(&mut self, x: &[f32]) -> Vec<f32> {
        let mut p = Vec::with_capacity(15 + x.len());
        p.extend_from_slice(&self.up_hist);
        p.extend_from_slice(x);
        self.up_hist.copy_from_slice(&p[p.len() - 15..]);
        let mut out = Vec::with_capacity(2 * x.len());
        for n in 0..x.len() {
            out.push(p[7 + n]);
            out.push(p[n..n + 16].iter().zip(&self.odd).map(|(a, b)| a * b).sum());
        }
        out
    }

    /// `2N` samples at 16 kHz → `N` at 8 kHz (anti-aliased; 15 output samples of delay).
    pub fn downsample(&mut self, x: &[f32]) -> Vec<f32> {
        let mut p = Vec::with_capacity(30 + x.len());
        p.extend_from_slice(&self.dn_hist);
        p.extend_from_slice(x);
        self.dn_hist.copy_from_slice(&p[p.len() - 30..]);
        (0..x.len() / 2)
            .map(|n| {
                p[2 * n..2 * n + 31]
                    .iter()
                    .zip(&self.taps)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halfband_is_symmetric_and_zero_on_even_offsets() {
        let h = halfband_taps();
        for i in 0..31 {
            assert!((h[i] - h[30 - i]).abs() < 1e-7);
            if i != 15 && (i as i32 - 15) % 2 == 0 {
                assert!(h[i].abs() < 1e-7, "tap {i} = {}", h[i]);
            }
        }
        assert!((h.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn resampler_round_trips_a_low_tone() {
        let mut r = HalfBand::new();
        let x: Vec<f32> = (0..800)
            .map(|n| (2.0 * std::f32::consts::PI * 300.0 * n as f32 / 8000.0).sin())
            .collect();
        let mut up = vec![0.0];
        up.extend(r.upsample(&x));
        let dn = r.downsample(&up);
        // x[k] → up[2k + 16] (+1 for the zero in front); dn[j] is centred on up[2j − 15].
        let d = 16;
        let err: f32 = (100..700)
            .map(|n| (dn[n + d] - x[n]).abs())
            .fold(0.0, f32::max);
        assert!(err < 1e-2, "max error {err}");
    }

    #[test]
    fn stft_reconstructs_with_overlap_add() {
        for (n_fft, hop) in [(320, 160), (160, 80), (960, 480)] {
            let mut s = Stft::new(n_fft);
            let x: Vec<f32> = (0..4800)
                .map(|n| ((n * 7919) % 97) as f32 / 97.0 - 0.5)
                .collect();
            let mut out = vec![0f32; 4800 + n_fft];
            let mut spec = vec![0f32; (n_fft / 2 + 1) * 2];
            for f in 0..(4800 - n_fft) / hop + 1 {
                s.analyze(&x[f * hop..f * hop + n_fft], &mut spec);
                s.synthesize_add(&spec, &mut out[f * hop..f * hop + n_fft]);
            }
            // The Vorbis window is power-complementary at 50% overlap.
            let err: f32 = (hop..4800 - n_fft)
                .map(|n| (out[n] - x[n]).abs())
                .fold(0.0, f32::max);
            assert!(err < 1e-5, "{n_fft}: max error {err}");
        }
    }
}
