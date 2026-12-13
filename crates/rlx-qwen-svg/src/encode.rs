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

//! Waveform → CodeAudio. Qwen-SVG has not published its encoder; this one
//! writes documents the reference decoder accepts, from the same transform:
//!
//! 1. MDCT analysis on the decoder's own frame grid (frame `t` covers mix
//!    samples `t·hop … t·hop + 2·hop`, the signal starting one hop in), so
//!    analysis and synthesis are a TDAC pair: unquantized, every coefficient
//!    kept, the round trip is exact up to rounding.
//! 2. Per frame, the `max_bins` largest coefficients; the frame gain is the
//!    smallest integer dB whose scale covers the largest of them, and each is
//!    quantized by inverting `a = sgn(q)·10^(g/20)·(q/9)²`.
//! 3. Per 16-frame segment, the base gain is the loudest frame's gain.
//! 4. What was not kept goes to the background: per band and frame, the RMS
//!    of the dropped coefficients as a dB level, simplified to linear knots.

use std::fmt::Write as _;

use anyhow::{Result, bail, ensure};

use crate::codeaudio::{
    self, AUDIO_NS, HOPS, MAX_RUN, SEGMENT_FRAMES, SILENT_DB, SVG_NS, band_edges, basis,
    sine_window, timestamp,
};

/// Encoder settings.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    /// MDCT hop (one of [`HOPS`], with a terminating `hop / rate`).
    pub hop: usize,
    /// Largest number of coefficients kept per frame.
    pub max_bins: usize,
    /// Zeros a run may bridge before a new `bin:` run starts.
    pub max_gap: usize,
    /// `noiseGain=`: scale of the background fill.
    pub noise_gain: f64,
    /// Fill dropped coefficients with banded noise (otherwise every band is
    /// silent).
    pub background: bool,
    /// Largest envelope error (dB) the knot simplification accepts.
    pub knot_tolerance_db: f64,
    /// `peak=`: 0.99 limits the output peak, 0 leaves it alone.
    pub peak: f64,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            hop: 512,
            max_bins: 24,
            max_gap: 2,
            noise_gain: 0.5,
            background: true,
            knot_tolerance_db: 4.0,
            peak: 0.99,
        }
    }
}

/// Encoded track, before it is written out.
#[derive(Debug, Clone)]
pub struct Encoded {
    pub rate: u32,
    pub length: usize,
    pub hop: usize,
    /// Per frame: gain (dB) and kept `(bin, q)` pairs, ascending; `None` for
    /// frames with nothing kept.
    pub frames: Vec<Option<(i32, Vec<(usize, i8)>)>>,
    /// Per band: knots `(frame, dB)`.
    pub bands: Vec<Vec<(usize, i32)>>,
    pub noise_gain: f64,
    pub peak: f64,
}

/// MDCT coefficients of `samples` on the decoder's grid, frame-major,
/// scaled so that `Σ_k a[t][k]·ψ_k` overlap-adds back to the signal.
pub fn analyze(samples: &[f32], hop: usize) -> Vec<Vec<f64>> {
    let frame_count = samples.len().div_ceil(hop) + 1;
    let width = 2 * hop;
    let mut padded = vec![0f64; (frame_count + 1) * hop];
    for (p, &s) in padded[hop..].iter_mut().zip(samples) {
        *p = s as f64;
    }
    let window = sine_window(hop);
    let bases: Vec<Vec<f64>> = (0..hop).map(|k| basis(&window, hop, k)).collect();
    let norm = 2.0 / hop as f64;
    (0..frame_count)
        .map(|t| {
            let x = &padded[t * hop..t * hop + width];
            bases
                .iter()
                .map(|b| norm * b.iter().zip(x).map(|(b, x)| b * x).sum::<f64>())
                .collect()
        })
        .collect()
}

/// `q` for weight `a` at frame scale `scale` (0 when it rounds away).
fn quantize(a: f64, scale: f64) -> i8 {
    let q = (9.0 * (a.abs() / scale).sqrt()).round().min(9.0);
    (a.signum() * q) as i8
}

/// Greedy piecewise-linear knots through `values` within `tolerance`.
fn knots(values: &[f64], tolerance: f64) -> Vec<(usize, i32)> {
    let level = |v: f64| v.round().clamp(-120.0, 10.0) as i32;
    let n = values.len();
    let mut out = vec![(0, level(values[0]))];
    let mut start = 0;
    while start < n - 1 {
        let (s, sv) = (start, level(values[start]) as f64);
        let mut end = start + 1;
        // Extend while the chord through the rounded endpoints stays close.
        while end + 1 < n {
            let e = end + 1;
            let ev = level(values[e]) as f64;
            let fits = (s + 1..e).all(|t| {
                let line = sv + (ev - sv) * (t - s) as f64 / (e - s) as f64;
                // Anything at or below silence is silence: no need to follow it.
                (line - values[t]).abs() <= tolerance
                    || (line <= SILENT_DB && values[t] <= SILENT_DB)
            });
            if !fits {
                break;
            }
            end = e;
        }
        out.push((end, level(values[end])));
        start = end;
    }
    out
}

/// Encode a mono waveform at 16 or 24 kHz.
pub fn encode(samples: &[f32], rate: u32, opts: &EncodeOptions) -> Result<Encoded> {
    let hop = opts.hop;
    ensure!(
        rate == 16000 || rate == 24000,
        "CodeAudio rates are 16000 and 24000 Hz, not {rate}"
    );
    ensure!(HOPS.contains(&hop), "hop {hop} is not one of {HOPS:?}");
    if timestamp(1, hop, rate).is_none() {
        bail!("hop {hop} at {rate} Hz puts frames off a 7-digit decimal grid");
    }
    ensure!(
        !samples.is_empty() && samples.len() <= 1_440_000,
        "track length {} out of range",
        samples.len()
    );
    ensure!(
        (0.0..=2.0).contains(&opts.noise_gain),
        "noise gain must lie in [0, 2]"
    );
    ensure!(
        opts.peak == 0.0 || opts.peak == 0.99,
        "peak must be 0 or 0.99"
    );

    let coeffs = analyze(samples, hop);
    let edges = band_edges(rate, hop);
    let mut frames = Vec::with_capacity(coeffs.len());
    let mut levels = vec![Vec::with_capacity(coeffs.len()); edges.len() - 1];
    for a in &coeffs {
        let mut order: Vec<usize> = (0..hop).filter(|&k| a[k] != 0.0).collect();
        order.sort_by(|&i, &j| a[j].abs().total_cmp(&a[i].abs()));
        order.truncate(opts.max_bins);
        let mut kept = Vec::new();
        let mut gain = 0;
        if let Some(&top) = order.first() {
            gain = (20.0 * a[top].abs().log10()).ceil().clamp(-200.0, 60.0) as i32;
            let scale = crate::fdlibm::pow10(gain as f64 / 20.0);
            kept = order
                .iter()
                .map(|&k| (k, quantize(a[k], scale)))
                .filter(|&(_, q)| q != 0)
                .collect();
            kept.sort_unstable();
        }
        // Background: the RMS of what was not kept, per band.
        let mut held = vec![false; hop];
        for &(k, _) in &kept {
            held[k] = true;
        }
        for (b, level) in levels.iter_mut().enumerate() {
            let (lo, hi) = (edges[b], edges[b + 1]);
            let (mut sum, mut n) = (0.0, 0usize);
            for k in lo..hi {
                if !held[k] {
                    sum += a[k] * a[k];
                    n += 1;
                }
            }
            let rms = if n == 0 { 0.0 } else { (sum / n as f64).sqrt() };
            let db = if opts.background && opts.noise_gain > 0.0 && rms > 0.0 {
                20.0 * (rms / opts.noise_gain).log10()
            } else {
                f64::NEG_INFINITY
            };
            level.push(db.clamp(-120.0, 10.0));
        }
        frames.push((!kept.is_empty()).then_some((gain, kept)));
    }
    let bands = levels
        .iter()
        .map(|v| knots(v, opts.knot_tolerance_db))
        .collect();
    Ok(Encoded {
        rate,
        length: samples.len(),
        hop,
        frames,
        bands,
        noise_gain: opts.noise_gain,
        peak: opts.peak,
    })
}

/// Split ascending `(bin, q)` pairs into `bins=` runs: a run bridges at most
/// `max_gap` zeros, holds at most 16 values, and never crosses `hop/16`,
/// `hop/4` or `hop/2`.
fn runs(kept: &[(usize, i8)], hop: usize, max_gap: usize) -> String {
    let edges = [hop / 16, hop / 4, hop / 2, hop];
    let mut out = String::new();
    let mut i = 0;
    while i < kept.len() {
        let first = kept[i].0;
        let limit = edges.iter().copied().find(|&e| e > first).unwrap_or(hop);
        let mut values = vec![kept[i].1];
        let mut j = i + 1;
        while j < kept.len() {
            let (k, q) = kept[j];
            let gap = k - (first + values.len());
            if gap > max_gap || k + 1 - first > MAX_RUN || k + 1 > limit {
                break;
            }
            values.extend(std::iter::repeat_n(0, gap));
            values.push(q);
            j += 1;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        let list: Vec<String> = values.iter().map(|v| v.to_string()).collect();
        let _ = write!(out, "{first}:{}", list.join(","));
        i = j;
    }
    out
}

impl Encoded {
    /// The `<audio>` element.
    pub fn audio_element(&self, max_gap: usize) -> String {
        let (hop, rate) = (self.hop, self.rate);
        let ts = |t: usize| timestamp(t, hop, rate).expect("grid checked in encode");
        let duration = self.length as f64 / rate as f64;
        let mut s = String::new();
        let _ = write!(
            s,
            r#"<audio xmlns="{AUDIO_NS}" profile="mdct-r{rate}-h{hop}-q9-legacybg" rate="{rate}" samples="{}" duration="{duration}s" noiseGain="{}" peak="{}">"#,
            self.length, self.noise_gain, self.peak
        );
        s.push_str(r#"<g id="mdct-main">"#);
        for (seg, chunk) in self.frames.chunks(SEGMENT_FRAMES).enumerate() {
            let rows: Vec<(usize, &(i32, Vec<(usize, i8)>))> = chunk
                .iter()
                .enumerate()
                .filter_map(|(i, f)| f.as_ref().map(|f| (seg * SEGMENT_FRAMES + i, f)))
                .collect();
            let Some(base) = rows.iter().map(|(_, (g, _))| *g).max() else {
                continue;
            };
            let _ = write!(
                s,
                r#"<g at="{}" gainDb="{base}">"#,
                ts(seg * SEGMENT_FRAMES)
            );
            for (t, (gain, kept)) in rows {
                let _ = write!(
                    s,
                    r#"<cosine at="{}" gainOffsetDb="{}" bins="{}"/>"#,
                    ts(t),
                    gain - base,
                    runs(kept, hop, max_gap)
                );
            }
            s.push_str("</g>");
        }
        s.push_str(r#"</g><g id="stochastic-background">"#);
        let edges = band_edges(rate, hop);
        for (b, knots) in self.bands.iter().enumerate() {
            let list: Vec<String> = knots
                .iter()
                .map(|&(t, db)| format!("{}:{db}", ts(t)))
                .collect();
            let _ = write!(
                s,
                r#"<band lo="{}" hi="{}" knots="{}"/>"#,
                edges[b],
                edges[b + 1],
                list.join(" ")
            );
        }
        s.push_str("</g></audio>");
        s
    }

    /// A standalone SVG holding only the track.
    pub fn to_svg(&self, max_gap: usize) -> String {
        format!(
            r#"<svg xmlns="{SVG_NS}" width="0" height="0">{}</svg>"#,
            self.audio_element(max_gap)
        )
    }
}

/// Encode and write a standalone document, checked by the decoder.
pub fn encode_svg(samples: &[f32], rate: u32, opts: &EncodeOptions) -> Result<String> {
    let svg = encode(samples, rate, opts)?.to_svg(opts.max_gap);
    codeaudio::read_audio_parameters(&svg)?;
    Ok(svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, seconds: f64, hz: &[f64]) -> Vec<f32> {
        let n = (rate as f64 * seconds) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / rate as f64;
                hz.iter()
                    .map(|f| (2.0 * std::f64::consts::PI * f * t).sin())
                    .sum::<f64>() as f32
                    * 0.25
            })
            .collect()
    }

    #[test]
    fn analysis_and_synthesis_are_a_tdac_pair() {
        let hop = 128;
        let x = tone(16000, 0.1, &[310.0, 1220.0]);
        let a = analyze(&x, hop);
        let w = sine_window(hop);
        let mut mix = vec![0f64; x.len() + 3 * hop];
        for (t, frame) in a.iter().enumerate() {
            for (k, &c) in frame.iter().enumerate() {
                for (j, b) in basis(&w, hop, k).iter().enumerate() {
                    mix[t * hop + j] += c * b;
                }
            }
        }
        for (i, &s) in x.iter().enumerate() {
            assert!((mix[hop + i] - s as f64).abs() < 1e-9, "sample {i}");
        }
    }

    #[test]
    fn quantize_inverts_the_q9_weight() {
        for q in -9i8..=9 {
            let scale = 10f64.powf(-13.0 / 20.0);
            let a = q.signum() as f64 * scale * (q.unsigned_abs() as f64 / 9.0).powi(2);
            assert_eq!(quantize(a, scale), q);
        }
    }

    #[test]
    fn runs_respect_the_grammar() {
        let kept = [(3, 4), (5, -2), (31, 9), (32, 1), (60, 3), (61, 3)];
        // hop 512: edges 32, 128, 256 — 31 and 32 may not share a run.
        assert_eq!(runs(&kept, 512, 2), "3:4,0,-2 31:9 32:1 60:3,3");
        let long: Vec<(usize, i8)> = (40..60).map(|k| (k, 1)).collect();
        assert_eq!(runs(&long, 512, 0).split(' ').count(), 2);
    }

    #[test]
    fn knots_span_and_stay_close() {
        let v: Vec<f64> = (0..50)
            .map(|t| -60.0 + (t as f64 * 0.3).sin() * 20.0)
            .collect();
        let k = knots(&v, 3.0);
        assert_eq!(k[0].0, 0);
        assert_eq!(k.last().unwrap().0, 49);
        assert!(k.windows(2).all(|w| w[1].0 > w[0].0));
    }
}
