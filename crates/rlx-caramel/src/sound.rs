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

//! What the published code does to finished takes: choose the cleanest and master it. All
//! filters are for 48 kHz.
//!
//! The published mastering also sends the take through Opus at 48 kbit/s when it finds ffmpeg.
//! That step is left out here, as it is there without ffmpeg.

const RATE: f64 = 48_000.0;

/// `b0 b1 b2 a1 a2`, with `a0` one.
type Biquad = [f64; 5];

/// Butterworth, second order, 72 Hz.
const HIGH_PASS: [Biquad; 1] = [[
    0.9933578327104298,
    -1.9867156654208595,
    0.9933578327104298,
    -1.9866715465479383,
    0.9867597842937811,
]];
/// Butterworth, third order, 80 to 3400 Hz.
const VOICE_BAND: [Biquad; 3] = [
    [
        0.006943801821902066,
        0.013887603643804132,
        0.006943801821902066,
        -1.5005972555873819,
        0.6588804861803759,
    ],
    [1.0, 0.0, -1.0, -1.634420290156887, 0.6382977865575415],
    [1.0, -2.0, 1.0, -1.9897271723243035, 0.9898386792150385],
];
/// Butterworth, third order, 150 to 3400 Hz.
const MIDDLE_BAND: [Biquad; 3] = [
    [
        0.006561986773132765,
        0.01312397354626553,
        0.006561986773132765,
        -1.5134523924469516,
        0.6702929876557594,
    ],
    [1.0, 0.0, -1.0, -1.6374732201197375, 0.6447648420403876],
    [1.0, -2.0, 1.0, -1.9810974239501877, 0.9814944027499259],
];
/// The K weighting of BS.1770 as pyloudnorm designs it.
const LOUDNESS: [Biquad; 2] = [
    [
        1.5351828863637502,
        -2.691804030199196,
        1.198426263333146,
        -1.6906995865986896,
        0.7325047060963897,
    ],
    [
        0.9950442970178917,
        -1.9900885940357833,
        0.9950442970178917,
        -1.990076284018423,
        0.9901009040531438,
    ],
];

fn filter(x: &mut [f64], stages: &[Biquad]) {
    for [b0, b1, b2, a1, a2] in stages {
        let (mut z1, mut z2) = (0.0, 0.0);
        for v in x.iter_mut() {
            let y = b0 * *v + z1;
            z1 = b1 * *v - a1 * y + z2;
            z2 = b2 * *v - a2 * y;
            *v = y;
        }
    }
}

/// Integrated loudness in LUFS, gated as in BS.1770. Not finite for silence.
fn loudness(x: &[f64]) -> f64 {
    let mut x = x.to_vec();
    x.resize(x.len().max((RATE * 0.4).round() as usize), 0.0);
    filter(&mut x, &LOUDNESS);
    let seconds = x.len() as f64 / RATE;
    let blocks = ((seconds - 0.4) / (0.4 * 0.25)).round_ties_even() as usize + 1;
    let power: Vec<f64> = (0..blocks)
        .map(|j| {
            let from = (0.4 * (j as f64 * 0.25) * RATE) as usize;
            let to = (0.4 * (j as f64 * 0.25 + 1.0) * RATE) as usize;
            let part = &x[from.min(x.len())..to.min(x.len())];
            part.iter().map(|v| v * v).sum::<f64>() / (0.4 * RATE)
        })
        .collect();
    let level = |p: f64| -0.691 + 10.0 * p.log10();
    let mean = |keep: &dyn Fn(f64) -> bool| {
        let kept: Vec<f64> = power.iter().copied().filter(|p| keep(level(*p))).collect();
        kept.iter().sum::<f64>() / kept.len() as f64
    };
    let gate = level(mean(&|l| l >= -70.0)) - 10.0;
    let p = mean(&|l| l > gate && l > -70.0);
    level(if p.is_nan() { 0.0 } else { p })
}

/// Rumble out, a little presence, then -16 LUFS under a peak limit of -1.35 dB.
pub fn master(audio: &[f32]) -> Vec<f32> {
    const TARGET: f64 = -16.0;
    /// Samples in a step of the limiter, one millisecond.
    const STEP: usize = 48;
    let mut y: Vec<f64> = audio.iter().map(|v| f64::from(*v)).collect();
    if peak(&y) < 0.001 {
        return audio.to_vec();
    }
    filter(&mut y, &HIGH_PASS);
    filter(&mut y, &[presence()]);

    let before = loudness(&y);
    let heard = before.is_finite() && before > -55.0;
    let mut gain = if heard {
        (TARGET - before).min(24.0)
    } else {
        0.0
    };
    let peaks: Vec<f64> = y.chunks(STEP).map(peak).collect();
    let ceiling = 10f64.powf(-1.35 / 20.0);
    let mut out = Vec::new();
    for _ in 0..3 {
        let factor = 10f64.powf(gain / 20.0);
        let over = |p: &f64| (20.0 * (ceiling / (p * factor).max(1e-9)).log10()).min(0.0);
        let trim: Vec<f64> = peaks.iter().map(over).collect();
        out = if trim.iter().any(|t| *t < 0.0) {
            let smooth = blur(&hold(&trim));
            let gained = |(i, v): (usize, &f64)| {
                let (at, part) = (i / STEP, (i % STEP) as f64 / STEP as f64);
                let next = smooth[(at + 1).min(smooth.len() - 1)];
                let env = smooth[at] + (next - smooth[at]) * part;
                v * 10f64.powf((gain + env) / 20.0)
            };
            y.iter().enumerate().map(gained).collect()
        } else {
            y.iter().map(|v| v * factor).collect()
        };
        let after = loudness(&out);
        if !after.is_finite() || !heard || gain >= 24.0 || TARGET - after < 0.06 {
            break;
        }
        gain = (gain + TARGET - after).min(24.0);
    }
    let peak = peak(&out);
    let scale = if peak > ceiling { ceiling / peak } else { 1.0 };
    out.iter().map(|v| (v * scale) as f32).collect()
}

fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// +1 dB around 2.7 kHz.
fn presence() -> Biquad {
    let w = std::f64::consts::TAU * 2700.0 / RATE;
    let a = 10f64.powf(1.0 / 40.0);
    let alpha = w.sin() / 1.6;
    let middle = -2.0 * w.cos();
    let a0 = 1.0 + alpha / a;
    [
        (1.0 + alpha * a) / a0,
        middle / a0,
        (1.0 - alpha * a) / a0,
        middle / a0,
        (1.0 - alpha / a) / a0,
    ]
}

/// The lowest value from 32 steps before to 12 after.
fn hold(x: &[f64]) -> Vec<f64> {
    let around = |i: usize| &x[i.saturating_sub(32)..(i + 13).min(x.len())];
    let lowest = |i| around(i).iter().copied().fold(f64::INFINITY, f64::min);
    (0..x.len()).map(lowest).collect()
}

/// A Gaussian of 4 steps, cut at 10, with the ends held.
fn blur(x: &[f64]) -> Vec<f64> {
    let kernel: Vec<f64> = (-10..=10)
        .map(|i| (-0.5 * f64::from(i * i) / 16.0).exp())
        .collect();
    let sum: f64 = kernel.iter().sum();
    let last = x.len() - 1;
    let at = |i: usize, k: usize| x[(i + k).saturating_sub(10).min(last)];
    let one = |i| {
        kernel
            .iter()
            .enumerate()
            .map(|(k, w)| w / sum * at(i, k))
            .sum()
    };
    (0..x.len()).map(one).collect()
}

/// A finished take.
pub struct Take {
    /// Latent frames, one after the other.
    pub latents: Vec<f32>,
    pub audio: Vec<f32>,
    /// It ended by itself.
    pub stopped: bool,
}

const WINDOW: usize = 1440;
const HOP: usize = 480;

/// The take with the clearest voice and quietest pauses, closest to the voice's average latent
/// and to the usual length.
pub fn choose(takes: &[Take], voice: &[f32]) -> usize {
    let seconds = |t: &Take| t.audio.len() as f64 / RATE;
    let ended: Vec<f64> = takes.iter().filter(|t| t.stopped).map(seconds).collect();
    let usual = match ended.is_empty() {
        true => median(takes.iter().map(seconds).collect()),
        false => median(ended),
    };
    let mut best = (0, -1e9);
    for (i, take) in takes.iter().enumerate() {
        if takes.len() == 1 || take.audio.len() < 4 * WINDOW {
            continue;
        }
        let (clear, creaky) = clarity(&take.audio);
        let murmur = (murmur(&take.audio) - 0.03).max(0.0);
        let off = (seconds(take) - usual).abs() / usual.max(1.0);
        let cut = if take.stopped { 0.0 } else { 3.5 };
        let score = 2.6 * clear - 2.2 * creaky - 3.5 * murmur
            + 1.6 * likeness(&take.latents, voice)
            - 2.2 * off
            - cut;
        if score > best.1 {
            best = (i, score);
        }
    }
    best.0
}

fn band(audio: &[f32], stages: &[Biquad]) -> Vec<f32> {
    let mut x: Vec<f64> = audio.iter().map(|v| f64::from(*v)).collect();
    filter(&mut x, stages);
    x.iter().map(|v| *v as f32).collect()
}

fn frames(x: &[f32]) -> impl Iterator<Item = &[f32]> {
    x.windows(WINDOW).step_by(HOP)
}

fn rms(frame: &[f32]) -> f64 {
    let power: f64 = frame.iter().map(|v| f64::from(*v).powi(2)).sum();
    (power / frame.len() as f64).sqrt()
}

/// How periodic the voiced frames are, from 65 to 400 Hz, and the share of them below 79 Hz.
fn clarity(audio: &[f32]) -> (f64, f64) {
    const LAGS: std::ops::Range<usize> = 120..738;
    const CREAK: usize = 607;
    let x = band(audio, &VOICE_BAND);
    let levels: Vec<f64> = frames(&x).map(rms).collect();
    let floor = (0.25 * (percentile(&levels, 90.0) + 1e-8)).max(0.012);
    let mut peaks = Vec::new();
    let mut creaks = 0;
    for (frame, level) in frames(&x).zip(&levels) {
        if *level <= floor {
            continue;
        }
        let mean = frame.iter().sum::<f32>() / WINDOW as f32;
        let v: Vec<f32> = frame.iter().map(|x| x - mean).collect();
        let energy = f64::from(dot(&v, &v)) + 1e-8;
        let mut best = (0, f64::NEG_INFINITY);
        for lag in LAGS {
            let r = f64::from(dot(&v, &v[lag..])) / energy;
            if r > best.1 {
                best = (lag, r);
            }
        }
        peaks.push(best.1);
        creaks += usize::from(best.0 > CREAK);
    }
    match peaks.len() {
        0..4 => (0.0, 1.0),
        n => (median(peaks), creaks as f64 / n as f64),
    }
}

/// In lanes, which the compiler turns into vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for ((s, a), b) in sums.iter_mut().zip(a).zip(b) {
            *s += a * b;
        }
    }
    let n = a.len().min(b.len());
    let rest = a[n / 16 * 16..n].iter().zip(&b[n / 16 * 16..n]);
    sums.iter().sum::<f32>() + rest.map(|(a, b)| a * b).sum::<f32>()
}

/// The level in the pauses against the level of the speech.
fn murmur(audio: &[f32]) -> f64 {
    let x = band(audio, &MIDDLE_BAND);
    let levels: Vec<f64> = frames(&x).map(rms).collect();
    let inner = match levels.len() > 40 {
        true => &levels[15..levels.len() - 15],
        false => &levels[..],
    };
    let edge = percentile(inner, 35.0);
    let quiet: Vec<f64> = inner.iter().copied().filter(|v| *v <= edge).collect();
    percentile(&quiet, 75.0) / (percentile(inner, 90.0) + 1e-8)
}

/// The cosine between the average of the louder frames and the voice's.
fn likeness(latents: &[f32], voice: &[f32]) -> f64 {
    let feat = voice.len();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let norms: Vec<f64> = latents.chunks_exact(feat).map(norm).collect();
    let edge = match norms.len() > 4 {
        true => percentile(&norms, 25.0),
        false => 0.0,
    };
    let mut sum = vec![0f32; feat];
    let mut count = 0;
    for (frame, n) in latents.chunks_exact(feat).zip(&norms) {
        if *n >= edge {
            sum.iter_mut().zip(frame).for_each(|(s, v)| *s += v);
            count += 1;
        }
    }
    sum.iter_mut().for_each(|s| *s /= count.max(1) as f32);
    let dot: f64 = sum.iter().zip(voice).map(|(a, b)| f64::from(a * b)).sum();
    dot / (norm(voice) + 1e-8) / (norm(&sum) + 1e-8)
}

fn median(x: Vec<f64>) -> f64 {
    percentile(&x, 50.0)
}

/// numpy's, which interpolates.
fn percentile(x: &[f64], p: f64) -> f64 {
    let mut x = x.to_vec();
    x.sort_by(f64::total_cmp);
    let Some(last) = x.len().checked_sub(1) else {
        return 0.0;
    };
    let at = p / 100.0 * last as f64;
    let i = at as usize;
    x[i] + (x[(i + 1).min(last)] - x[i]) * at.fract()
}
