// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! One stream, one 10 ms frame at a time, in integers.
//!
//! [`step`] is `rlx_dpdfnet::embedded::reference::Reference::step` plus the DSP around it
//! (STFT, features, synthesis), each op in the same order. Formats are in the crate docs;
//! every scale an op needs comes from the model file.

use crate::fixed::{
    isqrt, log2_q16, requant, requant_wide, rescale, sat16, sat32, shr_round, sigmoid_q15, tanh_q15,
};
use crate::model::{
    DF_ORDER, DPRNN_C, Dims, Gru, HIDDEN, Mat, Model, Q_COEF, Q_COMB, Q_D0, Q_D1, Q_D2, Q_D3,
    Q_DF_FEAT, Q_DFSUM, Q_DPRNN, Q_ERB_FEAT, W, max,
};

/// Frames of mask / deep-filter look-ahead.
const LOOKAHEAD: usize = 2;
/// Running-mean weights, Q15 (`0.98`, `0.02`).
const ALPHA: i64 = 32113;
const ONE_MINUS_ALPHA: i64 = 655;
/// `10 · log10(2)` in Q16.
const DB_PER_OCTAVE_Q16: i64 = 197_283;
/// Spectrum fractional bits: the windowed STFT × 1/n never exceeds 1, so Q30 fits int32
/// and its power (Q60) fits int64.
const QS: i32 = 30;

/// Everything one stream carries from frame to frame, and the scratch a step uses.
/// Fixed-size: about 140 kB, so a `static` rather than a stack value on an MCU.
pub struct State {
    stft_tail: [i16; max::HOP],
    ola: [i32; max::HOP],
    norm_erb: [i32; max::ERB],
    norm_spec: [i32; max::DF],
    erb_buf: [i16; 2 * max::ERB],
    df_buf: [i16; 2 * 2 * max::DF],
    h: [[i16; HIDDEN]; 5],
    convp_buf: [i16; 64 * 4 * max::DF],
    mask_buf: [i32; LOOKAHEAD * 2 * max::FREQS],
    coefs_buf: [i16; LOOKAHEAD * max::DF * 2 * DF_ORDER],
    dfspec_buf: [i32; (DF_ORDER - 1) * 2 * max::FREQS],
    dprnn_h: [[i16; max::BLOCK_BINS * DPRNN_C]; max::BLOCKS],
    s: Scratch,
}

struct Scratch {
    frame: [i16; max::N_FFT],
    spec: [i32; 2 * max::FREQS],
    erb_in: [i16; 3 * max::ERB],
    df_in: [i16; 2 * 3 * max::DF],
    e: [[i16; 64 * max::ENC]; 4],
    c0: [i16; 64 * max::DF],
    c1: [i16; 64 * max::C1],
    tmp: [i16; 64 * max::ENC * 3],
    tmp2: [i16; 64 * max::ENC],
    d: [i16; 64 * max::ENC],
    col: [i16; 192],
    vec_a: [i16; 3 * HIDDEN + 1024],
    vec_b: [i16; 3 * HIDDEN + 1024],
    emb: [i16; 1024],
    lsnr: [i16; 512],
    x: [i16; 1024],
    mask: [i32; max::FREQS],
    masked: [i32; 2 * max::FREQS],
    coefs: [i16; max::DF * 2 * DF_ORDER],
    convp_in: [i16; 64 * 5 * max::DF],
    cp: [i16; 10 * max::DF],
    out_spec: [i32; 2 * max::FREQS],
    intra: [i16; max::BLOCK_BINS * 2 * DPRNN_C],
}

impl State {
    /// A fresh stream for `m`.
    pub fn new(m: &Model<'_>) -> Self {
        let mut s = Self {
            stft_tail: [0; max::HOP],
            ola: [0; max::HOP],
            norm_erb: [0; max::ERB],
            norm_spec: [0; max::DF],
            erb_buf: [0; 2 * max::ERB],
            df_buf: [0; 2 * 2 * max::DF],
            h: [[0; HIDDEN]; 5],
            convp_buf: [0; 64 * 4 * max::DF],
            mask_buf: [0; LOOKAHEAD * 2 * max::FREQS],
            coefs_buf: [0; LOOKAHEAD * max::DF * 2 * DF_ORDER],
            dfspec_buf: [0; (DF_ORDER - 1) * 2 * max::FREQS],
            dprnn_h: [[0; max::BLOCK_BINS * DPRNN_C]; max::BLOCKS],
            s: Scratch {
                frame: [0; max::N_FFT],
                spec: [0; 2 * max::FREQS],
                erb_in: [0; 3 * max::ERB],
                df_in: [0; 2 * 3 * max::DF],
                e: [[0; 64 * max::ENC]; 4],
                c0: [0; 64 * max::DF],
                c1: [0; 64 * max::C1],
                tmp: [0; 64 * max::ENC * 3],
                tmp2: [0; 64 * max::ENC],
                d: [0; 64 * max::ENC],
                col: [0; 192],
                vec_a: [0; 3 * HIDDEN + 1024],
                vec_b: [0; 3 * HIDDEN + 1024],
                emb: [0; 1024],
                lsnr: [0; 512],
                x: [0; 1024],
                mask: [0; max::FREQS],
                masked: [0; 2 * max::FREQS],
                coefs: [0; max::DF * 2 * DF_ORDER],
                convp_in: [0; 64 * 5 * max::DF],
                cp: [0; 10 * max::DF],
                out_spec: [0; 2 * max::FREQS],
                intra: [0; max::BLOCK_BINS * 2 * DPRNN_C],
            },
        };
        s.reset(m);
        s
    }

    /// Back to a fresh stream, in place. A `State` whose bytes are all zero (a `static` in
    /// `.bss`) is valid to call this on, which is how an MCU avoids building one on the
    /// stack.
    pub fn reset(&mut self, m: &Model<'_>) {
        // Every field is an integer array: zero them all.
        // SAFETY: all-zero bytes are a valid value of every field.
        unsafe { core::ptr::write_bytes(self as *mut Self, 0, 1) };
        let d = m.dims;
        self.norm_erb[..d.erb_bins].copy_from_slice(m.erb_norm_init);
        self.norm_spec[..d.df_bins].copy_from_slice(m.spec_norm_init);
    }
}

#[inline(always)]
fn dot(w: &[i8], x: &[i16]) -> i32 {
    let mut acc = 0i32;
    for (&a, &b) in w.iter().zip(x) {
        acc += a as i32 * b as i32;
    }
    acc
}

/// int16 weights are within ±32767, so two products sum below 2^31: pairs add in 32 bits
/// before widening (one dual multiply-accumulate-long on Cortex-M).
#[inline(always)]
fn dot16(w: &[i16], x: &[i16]) -> i64 {
    let mut acc = 0i64;
    let (wp, wr) = w.as_chunks::<2>();
    let (xp, xr) = x[..w.len()].as_chunks::<2>();
    for (a, b) in wp.iter().zip(xp) {
        acc += (a[0] as i32 * b[0] as i32 + a[1] as i32 * b[1] as i32) as i64;
    }
    for (&a, &b) in wr.iter().zip(xr) {
        acc += (a as i32 * b as i32) as i64;
    }
    acc
}

/// Output `r` of `m` for the row's input `x` (`m.k` values): the multiply-accumulate and
/// requantization every matrix, convolution and GRU projection runs (the FPGA row engine).
#[inline(always)]
pub fn row(m: &Mat<'_>, r: usize, x: &[i16]) -> i16 {
    let k = m.k;
    #[cfg(feature = "tally")]
    crate::tally::row(k, matches!(m.w, W::I16(_)));
    match m.w {
        W::I8(w) => requant(
            m.bias[r] + dot(&w[r * k..(r + 1) * k], x),
            m.mul[r],
            m.shift[r],
        ),
        W::I16(w) => {
            let bias = (m.bias[2 * r] as u32 as i64) | ((m.bias[2 * r + 1] as i64) << 32);
            requant_wide(
                bias + dot16(&w[r * k..(r + 1) * k], x),
                m.mul[r],
                m.shift[r],
            )
        }
    }
}

/// `y = m · x` (all rows read the same `x`).
fn matvec(m: &Mat<'_>, x: &[i16], y: &mut [i16], relu: bool) {
    for (r, o) in y[..m.o].iter_mut().enumerate() {
        let v = row(m, r, x);
        *o = if relu { v.max(0) } else { v };
    }
}

/// A GroupedLinear: `x` is `G` slices of `m.k`; row `r` reads slice `r / (o / G)`.
fn grouped(m: &Mat<'_>, x: &[i16], y: &mut [i16], relu: bool) {
    let g = x.len() / m.k;
    let og = m.o / g;
    for (r, o) in y[..m.o].iter_mut().enumerate() {
        let gi = r / og;
        let v = row(m, r, &x[gi * m.k..(gi + 1) * m.k]);
        *o = if relu { v.max(0) } else { v };
    }
}

/// A conv on `x` `[c][t][f]` with rows `[c/groups][kt][kf]`, frequency stride and zero
/// padding, for the one output frame the last `kt` frames give: `y` `[o][fo]`.
#[allow(clippy::too_many_arguments)]
fn conv(
    m: &Mat<'_>,
    x: &[i16],
    (c, t, f): (usize, usize, usize),
    (kt, kf): (usize, usize),
    groups: usize,
    stride: usize,
    pad: usize,
    y: &mut [i16],
    col: &mut [i16],
    relu: bool,
) -> usize {
    let fo = (f + 2 * pad - kf) / stride + 1;
    let (cg, og) = (c / groups, m.o / groups);
    let t0 = t - kt;
    // One column per (group, position), shared by the group's output rows.
    for g in 0..groups {
        for j in 0..fo {
            for ci in 0..cg {
                for dt in 0..kt {
                    let base = ((g * cg + ci) * t + t0 + dt) * f;
                    for df in 0..kf {
                        let fi = (j * stride + df) as isize - pad as isize;
                        col[(ci * kt + dt) * kf + df] = if fi < 0 || fi >= f as isize {
                            0
                        } else {
                            x[base + fi as usize]
                        };
                    }
                }
            }
            for oc in g * og..(g + 1) * og {
                let v = row(m, oc, &col[..m.k]);
                y[oc * fo + j] = if relu { v.max(0) } else { v };
            }
        }
    }
    fo
}

/// One GRU cell step on `h` (Q15) from input `x`.
fn gru(g: &Gru<'_>, x: &[i16], h: &mut [i16], tanh: &[i16], gx: &mut [i16], gh: &mut [i16]) {
    let hid = h.len();
    matvec(&g.ih, x, gx, false);
    matvec(&g.hh, h, gh, false);
    let q = g.ih.q;
    for j in 0..hid {
        let r = sigmoid_q15(gx[j] as i32 + gh[j] as i32, q, tanh) as i64;
        let z = sigmoid_q15(gx[hid + j] as i32 + gh[hid + j] as i32, q, tanh) as i64;
        let rh = shr_round(r * gh[2 * hid + j] as i64, 15);
        let n = tanh_q15(sat32(gx[2 * hid + j] as i64 + rh), q, tanh) as i64;
        h[j] = sat16(n + shr_round(z * (h[j] as i64 - n), 15));
    }
}

/// `(n + d/2) / d` rounded half away from zero, `d > 0`.
fn div_round(n: i64, d: i64) -> i64 {
    if n >= 0 {
        (n + d / 2) / d
    } else {
        (n - d / 2) / d
    }
}

/// LayerNorm over `v` (scale `2^-q`): normalized to Q12, then the affine `ln` (one row
/// per channel), into `y`.
fn layer_norm(v: &[i16], q: i8, ln: &Mat<'_>, y: &mut [i16]) {
    let n = v.len() as i64;
    let sum: i64 = v.iter().map(|&a| a as i64).sum();
    let mean = div_round(sum, n);
    let var = div_round(v.iter().map(|&a| (a as i64 - mean).pow(2)).sum::<i64>(), n);
    // eps = 1e-5 at scale 2^-2q.
    let eps = ((1i64 << (2 * q as i32)) * 10 + 500_000) / 1_000_000;
    let s = isqrt((var + eps) as u64).max(1) as i64;
    for (i, (o, &a)) in y.iter_mut().zip(v).enumerate() {
        let norm = sat16(div_round((a as i64 - mean) << 12, s));
        *o = row(ln, i, &[norm]);
    }
}

/// One dual-path block on `x` `[64][f]` (scale `2^-qx`), its per-bin state `h` `[f][64]`.
/// Returns the block output's scale (`x` overwritten).
#[allow(clippy::too_many_arguments)]
fn dprnn(
    m: &Model<'_>,
    blk: usize,
    x: &mut [i16],
    f: usize,
    h: &mut [i16],
    s: &mut Scratch,
    qx: i8,
) -> i8 {
    let b = m.dprnn[blk].as_ref().unwrap();
    let c = DPRNN_C;
    let (q_intra, q_out) = (m.q[Q_DPRNN + 2 * blk], m.q[Q_DPRNN + 2 * blk + 1]);
    // Intra: bidirectional across the bins, from zero.
    for (dir, g) in b.intra.iter().enumerate() {
        let mut hs = [0i16; DPRNN_C];
        let mut xin = [0i16; DPRNN_C];
        for step in 0..f {
            let fi = if dir == 0 { step } else { f - 1 - step };
            for ch in 0..c {
                xin[ch] = x[ch * f + fi];
            }
            gru(g, &xin, &mut hs, m.tanh, &mut s.vec_a, &mut s.vec_b);
            s.intra[fi * 2 * c + dir * c..fi * 2 * c + (dir + 1) * c].copy_from_slice(&hs);
        }
    }
    let mut fc = [0i16; DPRNN_C];
    let mut ln = [0i16; DPRNN_C];
    for fi in 0..f {
        matvec(
            &b.fc_intra,
            &s.intra[fi * 2 * c..(fi + 1) * 2 * c],
            &mut fc,
            false,
        );
        layer_norm(&fc, b.fc_intra.q, &b.ln_intra, &mut ln);
        for ch in 0..c {
            let a = rescale(x[ch * f + fi] as i32, qx, q_intra) as i32;
            let r = rescale(ln[ch] as i32, b.ln_intra.q, q_intra) as i32;
            x[ch * f + fi] = sat16((a + r) as i64);
        }
    }
    // Inter: a GRU cell across time per bin.
    let mut xin = [0i16; DPRNN_C];
    for fi in 0..f {
        for ch in 0..c {
            xin[ch] = x[ch * f + fi];
        }
        let hb = &mut h[fi * c..(fi + 1) * c];
        gru(&b.inter, &xin, hb, m.tanh, &mut s.vec_a, &mut s.vec_b);
        matvec(&b.fc_inter, hb, &mut fc, false);
        layer_norm(&fc, b.fc_inter.q, &b.ln_inter, &mut ln);
        for ch in 0..c {
            let a = rescale(x[ch * f + fi] as i32, q_intra, q_out) as i32;
            let r = rescale(ln[ch] as i32, b.ln_inter.q, q_out) as i32;
            x[ch * f + fi] = sat16((a + r) as i64);
        }
    }
    q_out
}

/// The multiplier taking an `n`-point DFT accumulator (Q30) to the scaled spectrum (Q30,
/// × 1/n): `round(2^32 / n)`, applied as `(acc · R) >> 32` (`|acc| ≤ n · 2^30`, so the
/// product stays below 2^63).
fn spec_mul(n: usize) -> i64 {
    let d = n as i64;
    ((1i64 << 32) + d / 2) / d
}

/// `10 · log10(v · 2^-frac)` in Q16 (at least `v = 1`).
fn db_q16(v: u64, frac: i32, log2: &[i32]) -> i64 {
    let l = log2_q16(v.max(1), frac, log2) as i64;
    shr_round(l * DB_PER_OCTAVE_Q16, 16)
}

/// A named intermediate tensor and its fractional bits (value = int · 2^-frac).
#[derive(Debug, Clone, Copy)]
pub enum Tensor<'a> {
    I16(&'a [i16], i32),
    I32(&'a [i32], i32),
}

/// Observes intermediates (host diagnostics, FPGA reference vectors); `|_, _| {}` for none.
pub type Probe<'p> = &'p mut dyn FnMut(&str, Tensor<'_>);

/// One frame: `pcm` (`hop` int16 samples, Q15) in, `out` (`hop` samples) written — the
/// enhanced signal [`crate::LATENCY_FRAMES`] frames back.
pub fn step(m: &Model<'_>, st: &mut State, pcm: &[i16], out: &mut [i16]) {
    step_with(m, st, pcm, out, &mut |_, _| {});
}

/// [`step`], reporting intermediates to `probe` under the names the f32 reference uses.
pub fn step_with(m: &Model<'_>, st: &mut State, pcm: &[i16], out: &mut [i16], probe: Probe<'_>) {
    let d: Dims = m.dims;
    let (n, hop, freqs, erb_bins, df_bins) = (d.n_fft, d.hop, d.freqs, d.erb_bins, d.df_bins);
    let s = &mut st.s;

    // ── STFT ──
    s.frame[..hop].copy_from_slice(&st.stft_tail[..hop]);
    s.frame[hop..n].copy_from_slice(&pcm[..hop]);
    st.stft_tail[..hop].copy_from_slice(&pcm[..hop]);
    // The windowed frame stays at Q30 (no rounding before the DFT).
    let mut xw = [0i32; max::N_FFT];
    for i in 0..n {
        xw[i] = s.frame[i] as i32 * m.window[i] as i32;
    }
    let rmul = spec_mul(n);
    let q3 = 3 * n / 4;
    for k in 0..freqs {
        // Q30 · Q15 over at most 320 terms: below 2^54. The phase index `k·i mod n` and
        // its quarter-turn `sin θ = cos(θ − π/2)` advance by `k` per sample.
        let (mut re, mut im) = (0i64, 0i64);
        let (mut a, mut b) = (0usize, q3);
        for &x in &xw[..n] {
            re += x as i64 * m.cos[a] as i64;
            im -= x as i64 * m.cos[b] as i64;
            a += k;
            if a >= n {
                a -= n;
            }
            b += k;
            if b >= n {
                b -= n;
            }
        }
        // Q45 → Q30, then × 1/n.
        s.spec[2 * k] = sat32(shr_round(shr_round(re, 15) * rmul, 32));
        s.spec[2 * k + 1] = sat32(shr_round(shr_round(im, 15) * rmul, 32));
    }

    // ── Features ──
    let q_erb = m.q[Q_ERB_FEAT];
    let q_df = m.q[Q_DF_FEAT];
    // `(db − μ) / 40` at scale 2^-q_erb: × round(2^(8 + q) / 40), >> 24.
    let k40 = ((1i64 << (8 + q_erb as i32)) + 20) / 40;
    let mut feat = [0i16; max::ERB];
    for j in 0..erb_bins {
        let db = if d.learned {
            // The bin's magnitude at Q31 (power Q60 << 2 < 2^63), then at Q39 `+ 1e-10`
            // (55).
            let (r, i) = (s.spec[2 * j] as i64, s.spec[2 * j + 1] as i64);
            let mag = isqrt(((r * r + i * i) as u64) << 2);
            db_q16((mag << 8) + 55, 39, m.log2)
        } else {
            // Band power at Q40: bin powers (Q60) >> 20, weighted (Q15); a full-scale band
            // stays below 2^62. Then `+ 1e-10` (110 at Q40).
            let mut acc = 0u64;
            for k in 0..freqs {
                let (r, i) = (s.spec[2 * k] as i64, s.spec[2 * k + 1] as i64);
                let p40 = ((r * r + i * i) >> 20) as u64;
                acc += p40 * m.erb_fb[k * erb_bins + j] as u64;
            }
            db_q16((acc >> 15) + 110, 40, m.log2)
        };
        let mu = shr_round(st.norm_erb[j] as i64 * ALPHA + db * ONE_MINUS_ALPHA, 15);
        st.norm_erb[j] = mu as i32;
        feat[j] = sat16(shr_round((db - mu) * k40, 24));
    }
    let mut df_feat = [0i16; 2 * max::DF];
    for k in 0..df_bins {
        let (r, i) = (s.spec[2 * k] as i64, s.spec[2 * k + 1] as i64);
        let mag = isqrt((r * r + i * i) as u64) as i64;
        let mu = shr_round(st.norm_spec[k] as i64 * ALPHA + mag * ONE_MINUS_ALPHA, 15);
        st.norm_spec[k] = mu as i32;
        // spec / sqrt(μ): Q30 / (Q15 · 2^15), at the feature scale.
        let den = (isqrt(mu.max(0) as u64) as i64).max(1) << 15;
        df_feat[k] = sat16(div_round(r << q_df, den));
        df_feat[df_bins + k] = sat16(div_round(i << q_df, den));
    }
    probe("spec", Tensor::I32(&s.spec[..2 * freqs], QS));
    probe("erb_feat", Tensor::I16(&feat[..erb_bins], q_erb as i32));
    probe("df_feat", Tensor::I16(&df_feat[..2 * df_bins], q_df as i32));

    // ── Encoder ──
    let [f0, f1, f2, f3] = d.enc_f();
    let mats = &m.mats;
    s.erb_in[..2 * erb_bins].copy_from_slice(&st.erb_buf[..2 * erb_bins]);
    s.erb_in[2 * erb_bins..3 * erb_bins].copy_from_slice(&feat[..erb_bins]);
    st.erb_buf[..2 * erb_bins].copy_from_slice(&s.erb_in[erb_bins..3 * erb_bins]);
    let mut enc_in = [0i16; 3 * max::ENC];
    for t in 0..3 {
        enc_in[t * d.enc_bins..(t + 1) * d.enc_bins]
            .copy_from_slice(&s.erb_in[t * erb_bins..t * erb_bins + d.enc_bins]);
    }
    let [e0, e1, e2, e3] = &mut s.e;
    conv(
        &mats.erb_conv0,
        &enc_in,
        (1, 3, d.enc_bins),
        (3, 3),
        1,
        1,
        1,
        e0,
        &mut s.col,
        true,
    );
    let dw_pw = |pair: &[Mat<'_>; 2],
                 x: &[i16],
                 f: usize,
                 stride: usize,
                 y: &mut [i16],
                 tmp: &mut [i16],
                 col: &mut [i16]| {
        let fo = conv(
            &pair[0],
            x,
            (64, 1, f),
            (1, 3),
            64,
            stride,
            1,
            tmp,
            col,
            false,
        );
        conv(&pair[1], tmp, (64, 1, fo), (1, 1), 1, 1, 0, y, col, true)
    };
    dw_pw(
        &mats.erb_conv[0],
        e0,
        f0,
        d.strides[0],
        e1,
        &mut s.tmp,
        &mut s.col,
    );
    dw_pw(
        &mats.erb_conv[1],
        e1,
        f1,
        d.strides[1],
        e2,
        &mut s.tmp,
        &mut s.col,
    );
    dw_pw(
        &mats.erb_conv[2],
        e2,
        f2,
        d.strides[2],
        e3,
        &mut s.tmp,
        &mut s.col,
    );
    probe("e0", Tensor::I16(&e0[..64 * f0], mats.erb_conv0.q as i32));
    probe(
        "e1",
        Tensor::I16(&e1[..64 * f1], mats.erb_conv[0][1].q as i32),
    );
    probe(
        "e2",
        Tensor::I16(&e2[..64 * f2], mats.erb_conv[1][1].q as i32),
    );
    probe(
        "e3",
        Tensor::I16(&e3[..64 * f3], mats.erb_conv[2][1].q as i32),
    );
    let mut q_e3 = mats.erb_conv[2][1].q;
    // The DPRNN stack runs on a copy: the decoder's skip uses e3 from before it.
    let mut e3d = [0i16; 64 * 16];
    e3d[..64 * f3].copy_from_slice(&e3[..64 * f3]);

    for blk in 0..d.dprnn {
        q_e3 = dprnn(
            m,
            blk,
            &mut e3d[..64 * f3],
            f3,
            &mut st.dprnn_h[blk],
            s,
            q_e3,
        );
    }

    for ch in 0..2 {
        for t in 0..2 {
            s.df_in[(ch * 3 + t) * df_bins..(ch * 3 + t + 1) * df_bins]
                .copy_from_slice(&st.df_buf[(ch * 2 + t) * df_bins..(ch * 2 + t + 1) * df_bins]);
        }
        s.df_in[(ch * 3 + 2) * df_bins..(ch * 3 + 3) * df_bins]
            .copy_from_slice(&df_feat[ch * df_bins..(ch + 1) * df_bins]);
        for t in 0..2 {
            let (src, dst) = ((ch * 3 + t + 1) * df_bins, (ch * 2 + t) * df_bins);
            st.df_buf[dst..dst + df_bins].copy_from_slice(&s.df_in[src..src + df_bins]);
        }
    }
    conv(
        &mats.df_conv0,
        &s.df_in,
        (2, 3, df_bins),
        (3, 3),
        1,
        1,
        1,
        &mut s.c0,
        &mut s.col,
        true,
    );
    let c1n = dw_pw(
        &mats.df_conv1,
        &s.c0,
        df_bins,
        2,
        &mut s.c1,
        &mut s.tmp,
        &mut s.col,
    );
    probe(
        "c0",
        Tensor::I16(&s.c0[..64 * df_bins], mats.df_conv0.q as i32),
    );
    probe(
        "c1",
        Tensor::I16(&s.c1[..64 * c1n], mats.df_conv1[1].q as i32),
    );
    let mut q_c1 = mats.df_conv1[1].q;
    for blk in d.dprnn..2 * d.dprnn {
        let mut c1 = [0i16; 64 * max::C1];
        c1[..64 * c1n].copy_from_slice(&s.c1[..64 * c1n]);
        q_c1 = dprnn(
            m,
            blk,
            &mut c1[..64 * c1n],
            c1n,
            &mut st.dprnn_h[blk],
            s,
            q_c1,
        );
        s.c1[..64 * c1n].copy_from_slice(&c1[..64 * c1n]);
    }

    // [64][F] → frequency-major, channel-minor.
    let flat = |x: &[i16], f: usize, y: &mut [i16]| {
        for i in 0..f {
            for c in 0..64 {
                y[i * 64 + c] = x[c * f + i];
            }
        }
    };
    let mut fl = [0i16; 64 * max::C1];
    flat(&s.c1, c1n, &mut fl);
    let mut cemb = [0i16; 512];
    grouped(&mats.df_fc_emb, &fl[..64 * c1n], &mut cemb, true);
    probe("cemb", Tensor::I16(&cemb, mats.df_fc_emb.q as i32));
    let q_comb = m.q[Q_COMB];
    let (emb_w, q_emb) = if let Some(mm) = &mats.erb_fc_emb {
        flat(&e3d, f3, &mut fl);
        grouped(mm, &fl[..64 * f3], &mut s.emb, true);
        (512, mm.q)
    } else {
        flat(&e3d, f3, &mut s.emb);
        (64 * f3, q_e3)
    };
    for i in 0..emb_w {
        s.x[i] = rescale(s.emb[i] as i32, q_emb, q_comb);
    }
    for i in 0..512 {
        s.x[emb_w + i] = rescale(cemb[i] as i32, mats.df_fc_emb.q, q_comb);
    }
    let mut v = [0i16; HIDDEN];
    grouped(&mats.emb_in, &s.x[..emb_w + 512], &mut v, true);
    probe("emb_in", Tensor::I16(&v, mats.emb_in.q as i32));
    let [h0, h1, h2, h3, h4] = &mut st.h;
    gru(&mats.emb_gru, &v, h0, m.tanh, &mut s.vec_a, &mut s.vec_b);
    probe("enc.emb_gru.gru.0.h", Tensor::I16(&h0[..], 15));
    grouped(&mats.emb_out, h0, &mut s.lsnr, true);
    probe("lsnr_emb", Tensor::I16(&s.lsnr, mats.emb_out.q as i32));

    // ── ERB decoder ──
    grouped(&mats.erb_dec_in, &s.lsnr, &mut v, true);
    gru(
        &mats.erb_dec_gru[0],
        &v,
        h1,
        m.tanh,
        &mut s.vec_a,
        &mut s.vec_b,
    );
    let h1c = *h1;
    gru(
        &mats.erb_dec_gru[1],
        &h1c,
        h2,
        m.tanh,
        &mut s.vec_a,
        &mut s.vec_b,
    );
    probe("erb_dec.emb_gru.gru.0.h", Tensor::I16(&h1[..], 15));
    probe("erb_dec.emb_gru.gru.1.h", Tensor::I16(&h2[..], 15));
    let mut dec = [0i16; 64 * 16];
    grouped(&mats.erb_dec_out, h2, &mut dec, true);
    let mut q_dec = mats.erb_dec_out.q;
    if let Some(mm) = &mats.erb_dec_emb {
        let mut t = [0i16; 512];
        t.copy_from_slice(&dec[..512]);
        grouped(mm, &t, &mut dec, true);
        q_dec = mm.q;
    }
    let skips = [
        (&s.e[3], f3, Q_D3),
        (&s.e[2], f2, Q_D2),
        (&s.e[1], f1, Q_D1),
        (&s.e[0], f0, Q_D0),
    ];
    // d (running) starts as the reshaped decoder embedding [F3][64] → [64][F3].
    let mut dcur = [0i16; 64 * max::ENC];
    let mut q_cur = q_dec;
    for c in 0..64 {
        for i in 0..f3 {
            dcur[c * f3 + i] = dec[i * 64 + c];
        }
    }
    let mut fcur = f3;
    for (stage, &(skip, fs, q_slot)) in skips.iter().enumerate() {
        debug_assert_eq!(fs, fcur);
        let pw = &mats.pathway[stage];
        let q_sum = m.q[q_slot];
        for c in 0..64 {
            for i in 0..fs {
                let p = row(pw, c, &[skip[c * fs + i]]).max(0);
                let a = rescale(p as i32, pw.q, q_sum) as i32;
                let b = rescale(dcur[c * fs + i] as i32, q_cur, q_sum) as i32;
                s.d[c * fs + i] = sat16((a + b) as i64);
            }
        }
        const SUMS: [&str; 4] = ["sum3", "sum2", "sum1", "sum0"];
        probe(SUMS[stage], Tensor::I16(&s.d[..64 * fs], q_sum as i32));
        if stage == 3 {
            break;
        }
        // Upsample (or not) into dcur.
        let (parts, pwise) = &mats.up[stage];
        let k = d.up[stage];
        let fu = k * fs;
        let mut u = [0i16; 64 * max::ENC];
        for (j, part) in parts.iter().take(k).enumerate() {
            let part = part.as_ref().unwrap();
            conv(
                part,
                &s.d,
                (64, 1, fs),
                (1, 3),
                64,
                1,
                1,
                &mut s.tmp2,
                &mut s.col,
                false,
            );
            for c in 0..64 {
                for i in 0..fs {
                    u[c * fu + k * i + j] = s.tmp2[c * fs + i];
                }
            }
        }
        conv(
            pwise,
            &u,
            (64, 1, fu),
            (1, 1),
            1,
            1,
            0,
            &mut dcur,
            &mut s.col,
            true,
        );
        q_cur = pwise.q;
        fcur = fu;
    }
    // Mask.
    let mut logit = [0i16; max::ENC];
    conv(
        &mats.conv0_out,
        &s.d,
        (64, 1, f0),
        (1, 3),
        1,
        1,
        1,
        &mut logit,
        &mut s.col,
        false,
    );
    let q_logit = mats.conv0_out.q;
    probe("mask_logit", Tensor::I16(&logit[..f0], q_logit as i32));
    let mut msk = [0i16; max::ENC];
    for i in 0..f0 {
        msk[i] = sigmoid_q15(logit[i] as i32, q_logit, m.tanh);
    }
    if d.learned {
        for i in 0..d.enc_bins {
            s.mask[i] = msk[i] as i32;
        }
        s.mask[d.enc_bins] = msk[d.enc_bins - 2] as i32;
    } else {
        for k in 0..freqs {
            let acc: i64 = (0..erb_bins)
                .map(|e| msk[e] as i64 * m.erb_inv[e * freqs + k] as i64)
                .sum();
            s.mask[k] = shr_round(acc, 15) as i32;
        }
    }
    probe("mask", Tensor::I32(&s.mask[..freqs], 15));
    let fsz = 2 * freqs;
    for i in 0..fsz {
        s.masked[i] = sat32(shr_round(st.mask_buf[i] as i64 * s.mask[i / 2] as i64, 15));
    }
    st.mask_buf.copy_within(fsz..LOOKAHEAD * fsz, 0);
    st.mask_buf[(LOOKAHEAD - 1) * fsz..LOOKAHEAD * fsz].copy_from_slice(&s.spec[..fsz]);

    // ── Deep-filter decoder ──
    grouped(&mats.df_dec_in, &s.lsnr, &mut v, true);
    gru(
        &mats.df_dec_gru[0],
        &v,
        h3,
        m.tanh,
        &mut s.vec_a,
        &mut s.vec_b,
    );
    let h3c = *h3;
    gru(
        &mats.df_dec_gru[1],
        &h3c,
        h4,
        m.tanh,
        &mut s.vec_a,
        &mut s.vec_b,
    );
    probe("df_dec.df_gru.gru.0.h", Tensor::I16(&h3[..], 15));
    probe("df_dec.df_gru.gru.1.h", Tensor::I16(&h4[..], 15));
    let mut skip = [0i16; HIDDEN];
    grouped(&mats.df_skip, &s.lsnr, &mut skip, false);
    let q_sum = m.q[Q_DFSUM];
    for j in 0..HIDDEN {
        let a = rescale(h4[j] as i32, 15, q_sum) as i32;
        let b = rescale(skip[j] as i32, mats.df_skip.q, q_sum) as i32;
        v[j] = sat16((a + b) as i64);
    }
    let nc = 2 * DF_ORDER;
    let mut pre = [0i16; max::DF * 2 * DF_ORDER];
    probe("df_sum", Tensor::I16(&v, q_sum as i32));
    grouped(&mats.df_out, &v, &mut pre, false);
    probe(
        "df_out_pre",
        Tensor::I16(&pre[..df_bins * nc], mats.df_out.q as i32),
    );
    // convp over [64][5][df]: the four buffered frames of c0, then this one.
    for c in 0..64 {
        let (bi, ci) = (c * 4 * df_bins, c * 5 * df_bins);
        s.convp_in[ci..ci + 4 * df_bins].copy_from_slice(&st.convp_buf[bi..bi + 4 * df_bins]);
        s.convp_in[ci + 4 * df_bins..ci + 5 * df_bins]
            .copy_from_slice(&s.c0[c * df_bins..(c + 1) * df_bins]);
        st.convp_buf[bi..bi + 4 * df_bins]
            .copy_from_slice(&s.convp_in[ci + df_bins..ci + 5 * df_bins]);
    }
    let mut cp1 = [0i16; 10 * max::DF];
    conv(
        &mats.convp1,
        &s.convp_in,
        (64, 5, df_bins),
        (5, 1),
        2,
        1,
        0,
        &mut cp1,
        &mut s.col,
        false,
    );
    conv(
        &mats.convp2,
        &cp1,
        (10, 1, df_bins),
        (1, 1),
        1,
        1,
        0,
        &mut s.cp,
        &mut s.col,
        true,
    );
    probe(
        "convp",
        Tensor::I16(&s.cp[..10 * df_bins], mats.convp2.q as i32),
    );
    let q_coef = m.q[Q_COEF];
    for i in 0..df_bins * nc {
        let t = tanh_q15(pre[i] as i32, mats.df_out.q, m.tanh) as i32;
        let a = rescale(t, 15, q_coef) as i32;
        let b = rescale(
            s.cp[(i % nc) * df_bins + i / nc] as i32,
            mats.convp2.q,
            q_coef,
        ) as i32;
        s.coefs[i] = sat16((a + b) as i64);
    }
    probe(
        "coefs",
        Tensor::I16(&s.coefs[..df_bins * nc], q_coef as i32),
    );
    let csz = df_bins * nc;
    let mut cdel = [0i16; max::DF * 2 * DF_ORDER];
    cdel[..csz].copy_from_slice(&st.coefs_buf[..csz]);
    st.coefs_buf.copy_within(csz..LOOKAHEAD * csz, 0);
    st.coefs_buf[(LOOKAHEAD - 1) * csz..LOOKAHEAD * csz].copy_from_slice(&s.coefs[..csz]);

    // The deep filter over the last five masked spectra.
    for k in 0..freqs {
        let at = |i: usize, c: usize| -> i64 {
            if i < DF_ORDER - 1 {
                st.dfspec_buf[i * fsz + 2 * k + c] as i64
            } else {
                s.masked[2 * k + c] as i64
            }
        };
        if k < df_bins {
            let (mut re, mut im) = (0i64, 0i64);
            for i in 0..DF_ORDER {
                let (sr, si) = (at(i, 0), at(i, 1));
                let (cr, ci) = (cdel[k * nc + 2 * i] as i64, cdel[k * nc + 2 * i + 1] as i64);
                re += sr * cr - si * ci;
                im += sr * ci + si * cr;
            }
            s.out_spec[2 * k] = sat32(shr_round(re, q_coef as i32));
            s.out_spec[2 * k + 1] = sat32(shr_round(im, q_coef as i32));
        } else {
            s.out_spec[2 * k] = at(LOOKAHEAD, 0) as i32;
            s.out_spec[2 * k + 1] = at(LOOKAHEAD, 1) as i32;
        }
    }
    st.dfspec_buf.copy_within(fsz..(DF_ORDER - 1) * fsz, 0);
    st.dfspec_buf[(DF_ORDER - 2) * fsz..(DF_ORDER - 1) * fsz].copy_from_slice(&s.masked[..fsz]);

    // ── Synthesis: inverse real DFT (×2 for the bins with a mirror), window, overlap-add ──
    for i in 0..n {
        // DC and Nyquist once with no imaginary part, the bins between twice; the phase
        // index `k·i mod n` advances by `i` per bin.
        let (zr0, zrn) = (s.out_spec[0] as i64, s.out_spec[2 * (freqs - 1)] as i64);
        let nyq = if i % 2 == 0 { 1 } else { -1 };
        let mut acc = zr0 * m.cos[0] as i64 + nyq * zrn * m.cos[0] as i64;
        let (mut a, mut b) = (i % n, (i + q3) % n);
        for k in 1..freqs - 1 {
            let (zr, zi) = (s.out_spec[2 * k] as i64, s.out_spec[2 * k + 1] as i64);
            acc += 2 * (zr * m.cos[a] as i64 - zi * m.cos[b] as i64);
            a += i;
            if a >= n {
                a -= n;
            }
            b += i;
            if b >= n {
                b -= n;
            }
        }
        // Q30 · Q15 → Q15, then the window (Q15).
        let y = shr_round(acc, QS);
        let yw = shr_round(y * m.window[i] as i64, 15);
        if i < hop {
            out[i] = sat16(st.ola[i] as i64 + yw);
        } else {
            st.ola[i - hop] = sat32(yw);
        }
    }
}
