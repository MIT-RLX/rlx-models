// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! The integer model file `rlx-dpdfnet-core` runs: calibrate on speech, quantize, write.
//!
//! Calibration runs the f32 [`Reference`] and records each tensor's peak magnitude; every
//! int16 tensor then gets the finest power-of-two scale that holds its peak with 25%
//! headroom. Weights are int8 per output row (symmetric); each row's bias goes into the
//! accumulator's units and its scale into a 31-bit multiplier and a shift
//! (`rlx_dpdfnet_core::fixed::requant`). The file layout is `rlx_dpdfnet_core::model`'s.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use rlx_dpdfnet_core::fixed::{LOG2_LEN, TANH_LEN};
use rlx_dpdfnet_core::model::{self as core_model, DF_ORDER, HIDDEN, MAGIC, VERSION};

use super::frames;
use super::reference::Reference;
use crate::layout::{ErbPath, Layout};
use crate::weights::{Arch, DPRNN_HIDDEN, Weights};

/// Peak magnitude per named tensor.
#[derive(Debug, Clone, Default)]
pub struct Calibration {
    pub peak: HashMap<String, f32>,
}

impl Calibration {
    fn add(&mut self, name: &str, v: &[f32]) {
        let m = v.iter().fold(0f32, |a, &b| a.max(b.abs()));
        let e = self.peak.entry(name.to_string()).or_insert(0.0);
        *e = e.max(m);
    }

    fn get(&self, name: &str) -> Result<f32> {
        match self.peak.get(name) {
            Some(&v) => Ok(v),
            None => bail!("calibration has no tensor `{name}`"),
        }
    }

    /// The scale exponent for `name` (see [`q_for`]).
    pub fn q(&self, name: &str) -> Result<i8> {
        Ok(q_for(self.get(name)?))
    }
}

/// The finest scale `2^-q` an int16 holds `peak · 1.25` at, `q` in `-4..=15`.
pub fn q_for(peak: f32) -> i8 {
    if peak <= 0.0 {
        return 15;
    }
    let q = (32767.0 / (f64::from(peak) * 1.25)).log2().floor();
    q.clamp(-4.0, 15.0) as i8
}

/// Run the reference over each clip (each from a fresh stream) and record every tensor's
/// peak, the input features' included.
pub fn calibrate(w: &Weights, clips: &[Vec<f32>]) -> Calibration {
    let r = Reference::new(w);
    let mut cal = Calibration::default();
    for clip in clips {
        let mut st = r.state();
        for (erb, df, sp) in frames(w, clip) {
            cal.add("erb_feat", &erb);
            cal.add("df_feat", &df);
            r.step(&mut st, &erb, &df, &sp, &mut |n, v| cal.add(n, v));
        }
    }
    cal
}

/// The speech the exporter calibrates on: the parity fixture's noisy speech at two levels,
/// and synthetic speech in noise, at the model's rate.
pub fn calibration_clips(w: &Weights, fixture: Option<&[f32]>) -> Vec<Vec<f32>> {
    let rate = w.arch.layout.sample_rate;
    let mut clips = vec![crate::cli::synthetic_noisy_speech_at(4.0, 11, rate)];
    if let Some(x) = fixture {
        clips.push(x.to_vec());
        clips.push(x.iter().map(|v| v * 0.3).collect());
    }
    clips
}

/// Little-endian words with padded byte arrays.
#[derive(Default)]
struct Writer {
    b: Vec<u8>,
}

impl Writer {
    fn pad(&mut self) {
        while !self.b.len().is_multiple_of(4) {
            self.b.push(0);
        }
    }
    fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }
    fn i8s(&mut self, v: &[i8]) {
        self.b.extend(v.iter().map(|&x| x as u8));
        self.pad();
    }
    fn u8s(&mut self, v: &[u8]) {
        self.b.extend_from_slice(v);
        self.pad();
    }
    fn i16s(&mut self, v: &[i16]) {
        for x in v {
            self.b.extend_from_slice(&x.to_le_bytes());
        }
        self.pad();
    }
    fn i32s(&mut self, v: &[i32]) {
        for x in v {
            self.b.extend_from_slice(&x.to_le_bytes());
        }
    }

    /// A quantized matrix: rows `[o][k]` row-major, bias `[o]` (or zeros), input scale
    /// `2^-qx`, output scale `2^-qy`. Weights are int8 for matrices of more than
    /// [`WIDE_LIMIT`] values (the big GRU projections), int16 otherwise.
    fn mat(&mut self, rows: &[f32], bias: Option<&[f32]>, o: usize, k: usize, qx: i8, qy: i8) {
        assert_eq!(rows.len(), o * k, "matrix {o}×{k}");
        assert!(
            k <= 512,
            "a {k}-long dot product could overflow the 32-bit accumulator"
        );
        let wide = o * k <= WIDE_LIMIT;
        let levels = if wide { 32767.0 } else { 127.0 };
        let (mut w8, mut w16) = (Vec::new(), Vec::new());
        let (mut b, mut mul, mut shift) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..o {
            let row = &rows[r * k..(r + 1) * k];
            let absmax = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = if absmax > 0.0 {
                f64::from(absmax) / levels
            } else {
                1.0
            };
            for &v in row {
                let q = (f64::from(v) / s).round().clamp(-levels, levels);
                if wide {
                    w16.push(q as i16);
                } else {
                    w8.push(q as i8);
                }
            }
            let bv = bias.map_or(0.0, |bb| f64::from(bb[r]));
            let bi = (bv * 2f64.powi(qx.into()) / s).round();
            if wide {
                // |acc| < 2^46 (`requant_wide`): at most 512 terms of 2^30, plus this.
                let bi = bi.clamp(-(1i64 << 45) as f64, (1i64 << 45) as f64) as i64;
                b.push(bi as i32);
                b.push((bi >> 32) as i32);
            } else {
                b.push(bi.clamp(-(1i64 << 30) as f64, (1i64 << 30) as f64) as i32);
            }
            let m = s * 2f64.powi(i32::from(qy) - i32::from(qx));
            let (mm, sh) = multiplier(m, if wide { 94 } else { 62 });
            mul.push(mm);
            shift.push(sh);
        }
        self.u32(o as u32);
        self.u32(k as u32);
        self.u32(i32::from(qy) as u32);
        if wide {
            self.u32(16);
            self.i16s(&w16);
        } else {
            self.u32(8);
            self.i8s(&w8);
        }
        self.i32s(&b);
        self.i32s(&mul);
        self.u8s(&shift);
    }
}

/// Matrices of at most this many weights are stored as int16.
pub const WIDE_LIMIT: usize = 65_536;

/// `m ≈ mul · 2^-shift` with `mul` in `[2^30, 2^31)` and `shift` in `1..=max_shift`.
fn multiplier(m: f64, max_shift: i32) -> (i32, u8) {
    if m <= 0.0 {
        return (0, 1);
    }
    let e = m.log2().floor() as i32;
    let mut s = 30 - e;
    let mut mm = (m * 2f64.powi(s)).round();
    if mm >= 2f64.powi(31) {
        mm /= 2.0;
        s -= 1;
    }
    if s > max_shift {
        mm = (m * 2f64.powi(max_shift)).round();
        s = max_shift;
    }
    assert!(s >= 1, "multiplier {m} too large");
    (mm as i32, s as u8)
}

/// `[in][out]` (a `weight_t`) → rows `[out][in]`.
fn transpose(w: &[f32], i: usize, o: usize) -> Vec<f32> {
    let mut t = vec![0f32; w.len()];
    for a in 0..i {
        for b in 0..o {
            t[b * i + a] = w[a * o + b];
        }
    }
    t
}

/// A GroupedLinear's `[G][in][out]` → rows `g·out + o`, each its group's `in` weights.
fn grouped_rows(w: &[f32], g: usize, i: usize, o: usize) -> Vec<f32> {
    let mut t = vec![0f32; w.len()];
    for gi in 0..g {
        for a in 0..i {
            for b in 0..o {
                t[(gi * o + b) * i + a] = w[(gi * i + a) * o + b];
            }
        }
    }
    t
}

/// Write the integer model for `w`, quantized with `cal`.
pub fn export(w: &Weights, cal: &Calibration) -> Result<Vec<u8>> {
    let r = Reference::new(w);
    let l: Layout = w.arch.layout;
    let learned = l.erb_path == ErbPath::Learned;
    let dprnn = w.arch.dprnn;
    let (layout_id, dims) = match l {
        Layout::WIDEBAND => (0u32, core_model::Dims::WIDEBAND),
        Layout::NARROWBAND => (1, core_model::Dims::NARROWBAND),
        _ => bail!("the embedded build supports the 16 kHz and 8 kHz layouts"),
    };
    ensure!(
        dims.dprnn == dprnn || (!learned && dprnn == 0),
        "layout {layout_id} with {dprnn} DPRNN blocks is not supported"
    );
    let p = |n: &str| r.param(n);
    let mut f = Writer::default();

    // Header and tables.
    f.u32(MAGIC);
    f.u32(VERSION);
    f.u32(layout_id);
    f.u32(dprnn as u32);
    let q15 = |v: f64| (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
    let win = crate::dsp::vorbis_window(l.n_fft);
    f.i16s(&win.iter().map(|&v| q15(f64::from(v))).collect::<Vec<_>>());
    let n = l.n_fft as f64;
    f.i16s(
        &(0..l.n_fft)
            .map(|m| q15((2.0 * std::f64::consts::PI * m as f64 / n).cos()))
            .collect::<Vec<_>>(),
    );
    f.i16s(
        &(0..TANH_LEN)
            .map(|i| q15((i as f64 / 256.0).tanh()))
            .collect::<Vec<_>>(),
    );
    f.i32s(
        &(0..LOG2_LEN)
            .map(|i| ((1.0 + i as f64 / 256.0).log2() * 65536.0).round() as i32)
            .collect::<Vec<_>>(),
    );
    if !learned {
        let fb = &w.get("erb_fb").data;
        let inv = p("erb_inv_fb");
        let peak = fb.iter().chain(inv).fold(0f32, |a, &v| a.max(v.abs()));
        ensure!(
            peak <= 1.0 + 1e-6,
            "ERB filterbank weight {peak} > 1 does not fit Q15"
        );
        f.i16s(&fb.iter().map(|&v| q15(f64::from(v))).collect::<Vec<_>>());
        f.i16s(&inv.iter().map(|&v| q15(f64::from(v))).collect::<Vec<_>>());
    }
    f.i32s(
        &w.erb_norm_init
            .iter()
            .map(|&v| (f64::from(v) * 65536.0).round() as i32)
            .collect::<Vec<_>>(),
    );
    f.i32s(
        &w.spec_norm_init
            .iter()
            .map(|&v| (f64::from(v) * 1_073_741_824.0).round() as i32)
            .collect::<Vec<_>>(),
    );

    // Scales of the element-wise ops.
    let blocks = Arch { layout: l, dprnn }.dprnn_blocks();
    let q_e3_plain = cal.q("enc.erb_conv3")?;
    let q_c1_plain = cal.q("enc.df_conv1")?;
    // A stack's output scale: its last block's, else the conv's.
    let stack_q = |first: usize, plain: i8| -> Result<i8> {
        if dprnn == 0 {
            Ok(plain)
        } else {
            cal.q(&format!("{}.x", blocks[first + dprnn - 1].0))
        }
    };
    let q_e3 = stack_q(0, q_e3_plain)?;
    let q_c1 = stack_q(dprnn, q_c1_plain)?;
    let emb_name = if learned { "emb" } else { "e3" };
    let emb_peak = if learned {
        cal.get("emb")?
    } else if dprnn == 0 {
        cal.get("e3")?
    } else {
        cal.get(&format!("{}.x", blocks[dprnn - 1].0))?
    };
    let _ = emb_name;
    let q_comb = q_for(emb_peak.max(cal.get("cemb")?));
    let mut qt = vec![0i8; core_model::q_len(dprnn)];
    qt[core_model::Q_ERB_FEAT] = cal.q("erb_feat")?;
    qt[core_model::Q_DF_FEAT] = cal.q("df_feat")?;
    qt[core_model::Q_COMB] = q_comb;
    qt[core_model::Q_D3] = cal.q("sum3")?;
    qt[core_model::Q_D2] = cal.q("sum2")?;
    qt[core_model::Q_D1] = cal.q("sum1")?;
    qt[core_model::Q_D0] = cal.q("sum0")?;
    qt[core_model::Q_DFSUM] = cal.q("df_sum")?;
    qt[core_model::Q_COEF] = cal.q("coefs")?;
    for (i, (name, _)) in blocks.iter().enumerate() {
        qt[core_model::Q_DPRNN + 2 * i] = cal.q(&format!("{name}.x_intra"))?;
        qt[core_model::Q_DPRNN + 2 * i + 1] = cal.q(&format!("{name}.x"))?;
    }
    f.i8s(&qt);

    // A GRU cell: projections `weight_*_t` `[in][3H]`; both at the gates' scale.
    let gru = |f: &mut Writer, layer: &str, input: usize, hid: usize, qx: i8| -> Result<()> {
        let qg = q_for(
            cal.get(&format!("{layer}.gx"))?
                .max(cal.get(&format!("{layer}.gh"))?),
        );
        let wih = transpose(p(&format!("{layer}.grucell.weight_ih_t")), input, 3 * hid);
        let whh = transpose(p(&format!("{layer}.grucell.weight_hh_t")), hid, 3 * hid);
        f.mat(
            &wih,
            Some(p(&format!("{layer}.grucell.bias_ih"))),
            3 * hid,
            input,
            qx,
            qg,
        );
        f.mat(
            &whh,
            Some(p(&format!("{layer}.grucell.bias_hh"))),
            3 * hid,
            hid,
            15,
            qg,
        );
        Ok(())
    };
    let linear_t = |f: &mut Writer, module: &str, i: usize, o: usize, qx: i8, qy: i8| {
        let wt = transpose(p(&format!("{module}.weight_t")), i, o);
        f.mat(&wt, Some(p(&format!("{module}.bias"))), o, i, qx, qy);
    };
    let ln = |f: &mut Writer, module: &str, qy: i8| {
        f.mat(
            p(&format!("{module}.weight")),
            Some(p(&format!("{module}.bias"))),
            DPRNN_HIDDEN,
            1,
            12,
            qy,
        );
    };
    let block = |f: &mut Writer, name: &str, qx: i8| -> Result<()> {
        let c = DPRNN_HIDDEN;
        let qg = q_for(
            cal.get(&format!("{name}.intra_gru.gx"))?
                .max(cal.get(&format!("{name}.intra_gru.gh"))?),
        );
        let per = 3 * c * c;
        let (wi, wh) = (
            p(&format!("{name}.intra_gru.w_ih")),
            p(&format!("{name}.intra_gru.w_hh")),
        );
        let (bi, bh) = (
            p(&format!("{name}.intra_gru.b_ih")),
            p(&format!("{name}.intra_gru.b_hh")),
        );
        for d in 0..2 {
            f.mat(
                &wi[d * per..(d + 1) * per],
                Some(&bi[d * 3 * c..(d + 1) * 3 * c]),
                3 * c,
                c,
                qx,
                qg,
            );
            f.mat(
                &wh[d * per..(d + 1) * per],
                Some(&bh[d * 3 * c..(d + 1) * 3 * c]),
                3 * c,
                c,
                15,
                qg,
            );
        }
        let q_fc = cal.q(&format!("{name}.fc_intra"))?;
        linear_t(f, &format!("{name}.fc_intra"), 2 * c, c, 15, q_fc);
        ln(
            f,
            &format!("{name}.ln_intra"),
            cal.q(&format!("{name}.ln_intra"))?,
        );
        let q_xi = cal.q(&format!("{name}.x_intra"))?;
        gru(f, &format!("{name}.inter_gru"), c, c, q_xi)?;
        let q_fi = cal.q(&format!("{name}.fc_inter"))?;
        linear_t(f, &format!("{name}.fc_inter"), c, c, 15, q_fi);
        ln(
            f,
            &format!("{name}.ln_inter"),
            cal.q(&format!("{name}.ln_inter"))?,
        );
        Ok(())
    };
    let grouped = |f: &mut Writer, module: &str, input: usize, qx: i8, qy: i8| {
        let wv = p(&format!("{module}.weight"));
        let b = p(&format!("{module}.bias"));
        let (o_tot, len) = (b.len(), wv.len());
        let g = input * o_tot / len;
        let (i, o) = (input / g, o_tot / g);
        f.mat(&grouped_rows(wv, g, i, o), Some(b), o_tot, i, qx, qy);
    };
    let conv = |f: &mut Writer, module: &str, o: usize, k: usize, bias: bool, qx: i8, qy: i8| {
        let b = bias.then(|| p(&format!("{module}.bias")));
        f.mat(p(&format!("{module}.weight")), b, o, k, qx, qy);
    };

    // Encoder, ERB stack.
    let q_e = [cal.q("e0")?, cal.q("e1")?, cal.q("e2")?, cal.q("e3")?];
    conv(
        &mut f,
        "enc.erb_conv0.1",
        64,
        9,
        true,
        qt[core_model::Q_ERB_FEAT],
        q_e[0],
    );
    for i in 0..3 {
        let m = format!("enc.erb_conv{}", i + 1);
        let q_dw = cal.q(&format!("{m}.dw"))?;
        conv(&mut f, &format!("{m}.0"), 64, 3, false, q_e[i], q_dw);
        conv(&mut f, &format!("{m}.1"), 64, 64, true, q_dw, q_e[i + 1]);
    }
    let mut qx = q_e[3];
    for (name, _) in blocks.iter().take(dprnn) {
        block(&mut f, name, qx)?;
        qx = cal.q(&format!("{name}.x"))?;
    }
    // Encoder, deep-filter stack.
    let q_c0 = cal.q("c0")?;
    conv(
        &mut f,
        "enc.df_conv0",
        64,
        18,
        true,
        qt[core_model::Q_DF_FEAT],
        q_c0,
    );
    let q_dw = cal.q("enc.df_conv1.dw")?;
    conv(&mut f, "enc.df_conv1.0", 64, 3, false, q_c0, q_dw);
    conv(&mut f, "enc.df_conv1.1", 64, 64, true, q_dw, q_c1_plain);
    let mut qx = q_c1_plain;
    for (name, _) in blocks.iter().skip(dprnn).take(dprnn) {
        block(&mut f, name, qx)?;
        qx = cal.q(&format!("{name}.x"))?;
    }
    let c1 = l.c1_bins();
    let f3 = l.e3_bins();
    let q_cemb = cal.q("cemb")?;
    grouped(&mut f, "enc.df_fc_emb.0", 64 * c1, q_c1, q_cemb);
    if learned {
        grouped(&mut f, "enc.erb_fc_emb.0", 64 * f3, q_e3, cal.q("emb")?);
    }
    let emb_w = if learned { 512 } else { 64 * f3 };
    let q_emb_in = cal.q("emb_in")?;
    grouped(
        &mut f,
        "enc.emb_gru.linear_in.0",
        emb_w + 512,
        q_comb,
        q_emb_in,
    );
    gru(&mut f, "enc.emb_gru.gru.0", HIDDEN, HIDDEN, q_emb_in)?;
    let q_lsnr = cal.q("lsnr_emb")?;
    grouped(&mut f, "enc.emb_gru.linear_out.0", HIDDEN, 15, q_lsnr);

    // ERB decoder.
    let q_di = cal.q("erb_dec_in")?;
    grouped(&mut f, "erb_dec.emb_gru.linear_in.0", 512, q_lsnr, q_di);
    gru(&mut f, "erb_dec.emb_gru.gru.0", HIDDEN, HIDDEN, q_di)?;
    gru(&mut f, "erb_dec.emb_gru.gru.1", HIDDEN, HIDDEN, 15)?;
    let q_do = cal.q("erb_dec_out")?;
    grouped(&mut f, "erb_dec.emb_gru.linear_out.0", HIDDEN, 15, q_do);
    if learned {
        grouped(
            &mut f,
            "erb_dec.erb_fc_emb.0",
            512,
            q_do,
            cal.q("erb_dec_emb")?,
        );
    }
    for (k, skip_q) in [(3usize, q_e[3]), (2, q_e[2]), (1, q_e[1]), (0, q_e[0])] {
        let m = format!("erb_dec.conv{k}p.0");
        conv(
            &mut f,
            &m,
            64,
            1,
            true,
            skip_q,
            cal.q(&format!("erb_dec.conv{k}p"))?,
        );
    }
    for (stage, (module, sum)) in [
        ("erb_dec.convt3", "sum3"),
        ("erb_dec.convt2", "sum2"),
        ("erb_dec.convt1", "sum1"),
    ]
    .into_iter()
    .enumerate()
    {
        let k = l.up[stage];
        let q_in = cal.q(sum)?;
        let q_parts = cal.q(&format!("{module}.parts"))?;
        if k == 1 {
            conv(&mut f, &format!("{module}.0"), 64, 3, false, q_in, q_parts);
        } else {
            for j in 0..k {
                conv(
                    &mut f,
                    &format!("{module}.0.convs.{j}"),
                    64,
                    3,
                    false,
                    q_in,
                    q_parts,
                );
            }
        }
        conv(
            &mut f,
            &format!("{module}.1"),
            64,
            64,
            true,
            q_parts,
            cal.q(module)?,
        );
    }
    conv(
        &mut f,
        "erb_dec.conv0_out.0",
        1,
        64 * 3,
        true,
        cal.q("sum0")?,
        cal.q("mask_logit")?,
    );

    // Deep-filter decoder.
    let q_dfi = cal.q("df_dec_in")?;
    grouped(&mut f, "df_dec.df_gru.linear_in.0", 512, q_lsnr, q_dfi);
    gru(&mut f, "df_dec.df_gru.gru.0", HIDDEN, HIDDEN, q_dfi)?;
    gru(&mut f, "df_dec.df_gru.gru.1", HIDDEN, HIDDEN, 15)?;
    grouped(&mut f, "df_dec.df_skip", 512, q_lsnr, cal.q("df_skip")?);
    grouped(
        &mut f,
        "df_dec.df_out.0",
        HIDDEN,
        cal.q("df_sum")?,
        cal.q("df_out_pre")?,
    );
    let q_cp1 = cal.q("convp1")?;
    conv(&mut f, "df_dec.df_convp.1", 10, 32 * 5, false, q_c0, q_cp1);
    conv(
        &mut f,
        "df_dec.df_convp.2",
        10,
        10,
        true,
        q_cp1,
        cal.q("convp")?,
    );
    let _ = DF_ORDER;

    let blob = f.b;
    // The core must read back exactly this.
    rlx_dpdfnet_core::model::Model::parse(&aligned(&blob))
        .map_err(|e| anyhow::anyhow!("written model does not parse: {e:?}"))?;
    Ok(blob)
}

/// `bytes` copied to a 4-byte-aligned buffer.
pub fn aligned(bytes: &[u8]) -> AlignedBytes {
    let mut words = vec![0u32; bytes.len().div_ceil(4)];
    // SAFETY: `words` holds at least `bytes.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len());
    }
    AlignedBytes {
        words,
        len: bytes.len(),
    }
}

/// A byte buffer that starts on a word boundary.
pub struct AlignedBytes {
    words: Vec<u32>,
    len: usize,
}

impl std::ops::Deref for AlignedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `words` holds `len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }
}
