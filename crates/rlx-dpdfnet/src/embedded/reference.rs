// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! The network one frame of one stream at a time in scalar f32, every op written out.
//!
//! This is the specification the integer core (`rlx-dpdfnet-core`) follows step by step,
//! and the place its fixed-point formats are calibrated from (`observe`). It is checked
//! against the compiled graph ([`crate::graph::build_graph`] at `B = T = 1`), so it inherits
//! that graph's parity with Ceva's export.

use std::collections::HashMap;

use crate::graph::{DF_ORDER, HIDDEN, LOOKAHEAD};
use crate::layout::{ErbPath, Layout};
use crate::weights::{DPRNN_HIDDEN, Precision, Weights};

/// The f32 weights by name, plus the sizes the step needs.
pub struct Reference {
    w: HashMap<String, Vec<f32>>,
    pub layout: Layout,
    pub dprnn: usize,
}

/// One stream's carried state, as [`crate::graph::state_specs`] lists it for `B = 1`.
#[derive(Clone)]
pub struct RefState {
    /// `[2][erb_bins]`: the last two frames of ERB features.
    pub erb_buf: Vec<f32>,
    /// `[2 ch][2 t][df_bins]`.
    pub df_buf: Vec<f32>,
    /// The five 256-wide GRU states.
    pub h: [Vec<f32>; 5],
    /// `[64][4][df_bins]`: the last four frames of `c0`.
    pub convp_buf: Vec<f32>,
    /// `[2][freqs][2]`: spectra waiting for their mask.
    pub mask_buf: Vec<f32>,
    /// `[2][df_bins][10]`: coefficients waiting for their spectrum.
    pub coefs_buf: Vec<f32>,
    /// `[4][freqs][2]`: masked spectra the deep filter reaches back to.
    pub dfspec_buf: Vec<f32>,
    /// Per DPRNN block (ERB stack first): `[bins][64]`.
    pub dprnn_h: Vec<Vec<f32>>,
}

/// Input `[C][T][F]` through a conv with weight `[O][C/g][kt][kf]` → `[O][F_out]` for the
/// one output frame the last `kt` input frames give. Frequency padded with zeros by `pad`.
#[allow(clippy::too_many_arguments)]
pub fn conv(
    x: &[f32],
    (c, t, f): (usize, usize, usize),
    w: &[f32],
    (o, kt, kf): (usize, usize, usize),
    groups: usize,
    stride: usize,
    pad: usize,
    bias: Option<&[f32]>,
) -> (Vec<f32>, usize) {
    let fo = (f + 2 * pad - kf) / stride + 1;
    let (cg, og) = (c / groups, o / groups);
    let t0 = t - kt;
    let mut y = vec![0f32; o * fo];
    for oc in 0..o {
        let g = oc / og;
        for j in 0..fo {
            let mut acc = bias.map_or(0.0, |b| b[oc]);
            for ci in 0..cg {
                let cin = g * cg + ci;
                for dt in 0..kt {
                    for df in 0..kf {
                        let fi = (j * stride + df) as isize - pad as isize;
                        if fi < 0 || fi >= f as isize {
                            continue;
                        }
                        let xv = x[(cin * t + t0 + dt) * f + fi as usize];
                        acc += w[((oc * cg + ci) * kt + dt) * kf + df] * xv;
                    }
                }
            }
            y[oc * fo + j] = acc;
        }
    }
    (y, fo)
}

fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.0);
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

impl Reference {
    pub fn new(weights: &Weights) -> Self {
        let spec = weights.net_spec(Precision::F32);
        let w = weights
            .graph_params(Precision::F32)
            .into_iter()
            .map(|(n, _, p)| (n, p.to_f32()))
            .collect();
        Self {
            w,
            layout: spec.layout,
            dprnn: spec.dprnn,
        }
    }

    pub fn param(&self, name: &str) -> &[f32] {
        self.w
            .get(name)
            .unwrap_or_else(|| panic!("no param {name}"))
    }

    pub fn state(&self) -> RefState {
        let l = self.layout;
        let blocks = crate::weights::Arch {
            layout: l,
            dprnn: self.dprnn,
        }
        .dprnn_blocks();
        RefState {
            erb_buf: vec![0.0; 2 * l.erb_bins],
            df_buf: vec![0.0; 2 * 2 * l.df_bins],
            h: std::array::from_fn(|_| vec![0.0; HIDDEN]),
            convp_buf: vec![0.0; 64 * 4 * l.df_bins],
            mask_buf: vec![0.0; LOOKAHEAD * l.freqs * 2],
            coefs_buf: vec![0.0; LOOKAHEAD * l.df_bins * 2 * DF_ORDER],
            dfspec_buf: vec![0.0; (DF_ORDER - 1) * l.freqs * 2],
            dprnn_h: blocks
                .iter()
                .map(|(_, bins)| vec![0.0; bins * DPRNN_HIDDEN])
                .collect(),
        }
    }

    /// `x · W + b` for `W` `[in, out]` (a GRU matrix or a linear's `weight_t`).
    fn linear(&self, x: &[f32], w: &str, b: &str) -> Vec<f32> {
        let (w, b) = (self.param(w), self.param(b));
        let o = b.len();
        let mut y = b.to_vec();
        for (i, &xv) in x.iter().enumerate() {
            let row = &w[i * o..(i + 1) * o];
            for (yv, &wv) in y.iter_mut().zip(row) {
                *yv += xv * wv;
            }
        }
        y
    }

    /// GroupedLinear: weight `[G, in, out]`, `y[g·out + o] = Σ x[g·in + i]·w[g][i][o] + b`.
    fn grouped_linear(&self, x: &[f32], module: &str) -> Vec<f32> {
        self.grouped_linear_raw(x, module)
    }

    fn grouped_linear_raw(&self, x: &[f32], module: &str) -> Vec<f32> {
        let w = self.param(&format!("{module}.weight"));
        let b = self.param(&format!("{module}.bias"));
        let o_total = b.len();
        let g = grouped_groups(w.len(), x.len(), o_total);
        let (i_n, o_n) = (x.len() / g, o_total / g);
        let mut y = b.to_vec();
        for gi in 0..g {
            for i in 0..i_n {
                let xv = x[gi * i_n + i];
                let row = &w[(gi * i_n + i) * o_n..(gi * i_n + i + 1) * o_n];
                for o in 0..o_n {
                    y[gi * o_n + o] += xv * row[o];
                }
            }
        }
        y
    }

    /// One PyTorch GRUCell step: gates `r, z, n`; `n = tanh(x_n + r·(W_hn h + b_hn))`,
    /// `h' = (h − n)·z + n`.
    fn gru_cell(&self, x: &[f32], h: &mut [f32], layer: &str, obs: &mut dyn FnMut(&str, &[f32])) {
        let gx = self.linear(
            x,
            &format!("{layer}.grucell.weight_ih_t"),
            &format!("{layer}.grucell.bias_ih"),
        );
        let gh = self.linear(
            h,
            &format!("{layer}.grucell.weight_hh_t"),
            &format!("{layer}.grucell.bias_hh"),
        );
        obs(&format!("{layer}.gx"), &gx);
        obs(&format!("{layer}.gh"), &gh);
        let hid = h.len();
        for j in 0..hid {
            let r = sigmoid(gx[j] + gh[j]);
            let z = sigmoid(gx[hid + j] + gh[hid + j]);
            let n = (gx[2 * hid + j] + r * gh[2 * hid + j]).tanh();
            h[j] = (h[j] - n) * z + n;
        }
        obs(&format!("{layer}.h"), h);
    }

    /// Depthwise (1×3, `groups = 64`, frequency stride `s`) then pointwise + bias, ReLU.
    fn dw_pw(
        &self,
        x: &[f32],
        f: usize,
        module: &str,
        s: usize,
        obs: &mut dyn FnMut(&str, &[f32]),
    ) -> (Vec<f32>, usize) {
        let (d, fo) = conv(
            x,
            (64, 1, f),
            self.param(&format!("{module}.0.weight")),
            (64, 1, 3),
            64,
            s,
            1,
            None,
        );
        let (mut y, fo) = conv(
            &d,
            (64, 1, fo),
            self.param(&format!("{module}.1.weight")),
            (64, 1, 1),
            1,
            1,
            0,
            Some(self.param(&format!("{module}.1.bias"))),
        );
        relu(&mut y);
        obs(&format!("{module}.dw"), &d);
        obs(module, &y);
        (y, fo)
    }

    /// `k` depthwise 1×3 convs interleaved along frequency, then pointwise + bias, ReLU.
    fn upsample(
        &self,
        x: &[f32],
        f: usize,
        module: &str,
        k: usize,
        obs: &mut dyn FnMut(&str, &[f32]),
    ) -> (Vec<f32>, usize) {
        if k == 1 {
            let (y, fo) = self.dw_pw(x, f, module, 1, &mut |n, v| {
                let n = n.replace(".dw", ".parts");
                obs(&n, v)
            });
            return (y, fo);
        }
        let parts: Vec<Vec<f32>> = (0..k)
            .map(|j| {
                conv(
                    x,
                    (64, 1, f),
                    self.param(&format!("{module}.0.convs.{j}.weight")),
                    (64, 1, 3),
                    64,
                    1,
                    1,
                    None,
                )
                .0
            })
            .collect();
        for p in &parts {
            obs(&format!("{module}.parts"), p);
        }
        let fu = k * f;
        let mut u = vec![0f32; 64 * fu];
        for c in 0..64 {
            for i in 0..f {
                for (j, p) in parts.iter().enumerate() {
                    u[c * fu + k * i + j] = p[c * f + i];
                }
            }
        }
        let (mut y, _) = conv(
            &u,
            (64, 1, fu),
            self.param(&format!("{module}.1.weight")),
            (64, 1, 1),
            1,
            1,
            0,
            Some(self.param(&format!("{module}.1.bias"))),
        );
        relu(&mut y);
        obs(module, &y);
        (y, fu)
    }

    /// Per-channel scale and shift, ReLU (`conv{k}p`).
    fn pathway(&self, x: &[f32], f: usize, module: &str) -> Vec<f32> {
        let w = self.param(&format!("{module}.0.weight"));
        let b = self.param(&format!("{module}.0.bias"));
        let mut y = vec![0f32; 64 * f];
        for c in 0..64 {
            for i in 0..f {
                y[c * f + i] = (x[c * f + i] * w[c] + b[c]).max(0.0);
            }
        }
        y
    }

    fn layer_norm(&self, x: &mut [f32], module: &str) {
        let g = self.param(&format!("{module}.weight"));
        let b = self.param(&format!("{module}.bias"));
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for (i, v) in x.iter_mut().enumerate() {
            *v = (*v - mean) * inv * g[i] + b[i];
        }
    }

    /// One dual-path block on `x` `[64][F]` (one frame), with its per-bin state `[F][64]`.
    fn dprnn(
        &self,
        x: &mut [f32],
        f: usize,
        h: &mut [f32],
        blk: &str,
        obs: &mut dyn FnMut(&str, &[f32]),
    ) {
        let c = DPRNN_HIDDEN;
        // Intra: a bidirectional GRU across the bins, from zero.
        let wih = self.param(&format!("{blk}.intra_gru.w_ih"));
        let whh = self.param(&format!("{blk}.intra_gru.w_hh"));
        let bih = self.param(&format!("{blk}.intra_gru.b_ih"));
        let bhh = self.param(&format!("{blk}.intra_gru.b_hh"));
        let per = 3 * c * c;
        let mut y = vec![0f32; f * 2 * c];
        for d in 0..2 {
            let (wi, wh) = (&wih[d * per..(d + 1) * per], &whh[d * per..(d + 1) * per]);
            let (bi, bh) = (
                &bih[d * 3 * c..(d + 1) * 3 * c],
                &bhh[d * 3 * c..(d + 1) * 3 * c],
            );
            let mut hs = vec![0f32; c];
            for step in 0..f {
                let fi = if d == 0 { step } else { f - 1 - step };
                let xin: Vec<f32> = (0..c).map(|ch| x[ch * f + fi]).collect();
                // Row-major `[3c][c]` (rows = outputs).
                let mv = |m: &[f32], b: &[f32], v: &[f32]| -> Vec<f32> {
                    (0..3 * c)
                        .map(|r| b[r] + (0..c).map(|k| m[r * c + k] * v[k]).sum::<f32>())
                        .collect()
                };
                let gx = mv(wi, bi, &xin);
                let gh = mv(wh, bh, &hs);
                obs(&format!("{blk}.intra_gru.gx"), &gx);
                obs(&format!("{blk}.intra_gru.gh"), &gh);
                for j in 0..c {
                    let r = sigmoid(gx[j] + gh[j]);
                    let z = sigmoid(gx[c + j] + gh[c + j]);
                    let n = (gx[2 * c + j] + r * gh[2 * c + j]).tanh();
                    hs[j] = (hs[j] - n) * z + n;
                }
                y[fi * 2 * c + d * c..fi * 2 * c + (d + 1) * c].copy_from_slice(&hs);
            }
        }
        obs(&format!("{blk}.intra"), &y);
        for fi in 0..f {
            let mut v = self.linear(
                &y[fi * 2 * c..(fi + 1) * 2 * c],
                &format!("{blk}.fc_intra.weight_t"),
                &format!("{blk}.fc_intra.bias"),
            );
            obs(&format!("{blk}.fc_intra"), &v);
            self.layer_norm(&mut v, &format!("{blk}.ln_intra"));
            obs(&format!("{blk}.ln_intra"), &v);
            for ch in 0..c {
                x[ch * f + fi] += v[ch];
            }
        }
        obs(&format!("{blk}.x_intra"), x);
        // Inter: a GRUCell across time for each bin, its state carried.
        for fi in 0..f {
            let xin: Vec<f32> = (0..c).map(|ch| x[ch * f + fi]).collect();
            let hb = &mut h[fi * c..(fi + 1) * c];
            self.gru_cell(&xin, hb, &format!("{blk}.inter_gru"), obs);
            let mut v = self.linear(
                hb,
                &format!("{blk}.fc_inter.weight_t"),
                &format!("{blk}.fc_inter.bias"),
            );
            obs(&format!("{blk}.fc_inter"), &v);
            self.layer_norm(&mut v, &format!("{blk}.ln_inter"));
            obs(&format!("{blk}.ln_inter"), &v);
            for ch in 0..c {
                x[ch * f + fi] += v[ch];
            }
        }
        obs(&format!("{blk}.x"), x);
    }

    /// One frame: ERB features `[erb_bins]`, deep-filter features `[2][df_bins]` (re plane,
    /// im plane) and the spectrum `[freqs][2]` (× `wnorm`) → the enhanced spectrum
    /// `[freqs][2]` at the STFT's scale, [`LOOKAHEAD`] frames late.
    pub fn step(
        &self,
        st: &mut RefState,
        erb_feat: &[f32],
        df_feat: &[f32],
        spec: &[f32],
        obs: &mut dyn FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let l = self.layout;
        let (erb_bins, df_bins, freqs) = (l.erb_bins, l.df_bins, l.freqs);
        let learned = l.erb_path == ErbPath::Learned;
        let blocks = crate::weights::Arch {
            layout: l,
            dprnn: self.dprnn,
        }
        .dprnn_blocks();

        // ── Encoder ──
        let mut erb_in = st.erb_buf.clone();
        erb_in.extend_from_slice(erb_feat);
        st.erb_buf.copy_from_slice(&erb_in[erb_bins..]);
        let enc_in: Vec<f32> = (0..3)
            .flat_map(|t| erb_in[t * erb_bins..t * erb_bins + l.enc_bins].to_vec())
            .collect();
        let (mut e0, f0) = conv(
            &enc_in,
            (1, 3, l.enc_bins),
            self.param("enc.erb_conv0.1.weight"),
            (64, 3, 3),
            1,
            1,
            1,
            Some(self.param("enc.erb_conv0.1.bias")),
        );
        relu(&mut e0);
        obs("e0", &e0);
        let (e1, f1) = self.dw_pw(&e0, f0, "enc.erb_conv1", l.strides[0], obs);
        obs("e1", &e1);
        let (e2, f2) = self.dw_pw(&e1, f1, "enc.erb_conv2", l.strides[1], obs);
        obs("e2", &e2);
        let (e3, f3) = self.dw_pw(&e2, f2, "enc.erb_conv3", l.strides[2], obs);
        obs("e3", &e3);
        let mut e3d = e3.clone();
        for i in 0..self.dprnn {
            let (name, _) = &blocks[i];
            self.dprnn(&mut e3d, f3, &mut st.dprnn_h[i], name, obs);
        }

        // df_in [2 ch][3 t][df_bins]: buffer's two frames per channel, then the new one.
        let mut df_in = vec![0f32; 2 * 3 * df_bins];
        for ch in 0..2 {
            for t in 0..2 {
                df_in[(ch * 3 + t) * df_bins..(ch * 3 + t + 1) * df_bins].copy_from_slice(
                    &st.df_buf[(ch * 2 + t) * df_bins..(ch * 2 + t + 1) * df_bins],
                );
            }
            df_in[(ch * 3 + 2) * df_bins..(ch * 3 + 3) * df_bins]
                .copy_from_slice(&df_feat[ch * df_bins..(ch + 1) * df_bins]);
        }
        for ch in 0..2 {
            for t in 0..2 {
                st.df_buf[(ch * 2 + t) * df_bins..(ch * 2 + t + 1) * df_bins].copy_from_slice(
                    &df_in[(ch * 3 + t + 1) * df_bins..(ch * 3 + t + 2) * df_bins],
                );
            }
        }
        let (mut c0, fc0) = conv(
            &df_in,
            (2, 3, df_bins),
            self.param("enc.df_conv0.weight"),
            (64, 3, 3),
            1,
            1,
            1,
            Some(self.param("enc.df_conv0.bias")),
        );
        relu(&mut c0);
        obs("c0", &c0);
        let (mut c1, fc1) = self.dw_pw(&c0, fc0, "enc.df_conv1", 2, obs);
        obs("c1", &c1);
        for i in self.dprnn..2 * self.dprnn {
            let (name, _) = &blocks[i];
            self.dprnn(&mut c1, fc1, &mut st.dprnn_h[i], name, obs);
        }

        // [64][F] → frequency-major, channel-minor.
        let flat = |x: &[f32], f: usize| -> Vec<f32> {
            (0..f)
                .flat_map(|i| (0..64).map(move |c| x[c * f + i]))
                .collect()
        };
        let mut cemb = self.grouped_linear(&flat(&c1, fc1), "enc.df_fc_emb.0");
        relu(&mut cemb);
        obs("cemb", &cemb);
        let mut emb = flat(&e3d, f3);
        if learned {
            emb = self.grouped_linear(&emb, "enc.erb_fc_emb.0");
            relu(&mut emb);
            obs("emb", &emb);
        }
        let mut comb = emb;
        comb.extend_from_slice(&cemb);
        let mut x = self.grouped_linear(&comb, "enc.emb_gru.linear_in.0");
        relu(&mut x);
        obs("emb_in", &x);
        let [h0, h1, h2, h3, h4] = &mut st.h;
        self.gru_cell(&x, h0, "enc.emb_gru.gru.0", obs);
        let mut lsnr = self.grouped_linear(h0, "enc.emb_gru.linear_out.0");
        relu(&mut lsnr);
        obs("lsnr_emb", &lsnr);

        // ── ERB decoder ──
        let mut x = self.grouped_linear(&lsnr, "erb_dec.emb_gru.linear_in.0");
        relu(&mut x);
        obs("erb_dec_in", &x);
        self.gru_cell(&x, h1, "erb_dec.emb_gru.gru.0", obs);
        self.gru_cell(&h1.clone(), h2, "erb_dec.emb_gru.gru.1", obs);
        let mut x = self.grouped_linear(h2, "erb_dec.emb_gru.linear_out.0");
        relu(&mut x);
        obs("erb_dec_out", &x);
        if learned {
            x = self.grouped_linear(&x, "erb_dec.erb_fc_emb.0");
            relu(&mut x);
            obs("erb_dec_emb", &x);
        }
        // [F3][64] → [64][F3].
        let d3_in: Vec<f32> = (0..64)
            .flat_map(|c| (0..f3).map(move |i| (c, i)))
            .map(|(c, i)| x[i * 64 + c])
            .collect();
        let mut d3 = self.pathway(&e3, f3, "erb_dec.conv3p");
        obs("erb_dec.conv3p", &d3);
        d3.iter_mut().zip(&d3_in).for_each(|(a, b)| *a += b);
        obs("sum3", &d3);
        let (d3, fd3) = self.upsample(&d3, f3, "erb_dec.convt3", l.up[0], obs);
        let mut d2 = self.pathway(&e2, f2, "erb_dec.conv2p");
        obs("erb_dec.conv2p", &d2);
        assert_eq!(fd3, f2);
        d2.iter_mut().zip(&d3).for_each(|(a, b)| *a += b);
        obs("sum2", &d2);
        let (d2, fd2) = self.upsample(&d2, f2, "erb_dec.convt2", l.up[1], obs);
        let mut d1 = self.pathway(&e1, f1, "erb_dec.conv1p");
        obs("erb_dec.conv1p", &d1);
        assert_eq!(fd2, f1);
        d1.iter_mut().zip(&d2).for_each(|(a, b)| *a += b);
        obs("sum1", &d1);
        let (d1, fd1) = self.upsample(&d1, f1, "erb_dec.convt1", l.up[2], obs);
        let mut d0 = self.pathway(&e0, f0, "erb_dec.conv0p");
        obs("erb_dec.conv0p", &d0);
        assert_eq!(fd1, f0);
        d0.iter_mut().zip(&d1).for_each(|(a, b)| *a += b);
        obs("sum0", &d0);
        let (m, _) = conv(
            &d0,
            (64, 1, f0),
            self.param("erb_dec.conv0_out.0.weight"),
            (1, 1, 3),
            1,
            1,
            1,
            Some(self.param("erb_dec.conv0_out.0.bias")),
        );
        obs("mask_logit", &m);
        let m: Vec<f32> = m.iter().map(|&v| sigmoid(v)).collect();
        let mask: Vec<f32> = if learned {
            let mut v = m.clone();
            v.push(m[l.enc_bins - 2]);
            v
        } else {
            let inv = self.param("erb_inv_fb");
            (0..freqs)
                .map(|k| (0..erb_bins).map(|e| m[e] * inv[e * freqs + k]).sum())
                .collect()
        };
        obs("mask", &mask);

        // The mask applies to the spectrum LOOKAHEAD frames back.
        let fsz = freqs * 2;
        let delayed = st.mask_buf[..fsz].to_vec();
        st.mask_buf.copy_within(fsz.., 0);
        st.mask_buf[(LOOKAHEAD - 1) * fsz..].copy_from_slice(spec);
        let masked: Vec<f32> = (0..fsz).map(|i| delayed[i] * mask[i / 2]).collect();

        // ── Deep-filter decoder ──
        let mut x = self.grouped_linear(&lsnr, "df_dec.df_gru.linear_in.0");
        relu(&mut x);
        obs("df_dec_in", &x);
        self.gru_cell(&x, h3, "df_dec.df_gru.gru.0", obs);
        self.gru_cell(&h3.clone(), h4, "df_dec.df_gru.gru.1", obs);
        let skip = self.grouped_linear(&lsnr, "df_dec.df_skip");
        obs("df_skip", &skip);
        let sum: Vec<f32> = h4.iter().zip(&skip).map(|(a, b)| a + b).collect();
        obs("df_sum", &sum);
        let pre = self.grouped_linear(&sum, "df_dec.df_out.0");
        obs("df_out_pre", &pre);
        let df_fc: Vec<f32> = pre.iter().map(|v| v.tanh()).collect();

        // convp over [64][5][df_bins]: the four buffered frames of c0, then this one.
        let mut convp_in = vec![0f32; 64 * 5 * df_bins];
        for c in 0..64 {
            convp_in[c * 5 * df_bins..(c * 5 + 4) * df_bins]
                .copy_from_slice(&st.convp_buf[c * 4 * df_bins..(c + 1) * 4 * df_bins]);
            convp_in[(c * 5 + 4) * df_bins..(c * 5 + 5) * df_bins]
                .copy_from_slice(&c0[c * df_bins..(c + 1) * df_bins]);
            st.convp_buf[c * 4 * df_bins..(c + 1) * 4 * df_bins]
                .copy_from_slice(&convp_in[(c * 5 + 1) * df_bins..(c * 5 + 5) * df_bins]);
        }
        let (cp, _) = conv(
            &convp_in,
            (64, 5, df_bins),
            self.param("df_dec.df_convp.1.weight"),
            (10, 5, 1),
            2,
            1,
            0,
            None,
        );
        obs("convp1", &cp);
        let (mut cp, _) = conv(
            &cp,
            (10, 1, df_bins),
            self.param("df_dec.df_convp.2.weight"),
            (10, 1, 1),
            1,
            1,
            0,
            Some(self.param("df_dec.df_convp.2.bias")),
        );
        relu(&mut cp);
        obs("convp", &cp);
        let nc = 2 * DF_ORDER;
        let coefs: Vec<f32> = (0..df_bins * nc)
            .map(|i| df_fc[i] + cp[(i % nc) * df_bins + i / nc])
            .collect();
        obs("coefs", &coefs);
        let csz = df_bins * nc;
        let cdel = st.coefs_buf[..csz].to_vec();
        st.coefs_buf.copy_within(csz.., 0);
        st.coefs_buf[(LOOKAHEAD - 1) * csz..].copy_from_slice(&coefs);

        // The deep filter over the last five masked spectra.
        let mut win = st.dfspec_buf.clone();
        win.extend_from_slice(&masked);
        st.dfspec_buf.copy_from_slice(&win[fsz..]);
        let scale = l.n_fft as f32;
        let mut out = vec![0f32; fsz];
        for k in 0..freqs {
            if k < df_bins {
                let (mut re, mut im) = (0f32, 0f32);
                for i in 0..DF_ORDER {
                    let (sr, si) = (win[i * fsz + 2 * k], win[i * fsz + 2 * k + 1]);
                    let (cr, ci) = (cdel[k * nc + 2 * i], cdel[k * nc + 2 * i + 1]);
                    re += sr * cr - si * ci;
                    im += sr * ci + si * cr;
                }
                out[2 * k] = re * scale;
                out[2 * k + 1] = im * scale;
            } else {
                out[2 * k] = win[LOOKAHEAD * fsz + 2 * k] * scale;
                out[2 * k + 1] = win[LOOKAHEAD * fsz + 2 * k + 1] * scale;
            }
        }
        out
    }
}

/// Groups of a GroupedLinear from its flat weight length, input and output widths:
/// `len = G · (in/G) · (out/G)` ⇒ `G = in · out / len`.
fn grouped_groups(len: usize, input: usize, output: usize) -> usize {
    input * output / len
}
