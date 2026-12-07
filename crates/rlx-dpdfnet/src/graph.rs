// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! DPDFNet-baseline as one RLX graph over `B` streams × `T` frames.
//!
//! Ceva's export runs one 10 ms frame of one stream per call and threads a flat 38 256-float
//! state through ring buffers. This graph is the fast-dpdfnet `[B, T]` form of the same
//! network: every causal buffer is its own input and output, the convolutions see
//! `T + history` frames at once, the grouped linears are batched matmuls over all `B·T`
//! frames, and each GRU projects its whole input sequence in one matmul and then unrolls
//! only the `T` recurrent steps.
//!
//! Network (DeepFilterNet2 with a 2-frame look-ahead; `dpdfnet2/4/8` add a stack of
//! dual-path RNN blocks after each encoder branch):
//!
//! ```text
//!  erb feat ─ erb_conv0..3 ─┐                            ┌─ erb_dec (U-Net, skips e0..e3) ─ ERB mask
//!                           ├─ emb GRU ─ lsnr_emb ────────┤
//!  df feat ── df_conv0..1 ──┘                            └─ df GRU + skip ─ df_out ┐
//!               └───────────────── df_convp (5 frames) ──────────────────────────────┴ coefs
//!  spec ─ (delay 2) · mask ─ 5-tap complex filter (bins < 96) ─ spec_e
//! ```

use rlx_ir::{DType, Graph, GraphExt, NodeId, Shape};

use crate::layout::{ErbPath, Layout};
use crate::weights::{Arch, Precision};

pub const HIDDEN: usize = 256;
/// Deep-filter order (taps over time).
pub const DF_ORDER: usize = 5;
/// Frames of look-ahead the mask and the deep filter wait for.
pub const LOOKAHEAD: usize = 2;

/// Each carried state: input name, output name, shape for `b` streams — the baseline's
/// eleven, then one per DPRNN block (its inter-chunk GRU's hidden state, one per bin).
pub fn state_specs(b: usize, layout: &Layout, dprnn: usize) -> Vec<(String, String, Vec<usize>)> {
    let (erb_bins, df_bins, freqs) = (layout.erb_bins, layout.df_bins, layout.freqs);
    let mut v: Vec<(String, String, Vec<usize>)> = [
        ("erb_buf", vec![b, 1, 2, erb_bins]),
        ("df_buf", vec![b, 2, 2, df_bins]),
        ("h0", vec![b, HIDDEN]),
        ("h1", vec![b, HIDDEN]),
        ("h2", vec![b, HIDDEN]),
        ("h3", vec![b, HIDDEN]),
        ("h4", vec![b, HIDDEN]),
        ("convp_buf", vec![b, 64, 4, df_bins]),
        ("mask_buf", vec![b, LOOKAHEAD, freqs, 2]),
        ("coefs_buf", vec![b, LOOKAHEAD, df_bins, 2 * DF_ORDER]),
        ("dfspec_buf", vec![b, DF_ORDER - 1, freqs, 2]),
    ]
    .into_iter()
    .map(|(n, s)| (n.to_string(), format!("{n}_out"), s))
    .collect();
    let arch = Arch {
        layout: *layout,
        dprnn,
    };
    for (blk, bins) in arch.dprnn_blocks() {
        v.push((
            blk.clone(),
            format!("{blk}_out"),
            vec![b, bins, crate::weights::DPRNN_HIDDEN],
        ));
    }
    v
}

/// Floats per stream of all carried network state.
pub fn state_len(layout: &Layout, dprnn: usize) -> usize {
    state_specs(1, layout, dprnn)
        .iter()
        .map(|(_, _, s)| s.iter().product::<usize>())
        .sum()
}

/// What [`build_graph`] needs from a checkpoint: the precision, the DPRNN depth and each
/// parameter's shape ([`crate::Weights::net_spec`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetSpec {
    pub precision: Precision,
    pub dprnn: usize,
    pub layout: Layout,
    pub shapes: std::collections::BTreeMap<String, Vec<usize>>,
}

struct Builder<'a> {
    g: Graph,
    precision: Precision,
    spec: &'a NetSpec,
    /// Each param's node: one per name, however many unrolled steps read it.
    declared: std::collections::HashMap<String, NodeId>,
}

fn dims(g: &Graph, x: NodeId) -> Vec<usize> {
    let s = g.shape(x);
    (0..s.rank()).map(|i| s.dim(i).unwrap_static()).collect()
}

impl Builder<'_> {
    fn p(&mut self, name: &str) -> NodeId {
        if let Some(&id) = self.declared.get(name) {
            return id;
        }
        let shape = self
            .spec
            .shapes
            .get(name)
            .unwrap_or_else(|| panic!("no param {name}"));
        let id = self.g.param(
            name,
            Shape::new(shape, crate::weights::Param::dtype_of(name)),
        );
        self.declared.insert(name.to_string(), id);
        id
    }

    /// `x · W` for a GRU matrix (`[N, 256]` → `[N, 768]`, no bias).
    ///
    /// With [`Precision::Int8`] this is ONNX Runtime's `DynamicQuantizeLinear` →
    /// `MatMulInteger` → `Cast` → `Mul` on each row (one frame of one stream, as the
    /// one-frame export sees it): `scale = (max(x, 0) − min(x, 0)) / 255`,
    /// `zp = round(clamp(−min / scale, 0, 255))`, `q = clamp(round(x / scale) + zp, 0, 255)`,
    /// then `Σ (q − zp) · w_q` — integers below 2²⁴, so exact in f32 — times
    /// `scale · w_scale`. Quantizing per row rather than per call keeps streams in a batch
    /// independent.
    ///
    /// One `Op::DynQuantMatMul` over the int8 levels `[768, 256]` (row per output): the CPU
    /// runs it as integer dot products, other backends as the same arithmetic in f32.
    fn project(&mut self, x: NodeId, w: &str, bias: &str) -> NodeId {
        let bias = self.p(bias);
        if self.precision == Precision::F32 {
            let w = self.p(w);
            let y = self.g.mm(x, w);
            return self.g.add(y, bias);
        }
        let wq = self.p(&format!("{w}.q"));
        let ws = self.p(&format!("{w}.scale"));
        self.g.dyn_quant_matmul_with(x, wq, ws, Some(bias))
    }

    fn bias4(&mut self, x: NodeId, name: &str) -> NodeId {
        let b = self.p(name);
        let c = dims(&self.g, b)[0] as i64;
        let b = self.g.reshape_(b, vec![1, c, 1, 1]);
        self.g.add(x, b)
    }

    /// Conv with the weight's own kernel; `pad` on the frequency axis only (time is causal
    /// and arrives pre-padded with history).
    fn conv(
        &mut self,
        x: NodeId,
        module: &str,
        stride_f: usize,
        pad_f: usize,
        groups: usize,
        bias: bool,
    ) -> NodeId {
        let w = self.p(&format!("{module}.weight"));
        let ws = dims(&self.g, w);
        let y = self.g.conv2d(
            x,
            w,
            [ws[2], ws[3]],
            [1, stride_f],
            [0, pad_f],
            [1, 1],
            groups,
        );
        if bias {
            self.bias4(y, &format!("{module}.bias"))
        } else {
            y
        }
    }

    /// Depthwise (1×3) then pointwise conv, ReLU.
    fn dw_pw(&mut self, x: NodeId, module: &str, stride_f: usize) -> NodeId {
        let y = self.conv(x, &format!("{module}.0"), stride_f, 1, 64, false);
        let y = self.conv(y, &format!("{module}.1"), 1, 0, 1, true);
        self.g.relu(y)
    }

    /// Per-channel 1×1 (`groups = 64`) conv as a scale and shift, ReLU.
    fn pathway(&mut self, x: NodeId, module: &str) -> NodeId {
        let w = self.p(&format!("{module}.0.weight"));
        let w = self.g.reshape_(w, vec![1, 64, 1, 1]);
        let y = self.g.mul(x, w);
        let y = self.bias4(y, &format!("{module}.0.bias"));
        self.g.relu(y)
    }

    /// GroupedLinear: `[N, G·in]` → `[N, G·out]`, weight `[G, in, out]`.
    fn grouped_linear(&mut self, x: NodeId, module: &str) -> NodeId {
        let w = self.p(&format!("{module}.weight"));
        let [gr, i, o] = dims(&self.g, w)[..] else {
            unreachable!()
        };
        let n = dims(&self.g, x)[0];
        let y = self.g.reshape_(x, vec![n as i64, gr as i64, i as i64]);
        let y = self.g.transpose_(y, vec![1, 0, 2]);
        let y = self.g.mm(y, w);
        let y = self.g.transpose_(y, vec![1, 0, 2]);
        let y = self.g.reshape_(y, vec![n as i64, (gr * o) as i64]);
        let b = self.p(&format!("{module}.bias"));
        self.g.add(y, b)
    }

    /// One PyTorch GRUCell layer (hidden `H` from its bias) over `[B·T, in]` frames
    /// (`b`-major) from hidden `h` `[B, H]`. Returns the `[B·T, H]` outputs and the final
    /// hidden state.
    fn gru(&mut self, x: NodeId, h: NodeId, layer: &str, b: usize, t: usize) -> (NodeId, NodeId) {
        let wih = format!("{layer}.grucell.weight_ih_t");
        let whh = format!("{layer}.grucell.weight_hh_t");
        let (bih, bhh) = (
            format!("{layer}.grucell.bias_ih"),
            format!("{layer}.grucell.bias_hh"),
        );
        let hid = self.spec.shapes[&bih][0] / 3;
        let gx = self.project(x, &wih, &bih);
        let gx = self
            .g
            .reshape_(gx, vec![b as i64, t as i64, 3 * hid as i64]);
        let mut h = h;
        let mut steps = Vec::with_capacity(t);
        for s in 0..t {
            let xs = self.g.narrow_(gx, 1, s, 1);
            let xs = self.g.reshape_(xs, vec![b as i64, 3 * hid as i64]);
            let hs = self.project(h, &whh, &bhh);
            let part = |g: &mut Graph, v: NodeId, k: usize| g.narrow_(v, 1, k * hid, hid);
            let (xr, xz, xn) = (
                part(&mut self.g, xs, 0),
                part(&mut self.g, xs, 1),
                part(&mut self.g, xs, 2),
            );
            let (hr, hz, hn) = (
                part(&mut self.g, hs, 0),
                part(&mut self.g, hs, 1),
                part(&mut self.g, hs, 2),
            );
            let r = self.g.add(xr, hr);
            let r = self.g.sigmoid(r);
            let z = self.g.add(xz, hz);
            let z = self.g.sigmoid(z);
            let rn = self.g.mul(r, hn);
            let n = self.g.add(xn, rn);
            let n = self.g.tanh(n);
            // h' = (h − n) · z + n
            let d = self.g.sub(h, n);
            let d = self.g.mul(d, z);
            h = self.g.add(d, n);
            steps.push(self.g.reshape_(h, vec![b as i64, 1, hid as i64]));
        }
        let y = if t == 1 {
            steps[0]
        } else {
            self.g.concat_(steps, 1)
        };
        let y = self.g.reshape_(y, vec![(b * t) as i64, hid as i64]);
        (y, h)
    }

    /// LayerNorm over the last axis (`eps` 1e-5, as the export's `LayerNormalization`).
    fn layer_norm(&mut self, x: NodeId, module: &str) -> NodeId {
        let gamma = self.p(&format!("{module}.weight"));
        let beta = self.p(&format!("{module}.bias"));
        self.g.ln(x, gamma, beta, 1e-5)
    }

    /// One dual-path RNN block on `x` `[B, 64, T, F]` with its inter-chunk state `h`
    /// `[B, F, 64]`:
    ///
    /// - intra-chunk: a bidirectional GRU across the `F` bins of each frame (from zero),
    ///   `fc_intra` (128 → 64), LayerNorm, added back;
    /// - inter-chunk: a GRUCell across time for each bin (its state carried), `fc_inter`,
    ///   LayerNorm, added back.
    fn dprnn_block(&mut self, x: NodeId, h: NodeId, blk: &str) -> (NodeId, NodeId) {
        let [b, c, t, f] = dims(&self.g, x)[..] else {
            unreachable!()
        };
        let (bt, bf) = ((b * t) as i64, (b * f) as i64);

        let xi = self.g.transpose_(x, vec![0, 2, 3, 1]);
        let xi = self.g.reshape_(xi, vec![bt, f as i64, c as i64]);
        let wih = self.p(&format!("{blk}.intra_gru.w_ih"));
        let whh = self.p(&format!("{blk}.intra_gru.w_hh"));
        let bih = self.p(&format!("{blk}.intra_gru.b_ih"));
        let bhh = self.p(&format!("{blk}.intra_gru.b_hh"));
        let y = self.g.gru(
            xi,
            wih,
            whh,
            bih,
            bhh,
            None,
            c,
            1,
            true,
            Shape::new(&[b * t, f, 2 * c], DType::F32),
        );
        let y = self.g.reshape_(y, vec![bt * f as i64, 2 * c as i64]);
        let w = self.p(&format!("{blk}.fc_intra.weight_t"));
        let y = self.g.mm(y, w);
        let bias = self.p(&format!("{blk}.fc_intra.bias"));
        let y = self.g.add(y, bias);
        let y = self.layer_norm(y, &format!("{blk}.ln_intra"));
        let y = self
            .g
            .reshape_(y, vec![b as i64, t as i64, f as i64, c as i64]);
        let y = self.g.transpose_(y, vec![0, 3, 1, 2]);
        let x = self.g.add(x, y);

        let xr = self.g.transpose_(x, vec![0, 3, 2, 1]);
        let xr = self.g.reshape_(xr, vec![bf * t as i64, c as i64]);
        let h = self.g.reshape_(h, vec![bf, c as i64]);
        let (y, h) = self.gru(xr, h, &format!("{blk}.inter_gru"), b * f, t);
        let y = self.project(
            y,
            &format!("{blk}.fc_inter.weight_t"),
            &format!("{blk}.fc_inter.bias"),
        );
        let y = self.layer_norm(y, &format!("{blk}.ln_inter"));
        let y = self
            .g
            .reshape_(y, vec![b as i64, f as i64, t as i64, c as i64]);
        let y = self.g.transpose_(y, vec![0, 3, 2, 1]);
        let h = self.g.reshape_(h, vec![b as i64, f as i64, c as i64]);
        (self.g.add(x, y), h)
    }

    /// `[B, C, T, F]` → `[B·T, F·C]` (frequency-major, channel-minor, as the export flattens).
    fn flatten_tfc(&mut self, x: NodeId) -> NodeId {
        let [b, c, t, f] = dims(&self.g, x)[..] else {
            unreachable!()
        };
        let y = self.g.transpose_(x, vec![0, 2, 3, 1]);
        self.g.reshape_(y, vec![(b * t) as i64, (f * c) as i64])
    }

    /// The transposed (×`k` frequency) conv the export writes as `k` depthwise convs whose
    /// outputs interleave: `out[k·f + j] = convs.j[f]`; then pointwise, ReLU.
    fn upsample_f(&mut self, x: NodeId, module: &str, k: usize) -> NodeId {
        let parts: Vec<NodeId> = (0..k)
            .map(|j| self.conv(x, &format!("{module}.0.convs.{j}"), 1, 1, 64, false))
            .collect();
        let [b, ch, t, f] = dims(&self.g, parts[0])[..] else {
            unreachable!()
        };
        let shape5 = vec![b as i64, ch as i64, t as i64, f as i64, 1];
        let parts: Vec<NodeId> = parts
            .into_iter()
            .map(|p| self.g.reshape_(p, shape5.clone()))
            .collect();
        let y = self.g.concat_(parts, 4);
        let y = self
            .g
            .reshape_(y, vec![b as i64, ch as i64, t as i64, (k * f) as i64]);
        let y = self.conv(y, &format!("{module}.1"), 1, 0, 1, true);
        self.g.relu(y)
    }

    /// A decoder stage: plain depthwise + pointwise at `k = 1`, else [`Self::upsample_f`].
    fn up(&mut self, x: NodeId, module: &str, k: usize) -> NodeId {
        if k == 1 {
            self.dw_pw(x, module, 1)
        } else {
            self.upsample_f(x, module, k)
        }
    }
}

/// The network for `b` streams × `t` frames.
///
/// Inputs: `erb_feat` `[B, 1, T, 32]`, `df_feat` `[B, 2, T, 96]` (re plane, im plane),
/// `spec` `[B, T, 161, 2]` (the spectrum × 1/320) and the [`state_specs`] states.
/// Outputs: `spec_e` `[B, T, 161, 2]` (enhanced spectrum, × 320 back to the STFT's scale,
/// delayed by [`LOOKAHEAD`] frames), then the states' `…_out`, in [`state_specs`] order.
pub fn build_graph(b: usize, t: usize, net: &NetSpec) -> Graph {
    assert!(b >= 1 && t >= 1);
    let l = net.layout;
    let learned = l.erb_path == ErbPath::Learned;
    let (freqs, df_bins) = (l.freqs, l.df_bins);
    let mut s = Builder {
        g: Graph::new("dpdfnet"),
        precision: net.precision,
        spec: net,
        declared: Default::default(),
    };
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let erb_feat = s.g.input("erb_feat", f32s(&[b, 1, t, l.erb_bins]));
    let df_feat = s.g.input("df_feat", f32s(&[b, 2, t, df_bins]));
    let spec = s.g.input("spec", f32s(&[b, t, freqs, 2]));
    let specs = state_specs(b, &l, net.dprnn);
    let st: Vec<NodeId> = specs
        .iter()
        .map(|(name, _, shape)| s.g.input(name.as_str(), f32s(shape)))
        .collect();
    let [
        erb_buf,
        df_buf,
        h0,
        h1,
        h2,
        h3,
        h4,
        convp_buf,
        mask_buf,
        coefs_buf,
        dfspec_buf,
    ] = st[..11]
    else {
        unreachable!()
    };
    let dprnn_in = &st[11..];
    let mut dprnn_out = Vec::with_capacity(dprnn_in.len());
    let blocks = Arch {
        layout: l,
        dprnn: net.dprnn,
    }
    .dprnn_blocks();
    let bt = (b * t) as i64;

    // Encoder.
    let erb_in = s.g.concat_(vec![erb_buf, erb_feat], 2);
    let erb_buf_out = s.g.narrow_(erb_in, 2, t, 2);
    // A learned ERB path buffers every bin and encodes all but the last.
    let enc_in = if l.enc_bins < l.erb_bins {
        s.g.narrow_(erb_in, 3, 0, l.enc_bins)
    } else {
        erb_in
    };
    let e0 = s.conv(enc_in, "enc.erb_conv0.1", 1, 1, 1, true);
    let e0 = s.g.relu(e0);
    let e1 = s.dw_pw(e0, "enc.erb_conv1", l.strides[0]);
    let e2 = s.dw_pw(e1, "enc.erb_conv2", l.strides[1]);
    let e3 = s.dw_pw(e2, "enc.erb_conv3", l.strides[2]);
    // The ERB stack's blocks come first in `blocks`, the deep-filter stack's after.
    let mut e3_dprnn = e3;
    for i in 0..net.dprnn {
        let (y, h) = s.dprnn_block(e3_dprnn, dprnn_in[i], &blocks[i].0);
        e3_dprnn = y;
        dprnn_out.push(h);
    }

    let df_in = s.g.concat_(vec![df_buf, df_feat], 2);
    let df_buf_out = s.g.narrow_(df_in, 2, t, 2);
    let c0 = s.conv(df_in, "enc.df_conv0", 1, 1, 1, true);
    let c0 = s.g.relu(c0);
    let mut c1 = s.dw_pw(c0, "enc.df_conv1", 2);
    for i in net.dprnn..2 * net.dprnn {
        let (y, h) = s.dprnn_block(c1, dprnn_in[i], &blocks[i].0);
        c1 = y;
        dprnn_out.push(h);
    }

    let cemb = s.flatten_tfc(c1);
    let cemb = s.grouped_linear(cemb, "enc.df_fc_emb.0");
    let cemb = s.g.relu(cemb);
    let emb = s.flatten_tfc(e3_dprnn);
    let emb = if learned {
        let e = s.grouped_linear(emb, "enc.erb_fc_emb.0");
        s.g.relu(e)
    } else {
        emb
    };
    let comb = s.g.concat_(vec![emb, cemb], 1);
    let x = s.grouped_linear(comb, "enc.emb_gru.linear_in.0");
    let x = s.g.relu(x);
    let (x, h0_out) = s.gru(x, h0, "enc.emb_gru.gru.0", b, t);
    let lsnr_emb = s.grouped_linear(x, "enc.emb_gru.linear_out.0");
    let lsnr_emb = s.g.relu(lsnr_emb);

    // ERB decoder.
    let x = s.grouped_linear(lsnr_emb, "erb_dec.emb_gru.linear_in.0");
    let x = s.g.relu(x);
    let (x, h1_out) = s.gru(x, h1, "erb_dec.emb_gru.gru.0", b, t);
    let (x, h2_out) = s.gru(x, h2, "erb_dec.emb_gru.gru.1", b, t);
    let x = s.grouped_linear(x, "erb_dec.emb_gru.linear_out.0");
    let x = s.g.relu(x);
    let x = if learned {
        let x = s.grouped_linear(x, "erb_dec.erb_fc_emb.0");
        s.g.relu(x)
    } else {
        x
    };
    let x =
        s.g.reshape_(x, vec![b as i64, t as i64, l.e3_bins() as i64, 64]);
    let d3_in = s.g.transpose_(x, vec![0, 3, 1, 2]);

    let p3 = s.pathway(e3, "erb_dec.conv3p");
    let d3 = s.g.add(p3, d3_in);
    let d3 = s.up(d3, "erb_dec.convt3", l.up[0]);
    let p2 = s.pathway(e2, "erb_dec.conv2p");
    let d2 = s.g.add(p2, d3);
    let d2 = s.up(d2, "erb_dec.convt2", l.up[1]);
    let p1 = s.pathway(e1, "erb_dec.conv1p");
    let d1 = s.g.add(p1, d2);
    let d1 = s.up(d1, "erb_dec.convt1", l.up[2]);
    let p0 = s.pathway(e0, "erb_dec.conv0p");
    let d0 = s.g.add(p0, d1);
    let m = s.conv(d0, "erb_dec.conv0_out.0", 1, 1, 1, true);
    let m = s.g.sigmoid(m);
    let mask = if learned {
        // One per encoded bin; the last bin's is the one two below it (a reflection).
        let m = s.g.reshape_(m, vec![b as i64, t as i64, l.enc_bins as i64]);
        let last = s.g.narrow_(m, 2, l.enc_bins - 2, 1);
        s.g.concat_(vec![m, last], 2)
    } else {
        let m = s.g.reshape_(m, vec![bt, l.erb_bins as i64]);
        let inv = s.p("erb_inv_fb");
        s.g.mm(m, inv)
    };
    let mask =
        s.g.reshape_(mask, vec![b as i64, t as i64, freqs as i64, 1]);

    // The mask applies to the spectrum LOOKAHEAD frames back.
    let spec_cat = s.g.concat_(vec![mask_buf, spec], 1);
    let spec_delayed = s.g.narrow_(spec_cat, 1, 0, t);
    let mask_buf_out = s.g.narrow_(spec_cat, 1, t, LOOKAHEAD);
    let spec_masked = s.g.mul(spec_delayed, mask);

    // Deep-filter decoder.
    let x = s.grouped_linear(lsnr_emb, "df_dec.df_gru.linear_in.0");
    let x = s.g.relu(x);
    let (x, h3_out) = s.gru(x, h3, "df_dec.df_gru.gru.0", b, t);
    let (x, h4_out) = s.gru(x, h4, "df_dec.df_gru.gru.1", b, t);
    let skip = s.grouped_linear(lsnr_emb, "df_dec.df_skip");
    let x = s.g.add(x, skip);
    let x = s.grouped_linear(x, "df_dec.df_out.0");
    let x = s.g.tanh(x);
    let df_fc = s.g.reshape_(
        x,
        vec![b as i64, t as i64, df_bins as i64, 2 * DF_ORDER as i64],
    );

    let convp_in = s.g.concat_(vec![convp_buf, c0], 2);
    let convp_buf_out = s.g.narrow_(convp_in, 2, t, 4);
    let cp = s.conv(convp_in, "df_dec.df_convp.1", 1, 0, 2, false);
    let cp = s.conv(cp, "df_dec.df_convp.2", 1, 0, 1, true);
    let cp = s.g.relu(cp);
    let cp = s.g.transpose_(cp, vec![0, 2, 3, 1]);
    // [B, T, 96, 10]: per bin, (tap, re/im) interleaved.
    let coefs = s.g.add(df_fc, cp);

    let coefs_cat = s.g.concat_(vec![coefs_buf, coefs], 1);
    let coefs_del = s.g.narrow_(coefs_cat, 1, 0, t);
    let coefs_buf_out = s.g.narrow_(coefs_cat, 1, t, LOOKAHEAD);

    let dfs_cat = s.g.concat_(vec![dfspec_buf, spec_masked], 1);
    let dfspec_buf_out = s.g.narrow_(dfs_cat, 1, t, DF_ORDER - 1);
    let low = s.g.narrow_(dfs_cat, 2, 0, df_bins);
    let taps: Vec<NodeId> = (0..DF_ORDER).map(|i| s.g.narrow_(low, 1, i, t)).collect();
    // [B, T, 96, 10] in the coefficients' (tap, re/im) order.
    let win = s.g.concat_(taps, 3);
    // Real and imaginary parts: the (tap, re/im) axis as [5, 2], then each half of it.
    let part = |g: &mut Graph, x: NodeId, k: usize| {
        let x = g.reshape_(x, vec![(b * t * df_bins * DF_ORDER) as i64, 2]);
        let x = g.narrow_(x, 1, k, 1);
        g.reshape_(x, vec![b as i64, t as i64, df_bins as i64, DF_ORDER as i64])
    };
    let sr = part(&mut s.g, win, 0);
    let si = part(&mut s.g, win, 1);
    let cr = part(&mut s.g, coefs_del, 0);
    let ci = part(&mut s.g, coefs_del, 1);
    let rr = s.g.mul(sr, cr);
    let ii = s.g.mul(si, ci);
    let re = s.g.sub(rr, ii);
    let re = s.g.sum(re, vec![3], true);
    let ri = s.g.mul(sr, ci);
    let ir = s.g.mul(si, cr);
    let im = s.g.add(ri, ir);
    let im = s.g.sum(im, vec![3], true);
    let out_low = s.g.concat_(vec![re, im], 3);
    // Above the deep filter the masked spectrum passes through, aligned with the filter's
    // centre tap.
    let mid = s.g.narrow_(dfs_cat, 1, LOOKAHEAD, t);
    let out_high = s.g.narrow_(mid, 2, df_bins, freqs - df_bins);
    let spec_e = s.g.concat_(vec![out_low, out_high], 2);
    let scale = s.g.constant(l.n_fft as f64, DType::F32);
    let spec_e = s.g.mul(spec_e, scale);

    let mut outs = vec![
        spec_e,
        erb_buf_out,
        df_buf_out,
        h0_out,
        h1_out,
        h2_out,
        h3_out,
        h4_out,
        convp_buf_out,
        mask_buf_out,
        coefs_buf_out,
        dfspec_buf_out,
    ];
    outs.extend(dprnn_out);
    s.g.set_outputs(outs);
    s.g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::quantize_per_channel;

    /// The INT8 projection (with its bias) against ONNX Runtime's arithmetic on the host,
    /// row by row.
    #[test]
    fn int8_projection_is_dynamic_quantize_matmul_per_row() {
        let (n, k, m) = (3, HIDDEN, 3 * HIDDEN);
        let mut seed = 1u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let w: Vec<f32> = (0..k * m).map(|_| rnd() * 0.1).collect();
        let (q, ws) = quantize_per_channel(&w, m);
        // Rows of very different ranges; the middle one all zero, as a fresh hidden state.
        let x: Vec<f32> = (0..n * k)
            .map(|i| match i / k {
                0 => rnd(),
                1 => 0.0,
                _ => rnd().max(0.0) * 30.0,
            })
            .collect();

        let name = "enc.emb_gru.gru.0.grucell.weight_ih_t";
        let bias_name = "enc.emb_gru.gru.0.grucell.bias_ih";
        let bias: Vec<f32> = (0..m).map(|_| rnd()).collect();
        let net = NetSpec {
            precision: Precision::Int8,
            dprnn: 0,
            layout: Layout::WIDEBAND,
            shapes: [
                (format!("{name}.q"), vec![m, k]),
                (format!("{name}.scale"), vec![m]),
                (bias_name.to_string(), vec![m]),
            ]
            .into_iter()
            .collect(),
        };
        let mut b = Builder {
            g: Graph::new("t"),
            precision: Precision::Int8,
            spec: &net,
            declared: Default::default(),
        };
        let xi = b.g.input("x", Shape::new(&[n, k], DType::F32));
        let y = b.project(xi, name, bias_name);
        b.g.set_outputs(vec![y]);
        let device = std::env::var("DPDFNET_DEVICE")
            .map(|d| rlx_cli::parse_standard_device("rlx-dpdfnet", &d).unwrap())
            .unwrap_or(rlx_runtime::Device::Cpu);
        let mut c = rlx_runtime::Session::new(device).compile(b.g);
        let q_t: Vec<u8> = (0..m * k).map(|i| q[(i % k) * m + i / k] as u8).collect();
        c.set_param_typed(&format!("{name}.q"), &q_t, DType::I8);
        c.set_param(&format!("{name}.scale"), &ws);
        c.set_param(bias_name, &bias);
        let got = c.run(&[("x", &x)]).remove(0);

        for r in 0..n {
            let row = &x[r * k..(r + 1) * k];
            let mx = row.iter().copied().fold(0f32, f32::max);
            let mn = row.iter().copied().fold(0f32, f32::min);
            let scale = if mx == mn { 1.0 } else { (mx - mn) / 255.0 };
            let zp = (0.0 - mn / scale).clamp(0.0, 255.0).round_ties_even();
            let xq: Vec<f32> = row
                .iter()
                .map(|&v| ((v / scale).round_ties_even() + zp).clamp(0.0, 255.0) - zp)
                .collect();
            for j in 0..m {
                let acc: f32 = (0..k).map(|i| xq[i] * f32::from(q[i * m + j])).sum();
                let prod = acc * (scale * ws[j]);
                let want = prod + bias[j];
                let g = got[r * m + j];
                // Relative to the terms, not the sum: the bias can cancel most of the
                // product, and a backend may round the two in another order.
                assert!(
                    (g - want).abs() <= 1e-6 * (prod.abs() + bias[j].abs()).max(1e-3),
                    "row {r} col {j}: {g} vs {want}"
                );
            }
        }
    }
}
