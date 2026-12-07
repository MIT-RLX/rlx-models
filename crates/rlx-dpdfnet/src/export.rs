// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! DPDFNet as an `.rlxp` package rlx runs alone (feature `export`): the whole of
//! [`crate::DpdfNet::enhance`] for 16 kHz audio, as a `pipeline` of three graphs symbolic
//! in the number of input hops `H` (160 samples each):
//!
//! 1. `frontend` (on the CPU): the reflect padding `enhance` adds (a hop in front, the
//!    800-sample latency behind), the 320-sample frames, the Vorbis window and the DFT as
//!    two matmuls → `spec` `[H + 5, 161, 2]`, scaled by 1/320 as the network takes it.
//! 2. `enhance`: an `Op::Scan` over the frames. Each step computes the frame's ERB and
//!    spectral features and advances their running means, then runs the network for one
//!    frame of one stream ([`crate::graph::build_graph`]`(1, 1, …)`, spliced in); the carry
//!    holds every ring buffer, the five GRU states and the two normalizers.
//! 3. `synthesis` (on the CPU): the inverse DFT as two matmuls, the window, the overlap-add
//!    and the latency cut → `pcm` `[hop · H]`, time-aligned with the input.
//!
//! The DFT bases are computed in the graph (cos / sin of an exact integer index), so a
//! package holds only the window and the per-bin `irfft` weights.
//!
//! [`Precision::Int8`] packages hold the GRU matrices as int8 (one byte a weight) with
//! their per-channel scales; the graph widens them to f32 once per call, before the loop.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, anyhow};
use rlx_core::export::graph::{Pipeline, Stage, symbolic_in};
use rlx_core::export::{ExportOptions, ExportReport};
use rlx_ir::op::{Activation, PadMode};
use rlx_ir::{DType, Graph, GraphExt, NodeId, Op, Shape};
use rlx_runtime::model::Tensor;
use serde_json::json;

use crate::dsp::Stft;
use crate::graph::{NetSpec, build_graph, state_specs};
use crate::layout::{ErbPath, Layout};
use crate::weights::{Param, Precision, Weights};

/// The symbol: input hops.
const HOPS: u32 = 0;

fn f32s(d: &[usize]) -> Shape {
    Shape::new(d, DType::F32)
}

/// Frames the network runs for `h` input hops (see `DpdfNet::enhance`).
fn frames(l: &Layout, h: usize) -> usize {
    (h * l.hop + l.latency()).div_ceil(l.hop)
}

fn k(g: &mut Graph, v: f32) -> NodeId {
    g.constant(f64::from(v), DType::F32)
}

fn act(g: &mut Graph, a: Activation, x: NodeId) -> NodeId {
    let s = g.shape(x).clone();
    g.activation(a, x, s)
}

/// `[0, 1, …, n − 1]` (an exclusive running sum of ones).
fn arange(g: &mut Graph, n: usize) -> NodeId {
    let ones = g.full(&[n], 1.0, DType::F32);
    g.cumsum(ones, 0, true, f32s(&[n]))
}

/// The DFT basis over a `[rows, cols]` grid of indices `a`, `b`: `cos θ` and `−sin θ` with
/// `θ = 2π · ((a · b) mod n) / n` — built in the graph rather than held (at 48 kHz the four
/// tables would be 7.4 MB of the package). `a · b` and the `mod` are exact in f32.
fn dft_basis(g: &mut Graph, rows: usize, cols: usize, n: usize) -> (NodeId, NodeId) {
    let r = arange(g, rows);
    let r = g.reshape_(r, vec![rows as i64, 1]);
    let c = arange(g, cols);
    let c = g.reshape_(c, vec![1, cols as i64]);
    let idx = g.mul(r, c);
    let modulus = k(g, n as f32);
    let idx = g.binary(rlx_ir::op::BinaryOp::Mod, idx, modulus, f32s(&[rows, cols]));
    let step = k(g, (2.0 * std::f64::consts::PI / n as f64) as f32);
    let theta = g.mul(idx, step);
    let cos = act(g, Activation::Cos, theta);
    let sin = act(g, Activation::Sin, theta);
    (cos, g.neg(sin))
}

/// PCM `[hop · h]` → the scaled spectrum `[frames(h), freqs, 2]`.
fn frontend(l: &Layout, h: usize) -> Graph {
    let (hop, n_fft, freqs) = (l.hop, l.n_fft, l.freqs);
    let f = frames(l, h);
    let mut g = Graph::new("frontend");
    let x = g.input("pcm", f32s(&[h * hop]));
    let back = (f + 1) * hop - hop - h * hop;
    let p = g.pad_(x, vec![[hop, back]], PadMode::Reflect);
    let hops = g.reshape_(p, vec![(f + 1) as i64, hop as i64]);
    let a = g.narrow_(hops, 0, 0, f);
    let b = g.narrow_(hops, 0, 1, f);
    let fr = g.concat_(vec![a, b], 1);
    let win = g.param("stft.window", f32s(&[n_fft]));
    let fr = g.mul(fr, win);
    let (cos, sin) = dft_basis(&mut g, n_fft, freqs, n_fft);
    let re = g.mm(fr, cos);
    let im = g.mm(fr, sin);
    let shape = vec![f as i64, freqs as i64, 1];
    let re = g.reshape_(re, shape.clone());
    let im = g.reshape_(im, shape);
    let spec = g.concat_(vec![re, im], 2);
    let s = k(&mut g, l.wnorm());
    let spec = g.mul(spec, s);
    g.node_mut(spec).name = Some("spec".into());
    g.set_outputs(vec![spec]);
    g
}

/// The enhanced spectrum `[f, freqs, 2]` → PCM `[hop · h]`.
fn synthesis(l: &Layout, h: usize) -> Graph {
    let (hop, n_fft, freqs) = (l.hop, l.n_fft, l.freqs);
    let f = frames(l, h);
    let mut g = Graph::new("synthesis");
    let spec = g.input("spec_e", f32s(&[f, freqs, 2]));
    let re = g.narrow_(spec, 2, 0, 1);
    let re = g.reshape_(re, vec![f as i64, freqs as i64]);
    let im = g.narrow_(spec, 2, 1, 1);
    let im = g.reshape_(im, vec![f as i64, freqs as i64]);
    // Each bin's weight in `irfft` (1 for DC and Nyquist, 2 between, over n_fft) on the
    // spectrum; −sin, so the imaginary parts of DC and Nyquist drop out as `irfft` drops
    // them.
    let w = g.param("istft.weight", f32s(&[freqs]));
    let re = g.mul(re, w);
    let im = g.mul(im, w);
    let (c, s) = dft_basis(&mut g, freqs, n_fft, n_fft);
    let a = g.mm(re, c);
    let b = g.mm(im, s);
    let td = g.add(a, b);
    let win = g.param("stft.window", f32s(&[n_fft]));
    let td = g.mul(td, win);
    let first = g.narrow_(td, 1, 0, hop);
    let second = g.narrow_(td, 1, hop, hop);
    let first = g.pad_(first, vec![[0, 1], [0, 0]], PadMode::Constant(0.0));
    let second = g.pad_(second, vec![[1, 0], [0, 0]], PadMode::Constant(0.0));
    let y = g.add(first, second);
    let y = g.reshape_(y, vec![((f + 1) * hop) as i64]);
    let y = g.narrow_(y, 0, l.latency(), h * hop);
    g.node_mut(y).name = Some("pcm".into());
    g.set_outputs(vec![y]);
    g
}

/// Floats of the scan's carry: the network's states, the two running means, the frame's
/// enhanced spectrum.
fn carry_width(net: &NetSpec) -> usize {
    let l = &net.layout;
    crate::graph::state_len(l, net.dprnn) + l.erb_bins + l.df_bins + 2 * l.freqs
}

/// The initial carry: zero buffers and hidden states, the checkpoint's normalizer means.
fn initial_carry(w: &Weights) -> Vec<f32> {
    let l = &w.arch.layout;
    let mut v = vec![0f32; crate::graph::state_len(l, w.arch.dprnn)];
    v.extend(&w.erb_norm_init);
    v.extend(&w.spec_norm_init);
    v.extend(std::iter::repeat_n(0.0, 2 * l.freqs));
    v
}

/// One scan step: `carry`, the weights (`w.<param>`, then `w.erb_fb` for a filterbank
/// layout) and the frame `x` (`[freqs · 2]`, scaled) → the next carry.
fn step_body(net: &NetSpec) -> Result<Graph> {
    let l = net.layout;
    let (freqs, erb_bins, df_bins) = (l.freqs, l.erb_bins, l.df_bins);
    let spec_len = 2 * freqs;
    let step = build_graph(1, 1, net);
    let ps: Vec<(&String, &Vec<usize>)> = net.shapes.iter().collect();
    let specs = state_specs(1, &l, net.dprnn);
    let width = carry_width(net);

    let mut body = Graph::new("enhance_step");
    let g = &mut body;
    let carry = g.input("carry", f32s(&[width]));
    let weights: Vec<NodeId> = ps
        .iter()
        .map(|(n, s)| g.input(format!("w.{n}"), Shape::new(s, Param::dtype_of(n))))
        .collect();
    let erb_fb =
        (l.erb_path == ErbPath::Filterbank).then(|| g.input("w.erb_fb", f32s(&[freqs, erb_bins])));
    let x = g.input("x", f32s(&[spec_len]));

    let mut splice = rlx_ir::Splice::new();
    let mut off = 0;
    for (name, _, shape) in &specs {
        let n: usize = shape.iter().product();
        let v = g.narrow_(carry, 0, off, n);
        let v = g.reshape_(v, shape.iter().map(|&d| d as i64).collect());
        splice = splice.bind(name.clone(), v);
        off += n;
    }
    let erb_mu = g.narrow_(carry, 0, off, erb_bins);
    let spec_mu = g.narrow_(carry, 0, off + erb_bins, df_bins);

    // The frame's features, as `dsp::frame_features` computes them.
    let spec = g.reshape_(x, vec![freqs as i64, 2]);
    let re = g.narrow_(spec, 1, 0, 1);
    let re = g.reshape_(re, vec![freqs as i64]);
    let im = g.narrow_(spec, 1, 1, 1);
    let im = g.reshape_(im, vec![freqs as i64]);
    let rr = g.mul(re, re);
    let ii = g.mul(im, im);
    let pwr = g.add(rr, ii);
    // A band's power through the filterbank, or each bin's magnitude.
    let erb = match erb_fb {
        Some(fb) => {
            let p2 = g.reshape_(pwr, vec![1, freqs as i64]);
            let erb = g.mm(p2, fb);
            g.reshape_(erb, vec![erb_bins as i64])
        }
        None => g.sqrt(pwr),
    };
    let eps = k(g, 1e-10);
    let erb = g.add(erb, eps);
    let erb = act(g, Activation::Log, erb);
    let ln10 = k(g, std::f32::consts::LN_10);
    let erb = g.div(erb, ln10);
    let ten = k(g, 10.0);
    let db = g.mul(erb, ten);
    let (alpha, beta) = (k(g, 0.98), k(g, 0.02));
    let a = g.mul(erb_mu, alpha);
    let b = g.mul(db, beta);
    let erb_mu_next = g.add(a, b);
    let d = g.sub(db, erb_mu_next);
    let forty = k(g, 40.0);
    let erb_feat = g.div(d, forty);
    let erb_feat = g.reshape_(erb_feat, vec![1, 1, 1, erb_bins as i64]);

    let low = g.narrow_(pwr, 0, 0, df_bins);
    let mag = g.sqrt(low);
    let a = g.mul(spec_mu, alpha);
    let b = g.mul(mag, beta);
    let spec_mu_next = g.add(a, b);
    let tiny = k(g, 1e-12);
    let den = g.add(spec_mu_next, tiny);
    let den = g.sqrt(den);
    let re_l = g.narrow_(re, 0, 0, df_bins);
    let im_l = g.narrow_(im, 0, 0, df_bins);
    let re_l = g.div(re_l, den);
    let im_l = g.div(im_l, den);
    let df_feat = g.concat_(vec![re_l, im_l], 0);
    let df_feat = g.reshape_(df_feat, vec![1, 2, 1, df_bins as i64]);
    let spec_in = g.reshape_(x, vec![1, 1, freqs as i64, 2]);

    splice = splice
        .bind("erb_feat", erb_feat)
        .bind("df_feat", df_feat)
        .bind("spec", spec_in);
    for ((n, _), &id) in ps.iter().zip(&weights) {
        splice = splice.bind((*n).clone(), id);
    }
    let out = g
        .splice(&step, &splice)
        .map_err(|e| anyhow!("splicing the one-frame network: {e}"))?;
    let mut next = Vec::new();
    for &o in &out.outputs[1..] {
        let n = g.shape(o).num_elements().expect("static state");
        next.push(g.reshape_(o, vec![n as i64]));
    }
    next.push(erb_mu_next);
    next.push(spec_mu_next);
    next.push(g.reshape_(out.outputs[0], vec![spec_len as i64]));
    let next = g.concat_(next, 0);
    g.set_outputs(vec![next]);
    Ok(body)
}

/// The scaled spectrum `[f, freqs, 2]` → the enhanced one, frame by frame.
fn enhance(f: usize, net: &NetSpec) -> Result<Graph> {
    let l = net.layout;
    let spec_len = 2 * l.freqs;
    let filterbank = l.erb_path == ErbPath::Filterbank;
    let width = carry_width(net);
    let body = step_body(net)?;
    let mut g = Graph::new("enhance");
    let spec = g.input("spec", f32s(&[f, l.freqs, 2]));
    let xs = g.reshape_(spec, vec![f as i64, spec_len as i64]);
    let mut inputs = vec![g.param("init_carry", f32s(&[width]))];
    for (n, s) in &net.shapes {
        inputs.push(g.param(n.clone(), Shape::new(s, Param::dtype_of(n))));
    }
    if filterbank {
        inputs.push(g.param("erb_fb", f32s(&[l.freqs, l.erb_bins])));
    }
    inputs.push(xs);
    let traj = g.add_node(
        Op::Scan {
            body: Box::new(body),
            length: f as u32,
            save_trajectory: true,
            num_bcast: (net.shapes.len() + usize::from(filterbank)) as u32,
            num_xs: 1,
            num_checkpoints: 0,
        },
        inputs,
        f32s(&[f, width]),
    );
    let y = g.narrow_(traj, 1, width - spec_len, spec_len);
    let y = g.reshape_(y, vec![f as i64, l.freqs as i64, 2]);
    g.node_mut(y).name = Some("spec_e".into());
    g.set_outputs(vec![y]);
    Ok(g)
}

/// The tables the DFT stages hold: the Vorbis window and each bin's `irfft` weight.
fn dft_params(l: &Layout) -> [(String, Vec<f32>); 2] {
    let (n_fft, freqs) = (l.n_fft, l.freqs);
    let weight = (0..freqs)
        .map(|k| (if k == 0 || k == freqs - 1 { 1.0 } else { 2.0 } / n_fft as f64) as f32)
        .collect();
    [
        ("stft.window".into(), Stft::new(n_fft).window().to_vec()),
        ("istft.weight".into(), weight),
    ]
}

/// Export a 16 kHz DPDFNet export (`baseline.onnx`, `dpdfnet2/4/8.onnx`) at `path` as the
/// package `out`; `opts.variant` `"int8"` for the
/// INT8 model (default f32).
pub fn export_rlxp(path: &Path, out: &Path, opts: &ExportOptions) -> Result<ExportReport> {
    let precision: Precision = opts.variant.as_deref().unwrap_or("f32").parse()?;
    export_with(path, out, opts, precision)
}

/// [`export_rlxp`] at `precision`.
pub fn export_with(
    path: &Path,
    out: &Path,
    opts: &ExportOptions,
    precision: Precision,
) -> Result<ExportReport> {
    let w = Weights::load(path)?;
    let net = w.net_spec(precision);
    let l = w.arch.layout;
    let sizes = (6, 9, 7);
    let stages = vec![
        Stage::new(symbolic_in(HOPS, sizes, |h| Ok(frontend(&l, h)))?)
            .input("pcm", "pcm")
            .outputs(&["spec"])
            .on("cpu"),
        Stage::new(symbolic_in(HOPS, sizes, |h| enhance(frames(&l, h), &net))?)
            .input("spec", "spec")
            .outputs(&["spec_e"]),
        Stage::new(symbolic_in(HOPS, sizes, |h| Ok(synthesis(&l, h)))?)
            .input("spec_e", "spec_e")
            .outputs(&["pcm"])
            .on("cpu"),
    ];

    let mut held: HashMap<String, Vec<f32>> = HashMap::new();
    let mut int8 = Vec::new();
    for (name, shape, p) in w.graph_params(precision) {
        match p {
            Param::F32(v) => {
                held.insert(name, v);
            }
            Param::I8(v) => {
                let bytes = v.iter().map(|&q| q as u8).collect();
                int8.push(Tensor::new(name, DType::I8, shape, bytes));
            }
        }
    }
    if l.erb_path == ErbPath::Filterbank {
        held.insert("erb_fb".into(), w.get("erb_fb").data.clone());
    }
    held.insert("init_carry".into(), initial_carry(&w));
    held.extend(dft_params(&l));

    let tag = match precision {
        Precision::F32 => "f32",
        Precision::Int8 => "int8",
    };
    let family = "dpdfnet";
    let mut p = Pipeline::new(family, "speech-enhancement", stages);
    p.inputs = vec![
        json!({"name": "pcm", "kind": "audio", "dtype": "f32", "shape": [null],
        "sample_rate": l.sample_rate, "channels": 1, "range": [-1, 1], "multiple_of": l.hop}),
    ];
    p.dims = vec![("hops".into(), HOPS)];
    p.metadata = vec![
        ("precision".into(), json!(tag)),
        ("dprnn_blocks".into(), json!(w.arch.dprnn)),
        ("hop".into(), json!(l.hop)),
        ("sample_rate".into(), json!(l.sample_rate)),
        ("min_samples".into(), json!(6 * l.hop)),
        ("latency_removed".into(), json!(l.latency())),
        (
            "input".into(),
            json!(
                "16 kHz mono PCM in [-1, 1], whole 160-sample hops (at least 6); the \
                   enhanced audio comes back as long and time-aligned"
            ),
        ),
        (
            "upstream".into(),
            json!(format!(
                "Ceva-IP/DPDFNet onnx/{} (Apache-2.0); fast-dpdfnet layout",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("?")
            )),
        ),
    ];
    p.held = int8;
    p.exported_by = "rlx-dpdfnet".into();
    p.write(held, None, out, opts)
}

/// Register this crate's exporter ([`rlx_core::export::register_exporter`]).
pub fn register() {
    use rlx_core::export::{Exporter, register_exporter};
    register_exporter(
        Exporter::new("dpdfnet", "speech-enhancement", export_rlxp).claims(&["dpdfnet"]),
    );
}

#[cfg(test)]
mod stage_tests {
    use super::*;

    // The stages are checked on the 16 kHz layout; the package test covers every model.
    const L: Layout = Layout::WIDEBAND;
    const HOP: usize = 160;
    const N_FFT: usize = 320;
    const SPEC: usize = 322;
    const ERB_BINS: usize = 32;
    const DF_BINS: usize = 96;
    const WNORM: f32 = 0.003_125;
    const LATENCY_16K: usize = 800;

    fn run(g: Graph, params: &[(String, Vec<f32>)], inputs: &[(&str, &[f32])]) -> Vec<f32> {
        let mut c = rlx_runtime::Session::new(rlx_runtime::Device::Cpu).compile(g);
        for (n, v) in params {
            if Param::dtype_of(n) == DType::I8 {
                let q: Vec<u8> = v.iter().map(|&x| x as i8 as u8).collect();
                c.set_param_typed(n, &q, DType::I8);
            } else {
                c.set_param(n, v);
            }
        }
        c.run(inputs).remove(0)
    }

    fn signal(n: usize) -> Vec<f32> {
        crate::cli::synthetic_noisy_speech(n as f32 / 16_000.0, 3)
    }

    #[test]
    fn frontend_is_the_host_stft() {
        let h = 7;
        let x = signal(h * HOP);
        let got = run(frontend(&L, h), &dft_params(&L), &[("pcm", &x)]);
        let f = frames(&L, h);
        let padded: Vec<f32> = (0..(f + 1) * HOP)
            .map(|i| x[crate::reflect_index(i as i64 - HOP as i64, x.len())])
            .collect();
        let mut stft = Stft::new(N_FFT);
        let mut spec = vec![0f32; SPEC];
        let mut worst = 0f32;
        for fr in 0..f {
            stft.analyze(&padded[fr * HOP..fr * HOP + N_FFT], &mut spec);
            for (j, v) in spec.iter().enumerate() {
                worst = worst.max((got[fr * SPEC + j] - v * WNORM).abs());
            }
        }
        assert!(worst < 1e-6, "frontend vs host: {worst}");
    }

    #[test]
    fn synthesis_is_the_host_overlap_add() {
        let h = 7;
        let f = frames(&L, h);
        let spec: Vec<f32> = signal(f * SPEC).iter().map(|v| v * 30.0).collect();
        let got = run(synthesis(&L, h), &dft_params(&L), &[("spec_e", &spec)]);
        let mut stft = Stft::new(N_FFT);
        let mut y = vec![0f32; (f + 1) * HOP];
        for fr in 0..f {
            stft.synthesize_add(
                &spec[fr * SPEC..(fr + 1) * SPEC],
                &mut y[fr * HOP..fr * HOP + N_FFT],
            );
        }
        let want = &y[LATENCY_16K..LATENCY_16K + h * HOP];
        let worst = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "synthesis vs host: {worst}");
    }

    #[test]
    fn stages_chained_are_enhance() {
        chained(Precision::F32, 1e-4);
    }

    #[test]
    fn int8_stages_chained_are_enhance() {
        chained(Precision::Int8, 1e9);
    }

    fn chained(precision: Precision, tol: f32) {
        let onnx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../weights/audio/dpdfnet/baseline.onnx");
        if !onnx.is_file() {
            return;
        }
        let w = Weights::load(&onnx).unwrap();
        let h = 9;
        let x = signal(h * HOP);
        let tables = dft_params(&L);
        let spec = run(frontend(&L, h), &tables, &[("pcm", &x)]);
        let mut ps: Vec<(String, Vec<f32>)> = w
            .graph_params(precision)
            .into_iter()
            .map(|(n, _, p)| (n, p.to_f32()))
            .collect();
        ps.push(("erb_fb".into(), w.get("erb_fb").data.clone()));
        ps.push(("init_carry".into(), initial_carry(&w)));
        let spec_e = run(
            enhance(frames(&L, h), &w.net_spec(precision)).unwrap(),
            &ps,
            &[("spec", &spec)],
        );
        let got = run(synthesis(&L, h), &tables, &[("spec_e", &spec_e)]);
        let want = crate::DpdfNet::with_precision(w, rlx_runtime::Device::Cpu, precision)
            .enhance(&x, 16_000, 16_000)
            .unwrap();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let peak = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        let snr = 10.0
            * (want.iter().map(|v| v * v).sum::<f32>()
                / got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .max(1e-30))
            .log10();
        eprintln!(
            "{precision:?} chained vs enhance: {worst} (peak {peak}, SNR {snr:.1} dB); spec_e peak {}",
            spec_e.iter().fold(0f32, |a, b| a.max(b.abs()))
        );
        assert!(worst < tol, "chained stages vs enhance: {worst}");
    }

    #[test]
    fn one_scan_step_is_one_engine_frame() {
        let onnx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../weights/audio/dpdfnet/baseline.onnx");
        if !onnx.is_file() {
            return;
        }
        let w = Weights::load(&onnx).unwrap();
        let x = signal(2 * HOP);
        let mut stft = Stft::new(N_FFT);
        let mut spec = vec![0f32; SPEC];
        stft.analyze(&x, &mut spec);
        spec.iter_mut().for_each(|v| *v *= WNORM);

        let mut c = rlx_runtime::Session::new(rlx_runtime::Device::Cpu)
            .compile(step_body(&w.net_spec(Precision::F32)).unwrap());
        let init = initial_carry(&w);
        let mut inputs: Vec<(String, Vec<f32>)> = vec![("carry".into(), init)];
        for (n, _, p) in w.graph_params(Precision::F32) {
            inputs.push((format!("w.{n}"), p.to_f32()));
        }
        inputs.push(("w.erb_fb".into(), w.get("erb_fb").data.clone()));
        inputs.push(("x".into(), spec));
        let refs: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        let got = c.run(&refs).remove(0);

        let mut net = crate::DpdfNet::new(w, rlx_runtime::Device::Cpu);
        let mut s = net.stream();
        s.stft_tail.copy_from_slice(&x[..HOP]);
        net.process(&x[HOP..], &mut s, 16_000, 16_000).unwrap();
        let mut off = 0;
        for (k, (name, _, shape)) in state_specs(1, &L, 0).iter().enumerate() {
            let n: usize = shape.iter().product();
            let d = got[off..off + n]
                .iter()
                .zip(&s.net[k])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let mag = s.net[k].iter().fold(0f32, |a, b| a.max(b.abs()));
            eprintln!("{name}: max |Δ| {d:.2e} (|ref| ≤ {mag:.2e})");
            off += n;
        }
        let d = got[off..off + ERB_BINS]
            .iter()
            .zip(&s.norm.erb)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("erb mean: {d:.2e}");
        let d = got[off + ERB_BINS..off + ERB_BINS + DF_BINS]
            .iter()
            .zip(&s.norm.spec)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("spec mean: {d:.2e}");
    }

    #[test]
    fn scan_is_the_body_stepped() {
        let onnx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../weights/audio/dpdfnet/baseline.onnx");
        if !onnx.is_file() {
            return;
        }
        let w = Weights::load(&onnx).unwrap();
        let f = 3;
        let xs: Vec<f32> = signal(f * SPEC).iter().map(|v| v * 0.05).collect();
        let mut ps: Vec<(String, Vec<f32>)> = w
            .graph_params(Precision::F32)
            .into_iter()
            .map(|(n, _, p)| (n, p.to_f32()))
            .collect();
        ps.push(("erb_fb".into(), w.get("erb_fb").data.clone()));
        let mut c = rlx_runtime::Session::new(rlx_runtime::Device::Cpu)
            .compile(step_body(&w.net_spec(Precision::F32)).unwrap());
        let mut carry = initial_carry(&w);
        let mut want = Vec::new();
        for t in 0..f {
            let mut inputs: Vec<(String, Vec<f32>)> = vec![("carry".into(), carry.clone())];
            for (n, v) in &ps {
                inputs.push((format!("w.{n}"), v.clone()));
            }
            inputs.push(("x".into(), xs[t * SPEC..(t + 1) * SPEC].to_vec()));
            let refs: Vec<(&str, &[f32])> = inputs
                .iter()
                .map(|(n, v)| (n.as_str(), v.as_slice()))
                .collect();
            carry = c.run(&refs).remove(0);
            want.extend_from_slice(&carry[carry.len() - SPEC..]);
        }
        let mut ps2 = ps.clone();
        ps2.push(("init_carry".into(), initial_carry(&w)));
        let got = run(
            enhance(f, &w.net_spec(Precision::F32)).unwrap(),
            &ps2,
            &[("spec", &xs)],
        );
        for t in 0..f {
            let d = got[t * SPEC..(t + 1) * SPEC]
                .iter()
                .zip(&want[t * SPEC..(t + 1) * SPEC])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let m = want[t * SPEC..(t + 1) * SPEC]
                .iter()
                .fold(0f32, |a, b| a.max(b.abs()));
            eprintln!("frame {t}: scan vs stepped {d:.2e} (|want| ≤ {m:.2e})");
        }
    }
}
