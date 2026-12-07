// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! Parity vs Ceva's export run frame by frame in ONNX Runtime, from the fixtures
//! `scripts/dpdfnet_reference.py` writes. Skips without them.
//!
//! ```text
//! python scripts/dpdfnet_reference.py weights/audio/dpdfnet/MODEL.onnx \
//!     weights/audio/dpdfnet/fixtures/MODEL [--fast-dpdfnet SRC]
//! cargo test -p rlx-dpdfnet --release --test reference_parity
//! ```
//!
//! Every model in [`MODELS`] with its `.onnx` and fixtures is checked. `DPDFNET_DIR`
//! overrides the weights directory, `DPDFNET_MODELS` (comma-separated) picks models,
//! `DPDFNET_DEVICE` the backend. CUDA runs with TF32 off (`RLX_CUDA_NO_TF32`) unless that
//! is set explicitly.

use std::path::{Path, PathBuf};

use rlx_dpdfnet::{Device, DpdfNet, Stream, dsp};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Ceva's eight exports.
const MODELS: [&str; 8] = [
    "baseline",
    "dpdfnet2",
    "dpdfnet4",
    "dpdfnet8",
    "dpdfnet2_8khz",
    "dpdfnet8_8khz",
    "dpdfnet2_48khz_hr",
    "dpdfnet8_48khz_hr",
];

/// `(name, onnx, fixtures)` for each model on disk with fixtures.
fn models() -> Vec<(String, PathBuf, PathBuf)> {
    let dir = std::env::var("DPDFNET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root().join("weights/audio/dpdfnet"));
    let pick = std::env::var("DPDFNET_MODELS").ok();
    let out: Vec<_> = MODELS
        .iter()
        .filter(|m| {
            pick.as_deref()
                .is_none_or(|p| p.split(',').any(|x| x == **m))
        })
        .map(|m| {
            (
                m.to_string(),
                dir.join(format!("{m}.onnx")),
                dir.join("fixtures").join(m),
            )
        })
        .filter(|(_, onnx, fx)| onnx.is_file() && fx.join("output.f32").is_file())
        .collect();
    if out.is_empty() {
        eprintln!("skip: no models with fixtures in {}", dir.display());
    }
    out
}

fn device() -> Device {
    // The bounds are for f32 matmuls: CUDA's default TF32 takes f32 parity to ~96 dB
    // and moves a stream by ~1e-5 with its batch. Set the flag to 0 to measure TF32.
    if rlx_ir::env::var("RLX_CUDA_NO_TF32").is_none() {
        rlx_ir::env::set("RLX_CUDA_NO_TF32", "1");
    }
    std::env::var("DPDFNET_DEVICE")
        .ok()
        .map(|d| rlx_cli::parse_standard_device("rlx-dpdfnet", &d).unwrap())
        .unwrap_or(Device::Cpu)
}

fn read_f32(p: PathBuf) -> Vec<f32> {
    std::fs::read(&p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    let s: f64 = want.iter().map(|&x| f64::from(x).powi(2)).sum();
    let e: f64 = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| f64::from(a - b).powi(2))
        .sum();
    10.0 * (s / (e + 1e-30)).log10()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// One stream, `t`-frame pieces.
fn stream_through(net: &mut DpdfNet, x: &[f32], t: usize) -> Vec<f32> {
    net.chunk_frames = t;
    let mut s = net.stream();
    let mut out = Vec::new();
    for piece in x.chunks(t * net.layout().hop) {
        let r = net.sample_rate();
        out.extend(net.process(piece, &mut s, r, r).unwrap());
    }
    out
}

#[test]
fn matches_upstream_frame_by_frame() {
    for (model, onnx, fx) in models() {
        eprintln!("== {model}");
        matches_upstream_frame_by_frame_one(&onnx, &fx);
    }
}

fn matches_upstream_frame_by_frame_one(onnx: &Path, fx: &Path) {
    let x = read_f32(fx.join("input.f32"));
    let want = read_f32(fx.join("output.f32"));
    let mut net = DpdfNet::load(onnx, device()).unwrap();
    for t in [1, 4, 10] {
        let got = stream_through(&mut net, &x, t);
        assert_eq!(got.len(), want.len());
        let (err, snr) = (max_abs(&got, &want), snr_db(&got, &want));
        eprintln!("T={t}: max |Δ| {err:.3e}, SNR {snr:.1} dB vs onnxruntime");
        assert!(err < 1e-5 && snr > 100.0, "T={t}: max |Δ| {err}, SNR {snr}");
    }
}

#[test]
fn streams_are_independent_in_a_batch() {
    for (model, onnx, fx) in models() {
        eprintln!("== {model}");
        streams_are_independent_in_a_batch_one(&onnx, &fx);
    }
}

fn streams_are_independent_in_a_batch_one(onnx: &Path, fx: &Path) {
    let x = read_f32(fx.join("input.f32"));
    let mut net = DpdfNet::load(onnx, device()).unwrap();
    let (rate, step) = (net.sample_rate(), 4 * net.layout().hop);
    let n = x.len() / step * step;
    let tracks: Vec<Vec<f32>> = (0..4)
        .map(|i| {
            let mut v: Vec<f32> = x[..n].iter().map(|s| s * (0.4 + 0.15 * i as f32)).collect();
            v.rotate_right(i * 3 * step / 2);
            v
        })
        .collect();
    let alone: Vec<Vec<f32>> = tracks
        .iter()
        .map(|t| stream_through(&mut net, t, 4))
        .collect();

    // Even steps run all four together, odd steps two pairs: membership changes mid-stream.
    net.chunk_frames = 4;
    let mut st: Vec<Stream> = (0..4).map(|_| net.stream()).collect();
    let mut got = vec![Vec::new(); 4];
    for (k, pos) in (0..n).step_by(step).enumerate() {
        let groups: &[&[usize]] = if k % 2 == 0 {
            &[&[0, 1, 2, 3]]
        } else {
            &[&[0, 2], &[1, 3]]
        };
        for g in groups {
            let chunks: Vec<&[f32]> = g.iter().map(|&i| &tracks[i][pos..pos + step]).collect();
            let mut refs: Vec<&mut Stream> = st
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| g.contains(i))
                .map(|(_, s)| s)
                .collect();
            let out = net.process_batch(&chunks, &mut refs, rate, rate).unwrap();
            for (&i, y) in g.iter().zip(out) {
                got[i].extend(y);
            }
        }
    }
    for i in 0..4 {
        let err = max_abs(&got[i], &alone[i]);
        assert!(err < 1e-5, "stream {i}: max |Δ| {err} batched vs alone");
    }
}

#[test]
fn halfband_matches_fast_dpdfnet() {
    for (model, onnx, fx) in models() {
        eprintln!("== {model}");
        halfband_matches_fast_dpdfnet_one(&onnx, &fx);
    }
}

fn halfband_matches_fast_dpdfnet_one(_: &Path, fx: &Path) {
    let x = read_f32(fx.join("halfband_in.f32"));
    let want_up = read_f32(fx.join("halfband_up.f32"));
    let want_dn = read_f32(fx.join("halfband_down.f32"));
    let mut r = dsp::HalfBand::new();
    let up: Vec<f32> = [&x[..80], &x[80..560], &x[560..]]
        .iter()
        .flat_map(|p| r.upsample(p))
        .collect();
    let dn: Vec<f32> = [&up[..160], &up[160..1120], &up[1120..]]
        .iter()
        .flat_map(|p| r.downsample(p))
        .collect();
    assert!(max_abs(&up, &want_up) < 1e-6, "{}", max_abs(&up, &want_up));
    assert!(max_abs(&dn, &want_dn) < 1e-6, "{}", max_abs(&dn, &want_dn));
}

#[test]
fn enhance_is_aligned_with_its_input() {
    for (model, onnx, fx) in models() {
        eprintln!("== {model}");
        enhance_is_aligned_with_its_input_one(&onnx, &fx);
    }
}

fn enhance_is_aligned_with_its_input_one(onnx: &Path, fx: &Path) {
    let x = read_f32(fx.join("input.f32"));
    let mut net = DpdfNet::load(onnx, device()).unwrap();
    let rate = net.sample_rate();
    let y = net.enhance(&x, rate, rate).unwrap();
    assert_eq!(y.len(), x.len());
    // The output lines up with the input: the voice correlates best at lag 0, where the
    // raw stream would put it a latency (5 hops) late.
    let reach = net.latency() + net.layout().hop;
    let corr = |lag: usize| -> f64 {
        let n = x.len() - reach - 100;
        (0..n)
            .map(|i| f64::from(y[i + lag]) * f64::from(x[i]))
            .sum::<f64>()
    };
    let best = (0..=reach)
        .max_by(|&a, &b| corr(a).total_cmp(&corr(b)))
        .unwrap();
    assert_eq!(best, 0, "enhance output lags its input by {best} samples");

    // A 16 kHz model takes 8 kHz in and out too, keeping the length.
    if rate == 16_000 {
        let x8: Vec<f32> = x.iter().step_by(2).copied().collect();
        let y8 = net.enhance(&x8, 8000, 8000).unwrap();
        assert_eq!(y8.len(), x8.len());
    }
}

/// [`models`] with INT8 fixtures (`--fast-dpdfnet` given to the reference script).
fn int8_models() -> Vec<(String, PathBuf, PathBuf)> {
    models()
        .into_iter()
        .filter(|(m, _, fx)| {
            let ok = fx.join("output_int8.f32").is_file() && fx.join("t1_qint8.onnx").is_file();
            if !ok {
                eprintln!("skip {m}: no INT8 fixtures (reference script with --fast-dpdfnet)");
            }
            ok
        })
        .collect()
}

#[test]
fn int8_weights_match_onnxruntime_quantizer() {
    for (model, onnx, fx) in int8_models() {
        eprintln!("== {model}");
        int8_weights_match_onnxruntime_quantizer_one(&onnx, &fx);
    }
}

fn int8_weights_match_onnxruntime_quantizer_one(onnx: &Path, fx: &Path) {
    use protobuf::Message;
    use rlx_onnx_proto::onnx::ModelProto;
    let bytes = std::fs::read(fx.join("t1_qint8.onnx")).unwrap();
    let m = ModelProto::parse_from_bytes(&bytes).unwrap();
    // Each initializer's little-endian bytes, whether stored raw or as `float_data`.
    let init: std::collections::HashMap<&str, Vec<u8>> = m
        .graph
        .as_ref()
        .unwrap()
        .initializer
        .iter()
        .map(|t| {
            let b = if t.raw_data().is_empty() {
                t.float_data.iter().flat_map(|v| v.to_le_bytes()).collect()
            } else {
                t.raw_data().to_vec()
            };
            (t.name(), b)
        })
        .collect();
    let w = rlx_dpdfnet::Weights::load(onnx).unwrap();
    let mut shapes = std::collections::HashMap::new();
    let params: std::collections::HashMap<String, rlx_dpdfnet::weights::Param> = w
        .graph_params(rlx_dpdfnet::Precision::Int8)
        .into_iter()
        .map(|(n, s, p)| {
            shapes.insert(n.clone(), s);
            (n, p)
        })
        .collect();
    // Every matrix fast-dpdfnet quantizes: the five GRUCells, and in a DPRNN model each
    // block's inter-chunk GRUCell and `fc_inter`.
    let mut pairs: Vec<(String, String)> = Vec::new();
    for g in rlx_dpdfnet::weights::GRUS {
        for m in ["weight_ih", "weight_hh"] {
            pairs.push((
                format!("model.{g}.grucell.{m}.mm_T"),
                format!("{g}.grucell.{m}_t"),
            ));
        }
    }
    for (b, _) in w.arch.dprnn_blocks() {
        for m in ["weight_ih", "weight_hh"] {
            pairs.push((
                format!("model.{b}.inter_gru.grucell.{m}.mm_T"),
                format!("{b}.inter_gru.grucell.{m}_t"),
            ));
        }
        pairs.push((
            format!("model.{b}.fc_inter.weight.mm_T"),
            format!("{b}.fc_inter.weight_t"),
        ));
    }
    let mut checked = 0;
    {
        for (ort, ours) in &pairs {
            // Ours are `[out, in]`; ONNX Runtime's `MatMulInteger` B is `[in, out]`.
            let (q, _) = params[&format!("{ours}.q")].bytes();
            let (o, i) = (
                shapes[&format!("{ours}.q")][0],
                shapes[&format!("{ours}.q")][1],
            );
            let q: Vec<u8> = (0..o * i).map(|x| q[(x % o) * i + x / o]).collect();
            let (s, _) = params[&format!("{ours}.scale")].bytes();
            assert!(
                q == init[format!("{ort}_quantized").as_str()],
                "{ours}: int8 values"
            );
            assert!(s == init[format!("{ort}_scale").as_str()], "{ours}: scales");
            assert!(
                init[format!("{ort}_zero_point").as_str()]
                    .iter()
                    .all(|&z| z == 0)
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 10 + 6 * w.arch.dprnn);
    let quantized = init.keys().filter(|k| k.ends_with("_quantized")).count();
    assert_eq!(
        checked, quantized,
        "every matrix onnxruntime quantized is checked"
    );
}

/// INT8 end to end cannot be compared as tightly as f32: activations are rounded to 256
/// levels at run time, so an f32 difference of one ulp anywhere upstream can move a value
/// across a rounding boundary, and the GRUs carry that on. onnxruntime's own INT8 model,
/// given the input × (1 + 1e-7·N(0,1)), lands 44 dB from itself (35 dB at 1e-6), where its
/// f32 model stays at 111 dB. The exact parts are checked exactly — the weights byte for
/// byte (above), the per-row quantized matmul against onnxruntime's arithmetic (the graph's
/// unit test) — and end to end this asks for that band and for no more distance from f32
/// than onnxruntime's INT8 has.
#[test]
fn int8_matches_onnxruntime_int8() {
    for (model, onnx, fx) in int8_models() {
        eprintln!("== {model}");
        int8_matches_onnxruntime_int8_one(&onnx, &fx);
    }
}

fn int8_matches_onnxruntime_int8_one(onnx: &Path, fx: &Path) {
    let x = read_f32(fx.join("input.f32"));
    let want = read_f32(fx.join("output_int8.f32"));
    let f32_ref = read_f32(fx.join("output.f32"));
    let mut net = DpdfNet::load_with(onnx, device(), rlx_dpdfnet::Precision::Int8).unwrap();
    for t in [1, 4, 10] {
        let got = stream_through(&mut net, &x, t);
        let (err, snr) = (max_abs(&got, &want), snr_db(&got, &want));
        eprintln!(
            "int8 T={t}: max |Δ| {err:.3e}, SNR {snr:.1} dB vs onnxruntime int8 \
             ({:.1} dB vs f32)",
            snr_db(&got, &f32_ref)
        );
        assert!(snr > 30.0, "T={t}: SNR {snr} vs onnxruntime int8");
        let (ours, theirs) = (snr_db(&got, &f32_ref), snr_db(&want, &f32_ref));
        // No further from f32 than onnxruntime's INT8, within that measure's own spread:
        // onnxruntime's INT8 dpdfnet4 on this fixture, its input × (1 + 1e-7·N(0,1)) for six
        // seeds, lands 46.2–49.9 dB from f32. Closer is fine.
        assert!(
            ours > theirs - 3.0,
            "T={t}: {ours:.1} dB from f32, onnxruntime's INT8 {theirs:.1} dB"
        );
    }
}

#[test]
fn int8_streams_are_independent_in_a_batch() {
    for (model, onnx, fx) in int8_models() {
        eprintln!("== {model}");
        int8_streams_are_independent_in_a_batch_one(&onnx, &fx);
    }
}

fn int8_streams_are_independent_in_a_batch_one(onnx: &Path, fx: &Path) {
    let x = read_f32(fx.join("input.f32"));
    let probe = DpdfNet::load(onnx, Device::Cpu).unwrap();
    let (rate, step) = (probe.sample_rate(), 4 * probe.layout().hop);
    let n = x.len() / step * step;
    let a: Vec<f32> = x[..n].to_vec();
    let b: Vec<f32> = x[..n].iter().rev().map(|s| s * 0.3).collect();
    let mut net = DpdfNet::load_with(onnx, device(), rlx_dpdfnet::Precision::Int8).unwrap();
    let alone = [
        stream_through(&mut net, &a, 4),
        stream_through(&mut net, &b, 4),
    ];
    net.chunk_frames = 4;
    let (mut sa, mut sb) = (net.stream(), net.stream());
    let mut got = [Vec::new(), Vec::new()];
    for pos in (0..n).step_by(step) {
        let out = net
            .process_batch(
                &[&a[pos..pos + step], &b[pos..pos + step]],
                &mut [&mut sa, &mut sb],
                rate,
                rate,
            )
            .unwrap();
        got[0].extend(&out[0]);
        got[1].extend(&out[1]);
    }
    // Quantization is per row, so no stream's levels depend on another's; batched f32
    // arithmetic still rounds differently from one stream's, which INT8 amplifies (see
    // `int8_matches_onnxruntime_int8`).
    for i in 0..2 {
        let snr = snr_db(&got[i], &alone[i]);
        eprintln!("int8 stream {i}: batched vs alone {snr:.1} dB");
        assert!(snr > 30.0, "stream {i}: {snr} dB batched vs alone");
    }
}
