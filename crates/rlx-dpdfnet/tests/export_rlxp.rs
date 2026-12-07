// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! An exported DPDFNet package, opened by rlx alone, enhances audio as `DpdfNet::enhance`
//! does — every one of Ceva's eight exports on disk, f32 and INT8, at several lengths (one
//! graph symbolic in them), at the model's own rate. Needs the `.onnx` files
//! (`just fetch-dpdfnet`; `DPDFNET_DIR` overrides the directory, `DPDFNET_MODELS` picks
//! models, `DPDFNET_DEVICE` the backend); skips without them.

use std::path::PathBuf;

use rlx_core::export::ExportOptions;
use rlx_dpdfnet::export::export_with;
use rlx_dpdfnet::{Device, DpdfNet, Precision};
use rlx_runtime::model::Tensor;
use serde_json::json;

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

fn models() -> Vec<(String, PathBuf)> {
    let dir = std::env::var("DPDFNET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../weights/audio/dpdfnet")
        });
    let pick = std::env::var("DPDFNET_MODELS").ok();
    let out: Vec<_> = MODELS
        .iter()
        .filter(|m| {
            pick.as_deref()
                .is_none_or(|p| p.split(',').any(|x| x == **m))
        })
        .map(|m| (m.to_string(), dir.join(format!("{m}.onnx"))))
        .filter(|(_, p)| p.is_file())
        .collect();
    if out.is_empty() {
        eprintln!("skip: no DPDFNet exports in {}", dir.display());
    }
    out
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

fn check(precision: Precision, min_snr: f64) {
    let device = std::env::var("DPDFNET_DEVICE").unwrap_or_else(|_| "cpu".into());
    for (model, onnx) in models() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("dpdfnet.rlxp");
        let report = export_with(&onnx, &out, &ExportOptions::default(), precision).unwrap();
        eprintln!(
            "{model} {precision:?}: {:.2} MB, {}",
            std::fs::metadata(&out).unwrap().len() as f64 / 1e6,
            report.functions.join(", ")
        );
        let mut m =
            rlx_runtime::model::open_source(out.to_str().unwrap(), json!({"device": device}))
                .unwrap();
        let mut net = DpdfNet::load_with(&onnx, Device::Cpu, precision).unwrap();
        let (rate, hop) = (net.sample_rate(), net.layout().hop);
        // Real speech where the parity fixtures have it (the deeper models silence the
        // synthetic signal almost entirely, and an SNR against near-silence says little).
        let fx = onnx
            .with_file_name("fixtures")
            .join(&model)
            .join("input.f32");
        let audio: Vec<f32> = match std::fs::read(&fx) {
            Ok(b) => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Err(_) => rlx_dpdfnet::cli::synthetic_noisy_speech_at(2.0, 9, rate),
        };
        for hops in [6, 37, 200] {
            let x = &audio[..hops * hop];
            let want = net.enhance(x, rate, rate).unwrap();
            let got = m
                .run(&[Tensor::f32("pcm", vec![x.len()], x)], &json!({}))
                .unwrap()[0]
                .to_f32()
                .unwrap();
            assert_eq!(got.len(), want.len());
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let snr = snr_db(&got, &want);
            eprintln!("  {hops} hops: max |Δ| {worst:.2e}, SNR {snr:.1} dB vs enhance");
            // Within `min_snr` of the output, or (a 60 ms clip, where a model is still close
            // to silent) within −80 dB of full scale.
            assert!(
                snr > min_snr || worst < 1e-4,
                "{model} {precision:?} {hops} hops: {snr} dB, max |Δ| {worst}"
            );
        }
    }
}

#[test]
fn f32_package_enhances_as_the_runner_does() {
    // The package's DFT is two f32 matmuls, the runner's an f64 FFT.
    check(Precision::F32, 90.0);
}

#[test]
fn int8_package_enhances_as_the_runner_does() {
    // Run-time activation rounding amplifies the DFTs' f32 differences (see the parity
    // test's `int8_matches_onnxruntime_int8`).
    check(Precision::Int8, 30.0);
}
