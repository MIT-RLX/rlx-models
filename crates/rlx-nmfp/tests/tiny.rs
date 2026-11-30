// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Tests that need no download.
//!
//! - `fixtures/nmfp_tiny/`: a small NMFP saved by TensorFlow itself, with the
//!   authors' TF forward and essentia mel as reference
//!   (`scripts/nmfp_tiny_fixture.py`). Exercises the checkpoint reader, the
//!   weight layout, the frontend at another mel size and the graph.
//! - `fixtures/nmfp-triplet.ckpt-100.index`: the released model's index
//!   (metadata only, no weights) — the tensor contract of the real thing.
//!
//! `NMFP_DEVICE=metal` (with `--features metal`, …) runs the graphs there.

use std::path::{Path, PathBuf};

use rlx_nmfp::model::{Input, build_graph, output_names};
use rlx_nmfp::tf_bundle::TfBundle;
use rlx_nmfp::{Arch, Device, Nmfp, NmfpConfig, Weights};
use safetensors::SafeTensors;

/// `NMFP_DEVICE` (default `cpu`; build with the backend's feature).
fn device() -> Device {
    rlx_ir::env::read("NMFP_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .parse()
        .expect("NMFP_DEVICE")
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tiny() -> (NmfpConfig, Weights) {
    let dir = fixtures().join("nmfp_tiny");
    let cfg = NmfpConfig::load(&dir.join("config.yaml")).unwrap();
    let w = Weights::load(&dir, &cfg).unwrap();
    (cfg, w)
}

fn reference(name: &str) -> (Vec<f32>, Vec<usize>) {
    let bytes = std::fs::read(fixtures().join("nmfp_tiny/reference.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let t = st.tensor(name).unwrap();
    let v = t
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (v, t.shape().to_vec())
}

fn nhwc_to_nchw(v: &[f32], s: &[usize]) -> Vec<f32> {
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    let mut out = vec![0f32; v.len()];
    for n in 0..b {
        for y in 0..h {
            for x in 0..w {
                for ch in 0..c {
                    out[((n * c + ch) * h + y) * w + x] = v[((n * h + y) * w + x) * c + ch];
                }
            }
        }
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// `FingerPrinter`'s default strides in `nmfp/model/nnfp.py`, `(F, T)` for
/// the 1×3 then the 3×1 conv of each block.
const NNFP_STRIDES: [[[usize; 2]; 2]; 8] = [
    [[1, 2], [2, 1]],
    [[1, 2], [2, 1]],
    [[1, 2], [2, 1]],
    [[1, 2], [2, 1]],
    [[1, 1], [2, 1]],
    [[1, 2], [2, 1]],
    [[1, 1], [2, 1]],
    [[1, 2], [2, 1]],
];

#[test]
fn released_checkpoint_contract() {
    let cfg = NmfpConfig::load(&fixtures().join("nmfp-triplet.config.yaml")).unwrap();
    let bundle = TfBundle::open(&fixtures().join("nmfp-triplet.ckpt-100.index")).unwrap();
    let arch = Arch::from_bundle(&bundle, &cfg).unwrap();
    let channels: Vec<usize> = arch.blocks.iter().map(|b| b.c_out).collect();
    assert_eq!(channels, [128, 128, 256, 256, 512, 512, 1024, 1024]);
    for (b, s) in arch.blocks.iter().zip(NNFP_STRIDES) {
        assert_eq!([b.stride_1x3, b.stride_3x1], s, "{b:?}");
    }
    assert_eq!(arch.input_hw, [256, 33]);
    assert_eq!(arch.blocks.last().unwrap().out_3x1, [1, 1]);
    assert_eq!((arch.q, arch.slice, arch.unit), (128, 8, 32));
    // Both directions: everything the graph reads exists (from_bundle), and
    // the model/ tensors are exactly those.
    let model: Vec<&String> = bundle
        .entries
        .keys()
        .filter(|k| k.starts_with("model/"))
        .collect();
    assert_eq!(model.len(), arch.tf_tensors().count());
    assert_eq!(model.len(), 8 * 2 * 4 + 128 * 6);
}

#[test]
fn tiny_arch_from_tensorflow_checkpoint() {
    let (_, w) = tiny();
    let channels: Vec<usize> = w.arch.blocks.iter().map(|b| b.c_out).collect();
    assert_eq!(channels, [4, 4, 8, 8, 8, 8, 16, 16]);
    assert_eq!(w.arch.input_hw, [16, 33]);
    // 16 bands reach F = 1 after four blocks, so later F strides read as 1.
    let t_strides: Vec<[usize; 2]> = w
        .arch
        .blocks
        .iter()
        .map(|b| [b.stride_1x3[1], b.stride_3x1[1]])
        .collect();
    let want: Vec<[usize; 2]> = NNFP_STRIDES.iter().map(|s| [s[0][1], s[1][1]]).collect();
    assert_eq!(t_strides, want);
    assert_eq!((w.arch.q, w.arch.slice, w.arch.unit), (8, 2, 6));
}

#[test]
fn tiny_matches_tensorflow_per_layer() {
    let (cfg, w) = tiny();
    let (mel, ms) = reference("mel");
    let batch = ms[0];
    let mut c = rlx_nmfp::compile(
        device(),
        build_graph(&cfg, &w.arch, batch, Input::Mel, true),
    );
    for (name, (v, _)) in &w.tensors {
        c.set_param(name, v);
    }
    let out = c.run(&[("mel", &mel)]);
    // Blocks first, so a mismatch is reported where it starts.
    let names = output_names(&w.arch, Input::Mel, true);
    for (i, name) in names.iter().enumerate().rev() {
        let (r, s) = reference(name);
        let r = if s.len() == 4 {
            nhwc_to_nchw(&r, &s)
        } else {
            r
        };
        let d = max_diff(&out[i], &r);
        // Measured ≤ 2.4e-6. An off-by-one pad or a transposed LayerNorm
        // affine is ≥ 1e-1; a 3×1 conv run along time (one-row input) 2.
        assert!(d < 1e-4, "{name}: max |diff| {d:.3e}");
    }
}

#[test]
fn tiny_end_to_end_from_audio() {
    let (cfg, w) = tiny();
    let (segments, ss) = reference("segments");
    let (mel_ref, _) = reference("mel");
    let (emb_ref, _) = reference("emb");
    let mut c = rlx_nmfp::compile(
        device(),
        build_graph(&cfg, &w.arch, ss[0], Input::Audio, true),
    );
    for (name, (v, _)) in &w.tensors {
        c.set_param(name, v);
    }
    let out = c.run(&[("audio", &segments)]);
    let d = max_diff(&out[1], &mel_ref);
    // Measured ~1e-5 at 16 bands; the f64 filterbank edges were 3e-4 at 256.
    assert!(d < 1e-4, "mel: {d:.3e}");
    let d = max_diff(&out[0], &emb_ref);
    assert!(d < 1e-4, "emb: {d:.3e}");
}

#[test]
fn batching_does_not_change_fingerprints() {
    let (cfg, w) = tiny();
    let (audio, _) = reference("audio");
    let (emb_ref, _) = reference("emb");
    let mut one = Nmfp::new(cfg.clone(), w.clone(), device()).with_batch(1);
    let mut two = Nmfp::new(cfg.clone(), w, device()).with_batch(2);
    let hop = cfg.sample_rate / 2;
    let a = one.fingerprint(&audio, hop).unwrap();
    let b = two.fingerprint(&audio, hop).unwrap();
    assert_eq!(a.rows(), emb_ref.len() / a.dim);
    // Every op is per example, so batch size can only change rounding: the
    // GEMM blocking a backend picks per size (3e-7 measured on an x86 CPU,
    // 0 on Apple silicon). A segment fed into the wrong batch row is O(1).
    let d = max_diff(&a.data, &b.data);
    assert!(d < 1e-5, "batch 1 vs 2: {d:.3e}");
    assert!(max_diff(&a.data, &emb_ref) < 1e-4);
}

#[test]
fn corrupt_tensor_data_is_rejected() {
    let src = fixtures().join("nmfp_tiny");
    let dir = std::env::temp_dir().join(format!("rlx-nmfp-corrupt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in [
        "checkpoint",
        "ckpt-1.index",
        "ckpt-1.data-00000-of-00001",
        "config.yaml",
    ] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    let data = dir.join("ckpt-1.data-00000-of-00001");
    let bundle = TfBundle::open(&dir).unwrap();
    let name = "model/front_conv/layer_with_weights-0/conv2d_1x3/kernel/.ATTRIBUTES/VARIABLE_VALUE";
    assert!(bundle.read_f32(name).is_ok());
    let mut bytes = std::fs::read(&data).unwrap();
    bytes[bundle.entries[name].offset as usize] ^= 1;
    std::fs::write(&data, bytes).unwrap();
    let err = bundle.read_f32(name).unwrap_err().to_string();
    assert!(err.contains("crc32c"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn npy_round_trip() {
    let path = std::env::temp_dir().join(format!("rlx-nmfp-{}.npy", std::process::id()));
    let v: Vec<f32> = (0..15).map(|i| i as f32 * 0.5).collect();
    rlx_nmfp::cli::write_npy(&path, &v, 3, 5).unwrap();
    assert_eq!(rlx_nmfp::cli::read_npy(&path).unwrap(), (v, 3, 5));
    std::fs::remove_file(&path).ok();
}

/// `fixtures/audio/stereo.*`: one second at 8 kHz, left = 0.6·sin(2π·440t) +
/// 0.2·sin(2π·1250t + 1), right = −left / 2, both quantized to 16 bits.
#[cfg(feature = "decode")]
fn stereo_fixture_mono() -> Vec<f32> {
    (0..8000)
        .map(|i| {
            let t = i as f64 / 8000.0;
            let l = 0.6 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.2 * (2.0 * std::f64::consts::PI * 1250.0 * t + 1.0).sin();
            let q = |x: f64| (x * 32767.0).round() / 32768.0;
            ((q(l) + q(-0.5 * l)) / 2.0) as f32
        })
        .collect()
}

#[cfg(feature = "decode")]
#[test]
fn flac_decodes_to_the_channel_average() {
    let (pcm, rate) = rlx_nmfp::audio::load_mono(&fixtures().join("audio/stereo.flac")).unwrap();
    assert_eq!((rate, pcm.len()), (8000, 8000));
    // Lossless: exact up to f32 rounding of the 16-bit samples.
    let d = max_diff(&pcm, &stereo_fixture_mono());
    assert!(d < 1e-6, "flac vs expected mono: {d:.3e}");
}

#[cfg(feature = "decode")]
#[test]
fn mp3_decodes() {
    let (pcm, rate) = rlx_nmfp::audio::load_mono(&fixtures().join("audio/stereo.mp3")).unwrap();
    assert_eq!(rate, 8000);
    // MP3 frames may pad the ends (encoder delay), so the length is within a
    // couple of frames. The 32 kbps encode keeps 90.2% of the source's energy:
    // ffmpeg decodes this file to 180.42 with its −3 dB-per-channel downmix,
    // i.e. 90.21 as a channel average. A dropped frame is −14%.
    assert!(pcm.len().abs_diff(8000) < 2 * 1152, "{} samples", pcm.len());
    let energy: f32 = pcm.iter().map(|x| x * x).sum();
    assert!(
        (energy / 90.21 - 1.0).abs() < 0.01,
        "energy {energy}, ffmpeg 90.21"
    );
}

#[test]
fn reads_numpy_int64_boundaries() {
    // `np.save(path, np.array([123456, 363456]))`, as the dataset stores a
    // query's position in its track.
    let (v, rows, cols) = rlx_nmfp::cli::read_npy_i64(&fixtures().join("boundary.npy")).unwrap();
    assert_eq!((v, rows, cols), (vec![123456, 363456], 1, 2));
}
