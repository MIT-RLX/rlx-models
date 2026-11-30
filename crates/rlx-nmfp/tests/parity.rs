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

//! Parity with the authors' TensorFlow model and essentia frontend, on the
//! released checkpoint. Needs
//!
//! - `NMFP_WEIGHTS`: the model dir (`just fetch-nmfp` → `weights/audio/nmfp-triplet`),
//! - `NMFP_REFERENCE`: the file `scripts/nmfp_reference.py` writes,
//! - optionally `NMFP_DEVICE` (default `cpu`).
//!
//! Skipped (passes) without them. `just test-nmfp-parity` sets them up.
//!
//! Each stage is compared on the *reference's* input to it, so a mismatch is
//! located, not compounded: frontend (audio → mel), every conv block
//! (reference mel → block i), fingerprints (reference mel → emb), then the
//! whole graph (audio → emb).

use std::path::PathBuf;

use rlx_nmfp::model::{self, Input, output_names};
use rlx_nmfp::{Device, NmfpConfig, Weights};
use safetensors::SafeTensors;

fn env_path(k: &str) -> Option<PathBuf> {
    rlx_ir::env::read(k)
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

struct Ref {
    bytes: Vec<u8>,
}

impl Ref {
    fn get(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st
            .tensor(name)
            .unwrap_or_else(|_| panic!("reference has no {name}"));
        let v = t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        (v, t.shape().to_vec())
    }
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

/// `(max |a − b|, max |b|)`.
fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let d = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    (d, b.iter().map(|x| x.abs()).fold(0f32, f32::max))
}

fn min_row_cosine(a: &[f32], b: &[f32], dim: usize) -> f32 {
    a.chunks_exact(dim)
        .zip(b.chunks_exact(dim))
        .map(|(x, y)| {
            let d: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
            let nx: f32 = x.iter().map(|p| p * p).sum::<f32>().sqrt();
            let ny: f32 = y.iter().map(|p| p * p).sum::<f32>().sqrt();
            d / (nx * ny)
        })
        .fold(1f32, f32::min)
}

#[test]
fn matches_tensorflow_reference() {
    let (Some(dir), Some(reference)) = (env_path("NMFP_WEIGHTS"), env_path("NMFP_REFERENCE"))
    else {
        eprintln!("skipped: set NMFP_WEIGHTS and NMFP_REFERENCE (see `just test-nmfp-parity`)");
        return;
    };
    let device: Device = rlx_ir::env::read("NMFP_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .parse()
        .expect("NMFP_DEVICE");
    let cfg = NmfpConfig::load(&dir.join("config.yaml")).unwrap();
    let w = Weights::load(&dir, &cfg).unwrap();
    let r = Ref {
        bytes: std::fs::read(&reference).unwrap(),
    };
    let (segments, ss) = r.get("segments");
    let (mel_ref, ms) = r.get("mel");
    let (emb_ref, es) = r.get("emb");
    let (emb_fp16, _) = r.get("emb_fp16");
    let batch = ss[0];
    assert_eq!(ms, [batch, cfg.n_mels, cfg.n_frames()]);
    let dim = es[1];

    let compile = |input: Input| {
        let g = model::build_graph(&cfg, &w.arch, batch, input, true);
        let mut c = rlx_nmfp::compile(device, g);
        for (name, (v, _)) in &w.tensors {
            c.set_param(name, v);
        }
        c
    };

    // Reference mel in: every conv block and the fingerprints.
    let mut from_mel = compile(Input::Mel);
    let out = from_mel.run(&[("mel", &mel_ref)]);
    let names = output_names(&w.arch, Input::Mel, true);
    for (i, name) in names.iter().enumerate().skip(1) {
        let (v, s) = r.get(name);
        let (d, m) = diff(&out[i], &nhwc_to_nchw(&v, &s));
        eprintln!("{name:>6} {s:?}: max |diff| {d:.3e} (max |ref| {m:.2})");
        // f32 sums of up to 3·1024 products, then LayerNorm over the block.
        assert!(d <= 2e-3 * m.max(1.0), "{name}: {d:.3e}");
    }
    let (d, _) = diff(&out[0], &emb_ref);
    let cos = min_row_cosine(&out[0], &emb_ref, dim);
    let cos16 = min_row_cosine(&emb_fp16, &emb_ref, dim);
    eprintln!(
        "   emb from reference mel: max |diff| {d:.3e}, min cosine {cos:.8} \
         (TF mixed_float16 vs f32: {cos16:.8})"
    );
    assert!(d < 1e-4, "emb: {d:.3e}");

    // Audio in: the frontend, and everything end to end.
    let mut from_audio = compile(Input::Audio);
    let out = from_audio.run(&[("audio", &segments)]);
    let mel = &out[1];
    // The graph's mel is [B, 1, F, T]; the reference's [B, F, T] — same order.
    let (d, _) = diff(mel, &mel_ref);
    eprintln!("    mel: max |diff| {d:.3e}");
    // Measured 2.2e-5 (essentia's libm vs Rust's in the filterbank). Building
    // the filterbank edges in f64 instead of essentia's accumulated f32 gives
    // 3.3e-4; a one-frame misalignment ~0.1.
    assert!(d < 1e-4, "mel: {d:.3e}");
    let (d, _) = diff(&out[0], &emb_ref);
    let cos = min_row_cosine(&out[0], &emb_ref, dim);
    eprintln!("    emb from audio: max |diff| {d:.3e}, min cosine {cos:.8}");
    assert!(d < 1e-4 && cos > cos16, "end to end: {d:.3e}, cosine {cos}");
}
