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

//! Vision-transformer backbones vs Hugging Face transformers' autograd: the
//! objective and its image gradient, for every family `load` detects,
//! against a float64 torch run.
//!
//! ```text
//! .venv-trocr/bin/python scripts/deepdream_vit_reference.py --out /tmp/dd-vit
//! DEEPDREAM_VIT_REF=/tmp/dd-vit/reference.json \
//!     cargo test -p rlx-deepdream --release --test parity_vit -- --nocapture
//! ```
//!
//! The default fixture holds tiny random models of DINOv2 (± registers),
//! DINOv3 (plain, gated), SigLIP, CLIP and ViT at a non-native 10×13 patch
//! grid; `--real DIR` writes one for a downloaded checkpoint. Skips (passes)
//! without `DEEPDREAM_VIT_REF`; `RLX_DEEPDREAM_DEVICE` picks the backend.

use rlx_deepdream::{Dreamer, Objective, Planar};
use rlx_ir::env;

#[test]
fn vit_backbones_match_transformers() {
    let Ok(reference) = env::read("DEEPDREAM_VIT_REF") else {
        eprintln!("skipping: set DEEPDREAM_VIT_REF");
        return;
    };
    let device = env::var("RLX_DEEPDREAM_DEVICE")
        .map(|d| d.parse().unwrap())
        .unwrap_or(rlx_runtime::Device::Cpu);
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&reference).unwrap()).unwrap();
    let floats = |v: &serde_json::Value| -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let mut failures = Vec::new();
    for (name, m) in fixture["models"].as_object().unwrap() {
        let net = rlx_deepdream::load(m["dir"].as_str().unwrap()).unwrap();
        let (h, w) = (
            m["height"].as_u64().unwrap() as usize,
            m["width"].as_u64().unwrap() as usize,
        );
        let image = Planar::new(3, h, w, floats(&m["image"])).unwrap();
        for case in m["cases"].as_array().unwrap() {
            let spec = case["objectives"].as_str().unwrap();
            let mut d =
                Dreamer::shared(net.clone(), Objective::parse_list(spec).unwrap(), device).unwrap();
            let (loss, grad) = d.gradient(&image).unwrap();
            let want_loss = case["loss"].as_f64().unwrap() as f32;
            let want = floats(&case["grad"]);
            let dot: f64 = grad
                .iter()
                .zip(&want)
                .map(|(a, b)| (*a as f64) * (*b as f64))
                .sum();
            let na = grad.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let nb = want.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb);
            let max = want.iter().map(|b| b.abs()).fold(0.0f32, f32::max);
            let diff = grad
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let rel = (loss - want_loss).abs() / want_loss.abs();
            // The reference is float64. An f32 gradient can only be asked to
            // land as close to it as torch's own f32 run does (2× slack) —
            // DINOv3's large activations put that at a cosine of ~0.9995 —
            // or within the fixed bound, whichever is looser.
            let t_cos = case["torch_f32_cosine"].as_f64().unwrap_or(1.0);
            let t_diff = case["torch_f32_max_diff"].as_f64().unwrap_or(0.0) as f32;
            let cos_ok = 1.0 - cos <= (2.0 * (1.0 - t_cos)).max(1e-5);
            let diff_ok = diff <= (2.0 * t_diff).max(2e-3 * max);
            let ok = rel < 1e-4 && cos_ok && diff_ok;
            eprintln!(
                "{device:?} {:<8} {name:<13} {spec:<18} loss rel {rel:.1e}  cosine {cos:.8} \
                 (torch f32 {t_cos:.8})  max|Δ| {diff:.1e} of {max:.1e}{}",
                net.family(),
                if ok { "" } else { "  ← FAIL" }
            );
            if !ok {
                failures.push(format!("{name} {spec}"));
            }
        }
    }
    assert!(failures.is_empty(), "mismatches: {failures:?}");
}
