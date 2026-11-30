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

//! Objective and image gradient vs torchvision's autograd, on the released
//! GoogLeNet weights.
//!
//! Needs the checkpoint and a fixture from `scripts/deepdream_reference.py`
//! (absolute paths — the test runs from the crate directory):
//!
//! ```text
//! DEEPDREAM_WEIGHTS=$PWD/weights/vision/googlenet/googlenet-1378be20.pth \
//! DEEPDREAM_REF=/tmp/deepdream-ref.json \
//! RLX_DEEPDREAM_DEVICE=cpu cargo test -p rlx-deepdream --release --test parity
//! ```
//!
//! Skips (passes) without the two variables. `DEEPDREAM_DEBUG=1` prints the
//! largest per-pixel differences.
//!
//! Two references per case:
//!
//! - **`grad_folded`** — torchvision with each BatchNorm folded into its conv,
//!   the network rlx builds. Usually equal to ~1e-8 (150×211, 224×224 on
//!   CPU/Metal/MLX/wgpu), but convolution accumulation order still differs,
//!   so a near-tied window can flip here too (160×160 inception4c: 7e-4 of
//!   max|g|, cosine 0.99999998). Checked by cosine > 0.9999999 and 0.2%.
//! - **`grad`** — stock torchvision. From inception3a on, it differs from the
//!   folded network *in torch itself* by up to ~0.5% of max|g| in one patch:
//!   the fold's rounding flips a maxpool1 window whose top two inputs are
//!   3e-7 apart. Checked by cosine and a 1% per-pixel bound.
//!
//! The objective matches both within ~1e-6 relative.

use rlx_deepdream::{Dreamer, GoogLeNet, Objective, Planar};
use rlx_ir::env;

#[test]
fn loss_and_gradient_match_torchvision() {
    let (Some(weights), Some(reference)) = (
        env::read("DEEPDREAM_WEIGHTS").ok(),
        env::read("DEEPDREAM_REF").ok(),
    ) else {
        eprintln!("skipping: set DEEPDREAM_WEIGHTS and DEEPDREAM_REF");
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
    let h = fixture["height"].as_u64().unwrap() as usize;
    let w = fixture["width"].as_u64().unwrap() as usize;
    let image = Planar::new(3, h, w, floats(&fixture["image"])).unwrap();
    let net = GoogLeNet::open(&weights).unwrap();

    for case in fixture["cases"].as_array().unwrap() {
        let spec = case["objectives"].as_str().unwrap();
        let mut dreamer =
            Dreamer::new(net.clone(), Objective::parse_list(spec).unwrap(), device).unwrap();
        let (loss, grad) = dreamer.gradient(&image).unwrap();
        let want_loss = case["loss"].as_f64().unwrap() as f32;
        let stock = floats(&case["grad"]);
        let folded = floats(&case["grad_folded"]);
        let loss_rel = (loss - want_loss).abs() / want_loss.abs();
        let (cos_stock, max_stock, scale) = compare(&grad, &stock);
        let (cos_folded, max_folded, _) = compare(&grad, &folded);
        eprintln!(
            "{device:?} {spec}: loss rel {loss_rel:.1e}; vs folded: cosine {cos_folded:.8}, \
             max|Δ| {max_folded:.1e}; vs stock: cosine {cos_stock:.7}, max|Δ| {max_stock:.1e}; \
             max|g| {scale:.1e}"
        );
        if env::read("DEEPDREAM_DEBUG").is_ok() {
            let mut idx: Vec<usize> = (0..grad.len()).collect();
            idx.sort_by(|&i, &j| {
                (grad[j] - folded[j])
                    .abs()
                    .total_cmp(&(grad[i] - folded[i]).abs())
            });
            for &i in idx.iter().take(8) {
                let (c, y, x) = (i / (h * w), (i / w) % h, i % w);
                eprintln!(
                    "  c{c} y{y} x{x}: rlx {:.4e} folded {:.4e} stock {:.4e}",
                    grad[i], folded[i], stock[i]
                );
            }
        }
        assert!(
            cos_folded > 0.999_999_9,
            "{spec}: vs folded cosine {cos_folded}"
        );
        assert!(loss_rel < 1e-5, "{spec}: loss {loss} vs {want_loss}");
        assert!(
            max_folded < 2e-3 * scale,
            "{spec}: vs folded max|Δ| {max_folded} of {scale}"
        );
        assert!(cos_stock > 0.99998, "{spec}: vs stock cosine {cos_stock}");
        assert!(
            max_stock < 1e-2 * scale,
            "{spec}: vs stock max|Δ| {max_stock} of {scale}"
        );
    }
}

/// (cosine, max |a − b|, max |b|).
fn compare(a: &[f32], b: &[f32]) -> (f64, f32, f32) {
    assert_eq!(a.len(), b.len());
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().sqrt();
    let max_abs = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = b.iter().map(|y| y.abs()).fold(0.0f32, f32::max);
    (dot / (na * nb), max_abs, scale)
}
