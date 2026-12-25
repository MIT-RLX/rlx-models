// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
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

//! Against `transformers`' `CLIPVisionModelWithProjection` on the real weights
//! (`scripts/openclip_dump_reference.py`). `$RLX_OPENCLIP_MODEL`: the encoder's
//! folder; `$RLX_OPENCLIP_FIXTURE`: the dump. Prints SKIP when either is unset.

use std::path::PathBuf;

use rlx_core::weight_map::WeightMap;
use rlx_openclip::{OpenClipVision, preprocess_rgb};
use rlx_runtime::Device;
use safetensors::SafeTensors;

const LAYERS: [usize; 6] = [0, 8, 11, 16, 24, 32];

fn env(k: &str) -> Option<PathBuf> {
    rlx_ir::env::var_os(k).map(PathBuf::from)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|v| v.is_finite()));
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn run_on(device: Device) {
    let (Some(model), Some(fix)) = (env("RLX_OPENCLIP_MODEL"), env("RLX_OPENCLIP_FIXTURE")) else {
        eprintln!("SKIP: RLX_OPENCLIP_MODEL / RLX_OPENCLIP_FIXTURE unset");
        return;
    };
    let path = fix.join("reference.safetensors");
    let bytes = std::fs::read(&path).expect("reference");
    let raw = SafeTensors::deserialize(&bytes).expect("reference");
    let mut floats: Vec<String> = vec!["image_embeds".into()];
    floats.extend(LAYERS.map(|l| format!("hidden_{l}")));
    let get = |k: &str| -> Vec<f32> {
        let t = raw.tensor(k).expect("tensor");
        t.data()
            .as_chunks()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };

    // preprocessing, bit-exact up to the final float division
    let n = raw.tensor("image_embeds").expect("image_embeds").shape()[0];
    let mut pixels = vec![];
    for i in 0..n {
        let t = raw.tensor(&format!("rgb_{i}")).expect("rgb");
        let (h, w) = (t.shape()[0], t.shape()[1]);
        let want = get(&format!("pixels_{i}"));
        let d = max_abs(&preprocess_rgb(t.data(), w, h, 224).expect("rgb"), &want);
        eprintln!("pixels {w}x{h}: {d:.1e}");
        assert!(d < 1e-6, "image {i} ({w}x{h}): {d}");
        pixels.extend(want);
    }

    let mut m = OpenClipVision::builder()
        .weights(&model)
        .device(device)
        .batch(4) // 6 images: one full and one padded run
        .hidden_layers(&LAYERS)
        .build()
        .expect("build");
    let y = m.encode_pixels(&pixels).expect("encode");
    assert_eq!(y.hidden.len(), LAYERS.len());
    let mut all = vec![("image_embeds".to_string(), &y.image_embeds)];
    all.extend(y.hidden.iter().map(|(l, h)| (format!("hidden_{l}"), h)));
    for (k, got) in all {
        let want = get(&k);
        // relative error of every token (row)
        let width = if k == "image_embeds" { 1024 } else { 1280 };
        let mut e: Vec<f32> = got
            .chunks_exact(width)
            .zip(want.chunks_exact(width))
            .map(|(a, b)| {
                let d = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
                (d / b.iter().map(|v| v * v).sum::<f32>()).sqrt()
            })
            .collect();
        assert_eq!(got.len(), want.len());
        e.sort_by(f32::total_cmp);
        let (median, worst) = (e[e.len() / 2], e[e.len() - 1]);
        eprintln!("[{device:?}] {k:14} relative error: median {median:.1e}, worst {worst:.1e}");
        // Float32 rounding. Against a float64 run the median of layer 32 is 6e-6 here
        // and 3e-6 in PyTorch's own float32; a few tokens of deep layers are
        // ill-conditioned (worst: 2e-3 here, 5e-4 in PyTorch, the same token).
        assert!(median < 3e-5 && worst < 6e-3, "{k}: {median}, {worst}");
    }
    // nothing of the real file is unknown to the graph (checked while building), and
    // a truncated tower gives the same features
    let mut w = WeightMap::from_file(model.join("model.safetensors").to_str().expect("path"))
        .expect("weights");
    let mut cut = OpenClipVision::builder()
        .device(device)
        .hidden_layers(&[8])
        .projection(false)
        .build_from(m.config().clone(), &mut w)
        .expect("build");
    let c = cut.encode_pixels(&pixels[..3 * 224 * 224]).expect("encode");
    let full = &y.hidden[1].1[..c.hidden[0].1.len()];
    assert!(c.image_embeds.is_empty() && max_abs(&c.hidden[0].1, full) < 1e-3);
}

#[test]
fn cpu() {
    run_on(Device::Cpu);
}
