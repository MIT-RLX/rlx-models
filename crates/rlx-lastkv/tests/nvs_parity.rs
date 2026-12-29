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

//! The NVS view graph against the LastKV PyTorch `NVSModel` itself.
//!
//! `tests/fixtures/nvs/tiny_*` come from `scripts/nvs_reference.py tiny`: a
//! random 16×16, 2-layer, 32-wide model per `to_kv_mode`, three context views
//! and two targets, rendered in f32 by the reference `render`.

use std::path::PathBuf;

use rlx_core::weight_map::WeightMap;
use rlx_lastkv::nvs::render::{ContextView, NvsRenderer};
use rlx_lastkv::nvs::{Camera, KvMode, NvsConfig};
use rlx_runtime::Device;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nvs")
        .join(name)
}

fn read_f32(name: &str) -> Vec<f32> {
    std::fs::read(fixture(name))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn device() -> Device {
    std::env::var("RLX_LASTKV_TEST_DEVICE")
        .ok()
        .map(|d| d.parse().expect("RLX_LASTKV_TEST_DEVICE"))
        .unwrap_or(Device::Cpu)
}

fn tiny_cfg(mode: KvMode) -> NvsConfig {
    NvsConfig {
        image_size: 16,
        patch_size: 8,
        dim: 32,
        layers: 2,
        head_dim: 8,
        inter_multi: 3,
        vi_rms_norm: true,
        kv_mode: mode,
    }
}

fn tag(mode: KvMode) -> &'static str {
    match mode {
        KvMode::SharedLast => "tiny_shared_last",
        KvMode::PerLayer => "tiny_per_layer",
    }
}

struct Case {
    context: Vec<ContextView>,
    targets: Vec<Camera>,
    want: Vec<f32>,
}

fn case(mode: KvMode) -> Case {
    let t = tag(mode);
    let cams: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("{t}_cameras.json"))).unwrap(),
    )
    .unwrap();
    let cam = |k: &serde_json::Value, m: &serde_json::Value| Camera {
        intrinsics: serde_json::from_value(k.clone()).unwrap(),
        c2w: serde_json::from_value(m.clone()).unwrap(),
    };
    let ctx_cams: Vec<Camera> = cams["context_intrinsics"]
        .as_array()
        .unwrap()
        .iter()
        .zip(cams["context_c2w"].as_array().unwrap())
        .map(|(k, m)| cam(k, m))
        .collect();
    let targets = cams["target_intrinsics"]
        .as_array()
        .unwrap()
        .iter()
        .zip(cams["target_c2w"].as_array().unwrap())
        .map(|(k, m)| cam(k, m))
        .collect();
    let imgs = read_f32(&format!("{t}_context.f32"));
    let per = imgs.len() / ctx_cams.len();
    let context = ctx_cams
        .into_iter()
        .enumerate()
        .map(|(i, camera)| ContextView {
            rgb: imgs[i * per..(i + 1) * per].to_vec(),
            camera,
        })
        .collect();
    Case {
        context,
        targets,
        want: read_f32(&format!("{t}_render.f32")),
    }
}

fn renderer(mode: KvMode, cap_views: usize) -> NvsRenderer {
    let w = WeightMap::from_file(
        fixture(&format!("{}.safetensors", tag(mode)))
            .to_str()
            .unwrap(),
    )
    .unwrap();
    NvsRenderer::from_weights(tiny_cfg(mode), w, device(), cap_views).unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn std_dev(v: &[f32]) -> f32 {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32).sqrt()
}

#[test]
fn renders_match_the_reference_in_both_kv_modes() {
    for mode in [KvMode::SharedLast, KvMode::PerLayer] {
        let c = case(mode);
        // Spare history capacity must be invisible: 3 views in a graph for 5.
        for cap in [3, 5] {
            let mut r = renderer(mode, cap);
            let got: Vec<f32> = r.render(&c.context, &c.targets).unwrap().concat();
            let d = max_diff(&got, &c.want);
            eprintln!(
                "{mode:?} cap {cap}: max |Δ| = {d:.3e} (render std {:.3e})",
                std_dev(&c.want)
            );
            assert!(d < 1e-5, "{mode:?} cap {cap}: max |Δ| = {d:e}");
        }
    }
}

/// Each target reads the history and never extends it.
#[test]
fn targets_are_independent() {
    let c = case(KvMode::SharedLast);
    let mut r = renderer(KvMode::SharedLast, 3);
    let both = r.render(&c.context, &c.targets).unwrap();
    let second = r.render(&c.context, &c.targets[1..]).unwrap();
    assert_eq!(both[1], second[0]);
}

/// The history matters, and so does which views are in it: dropping a context
/// view moves the render far beyond the parity tolerance.
#[test]
fn the_history_is_read() {
    let c = case(KvMode::SharedLast);
    let mut r = renderer(KvMode::SharedLast, 3);
    let fewer: Vec<f32> = r.render(&c.context[..2], &c.targets).unwrap().concat();
    let d = max_diff(&fewer, &c.want);
    eprintln!("two of three context views: moves the render by {d:.3e}");
    assert!(d > 1e-3, "{d:e}");
}
