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

//! [`LastKvRunner::open`] on a synthetic HF checkpoint directory: two shards
//! plus `model.safetensors.index.json`, as the release is laid out.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use common::{Sabotage, Tensors, max_diff, reference_logits};
use rlx_core::weight_map::WeightMap;
use rlx_lastkv::synth::{TINY_CONFIG, synth_tensors, tiny_config};
use rlx_lastkv::{LastKvRunner, RunnerOptions, is_lastkv_dir};
use rlx_runtime::Device;
use safetensors::tensor::{Dtype, TensorView};

const IDS: [u32; 10] = [4, 9, 31, 2, 2, 47, 18, 0, 26, 13];

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rlx_lastkv_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn bf16_bits(x: f32) -> u16 {
    // Round to nearest even, as torch does.
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_round(x: f32) -> f32 {
    f32::from_bits((bf16_bits(x) as u32) << 16)
}

/// Write `t` into `dir` as two shards + index, in `dtype` (F32 or BF16).
fn write_checkpoint(dir: &Path, t: &Tensors, dtype: Dtype) {
    std::fs::write(dir.join("config.json"), TINY_CONFIG).unwrap();
    let bytes: BTreeMap<&str, Vec<u8>> = t
        .iter()
        .map(|(k, (d, _))| {
            let b = match dtype {
                Dtype::F32 => d.iter().flat_map(|v| v.to_le_bytes()).collect(),
                Dtype::BF16 => d.iter().flat_map(|v| bf16_bits(*v).to_le_bytes()).collect(),
                _ => unreachable!(),
            };
            (k.as_str(), b)
        })
        .collect();
    let mut weight_map = serde_json::Map::new();
    for (shard, part) in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    .iter()
    .enumerate()
    {
        let views: Vec<(&str, TensorView<'_>)> = bytes
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == shard)
            .map(|(_, (k, b))| (*k, TensorView::new(dtype, t[*k].1.clone(), b).unwrap()))
            .collect();
        for (k, _) in &views {
            weight_map.insert(k.to_string(), (*part).into());
        }
        safetensors::serialize_to_file(views, None, &dir.join(part)).unwrap();
    }
    let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string(&index).unwrap(),
    )
    .unwrap();
}

fn opts() -> RunnerOptions {
    RunnerOptions::new(Device::Cpu).max_ctx(16)
}

#[test]
fn opening_a_directory_equals_building_from_memory() {
    let cfg = tiny_config();
    let t = synth_tensors(&cfg, 3);
    let dir = temp_dir("f32");
    write_checkpoint(&dir, &t, Dtype::F32);
    assert!(is_lastkv_dir(&dir));

    let mut from_dir = LastKvRunner::open(&dir, opts()).unwrap();
    let c = cfg.clone();
    let mut from_mem = LastKvRunner::from_loader(
        cfg,
        move || Ok(WeightMap::from_tensors(synth_tensors(&c, 3))),
        opts(),
    )
    .unwrap();
    // Same graph, same f32 values: any difference is a loading mistake.
    assert_eq!(
        from_dir.feed_all(&IDS).unwrap(),
        from_mem.feed_all(&IDS).unwrap()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The release ships BF16. `WeightStorage::Auto` keeps the projections in
/// BF16; the result must match the reference run on the BF16-rounded values.
#[test]
fn bf16_checkpoint_matches_reference() {
    let cfg = tiny_config();
    let t = synth_tensors(&cfg, 5);
    let dir = temp_dir("bf16");
    write_checkpoint(&dir, &t, Dtype::BF16);
    let rounded: Tensors = t
        .iter()
        .map(|(k, (d, s))| {
            (
                k.clone(),
                (d.iter().map(|v| bf16_round(*v)).collect(), s.clone()),
            )
        })
        .collect::<HashMap<_, _>>();
    let want = reference_logits(&cfg, &rounded, &IDS, Sabotage::default());

    let mut run = LastKvRunner::open(&dir, opts()).unwrap();
    let got = run.feed_all(&IDS).unwrap();
    let (d, _) = max_diff(&got, &want);
    eprintln!("bf16 checkpoint: max |Δ| = {d:.3e}");
    // bf16 weights × f32 activations: the products are exact in f32, so only
    // accumulation order separates them.
    assert!(d < 1e-4, "max |Δ| = {d:e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn loading_is_strict() {
    let cfg = tiny_config();
    let mut t = synth_tensors(&cfg, 3);
    t.insert(
        "model.layers.0.self_attn.extra".into(),
        (vec![0.0; 2], vec![2]),
    );
    t.remove("model.layers.2.self_attn.deep_v_scale");
    let dir = temp_dir("strict");
    write_checkpoint(&dir, &t, Dtype::F32);
    let err = LastKvRunner::open(&dir, opts()).err().unwrap().to_string();
    assert!(
        err.contains("model.layers.2.self_attn.deep_v_scale"),
        "{err}"
    );
    assert!(err.contains("model.layers.0.self_attn.extra"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
