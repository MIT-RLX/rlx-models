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

//! The released checkpoint's contract, from committed fixtures: both
//! revisions' `config.json` verbatim, and the tensor manifest (name, dtype,
//! shape) read from the safetensors headers of `ZefanCai/LastKV-LLM-8B-Base`.

use std::collections::{BTreeMap, BTreeSet};

use rlx_flow::WeightStorage;
use rlx_lastkv::step::{StepDims, build_lastkv_step_flow};
use rlx_lastkv::synth::{synth_weights, tiny_config};
use rlx_lastkv::{LastKvConfig, config::MODEL_TYPE};

const CONFIG_8K: &str = include_str!("fixtures/lastkv_8b_config.json");
const CONFIG_256K: &str = include_str!("fixtures/lastkv_8b_256k_config.json");
const TENSORS: &str = include_str!("fixtures/lastkv_8b_tensors.tsv");

fn manifest() -> BTreeMap<String, Vec<usize>> {
    TENSORS
        .lines()
        .map(|l| {
            let mut f = l.split('\t');
            let name = f.next().unwrap().to_string();
            let _dtype = f.next().unwrap();
            let shape = f
                .next()
                .unwrap()
                .split('x')
                .map(|d| d.parse().unwrap())
                .collect();
            (name, shape)
        })
        .collect()
}

#[test]
fn both_revisions_parse() {
    for (text, ctx) in [(CONFIG_8K, 8192), (CONFIG_256K, 262_144)] {
        let cfg = LastKvConfig::from_hf_json(text).unwrap();
        assert_eq!(cfg.chunk_size, 1024);
        assert_eq!(cfg.layers(), 32);
        assert_eq!((cfg.heads(), cfg.kv_heads(), cfg.head_dim()), (32, 8, 128));
        assert_eq!(cfg.base.max_position_embeddings, ctx);
        assert!(cfg.use_rope && cfg.use_qk_norm && cfg.deep_kv_rescale);
        // Llama-3 scaling must be in effect: the lowest frequency is divided
        // by the factor (8).
        let f = cfg.inv_freq();
        let unscaled = 1.0 / 500_000f64.powf(126.0 / 128.0);
        assert!((f[63] - unscaled / 8.0).abs() < 1e-12 * unscaled);
    }
}

#[test]
fn tensor_names_and_shapes_match_the_checkpoint() {
    let cfg = LastKvConfig::from_hf_json(CONFIG_8K).unwrap();
    let m = manifest();
    assert_eq!(m.len(), 419);
    let want: BTreeSet<String> = cfg.tensor_names().into_iter().collect();
    let have: BTreeSet<String> = m.keys().cloned().collect();
    assert_eq!(
        want.symmetric_difference(&have).collect::<Vec<_>>(),
        Vec::<&String>::new()
    );
    let (h, i, v) = (cfg.hidden(), cfg.base.intermediate_size, cfg.vocab());
    for (name, shape) in &m {
        let expect: Vec<usize> =
            if name.ends_with("q_proj.weight") || name.ends_with("o_proj.weight") {
                vec![h, h]
            } else if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
                vec![cfg.kv_width(), h]
            } else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
                vec![i, h]
            } else if name.ends_with("down_proj.weight") {
                vec![h, i]
            } else if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                vec![cfg.head_dim()]
            } else if name.ends_with("deep_v_scale") || name.ends_with("prev_chunk_alphas") {
                vec![cfg.kv_heads()]
            } else if name.ends_with("norm.weight") {
                vec![h]
            } else {
                vec![v, h]
            };
        assert_eq!(shape, &expect, "{name}");
    }
}

/// The graph reads every tensor the config names, and nothing else — the
/// other half of strict loading.
#[test]
fn step_graph_consumes_every_tensor() {
    let cfg = tiny_config();
    let mut w = synth_weights(&cfg, 1);
    let dims = StepDims::for_context(&cfg, 2, 16);
    let _ = build_lastkv_step_flow(
        &cfg,
        &mut rlx_core::flow_util::WeightMapSource(&mut w),
        dims,
        WeightStorage::F32,
    )
    .unwrap();
    let left: Vec<&str> = w.keys().collect();
    assert!(left.is_empty(), "unread: {left:?}");
}

#[test]
fn unsupported_configs_are_refused() {
    let mut v: serde_json::Value = serde_json::from_str(CONFIG_8K).unwrap();
    v["v_gap"] = 4.into();
    let err = LastKvConfig::from_hf_json(&v.to_string()).unwrap_err();
    assert!(err.to_string().contains("final-layer"), "{err}");

    let mut v: serde_json::Value = serde_json::from_str(CONFIG_8K).unwrap();
    v["deep_scale_frozen"] = true.into();
    assert!(LastKvConfig::from_hf_json(&v.to_string()).is_err());

    let mut v: serde_json::Value = serde_json::from_str(CONFIG_8K).unwrap();
    v["model_type"] = "llama".into();
    assert!(LastKvConfig::from_hf_json(&v.to_string()).is_err());
    assert!(CONFIG_8K.contains(MODEL_TYPE));
}

#[test]
fn deep_capacity_covers_the_whole_context() {
    let cfg = LastKvConfig::from_hf_json(CONFIG_8K).unwrap();
    // At position 8191, 7 chunks are complete: 6 are old (deep), 1 blended.
    assert_eq!(StepDims::for_context(&cfg, 1, 8192).deep_cap, 6 * 1024);
    // 8193 positions need a 7th old chunk at position 8192.
    assert_eq!(StepDims::for_context(&cfg, 1, 8193).deep_cap, 7 * 1024);
    assert_eq!(StepDims::for_context(&cfg, 1, 2048).deep_cap, 0);
}
