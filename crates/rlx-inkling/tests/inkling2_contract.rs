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

//! The real Inkling-2-Mini contract, no weights: the published `config.json`,
//! the safetensors manifest, and the headers of Unsloth's `UD-Q4_K_M` in both
//! layouts (top-level file = PR #32695, `Shard_Rewrite/` = llama.cpp master),
//! read by HTTP range into `tests/fixtures/inkling2_mini/`. Every tensor the
//! model reads must exist with the declared shape, and every stored text
//! tensor must be read.

use rlx_gguf::MetaValue;
use rlx_inkling::inkling2::{
    GgufDialect, Inkling2Config, Inkling2Source, LoopConfig, expected_shapes, gguf_stored_name,
    hf_stored_name,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling2_mini")
}

fn json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir().join(name)).unwrap()).unwrap()
}

fn meta(v: &Value) -> MetaValue {
    match v {
        Value::Bool(b) => MetaValue::Bool(*b),
        Value::String(s) => MetaValue::String(s.clone()),
        Value::Number(n) if n.is_u64() => MetaValue::U32(n.as_u64().unwrap() as u32),
        Value::Number(n) => MetaValue::F32(n.as_f64().unwrap() as f32),
        Value::Array(a) => MetaValue::Array(a.iter().map(meta).collect()),
        other => panic!("unexpected metadata {other}"),
    }
}

/// `(config, dialect, name → row-major shape)` of a recorded GGUF header.
fn gguf(name: &str) -> (Inkling2Config, GgufDialect, BTreeMap<String, Vec<usize>>) {
    let v = json(name);
    let md: HashMap<String, MetaValue> = v["metadata"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, x)| (k.clone(), meta(x)))
        .collect();
    let (cfg, dialect) = Inkling2Config::from_gguf_metadata(&md).unwrap();
    let tensors = v["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, x)| {
            let mut s: Vec<usize> = x[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            s.reverse();
            (k.clone(), s)
        })
        .collect();
    (cfg, dialect, tensors)
}

fn hf_config() -> Inkling2Config {
    Inkling2Config::from_hf_value(&json("config.json")).unwrap()
}

#[test]
fn published_config() {
    let c = hf_config();
    assert_eq!(
        (c.hidden, c.layers, c.vocab, c.unpadded_vocab),
        (2304, 24, 201024, 200058)
    );
    assert_eq!(
        c.looped,
        Some(LoopConfig {
            start: 6,
            end: 18,
            passes: 3,
            gate_rank: 64,
            varying: false,
        })
    );
    let full: Vec<usize> = (0..24).filter(|&l| !c.swa[l]).collect();
    assert_eq!(full, vec![5, 11, 17, 23]);
    assert_eq!((c.experts, c.top_k, c.moe_inter), (128, 8, 1152));
    assert_eq!(c.applications().len(), 48);
    assert_eq!(c.n_slots(), 48);
    assert_eq!(c.eos, Some(200006));
    assert_eq!(c.image_token, 200054);
}

#[test]
fn published_vision_config() {
    let v = rlx_inkling::inkling2::VisionConfig::from_hf_value(&json("config.json")).unwrap();
    assert_eq!((v.hidden, v.layers, v.heads, v.inter), (1024, 23, 16, 4096));
    assert_eq!((v.patch, v.merge, v.grid, v.tile()), (20, 2, 32, 40));
}

#[test]
fn both_gguf_layouts_describe_the_published_config() {
    let want = hf_config();
    for (file, dialect) in [
        ("gguf_unrolled.json", GgufDialect::Unrolled),
        ("gguf_loop.json", GgufDialect::Loop),
    ] {
        let (cfg, d, _) = gguf(file);
        assert_eq!(d, dialect, "{file}");
        assert_eq!(cfg, want, "{file}");
    }
}

#[test]
fn gguf_manifests_match_both_ways() {
    for file in ["gguf_unrolled.json", "gguf_loop.json"] {
        let (cfg, dialect, tensors) = gguf(file);
        let lp = cfg.looped.unwrap();
        let mut read: HashSet<String> = HashSet::new();
        for (key, shape) in expected_shapes(&cfg) {
            if dialect == GgufDialect::Unrolled && key.ends_with(".loop_msg_query.weight") {
                continue; // gathered from the two global tables below
            }
            let name = gguf_stored_name(dialect, &key);
            let got = tensors
                .get(&name)
                .unwrap_or_else(|| panic!("{file}: `{name}` (for `{key}`) missing"));
            assert_eq!(got, &shape, "{file}: `{name}`");
            read.insert(name);
        }
        if dialect == GgufDialect::Unrolled {
            for t in ["loop_res_query.weight", "loop_kv_res_query.weight"] {
                assert_eq!(tensors[t], vec![2 * lp.core(), cfg.hidden], "{file}: {t}");
                read.insert(t.to_string());
            }
        }
        // Per-expert factors sit beside the NVFP4 banks.
        let scales: Vec<&String> = tensors
            .keys()
            .filter(|n| n.ends_with("_exps.scale"))
            .collect();
        for s in &scales {
            assert_eq!(tensors[*s], vec![cfg.experts], "{file}: {s}");
            read.insert((*s).clone());
        }
        assert_eq!(scales.len(), 40, "{file}: NVFP4 banks of layers 0–19");
        let unread: Vec<&String> = tensors.keys().filter(|n| !read.contains(*n)).collect();
        assert!(unread.is_empty(), "{file}: tensors never read: {unread:?}");
    }
}

#[test]
fn hf_manifest_matches_both_ways() {
    let cfg = hf_config();
    let man: BTreeMap<String, Vec<usize>> = json("hf_manifest.json")
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let s = v[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            (k.clone(), s)
        })
        .collect();
    let mut read: HashSet<String> = HashSet::new();
    for (key, shape) in expected_shapes(&cfg) {
        if key.ends_with(".loop_msg_query.weight") {
            continue;
        }
        let name = hf_stored_name(&cfg, &key).unwrap_or_else(|| panic!("no HF name for `{key}`"));
        let got = man
            .get(&name)
            .unwrap_or_else(|| panic!("`{name}` (for `{key}`) missing"));
        // Reshaped on load: convs ([C,1,K] / lag-major [K,C]), the relative
        // table (transposed), packed expert banks.
        let reshaped = key.contains("_conv.weight")
            || key.ends_with("attn_rel_bias.weight")
            || key.ends_with("_exps.weight");
        if !reshaped {
            assert_eq!(got, &shape, "`{name}`");
        }
        read.insert(name);
    }
    for t in [
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
    ] {
        assert_eq!(man[t], vec![24, cfg.hidden], "{t}");
        read.insert(t.to_string());
    }
    let companion = |n: &str| {
        ["_scale", "_amax", "_outer_scale_denominator"]
            .iter()
            .any(|s| n.ends_with(s) && read.contains(n.strip_suffix(s).unwrap()))
    };
    let unread: Vec<&String> = man
        .keys()
        .filter(|n| !read.contains(*n) && !companion(n))
        .collect();
    assert!(unread.is_empty(), "tensors never read: {unread:?}");
    // The canonical list itself has no duplicates.
    let keys = Inkling2Source::canonical_keys(&cfg);
    assert_eq!(keys.len(), keys.iter().collect::<HashSet<_>>().len());
}

/// Every ggml type in any of Unsloth's ten `Inkling-2-Mini-UD-*` files (from
/// their headers) is one rlx reads: a native float, or a packed scheme whose
/// block size the headers' byte spans agree with.
#[test]
fn every_unsloth_quant_uses_readable_types() {
    use rlx_gguf::GgmlType;
    let v = json("quant_types.json");
    for (quant, types) in v.as_object().unwrap() {
        for pair in types.as_array().unwrap() {
            let id = pair[0].as_u64().unwrap() as u32;
            let ty = GgmlType::from_u32(id).unwrap_or_else(|e| panic!("{quant}: type {id}: {e}"));
            let native = matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
            assert!(
                native || rlx_core::weight_loader::ggml_type_to_quant_scheme(ty).is_some(),
                "{quant}: {ty:?} (type {id}) has no packed scheme"
            );
        }
    }
}
