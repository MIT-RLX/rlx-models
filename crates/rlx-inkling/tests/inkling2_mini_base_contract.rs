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

//! `thinkingmachines/Inkling-2-Mini-Base` against this crate, no weights.
//!
//! The base checkpoint is the pre-instruct sibling of Inkling-2-Mini. Its
//! `config.json` differs in three places — no `mtp_config` block, `eos_token_id
//! = 199999` and a 512k `model_max_length` — and its safetensors carry the
//! vision tower next to the trunk. The fixtures under
//! `tests/fixtures/inkling2_mini_base/` are the published `config.json` and
//! every tensor's dtype and shape, read from the shard headers by HTTP range.
//!
//! The text half is asserted *equal* to the Inkling-2-Mini manifest that
//! `inkling2_contract.rs` already pins both ways, so everything proven there
//! holds here; the rest must be exactly the vision tower.

use rlx_inkling::inkling2::Inkling2Config;
use rlx_inkling::inkling2::vision::VisionConfig;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn json(rel: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(rel)).unwrap()).unwrap()
}

/// `name → (dtype, shape)`.
fn manifest(rel: &str) -> BTreeMap<String, Value> {
    json(rel)
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

#[test]
fn the_base_config_parses_without_an_mtp_block() {
    let v = json("inkling2_mini_base/config.json");
    assert!(
        v.get("mtp_config").is_none(),
        "the fixture is the base file"
    );
    let base = Inkling2Config::from_hf_value(&v).unwrap();
    let mini = Inkling2Config::from_hf_value(&json("inkling2_mini/config.json")).unwrap();

    assert_eq!(
        base.eos,
        Some(199_999),
        "the base model ends on <|endoftext|>"
    );
    // Everything that shapes the graph is the instruct model's.
    assert_eq!(
        (base.hidden, base.layers, base.vocab, base.unpadded_vocab),
        (mini.hidden, mini.layers, mini.vocab, mini.unpadded_vocab)
    );
    assert_eq!(base.looped, mini.looped);
    assert_eq!(base.swa, mini.swa);
    assert_eq!(
        (base.experts, base.top_k, base.moe_inter),
        (mini.experts, mini.top_k, mini.moe_inter)
    );
    assert_eq!(base.image_token, mini.image_token);
    assert_eq!(base.applications().len(), mini.applications().len());
}

#[test]
fn the_text_tensors_are_the_instruct_models() {
    let base = manifest("inkling2_mini_base/hf_manifest.json");
    let mini = manifest("inkling2_mini/hf_manifest.json");
    for (name, want) in &mini {
        assert_eq!(base.get(name), Some(want), "`{name}` (dtype, shape)");
    }
}

/// What the base adds is the vision tower, and nothing else: 6 embedding /
/// pre-norm tensors, 2 projector matrices and 18 per block — the set the HF
/// branch of `VisionSource` maps onto mmproj names.
#[test]
fn the_rest_is_exactly_the_vision_tower() {
    let base = manifest("inkling2_mini_base/hf_manifest.json");
    let mini = manifest("inkling2_mini/hf_manifest.json");
    let extra: Vec<&String> = base.keys().filter(|n| !mini.contains_key(*n)).collect();
    assert!(
        extra.iter().all(|n| n.starts_with("model.visual.")),
        "non-vision tensors beyond the instruct manifest: {:?}",
        extra
            .iter()
            .filter(|n| !n.starts_with("model.visual."))
            .collect::<Vec<_>>()
    );

    let vc = VisionConfig::from_hf_value(&json("inkling2_mini_base/config.json")).unwrap();
    assert_eq!(extra.len(), 6 + 2 + 18 * vc.layers);
    let per_block: Vec<&String> = extra
        .iter()
        .copied()
        .filter(|n| n.starts_with("model.visual.backbone.layers."))
        .collect();
    assert_eq!(per_block.len(), 18 * vc.layers);
    for l in 0..vc.layers {
        let q = format!("model.visual.backbone.layers.{l}.self_attn.q_proj.weight");
        let shape = &base[&q][1];
        assert_eq!(shape, &serde_json::json!([vc.hidden, vc.hidden]), "{q}");
    }
}
