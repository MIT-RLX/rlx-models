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

//! Google MedGemma 2 (`google/medgemma-2-E4B-it`, `-26B-A4B-it`) against this
//! crate, no weights.
//!
//! MedGemma 2 is a retrain of Gemma 4: `model_type = gemma4`, and the GGUF
//! headers of both sizes (and the E4B mmproj) carry exactly the tensor names,
//! dims and non-tokenizer metadata of the matching Gemma 4 release. The Google
//! repos are gated, so the configs here are from the ungated
//! `nativ-community/medgemma-2-*-bf16` mirrors, whose `config.json` is
//! Google's plus a modification notice; the tensor table is the header of
//! `unsloth/medgemma-2-26B-A4B-it-GGUF` UD-Q4_K_XL, read by HTTP range.
//!
//! The 26B-A4B is a MoE model: it needs the Gemma 4 MoE layer
//! (`tests/gemma4_moe_layers.rs`) and, on sliding layers, the layer's own
//! `v_proj` — only full-attention layers alias V to K.

use rlx_core::weight_loader::gguf_to_hf_name_for_arch;
use rlx_gemma::{GemmaArch, GemmaConfig};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// `GemmaConfig` reads from a path named `config.json`.
fn parse(name: &str) -> GemmaConfig {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rlx-gemma-medgemma2-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fixture(name), dir.join("config.json")).unwrap();
    let cfg = GemmaConfig::from_file(&dir.join("config.json")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    cfg
}

#[test]
fn the_26b_a4b_is_a_gemma4_moe_model() {
    let c = parse("medgemma2_26b_a4b_config.json");
    assert_eq!(c.arch, GemmaArch::Gemma4);
    assert!(c.is_moe());
    assert_eq!(
        (c.num_experts, c.num_experts_used, c.expert_ffn_dim()),
        (128, 8, 704)
    );
    assert_eq!(
        (c.hidden_size, c.intermediate_size, c.num_hidden_layers),
        (2816, 2112, 30)
    );
    let full: Vec<usize> = (0..30).filter(|&l| c.is_full_attention_layer(l)).collect();
    assert_eq!(full, vec![5, 11, 17, 23, 29]);
    for l in 0..30 {
        assert_eq!(
            c.layer_k_eq_v(l),
            full.contains(&l),
            "layer {l}: V = K only on full layers"
        );
    }
}

#[test]
fn the_e4b_is_a_dense_gemma4_with_per_layer_inputs() {
    let c = parse("medgemma2_e4b_config.json");
    assert_eq!(c.arch, GemmaArch::Gemma4);
    assert!(!c.is_moe());
    assert_eq!((c.hidden_size, c.num_hidden_layers), (2560, 42));
    assert_eq!(c.num_kv_shared_layers, 18);
    assert_eq!(c.hidden_size_per_layer_input, 256);
    assert!(
        (0..42).all(|l| !c.layer_k_eq_v(l)),
        "E4B ships v_proj everywhere"
    );
}

/// `name → GGML dims`.
fn gguf_tensors() -> BTreeMap<String, Vec<u64>> {
    std::fs::read_to_string(fixture("medgemma2_26b_a4b_gguf_tensors.tsv"))
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split('\t');
            let n = f.next().unwrap().to_string();
            let dims = f
                .next()
                .unwrap()
                .split(',')
                .map(|d| d.parse().unwrap())
                .collect();
            (n, dims)
        })
        .collect()
}

/// Every per-layer tensor of the GGUF has an HF name the flow reads, and the
/// file ships `attn_v` exactly on the layers the config says do not alias it.
#[test]
fn the_26b_a4b_gguf_maps_onto_the_flow() {
    let c = parse("medgemma2_26b_a4b_config.json");
    let t = gguf_tensors();
    // Read by the RoPE builder rather than a layer.
    let not_layer: BTreeSet<&str> = ["rope_freqs.weight"].into();
    for name in t.keys() {
        let Some(rest) = name.strip_prefix("blk.") else {
            continue;
        };
        let tail = rest.split_once('.').unwrap().1;
        if not_layer.contains(tail) {
            continue;
        }
        assert!(
            gguf_to_hf_name_for_arch(name, "gemma4").is_some(),
            "{name} has no HF name"
        );
    }
    for l in 0..c.num_hidden_layers {
        assert_eq!(
            t.contains_key(&format!("blk.{l}.attn_v.weight")),
            !c.layer_k_eq_v(l),
            "layer {l}"
        );
    }
    // The expert banks the MoE stage reads, in GGML order: [H, 2I, E] / [I, H, E].
    assert_eq!(t["blk.0.ffn_gate_up_exps.weight"], vec![2816, 2 * 704, 128]);
    assert_eq!(t["blk.0.ffn_down_exps.weight"], vec![704, 2816, 128]);
    assert_eq!(t["blk.0.ffn_down_exps.scale"], vec![128]);
}
