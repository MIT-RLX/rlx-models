// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Published Qwen3.5-family checkpoints against this crate's HF reader, no
//! weights.
//!
//! Each is a fine-tune of a Qwen release this crate already runs, so the
//! question is whether the reader describes the file, not whether to port
//! anything:
//!
//! | fixture | checkpoint | trunk |
//! |---|---|---|
//! | `lumine2` | `LumineResearch/Lumine2` | Qwen3.5-9B VLM |
//! | `sico_gui_4b` | `microsoft/Sico-GUI-4B` | Qwen3.5-4B VLM, shipped without the MTP head |
//! | `cadence_9b` | `abhisheke203/cadence-9b` | Qwen3.5-9B, text only (`Qwen3_5ForCausalLM`) |
//! | `sage_evolve_35b` | `internlm/Sage-Evolve-35B` | Qwen3.5-35B-A3B, 256-expert MoE |
//!
//! The fixtures under `tests/fixtures/checkpoints/` are each published
//! `config.json` and the text trunk's tensor list, read from the safetensors
//! headers by HTTP range. The contract is checked both ways: every key the
//! weight loader asks for, mapped through the same GGUF→HF table the runner
//! uses, names a tensor in the file; and every trunk tensor in the file is
//! one of those.

use rlx_core::weight_loader::gguf_to_hf_name_candidates;
use rlx_qwen35::Qwen35Config;
use rlx_qwen35::hf::hf_decoder_layer_count;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/checkpoints")
}

fn config(name: &str) -> Qwen35Config {
    let path = dir().join(format!("{name}_config.json"));
    Qwen35Config::from_hf_config_json(&path).unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

/// `name → row-major shape`.
fn tensors(name: &str) -> BTreeMap<String, Vec<usize>> {
    let text = std::fs::read_to_string(dir().join(format!("{name}_tensors.tsv"))).unwrap();
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split('\t');
            let n = f.next().unwrap().to_string();
            let s = f.next().unwrap();
            let shape = if s == "scalar" {
                vec![]
            } else {
                s.split('x').map(|d| d.parse().unwrap()).collect()
            };
            (n, shape)
        })
        .collect()
}

/// The GGUF-named keys `Qwen35Weights::from_loader` takes for `cfg`.
fn loader_keys(cfg: &Qwen35Config, layers: usize) -> Vec<String> {
    let mut keys = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    if !cfg.tie_word_embeddings {
        keys.push("output.weight".into());
    }
    let interval = cfg.full_attention_interval.max(1);
    for il in 0..layers {
        let mut tails: Vec<&str> = vec!["attn_norm.weight", "post_attention_norm.weight"];
        if (il + 1) % interval == 0 {
            tails.extend([
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ]);
        } else {
            tails.extend([
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
            ]);
        }
        if cfg.is_moe() {
            // HF ships the fused bank; the loader falls back to it.
            tails.extend([
                "ffn_gate_inp.weight",
                "ffn_gate_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ]);
        } else {
            tails.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
        }
        keys.extend(tails.into_iter().map(|t| format!("blk.{il}.{t}")));
    }
    keys
}

/// Both directions, with the config adjusted the way `hf::hf_text_model`
/// adjusts it: the trunk depth comes from the tensor names, because the config
/// reader subtracts the MTP layers that an HF file keeps in a separate module.
fn check(name: &str) -> (Qwen35Config, BTreeMap<String, Vec<usize>>) {
    let mut cfg = config(name);
    let file = tensors(name);
    let layers = hf_decoder_layer_count(file.keys().map(String::as_str)).unwrap();
    cfg.num_hidden_layers = layers;

    let mut read = BTreeSet::new();
    for key in loader_keys(&cfg, layers) {
        let hf = gguf_to_hf_name_candidates(&key)
            .into_iter()
            .find(|h| file.contains_key(h))
            .unwrap_or_else(|| {
                panic!("{name}: the loader takes `{key}`, the file has no HF name for it")
            });
        read.insert(hf);
    }
    let unread: Vec<&String> = file.keys().filter(|n| !read.contains(*n)).collect();
    assert!(unread.is_empty(), "{name}: tensors never read: {unread:?}");
    (cfg, file)
}

#[test]
fn lumine2_is_a_qwen35_9b_trunk() {
    let (c, _) = check("lumine2");
    assert_eq!((c.hidden_size, c.num_hidden_layers), (4096, 32));
    assert_eq!((c.ssm_group_count, c.ssm_time_step_rank), (16, 32));
    assert!(!c.tie_word_embeddings);
    assert!(!c.is_moe());
}

#[test]
fn sico_gui_4b_is_a_qwen35_4b_trunk() {
    let (c, _) = check("sico_gui_4b");
    assert_eq!((c.hidden_size, c.num_hidden_layers), (2560, 32));
    assert!(c.tie_word_embeddings, "4B ties the head: no lm_head tensor");
}

#[test]
fn cadence_9b_is_a_text_only_qwen35_9b() {
    let (c, file) = check("cadence_9b");
    assert_eq!((c.hidden_size, c.num_hidden_layers), (4096, 32));
    assert!(file.contains_key("lm_head.weight"));
    // A `Qwen3_5ForCausalLM` keeps the VLM's `model.language_model.*` names.
    assert!(
        file.keys()
            .all(|n| n == "lm_head.weight" || n.starts_with("model.language_model."))
    );
}

/// The MoE trunk, including the two things the HF layout changes: one fused
/// expert bank rather than a gate/up pair, and no routed-output scale.
#[test]
fn sage_evolve_is_a_qwen35_35b_a3b_moe() {
    let (c, file) = check("sage_evolve_35b");
    assert_eq!((c.hidden_size, c.num_hidden_layers), (2048, 40));
    assert_eq!(
        (c.num_experts, c.num_experts_used, c.expert_ffn_dim()),
        (256, 8, 512)
    );
    assert_eq!(c.shared_expert_ffn_dim(), 512);
    assert_eq!(
        c.expert_weights_scale, 1.0,
        "`router_aux_loss_coef` is a training weight, not an output scale"
    );
    let p = "model.language_model.layers.0.mlp.";
    let (e, f, d) = (c.num_experts, c.expert_ffn_dim(), c.hidden_size);
    assert_eq!(file[&format!("{p}experts.gate_up_proj")], vec![e, 2 * f, d]);
    assert_eq!(file[&format!("{p}experts.down_proj")], vec![e, d, f]);
    assert_eq!(file[&format!("{p}gate.weight")], vec![e, d]);
}
