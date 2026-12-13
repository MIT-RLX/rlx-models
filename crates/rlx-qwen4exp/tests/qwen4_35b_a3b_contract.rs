// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Qwen4-35B-A3B's checkpoint contract, against the real published headers of
//! `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL — both shards, all 41 blocks.
//!
//! The metadata below is copied verbatim from shard 1 (hash constants
//! included, not derived), and the tensor list is the two shards' headers,
//! read with HTTP range requests. Two things differ from Qwen3.8-Flash-Next and
//! are checked here specifically:
//!
//! * the MTP block ships **inside** shard 1 (`block_count = 41`, `blk.40`), and
//!   the n-gram table is shard 2's only tensor;
//! * four projection pairs are **merged** along the output axis
//!   (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_{attn,ffn}_down_inject`), which
//!   `SplitMergedSource` splits. Order `[a | b]` is llama.cpp's
//!   `_SHARED_INPUT_MERGES`; the shapes here pin the row counts.

use rlx_gguf::{GgufFile, MetaValue};
use rlx_qwen4exp::config::LayerKind;
use rlx_qwen4exp::{PleHash, Qwen4ExpConfig, synth};
use std::collections::{BTreeMap, BTreeSet};

const MANIFEST: &str = include_str!("fixtures/qwen4_35b_a3b_tensors.tsv");
/// `oracomputing/Qwen4-35B-A3B-Ora-GGUF`: the same tensors re-quantized with a
/// per-layer i-quant allocation, and Unsloth's n-gram table file unchanged.
const ORA_MANIFESTS: [(&str, &str); 2] = [
    (
        "2.6bpw",
        include_str!("fixtures/qwen4_35b_a3b_ora_2_6bpw_tensors.tsv"),
    ),
    (
        "3.5bpw",
        include_str!("fixtures/qwen4_35b_a3b_ora_3_5bpw_tensors.tsv"),
    ),
];

const LAYER_MULTIPLIERS: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];
const HEAD_OFFSETS: [u64; 16] = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183,
    100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
];
const HEAD_VOCAB_SIZES: [u64; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223,
    10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
];

/// Merged tensor suffix -> (first, second) suffixes, in file order.
const MERGES: [(&str, &str, &str); 4] = [
    (
        "attn_qkv_gate.weight",
        "attn_qkv.weight",
        "attn_gate.weight",
    ),
    (
        "ssm_beta_alpha.weight",
        "ssm_beta.weight",
        "ssm_alpha.weight",
    ),
    (
        "hc_attn_down_inject.weight",
        "hc_attn_down.weight",
        "hc_attn_inject.weight",
    ),
    (
        "hc_ffn_down_inject.weight",
        "hc_ffn_down.weight",
        "hc_ffn_inject.weight",
    ),
];

/// Shard 1's metadata as published (tokenizer lists elided to their length).
fn published_gguf() -> GgufFile {
    let mut g = GgufFile::empty();
    g.metadata.insert(
        "general.architecture".into(),
        MetaValue::String("qwen4exp".into()),
    );
    g.metadata.insert(
        "general.name".into(),
        MetaValue::String("Qwen4-35B-A3B".into()),
    );
    for (k, v) in [
        ("qwen4exp.block_count", 41u32),
        ("qwen4exp.context_length", 1_048_576),
        ("qwen4exp.embedding_length", 2048),
        ("qwen4exp.attention.head_count", 16),
        ("qwen4exp.attention.head_count_kv", 2),
        ("qwen4exp.expert_count", 256),
        ("qwen4exp.expert_used_count", 8),
        ("qwen4exp.attention.key_length", 256),
        ("qwen4exp.attention.value_length", 256),
        ("qwen4exp.expert_feed_forward_length", 512),
        ("qwen4exp.expert_shared_feed_forward_length", 512),
        ("qwen4exp.nextn_predict_layers", 1),
        ("qwen4exp.ssm.conv_kernel", 4),
        ("qwen4exp.ssm.state_size", 128),
        ("qwen4exp.ssm.group_count", 16),
        ("qwen4exp.ssm.time_step_rank", 32),
        ("qwen4exp.ssm.inner_size", 4096),
        ("qwen4exp.full_attention_interval", 4),
        ("qwen4exp.rope.dimension_count", 64),
        ("qwen4exp.hyper_connection.count", 4),
        ("qwen4exp.hyper_connection.low_rank", 256),
        ("qwen4exp.attention.indexer.head_count", 4),
        ("qwen4exp.attention.indexer.key_length", 128),
        ("qwen4exp.attention.indexer.top_k", 2048),
        ("qwen4exp.ple.ngram_size", 3),
        ("qwen4exp.ple.heads_per_ngram", 8),
        ("qwen4exp.ple.conv_kernel", 4),
        ("qwen4exp.ple.eos_token_id", 248_044),
        ("qwen4exp.ple.image_token_id", 248_056),
        ("qwen4exp.embedding_length_per_layer_input", 128),
    ] {
        g.metadata.insert(k.into(), MetaValue::U32(v));
    }
    g.metadata.insert(
        "qwen4exp.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(1e-6),
    );
    g.metadata
        .insert("qwen4exp.rope.freq_base".into(), MetaValue::F32(1e7));
    let arr_u32 = |v: Vec<u32>| MetaValue::Array(v.into_iter().map(MetaValue::U32).collect());
    let arr_u64 = |v: &[u64]| MetaValue::Array(v.iter().copied().map(MetaValue::U64).collect());
    g.metadata.insert(
        "qwen4exp.rope.dimension_sections".into(),
        arr_u32(vec![11, 11, 10, 0]),
    );
    // 41 entries: the 40 trunk layers, then the MTP block (a QSA layer).
    g.metadata.insert(
        "qwen4exp.attention.compress_ratios".into(),
        arr_u32(
            (0..41)
                .map(|i| if i == 40 || (i + 1) % 4 == 0 { 4 } else { 0 })
                .collect(),
        ),
    );
    g.metadata.insert(
        "qwen4exp.attention.recurrent_layers".into(),
        MetaValue::Array(
            (0..41)
                .map(|i| MetaValue::Bool(i != 40 && (i + 1) % 4 != 0))
                .collect(),
        ),
    );
    g.metadata
        .insert("qwen4exp.ple.layers".into(), arr_u32(vec![1]));
    g.metadata.insert(
        "qwen4exp.ple.layer_multipliers".into(),
        arr_u64(&LAYER_MULTIPLIERS),
    );
    g.metadata
        .insert("qwen4exp.ple.head_offsets".into(), arr_u64(&HEAD_OFFSETS));
    g.metadata.insert(
        "qwen4exp.ple.head_vocab_sizes".into(),
        arr_u64(&HEAD_VOCAB_SIZES),
    );
    g.metadata.insert(
        "tokenizer.ggml.tokens".into(),
        MetaValue::Array(vec![MetaValue::U32(0); 248_320]),
    );
    g
}

/// `name -> (dims in GGML order, ggml type)`.
fn published() -> BTreeMap<String, (Vec<usize>, String)> {
    manifest(MANIFEST)
}

fn manifest(tsv: &str) -> BTreeMap<String, (Vec<usize>, String)> {
    tsv.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let mut f = l.split('\t');
            let name = f.next().expect("name").to_string();
            let dims = f
                .next()
                .expect("dims")
                .split(',')
                .map(|d| d.parse().expect("dim"))
                .collect();
            (name, (dims, f.next().expect("type").to_string()))
        })
        .collect()
}

fn cfg() -> Qwen4ExpConfig {
    let mut c = Qwen4ExpConfig::from_gguf(&published_gguf()).expect("parse the published metadata");
    c.with_mtp = true;
    c
}

#[test]
fn published_metadata_is_the_hand_written_config() {
    let mut c = Qwen4ExpConfig::from_gguf(&published_gguf()).expect("parse");
    assert_eq!(c.num_hidden_layers, 40);
    assert_eq!(c.num_nextn_predict_layers, 1);
    let consts = c
        .ple_constants
        .take()
        .expect("the file publishes the hash constants");
    assert_eq!(consts.layer_multipliers, LAYER_MULTIPLIERS);
    assert_eq!(c, Qwen4ExpConfig::qwen4_35b_a3b());
}

/// The constants the checkpoint publishes must be the ones derived from
/// `(seed, vocab)` — and the padded row count must be the table's real height.
#[test]
fn derived_hash_matches_the_published_constants_and_table() {
    let c = cfg();
    c.validate()
        .expect("published constants agree with the derivation");
    let h = PleHash::derive(&c, 0);
    assert_eq!(h.layer_multipliers, LAYER_MULTIPLIERS);
    assert_eq!(h.head_offsets, HEAD_OFFSETS);
    assert_eq!(h.head_vocab_sizes, HEAD_VOCAB_SIZES);
    let (dims, ty) = &published()["per_layer_token_embd.weight"];
    assert_eq!(dims, &vec![c.ple_head_dim, h.padded_rows as usize]);
    assert_eq!(h.padded_rows, 160_003_584);
    assert_eq!(ty, "IQ4_NL");
}

#[test]
fn layer_schedule_agrees_with_the_tensors_present() {
    let c = cfg();
    let p = published();
    let has = |b: usize, s: &str| p.contains_key(&format!("blk.{b}.{s}"));
    let (mut linear, mut indexed) = (0, 0);
    for i in 0..c.num_hidden_layers {
        match c.layer_kind(i) {
            LayerKind::Linear => {
                assert!(
                    has(i, "ssm_a") && !has(i, "indexer.q_proj.weight"),
                    "blk.{i}"
                );
                linear += 1;
            }
            LayerKind::Indexed => {
                assert!(
                    has(i, "indexer.q_proj.weight") && !has(i, "ssm_a"),
                    "blk.{i}"
                );
                indexed += 1;
            }
        }
        assert_eq!(
            c.ple_layer_index(i).is_some(),
            has(i, "ple_key.weight"),
            "blk.{i}"
        );
    }
    assert_eq!((linear, indexed), (30, 10));
}

/// Expand the published names through [`MERGES`], then compare with the
/// contract block by block, in both directions.
#[test]
fn predicted_tensors_match_the_published_checkpoint() {
    let c = cfg();
    let p = published();
    let mut real: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    let mut globals = BTreeSet::new();
    for name in p.keys() {
        let Some(rest) = name.strip_prefix("blk.") else {
            globals.insert(name.clone());
            continue;
        };
        let (idx, suffix) = rest.split_once('.').expect("blk.N.suffix");
        let set = real.entry(idx.parse().expect("block index")).or_default();
        match MERGES.iter().find(|(m, _, _)| *m == suffix) {
            Some((_, a, b)) => {
                set.insert(a.to_string());
                set.insert(b.to_string());
            }
            None => {
                set.insert(suffix.to_string());
            }
        }
    }
    assert_eq!(
        globals,
        [
            "output.weight",
            "output_hc_down.weight",
            "output_hc_norm.weight",
            "output_hc_up.weight",
            "per_layer_token_embd.weight",
            "token_embd.weight",
        ]
        .map(String::from)
        .into_iter()
        .collect::<BTreeSet<_>>()
    );
    assert_eq!(real.len(), c.block_count(), "40 trunk blocks + blk.40 MTP");
    for (block, actual) in &real {
        let want: BTreeSet<String> = c.block_tensor_names(*block).into_iter().collect();
        let missing: Vec<_> = want.difference(actual).collect();
        let extra: Vec<_> = actual.difference(&want).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "blk.{block}: predicted-but-absent {missing:?}, present-but-unpredicted {extra:?}"
        );
    }
}

/// Every shape the emitters expect, against the file — a merged tensor must be
/// exactly its two halves stacked on the output axis.
#[test]
fn published_shapes_match_the_emitters_orientation() {
    let c = cfg();
    let p = published();
    let predicted: BTreeMap<String, Vec<usize>> = synth::tensor_shapes(&c)
        .into_iter()
        .filter(|(n, _)| n != "per_layer_token_embd.weight")
        .collect();
    let mut merged_seen = 0;
    for (name, (ggml, _)) in &p {
        if name == "per_layer_token_embd.weight" {
            continue;
        }
        let mut file: Vec<usize> = ggml.clone();
        file.reverse();
        let (prefix, suffix) = name
            .rsplit_once("blk.")
            .map_or(("", name.as_str()), |(_, r)| {
                let (i, s) = r.split_once('.').unwrap();
                (i, s)
            });
        if let Some((_, a, b)) = MERGES.iter().find(|(m, _, _)| *m == suffix) {
            let key = |s: &str| format!("blk.{prefix}.{s}");
            let (wa, wb) = (&predicted[&key(a)], &predicted[&key(b)]);
            assert_eq!(wa[1], wb[1], "{name}: halves disagree on the input width");
            assert_eq!(
                file,
                vec![wa[0] + wb[0], wa[1]],
                "{name}: file {file:?} vs {a} {wa:?} + {b} {wb:?}"
            );
            merged_seen += 1;
            continue;
        }
        let want = predicted
            .get(name)
            .unwrap_or_else(|| panic!("{name} is published but not predicted"));
        assert_eq!(
            &file, want,
            "{name}: file {file:?}, emitters expect {want:?}"
        );
    }
    // hc down/inject on all 41 blocks, qkv_gate + beta_alpha on the 30 linear ones.
    assert_eq!(merged_seen, 41 * 2 + 30 * 2);
}

/// Ora's quants are Unsloth's checkpoint tensor for tensor — same names, same
/// shapes, the n-gram table byte-identical — so everything above covers them.
/// What differs is the quant mix: six i-quants Unsloth's UD-Q4_K_XL never
/// used. Every quantized tensor must map to a scheme the packed path takes;
/// one that does not is silently widened to f32 (a routed bank alone is
/// ~1 GB that way, the model ~140 GB). Numerics: `tests/packed_real.rs`.
#[test]
fn ora_quants_are_the_same_tensors_and_all_stay_packed() {
    use rlx_core::weight_loader::{dequant_matmul_supported, ggml_type_to_quant_scheme};
    use rlx_gguf::GgmlType;

    let base = published();
    for (quant, tsv) in ORA_MANIFESTS {
        let ora = manifest(tsv);
        assert_eq!(
            ora.keys().collect::<Vec<_>>(),
            base.keys().collect::<Vec<_>>(),
            "{quant}: tensor names"
        );
        for (name, (dims, ty)) in &ora {
            assert_eq!(dims, &base[name].0, "{quant} {name}: dims");
            let t = GgmlType::from_name(ty).unwrap_or_else(|| panic!("{quant} {name}: type {ty}"));
            if matches!(t, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                continue;
            }
            let scheme = ggml_type_to_quant_scheme(t)
                .unwrap_or_else(|| panic!("{quant} {name}: {ty} has no packed scheme"));
            assert!(
                dequant_matmul_supported(scheme),
                "{quant} {name}: {scheme:?} is not allowed packed"
            );
        }
        assert_eq!(
            ora["per_layer_token_embd.weight"], base["per_layer_token_embd.weight"],
            "{quant}: the n-gram table is Unsloth's file"
        );
    }
}
