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

//! The released checkpoints' contract, no weights needed: the published
//! `config.json` and the safetensors header (names → shapes) of
//! `knowledgator/EdgeCoder-31M` and `knowledgator/EdgeCoder-Multilingual-61M`.
//!
//! Both directions are pinned: every tensor the encoder reads is in the file
//! with the shape it expects, and every tensor in the file is either read or
//! belongs to a pre-training head the encoder deliberately ignores.

use std::collections::BTreeMap;

use rlx_deberta::{DebertaConfig, DebertaKeys, Head};

/// Training-only modules of EdgeCoder-Multilingual's ELECTRA checkpoint.
const TRAINING_HEADS: [&str; 5] = [
    "generator.",
    "rtd_head.",
    "window_decoder_bias",
    "window_layer_norm.",
    "window_projection.",
];

fn check(config: &str, manifest: &str, want_prefix: &str, want_layers: usize, want_vocab: usize) {
    let cfg = DebertaConfig::from_json_str(config).unwrap();
    let manifest: BTreeMap<String, Vec<usize>> = serde_json::from_str(manifest).unwrap();
    assert_eq!(cfg.num_hidden_layers, want_layers);
    assert_eq!(cfg.vocab_size, want_vocab);
    assert_eq!(
        (cfg.hidden_size, cfg.head_dim, cfg.embedding_size),
        (384, 64, 128)
    );
    assert!(cfg.relative_attention && cfg.c2p && cfg.p2c && cfg.share_att_key);
    assert!(cfg.norm_rel_ebd && !cfg.position_biased_input);
    assert_eq!((cfg.att_span(), cfg.max_relative_positions), (512, 2048));
    assert_eq!(cfg.scale_factor, 3);

    let keys = DebertaKeys::detect(|k| manifest.contains_key(k)).unwrap();
    assert_eq!(keys.prefix, want_prefix);

    let read = keys.tensors(&cfg);
    for (name, shape) in &read {
        let got = manifest
            .get(name)
            .unwrap_or_else(|| panic!("{name} is read but not in the checkpoint"));
        assert_eq!(got, shape, "{name}");
    }
    for name in manifest.keys() {
        let is_read = read.iter().any(|(n, _)| n == name);
        let is_head = TRAINING_HEADS.iter().any(|h| name.starts_with(h));
        assert!(
            is_read || is_head,
            "{name} is in the checkpoint but never read"
        );
        assert!(!(is_read && is_head), "{name}");
    }
}

#[test]
fn edgecoder_31m() {
    check(
        include_str!("fixtures/edgecoder-31m.config.json"),
        include_str!("fixtures/edgecoder-31m.manifest.json"),
        "",
        8,
        128_100,
    );
}

#[test]
fn edgecoder_multilingual_61m() {
    check(
        include_str!("fixtures/edgecoder-multilingual-61m.config.json"),
        include_str!("fixtures/edgecoder-multilingual-61m.manifest.json"),
        "deberta.",
        16,
        251_000,
    );
}

/// HF's `make_log_bucket_position(·, 512, 2048)` for every distance up to 8191,
/// stored as the distances where the bucket changes.
/// The replaced-token-detection head the crate reads is the one the 61M
/// checkpoint carries, shape for shape; the 31M has none.
#[test]
fn rtd_head_tensors() {
    for (config, manifest, has) in [
        (
            include_str!("fixtures/edgecoder-multilingual-61m.config.json"),
            include_str!("fixtures/edgecoder-multilingual-61m.manifest.json"),
            true,
        ),
        (
            include_str!("fixtures/edgecoder-31m.config.json"),
            include_str!("fixtures/edgecoder-31m.manifest.json"),
            false,
        ),
    ] {
        let cfg = DebertaConfig::from_json_str(config).unwrap();
        let manifest: BTreeMap<String, Vec<usize>> = serde_json::from_str(manifest).unwrap();
        let rtd = Head::ReplacedTokenDetection.tensors(&cfg);
        assert_eq!(rtd.len(), 6);
        for (name, shape) in rtd {
            match manifest.get(&name) {
                Some(s) => assert!(has && *s == shape, "{name}: {s:?} vs {shape:?}"),
                None => assert!(!has, "{name} missing"),
            }
        }
        assert_eq!(
            manifest
                .keys()
                .filter(|k| k.starts_with("rtd_head."))
                .count(),
            if has { 6 } else { 0 }
        );
    }
}

#[test]
fn log_buckets_match_transformers() {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/log_buckets_512_2048.json")).unwrap();
    let points: Vec<(i64, i64)> = v["change_points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_i64().unwrap(), p[1].as_i64().unwrap()))
        .collect();
    let max = v["max_distance"].as_i64().unwrap();
    let mut want = 0;
    let mut next = points.iter().peekable();
    for r in 0..=max {
        if let Some(&&(at, b)) = next.peek()
            && at == r
        {
            want = b;
            next.next();
        }
        assert_eq!(rlx_deberta::log_bucket_position(r, 512, 2048), want, "+{r}");
        assert_eq!(
            rlx_deberta::log_bucket_position(-r, 512, 2048),
            -want,
            "-{r}"
        );
    }
}
