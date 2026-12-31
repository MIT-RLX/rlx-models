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

//! Text in, against `transformers`: tokens, embeddings, labels, reranking and
//! mask filling of real checkpoints. `$RLX_TEST_TEXT_ENCODERS` is the folder
//! rlx-text-encoders' parity test reads. Prints SKIP when unset.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rlx_core::weight_map::WeightMap;
use rlx_embed::{
    BertFiles, BertTextEncoder, BertTokenizer, EmbeddingModel, MaskFiller, Pooling, RlxBertModel,
    RlxEmbed, RlxReranker, SentenceEncoder, TextClassifier, embed_with_rlx,
};
use rlx_runtime::Device;
use safetensors::SafeTensors;

struct Checkpoint {
    name: String,
    dir: PathBuf,
    reference: WeightMap,
    meta: std::collections::HashMap<String, String>,
}

/// The checkpoints whose reference has `key`.
fn checkpoints(key: &str) -> Vec<Checkpoint> {
    let Some(root) = rlx_ir::env::var_os("RLX_TEST_TEXT_ENCODERS") else {
        eprintln!("SKIP: RLX_TEST_TEXT_ENCODERS unset");
        return Vec::new();
    };
    let mut all = Vec::new();
    for d in std::fs::read_dir(root).expect("RLX_TEST_TEXT_ENCODERS") {
        let dir = d.unwrap().path();
        let Ok(bytes) = std::fs::read(dir.join("rlx_reference.safetensors")) else {
            continue;
        };
        let (_, meta) = SafeTensors::read_metadata(&bytes).unwrap();
        let reference = WeightMap::from_bytes(&bytes).unwrap();
        if reference.has(key) {
            all.push(Checkpoint {
                name: dir.file_name().unwrap().to_string_lossy().into(),
                meta: meta.metadata().clone().unwrap(),
                reference,
                dir,
            });
        }
    }
    assert!(!all.is_empty(), "no reference with {key}");
    all.sort_by(|a, b| a.name.cmp(&b.name));
    all
}

impl Checkpoint {
    fn get(&self, key: &str) -> &[f32] {
        self.reference.get(key).unwrap().0
    }

    fn texts(&self) -> Vec<String> {
        serde_json::from_str(&self.meta["texts"]).unwrap()
    }
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |m, (x, y)| {
        assert!(x.is_finite());
        m.max((x - y).abs())
    })
}

/// `tokenizer.json` or `vocab.txt`, the ids are the reference tokenizer's.
#[test]
fn tokens_match() {
    for c in checkpoints("input_ids") {
        let max = c.meta["max_length"].parse().unwrap();
        let texts = c.texts();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let t = BertTokenizer::from_dir(&c.dir, max)
            .unwrap()
            .encode_batch(&texts)
            .unwrap();
        let flat = |v: &[Vec<u32>]| v.iter().flatten().map(|&x| x as f32).collect::<Vec<_>>();
        assert_eq!(
            flat(&t.attention_mask),
            c.get("attention_mask"),
            "{}",
            c.name
        );
        assert_eq!(flat(&t.input_ids), c.get("input_ids"), "{}", c.name);
    }
}

/// Every route from text to vector, against the pooled reference.
#[test]
fn embeddings_match() {
    for c in checkpoints("embeddings") {
        let want = c.get("embeddings");
        let texts = c.texts();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let mut m = SentenceEncoder::from_dir(&c.dir, Device::Cpu).unwrap();
        let limit: usize = c.meta["max_length"].parse().unwrap();
        // the reference cuts at 512 where a model takes more
        assert!(m.max_length() >= limit);
        let got = m.embed(&texts).unwrap();
        let size = want.iter().fold(0f32, |s, v| s.max(v.abs()));
        let e = largest_difference(&got.concat(), want) / size;
        let t = Instant::now();
        m.embed(&texts[..1]).unwrap();
        m.embed(&texts[..1]).unwrap();
        let t = t.elapsed();
        eprintln!(
            "{}: {:?} pooling, unit length {}: largest difference {e:.1e} relative; {t:.2?}",
            c.name,
            m.pooling(),
            m.normalizes()
        );
        assert!(e < 2e-5, "{}: {e}", c.name);
        let (pooling, dim) = (m.pooling(), m.dim());
        drop(m);

        let unit: Vec<f32> = want
            .chunks_exact(dim)
            .flat_map(|v| {
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter().map(move |x| x / n)
            })
            .collect();
        let weights = c.dir.join("model.safetensors");
        let (config, weights) = (c.dir.join("config.json"), weights.to_str().unwrap());
        let tok = BertTokenizer::from_dir(&c.dir, limit).unwrap();
        let mut m = RlxBertModel::load(&config, weights).unwrap();
        let got = embed_with_rlx(&mut m, &tok, &texts, pooling).unwrap();
        let e = largest_difference(&got.concat(), &unit);
        assert!(e < 5e-6, "{}: embed_with_rlx {e}", c.name);
    }
}

/// The two other entry points, on all-mpnet-base-v2, which rlx-bert cannot run.
#[test]
fn mpnet_runs_from_bytes_and_by_directory() {
    let all = checkpoints("embeddings");
    let Some(c) = all.iter().find(|c| c.name == "all-mpnet-base-v2") else {
        return;
    };
    let read = |f: &str| std::fs::read(c.dir.join(f)).unwrap();
    let files = BertFiles {
        config: &read("config.json"),
        weights: read("model.safetensors"),
        tokenizer: &read("tokenizer.json"),
        tokenizer_config: &read("tokenizer_config.json"),
        special_tokens_map: &read("special_tokens_map.json"),
    };
    let mut m = BertTextEncoder::from_bytes(files, Pooling::Mean, 384, Device::Cpu).unwrap();
    for (t, want) in c.texts().iter().zip(c.get("embeddings").chunks_exact(768)) {
        let e = largest_difference(&m.embed(t).unwrap(), want);
        assert!(e < 5e-6, "{e}");
    }
    drop(m);
    let mut m = RlxEmbed::from_dir(&c.dir, Pooling::Mean).unwrap();
    let (hidden, shape) = c.reference.get("hidden_states").unwrap();
    let (b, s) = (shape[0], shape[1]);
    let pos: Vec<f32> = (0..b * s).map(|i| (i % s + 2) as f32).collect();
    let inputs = [
        ("input_ids", c.get("input_ids")),
        ("attention_mask", c.get("attention_mask")),
        ("token_type_ids", &vec![0.0; b * s]),
        ("position_ids", &pos),
    ];
    let y = m.forward(&inputs, b, s).unwrap();
    assert_eq!(y.len(), hidden.len());
    let first = c.get("attention_mask")[..s].iter().sum::<f32>() as usize * 768;
    let e = largest_difference(&y[..first], &hidden[..first]);
    assert!(e < 5e-5, "{e}");
}

#[test]
fn classifiers_and_rerankers_match() {
    for c in checkpoints("pair_logits") {
        let pairs: Vec<(String, String)> = serde_json::from_str(&c.meta["pairs"]).unwrap();
        let want = c.get("pair_logits");
        if want.len() == pairs.len() {
            let config = c.dir.join("config.json");
            let weights = c.dir.join("model.safetensors");
            let mut m = RlxReranker::from_files(
                &config,
                weights.to_str().unwrap(),
                &c.dir,
                Device::Cpu,
                512,
            )
            .unwrap();
            let got: Vec<f32> = pairs.iter().map(|(q, p)| m.score(q, p).unwrap()).collect();
            eprintln!("{}: scores {got:?}, expected {want:?}", c.name);
            assert!(largest_difference(&got, want) < 1e-4, "{}", c.name);
            // both passages against the first query, in one batch
            let both = m.rerank(&pairs[0].0, &[&pairs[0].1, &pairs[1].1]).unwrap();
            let first = both.iter().find(|(i, _)| *i == 0).unwrap().1;
            assert!(
                (first - want[0]).abs() < 1e-4,
                "{}: batched {first}",
                c.name
            );
            continue;
        }
        let mut m = TextClassifier::from_dir(&c.dir, Device::Cpu).unwrap();
        let labels = m.labels().len();
        let softmax = |x: &[f32]| {
            let s: f32 = x.iter().map(|v| v.exp()).sum();
            x.iter().map(|v| v.exp() / s).collect::<Vec<_>>()
        };
        for (t, want) in c.texts().iter().zip(c.get("logits").chunks_exact(labels)) {
            let p = m.classify(t).unwrap();
            eprintln!("{}: {:?} {p:?}", c.name, m.labels());
            assert!(largest_difference(&p, &softmax(want)) < 1e-5, "{}", c.name);
        }
        for ((a, b), want) in pairs.iter().zip(want.chunks_exact(labels)) {
            let p = m.classify_pair(a, b).unwrap();
            assert!(largest_difference(&p, &softmax(want)) < 1e-5, "{}", c.name);
        }
    }
}

#[test]
fn masks_are_filled() {
    for c in checkpoints("mlm_logits") {
        let mut m = MaskFiller::from_dir(&c.dir, Device::Cpu).unwrap();
        let text = &c.meta["mlm_text"];
        assert!(
            text.contains(m.mask_token()),
            "{}: {}",
            c.name,
            m.mask_token()
        );
        let top = m.fill(text, 3).unwrap();
        eprintln!("{}: {text} {:?}", c.name, top[0]);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0][0].0, c.meta["mlm_top"], "{}", c.name);
    }
}

/// The registry against the checkpoints' own files.
#[test]
fn registry_agrees_with_the_checkpoints() {
    for c in checkpoints("embeddings") {
        let info = EmbeddingModel::list_supported()
            .into_iter()
            .find(|i| i.hf_repo.ends_with(&format!("/{}", c.name)))
            .unwrap_or_else(|| panic!("{} is not registered", c.name));
        let m = SentenceEncoder::from_dir(&c.dir, Device::Cpu).unwrap();
        assert_eq!(info.max_length, m.max_length(), "{}", c.name);
        assert_eq!(
            (info.dim, info.pooling),
            (m.dim(), m.pooling()),
            "{}",
            c.name
        );
    }
}

/// Without weights: dispatch is by `model_type`.
#[test]
fn dispatch_is_by_model_type() {
    use rlx_embed::{Arch, detect_arch};
    let d = tempfile::tempdir().unwrap();
    let p: &Path = &d.path().join("config.json");
    for (ty, text) in [
        ("mpnet", true),
        ("distilbert", true),
        ("modernbert", true),
        ("gte", true),
        ("new", true),
        ("bert", false),
        ("xlm-roberta", false),
    ] {
        std::fs::write(p, format!(r#"{{"model_type":"{ty}"}}"#)).unwrap();
        let a = detect_arch(p).unwrap();
        assert_eq!(matches!(a, Arch::TextEncoder(_)), text, "{ty}: {a:?}");
        assert_eq!(a == Arch::Bert, !text);
    }
}
