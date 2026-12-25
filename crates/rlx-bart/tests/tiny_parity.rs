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

//! Tiny random models of every variant against transformers
//! (`scripts/bart_dump_reference.py tiny`), and equivalences between the
//! crate's own paths. No network, no checkpoint.

mod common;

use common::{Reference, metadata, rel_err};
use rlx_bart::{BartClassifier, BartModel, EarlyStopping, GenerateConfig, TokenBatch};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const TOL: f32 = 1e-5;

const BART: &[u8] = include_bytes!("fixtures/bart.safetensors");
const CLASSIFIER: &[u8] = include_bytes!("fixtures/bart_cls.safetensors");
const GENERATORS: [(&str, &[u8]); 2] = [
    ("bart", BART),
    ("mbart", include_bytes!("fixtures/mbart.safetensors")),
];

/// A model directory that is removed on drop.
struct ModelDir(PathBuf);

impl Drop for ModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

type Tensors<'a> = Vec<(String, TensorView<'a>)>;

/// Write the fixture's weights and config as a checkpoint directory, after
/// `change` had its way with the tensors.
fn model_dir(bytes: &[u8], change: impl FnOnce(&mut Tensors<'_>)) -> ModelDir {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rlx-bart-test-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let dir = ModelDir(dir);
    let st = SafeTensors::deserialize(bytes).unwrap();
    let mut tensors: Tensors<'_> = st
        .iter()
        .filter_map(|(k, v)| Some((k.strip_prefix("w.")?.to_string(), v)))
        .collect();
    change(&mut tensors);
    safetensors::serialize_to_file(tensors, None, &dir.0.join("model.safetensors")).unwrap();
    std::fs::write(dir.0.join("config.json"), metadata(bytes, "config")).unwrap();
    dir
}

fn reference(bytes: &[u8]) -> Reference<'_> {
    Reference(SafeTensors::deserialize(bytes).unwrap())
}

fn load(dir: &Path) -> BartModel {
    BartModel::load(dir, Device::Cpu).unwrap()
}

fn batch(r: &Reference<'_>) -> TokenBatch {
    let keep = r.u32s("mask").iter().map(|&m| m == 1).collect();
    TokenBatch::with_mask(r.u32s("ids"), keep, r.shape("ids")[0]).unwrap()
}

/// Row `b` of a right-padded batch, on its own.
fn single(tokens: &TokenBatch, b: usize) -> TokenBatch {
    let row = b * tokens.len..(b + 1) * tokens.len;
    let n = tokens.keep[row.clone()].iter().filter(|&&k| k).count();
    TokenBatch::unmasked(tokens.ids[row][..n].to_vec(), 1).unwrap()
}

/// The settings table of the reference script.
fn settings() -> [(&'static str, GenerateConfig); 5] {
    let base = GenerateConfig {
        max_new_tokens: 12,
        ..Default::default()
    };
    [
        ("greedy", base.clone()),
        (
            "greedy_forced",
            GenerateConfig {
                forced_bos_token_id: Some(9),
                forced_eos_token_ids: vec![2, 7],
                min_length: 6,
                no_repeat_ngram_size: 3,
                ..base.clone()
            },
        ),
        (
            "beam4",
            GenerateConfig {
                num_beams: 4,
                ..base.clone()
            },
        ),
        (
            "beam4_cnn",
            GenerateConfig {
                num_beams: 4,
                length_penalty: 2.0,
                early_stopping: EarlyStopping::Full,
                no_repeat_ngram_size: 2,
                min_length: 5,
                forced_bos_token_id: Some(0),
                forced_eos_token_ids: vec![2],
                ..base.clone()
            },
        ),
        (
            "beam2_never",
            GenerateConfig {
                num_beams: 2,
                length_penalty: 0.5,
                early_stopping: EarlyStopping::Never,
                forced_eos_token_ids: vec![7],
                decoder_start_token_id: Some(11),
                ..base
            },
        ),
    ]
}

#[test]
fn encoder_matches_transformers() {
    for (name, bytes) in GENERATORS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let cases = [
            ("hidden", batch(&r)),
            (
                "hidden_nomask",
                TokenBatch::unmasked(r.u32s("ids"), 3).unwrap(),
            ),
            // Every learned position.
            (
                "long_hidden",
                TokenBatch::unmasked(r.u32s("long_ids"), 1).unwrap(),
            ),
        ];
        for (key, tokens) in cases {
            let e = rel_err(&m.encode(&tokens).unwrap().hidden, &r.f32s(key));
            println!("{name} {key}: {e:.1e}");
            assert!(e < TOL, "{name} {key}: relative error {e}");
        }
    }
}

#[test]
fn logits_match_transformers_and_cached_decode_matches_both() {
    for (name, bytes) in GENERATORS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let vocab = m.config().vocab_size;
        let enc = m.encode(&batch(&r)).unwrap();
        let (dec, want) = (r.u32s("dec_ids"), r.f32s("logits"));
        let len = dec.len() / 3;
        let full = m.decode_logits(&enc, &dec).unwrap();
        let e = rel_err(&full, &want);
        println!("{name} full decoder: {e:.1e}");
        assert!(e < TOL, "{name} full decoder: {e}");

        // 80 tokens: the cache grows twice on the way.
        let mut state = m.start_decode(&enc, 1).unwrap();
        let mut cached = vec![0.0; want.len()];
        for t in 0..len {
            let feed: Vec<u32> = (0..3).map(|b| dec[b * len + t]).collect();
            let row = m.step(&mut state, &feed).unwrap();
            for b in 0..3 {
                cached[(b * len + t) * vocab..][..vocab]
                    .copy_from_slice(&row[b * vocab..][..vocab]);
            }
        }
        for (what, reference) in [("transformers", &want), ("full decoder", &full)] {
            let e = rel_err(&cached, reference);
            println!("{name} cached vs {what}: {e:.1e}");
            assert!(e < TOL, "{name} cached vs {what}: {e}");
        }
        // There is no position for an 81st.
        let e = m.step(&mut state, &[3, 3, 3]).unwrap_err();
        assert!(e.to_string().contains("80 positions"), "{e}");
    }
}

#[test]
fn interleaved_decodes_keep_their_sources() {
    let r = reference(BART);
    let dir = model_dir(BART, |_| {});
    let mut m = load(&dir.0);
    let tokens = batch(&r);
    let encs = [0, 2].map(|b| m.encode(&single(&tokens, b)).unwrap());
    let mut states = [0, 1].map(|i| m.start_decode(&encs[i], 1).unwrap());
    let vocab = m.config().vocab_size;
    // Past the first growth, so graphs of two capacities alternate too.
    let prefix: Vec<u32> = (0..40).map(|i| 3 + i % 50).collect();
    for (t, &token) in prefix.iter().enumerate() {
        for i in 0..2 {
            let row = m.step(&mut states[i], &[token]).unwrap();
            if t % 13 == 0 || t + 1 == prefix.len() {
                let full = m.decode_logits(&encs[i], &prefix[..=t]).unwrap();
                let e = rel_err(&row, &full[t * vocab..]);
                assert!(e < TOL, "source {i}, token {t}: {e}");
            }
        }
    }
}

#[test]
fn padded_rows_match_unpadded_ones() {
    for (name, bytes) in GENERATORS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let d = m.config().d_model;
        let tokens = batch(&r);
        let all = m.encode(&tokens).unwrap().hidden;
        let opts = &settings()[3].1;
        let gen_all = m.generate(&tokens, opts).unwrap();
        for (b, out) in gen_all.iter().enumerate() {
            let one = single(&tokens, b);
            let hidden = m.encode(&one).unwrap().hidden;
            let e = rel_err(&all[b * tokens.len * d..][..one.len * d], &hidden);
            assert!(e < TOL, "{name} row {b}: {e}");
            assert_eq!(&m.generate(&one, opts).unwrap()[0], out, "{name} row {b}");
        }
    }
}

#[test]
fn generation_matches_transformers() {
    for (name, bytes) in GENERATORS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let tokens = batch(&r);
        for (key, opts) in settings() {
            let key = format!("gen.{key}");
            let (want, width) = (r.u32s(&key), r.shape(&key)[1]);
            let got = m.generate(&tokens, &opts).unwrap();
            for (b, (seq, want)) in got.iter().zip(want.chunks(width)).enumerate() {
                // The start token may be </s>; what follows a later one is
                // batch padding.
                let end = want[1..].iter().position(|&t| t == 2);
                let end = end.map_or(width, |i| i + 2);
                assert_eq!(seq, &want[..end], "{name} {key} row {b}");
            }
        }
    }
}

#[test]
fn beam_reordering_follows_the_parents() {
    let r = reference(BART);
    let dir = model_dir(BART, |_| {});
    let mut m = load(&dir.0);
    let vocab = m.config().vocab_size;
    let enc = m.encode(&single(&batch(&r), 0)).unwrap();
    // Two prefixes, swapped, then extended by one token.
    let mut state = m.start_decode(&enc, 2).unwrap();
    m.step(&mut state, &[2, 2]).unwrap();
    m.step(&mut state, &[5, 9]).unwrap();
    state.reorder(&[1, 0]);
    let got = m.step(&mut state, &[7, 7]).unwrap();
    for (row, prefix) in got.chunks(vocab).zip([[2, 9, 7], [2, 5, 7]]) {
        let full = m.decode_logits(&enc, &prefix).unwrap();
        let e = rel_err(row, &full[2 * vocab..]);
        assert!(e < TOL, "{prefix:?}: {e}");
    }
}

#[test]
fn classifier_matches_transformers() {
    let r = reference(CLASSIFIER);
    let dir = model_dir(CLASSIFIER, |_| {});
    let mut m = BartClassifier::load(&dir.0, Device::Cpu).unwrap();
    let tokens = batch(&r);
    let want = r.f32s("class_logits");
    let all = m.logits(&tokens).unwrap();
    let e = rel_err(&all, &want);
    println!("class logits: {e:.1e}");
    assert!(e < TOL, "{e}");
    for b in 0..3 {
        let one = m.logits(&single(&tokens, b)).unwrap();
        let e = rel_err(&one, &all[b * 3..][..3]);
        assert!(e < TOL, "row {b} unpadded: {e}");
    }
    // transformers refuses rows with differing numbers of </s>, or none.
    let uneven = TokenBatch::pad(&[vec![0, 5, 2, 2, 6, 2], vec![0, 5, 2]], 1).unwrap();
    assert!(m.logits(&uneven).is_err());
    assert!(
        m.logits(&TokenBatch::unmasked(vec![0, 5], 1).unwrap())
            .is_err()
    );
}

#[test]
fn every_tensor_is_accounted_for() {
    let error = |change: &dyn Fn(&mut Tensors<'_>)| {
        let dir = model_dir(BART, |t| change(t));
        match BartModel::load(&dir.0, Device::Cpu) {
            Ok(_) => panic!("loaded a broken checkpoint"),
            Err(e) => format!("{e:#}"),
        }
    };
    let ff = "model.encoder.layers.1.fc1.weight";
    let e = error(&|t| t.retain(|(k, _)| k != ff));
    assert!(e.contains("no tensor") && e.contains(ff), "{e}");
    let e = error(&|t| {
        let bias = t.iter().find(|(k, _)| k.ends_with("fc1.bias")).unwrap();
        let view = bias.1.clone();
        t.iter_mut().find(|(k, _)| k == ff).unwrap().1 = view;
    });
    assert!(e.contains("shape") && e.contains(ff), "{e}");
    let e = error(&|t| {
        let view = t[0].1.clone();
        t.push(("model.encoder.surprise".into(), view));
    });
    assert!(e.contains("model.encoder.surprise"), "{e}");
    let find = |t: &Tensors<'_>, key: &str| t.iter().position(|(k, _)| k == key).unwrap();
    let flipped: Vec<u8> = {
        let st = SafeTensors::deserialize(BART).unwrap();
        let t = st.tensor("w.model.shared.weight").unwrap();
        t.data().iter().map(|b| b ^ 1).collect()
    };
    let e = {
        let dir = model_dir(BART, |_| {});
        let bytes = std::fs::read(dir.0.join("model.safetensors")).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let mut t: Tensors<'_> = st.iter().map(|(k, v)| (k.to_string(), v)).collect();
        let shared = &t[find(&t, "model.shared.weight")].1;
        let view = TensorView::new(shared.dtype(), shared.shape().to_vec(), &flipped).unwrap();
        t.push(("model.decoder.embed_tokens.weight".into(), view));
        safetensors::serialize_to_file(t, None, &dir.0.join("model.safetensors")).unwrap();
        match BartModel::load(&dir.0, Device::Cpu) {
            Ok(_) => panic!("loaded two different input embeddings"),
            Err(e) => format!("{e:#}"),
        }
    };
    assert!(e.contains("untied input embeddings"), "{e}");
}

/// The namings published checkpoints use for the same model.
#[test]
fn other_namings_load_alike() {
    let r = reference(BART);
    let want = r.f32s("logits");
    let logits = |change: &dyn Fn(&mut Tensors<'_>)| {
        let dir = model_dir(BART, |t| change(t));
        let mut m = load(&dir.0);
        let enc = m.encode(&batch(&r)).unwrap();
        let unused: Vec<String> = m.unused_tensors().iter().map(|(k, _)| k.clone()).collect();
        (m.decode_logits(&enc, &r.u32s("dec_ids")).unwrap(), unused)
    };
    // Copies of the embedding next to it.
    let copies = [
        "model.decoder.embed_tokens.weight",
        "model.encoder.embed_tokens.weight",
    ];
    let (got, unused) = logits(&|t| {
        let shared = t.iter().find(|(k, _)| k == "model.shared.weight").unwrap();
        let view = shared.1.clone();
        t.extend(copies.map(|k| (k.to_string(), view.clone())));
        t.push(("lm_head.weight".into(), view));
    });
    assert_eq!(unused, copies);
    assert!(rel_err(&got, &want) < TOL);
    // The decoder's name for it only (facebook/bart-large-cnn), and a bare
    // BartModel (facebook/bart-base).
    let (got, unused) = logits(&|t| {
        for (k, _) in t.iter_mut() {
            *k = k.replace("model.shared", "model.decoder.embed_tokens");
        }
    });
    assert!(unused.is_empty());
    assert!(rel_err(&got, &want) < TOL);
    let (bare, unused) = logits(&|t| {
        for (k, _) in t.iter_mut() {
            *k = k.trim_start_matches("model.").to_string();
        }
    });
    assert!(unused.is_empty());
    assert_eq!(bare, got);
}

#[test]
fn bad_input_is_an_error() {
    let dir = model_dir(BART, |_| {});
    let mut m = load(&dir.0);
    let fails = |m: &mut BartModel, ids: Vec<u32>| {
        m.encode(&TokenBatch::unmasked(ids, 1).unwrap()).is_err()
    };
    assert!(fails(&mut m, vec![3, 64]));
    assert!(fails(&mut m, vec![3; 81]));
    let tokens = TokenBatch::unmasked(vec![0, 3, 2], 1).unwrap();
    for bad in [
        GenerateConfig {
            max_new_tokens: 81,
            ..Default::default()
        },
        GenerateConfig {
            num_beams: 0,
            ..Default::default()
        },
        GenerateConfig {
            forced_bos_token_id: Some(64),
            ..Default::default()
        },
    ] {
        assert!(m.generate(&tokens, &bad).is_err(), "{bad:?}");
    }
    assert!(BartClassifier::load(&dir.0, Device::Cpu).is_err());
}
