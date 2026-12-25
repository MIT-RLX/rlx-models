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
//! (`scripts/t5_dump_reference.py tiny`), and equivalences between the
//! crate's own paths. No network, no checkpoint.

mod common;

use common::{Reference, metadata, rel_err};
use rlx_runtime::Device;
use rlx_t5::bias::relative_position_bucket;
use rlx_t5::{EarlyStopping, GenerateConfig, T5Encoder, T5Model, TokenBatch};
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const TOL: f32 = 1e-5;

const VARIANTS: [(&str, &[u8]); 4] = [
    ("t5", include_bytes!("fixtures/t5.safetensors")),
    ("t5_v1_1", include_bytes!("fixtures/t5_v1_1.safetensors")),
    ("mt5", include_bytes!("fixtures/mt5.safetensors")),
    ("umt5", include_bytes!("fixtures/umt5.safetensors")),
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
        "rlx-t5-test-{}-{}",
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

fn load(dir: &Path) -> T5Model {
    T5Model::load(dir, Device::Cpu).unwrap()
}

fn batch(r: &Reference<'_>, ids: &str, mask: &str) -> TokenBatch {
    let keep = r.u32s(mask).iter().map(|&m| m == 1).collect();
    TokenBatch::with_mask(r.u32s(ids), keep, r.shape(ids)[0]).unwrap()
}

/// Row `b` of a right-padded batch, on its own.
fn single(tokens: &TokenBatch, b: usize) -> TokenBatch {
    let row = b * tokens.len..(b + 1) * tokens.len;
    let n = tokens.keep[row.clone()].iter().filter(|&&k| k).count();
    TokenBatch::unmasked(tokens.ids[row][..n].to_vec(), 1).unwrap()
}

/// The settings table of the reference script.
fn settings() -> [(&'static str, GenerateConfig); 4] {
    let base = GenerateConfig {
        max_new_tokens: 12,
        ..Default::default()
    };
    [
        ("greedy", base.clone()),
        (
            "beam4",
            GenerateConfig {
                num_beams: 4,
                ..base.clone()
            },
        ),
        (
            "beam3_full",
            GenerateConfig {
                num_beams: 3,
                length_penalty: 2.0,
                early_stopping: EarlyStopping::Full,
                no_repeat_ngram_size: 2,
                min_length: 5,
                ..base.clone()
            },
        ),
        (
            "beam2_never",
            GenerateConfig {
                num_beams: 2,
                length_penalty: 0.5,
                early_stopping: EarlyStopping::Never,
                ..base
            },
        ),
    ]
}

#[test]
fn buckets_match_transformers() {
    let r = reference(VARIANTS[0].1);
    for (name, bidirectional) in [("buckets_bi", true), ("buckets_causal", false)] {
        let want = r.u32s(name);
        assert_eq!(want.len(), 3001);
        for (rel, want) in (-1500i64..).zip(want) {
            let got = relative_position_bucket(rel, bidirectional, 32, 128);
            assert_eq!(got as u32, want, "{name} at {rel}");
        }
    }
}

#[test]
fn encoder_matches_transformers() {
    for (name, bytes) in VARIANTS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut enc = T5Encoder::load(&dir.0, Device::Cpu).unwrap();
        let cases = [
            ("hidden", batch(&r, "ids", "mask")),
            ("left_hidden", batch(&r, "left_ids", "left_mask")),
            (
                "hidden_nomask",
                TokenBatch::unmasked(r.u32s("ids"), 3).unwrap(),
            ),
            (
                "long_hidden",
                TokenBatch::unmasked(r.u32s("long_ids"), 1).unwrap(),
            ),
        ];
        for (key, tokens) in cases {
            let e = rel_err(&enc.encode(&tokens).unwrap(), &r.f32s(key));
            println!("{name} {key}: {e:.1e}");
            assert!(e < TOL, "{name} {key}: relative error {e}");
        }
    }
}

#[test]
fn logits_match_transformers_and_cached_decode_matches_both() {
    for (name, bytes) in VARIANTS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let vocab = m.config().vocab_size;
        let enc = m.encode(&batch(&r, "ids", "mask")).unwrap();
        let (dec, want) = (r.u32s("dec_ids"), r.f32s("logits"));
        let len = dec.len() / 3;
        let full = m.decode_logits(&enc, &dec).unwrap();
        let e = rel_err(&full, &want);
        println!("{name} full decoder: {e:.1e}");
        assert!(e < TOL, "{name} full decoder: {e}");

        let mut state = m.start_decode(&enc, 1, len).unwrap();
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
    }
}

#[test]
fn padded_rows_match_unpadded_ones() {
    for (name, bytes) in VARIANTS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let d = m.config().d_model;
        let tokens = batch(&r, "ids", "mask");
        let all = m.encode(&tokens).unwrap().hidden;
        let opts = &settings()[1].1;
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
    for (name, bytes) in VARIANTS {
        let r = reference(bytes);
        let dir = model_dir(bytes, |_| {});
        let mut m = load(&dir.0);
        let tokens = batch(&r, "ids", "mask");
        for (key, opts) in settings() {
            let key = format!("gen.{key}");
            let (want, width) = (r.u32s(&key), r.shape(&key)[1]);
            let got = m.generate(&tokens, &opts).unwrap();
            for (b, (seq, want)) in got.iter().zip(want.chunks(width)).enumerate() {
                // What follows end-of-sequence is batch padding.
                let end = want.iter().position(|&t| t == 1).map_or(width, |i| i + 1);
                assert_eq!(seq, &want[..end], "{name} {key} row {b}");
            }
        }
    }
}

#[test]
fn beam_reordering_follows_the_parents() {
    let (_, bytes) = VARIANTS[1];
    let r = reference(bytes);
    let dir = model_dir(bytes, |_| {});
    let mut m = load(&dir.0);
    let vocab = m.config().vocab_size;
    let enc = m.encode(&single(&batch(&r, "ids", "mask"), 0)).unwrap();
    // Two prefixes, swapped, then extended by one token.
    let mut state = m.start_decode(&enc, 2, 8).unwrap();
    m.step(&mut state, &[0, 0]).unwrap();
    m.step(&mut state, &[5, 9]).unwrap();
    state.reorder(&[1, 0]);
    let got = m.step(&mut state, &[7, 7]).unwrap();
    for (row, prefix) in got.chunks(vocab).zip([[0, 9, 7], [0, 5, 7]]) {
        let full = m.decode_logits(&enc, &prefix).unwrap();
        let e = rel_err(row, &full[2 * vocab..]);
        assert!(e < TOL, "{prefix:?}: {e}");
    }
}

#[test]
fn every_tensor_is_accounted_for() {
    let (_, bytes) = VARIANTS[0];
    let error = |change: &dyn Fn(&mut Tensors<'_>)| {
        let dir = model_dir(bytes, |t| change(t));
        match T5Model::load(&dir.0, Device::Cpu) {
            Ok(_) => panic!("loaded a broken checkpoint"),
            Err(e) => format!("{e:#}"),
        }
    };
    let ff = "encoder.block.1.layer.1.DenseReluDense.wi.weight";
    let e = error(&|t| t.retain(|(k, _)| k != ff));
    assert!(e.contains("no tensor") && e.contains(ff), "{e}");
    let e = error(&|t| {
        let norm = t.iter().find(|(k, _)| k.contains("layer_norm")).unwrap();
        let view = norm.1.clone();
        t.iter_mut().find(|(k, _)| k == ff).unwrap().1 = view;
    });
    assert!(e.contains("shape") && e.contains(ff), "{e}");
    let e = error(&|t| {
        let view = t[0].1.clone();
        t.push(("encoder.surprise".into(), view));
    });
    assert!(e.contains("encoder.surprise"), "{e}");

    // The dead tensor of the original T5 export, and a copied embedding.
    let dir = model_dir(bytes, |t| {
        let shared = t.iter().find(|(k, _)| k == "shared.weight").unwrap();
        let view = shared.1.clone();
        t.push(("encoder.embed_tokens.weight".into(), view));
    });
    let m = load(&dir.0);
    let unused: Vec<&str> = m.unused_tensors().iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        unused,
        [
            "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight",
            "encoder.embed_tokens.weight"
        ]
    );
}

#[test]
fn encoder_only_checkpoints_load() {
    let (_, bytes) = VARIANTS[1];
    let r = reference(bytes);
    let dir = model_dir(bytes, |t| {
        t.retain(|(k, _)| k.starts_with("encoder.") || k == "shared.weight")
    });
    let mut enc = T5Encoder::load(&dir.0, Device::Cpu).unwrap();
    let e = rel_err(
        &enc.encode(&batch(&r, "ids", "mask")).unwrap(),
        &r.f32s("hidden"),
    );
    assert!(e < TOL, "{e}");
    assert!(T5Model::load(&dir.0, Device::Cpu).is_err());
}

#[test]
fn bad_input_is_an_error() {
    let (_, bytes) = VARIANTS[0];
    let dir = model_dir(bytes, |_| {});
    let mut enc = T5Encoder::load(&dir.0, Device::Cpu).unwrap();
    let out_of_range = TokenBatch::unmasked(vec![3, 64], 1).unwrap();
    assert!(enc.encode(&out_of_range).is_err());
    assert!(TokenBatch::unmasked(vec![1, 2, 3], 2).is_err());
    assert!(TokenBatch::with_mask(vec![1, 2], vec![true, false], 2).is_err());
    assert!(TokenBatch::pad(&[], 0).is_err());
}
