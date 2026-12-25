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

//! Tiny random models of every architecture and head against `transformers`
//! (`scripts/text_encoders_dump_reference.py fixtures`). Always runs.

use std::path::PathBuf;
use std::sync::Arc;

use rlx_core::weight_map::WeightMap;
use rlx_text_encoders::{Task, TextEncoder, TextEncoderConfig, Tokens, mpnet_bucket};
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;

const ALL: [&str; 14] = [
    "mpnet_base",
    "mpnet_mlm",
    "mpnet_cls",
    "distilbert_mlm",
    "distilbert_cls",
    "distilbert_tok",
    "modernbert_mlm",
    "modernbert_cls_mean",
    "modernbert_cls_bias",
    "modernbert_tok",
    "gte_base",
    "gte_mlm",
    "gte_cls",
    "gte_tok",
];

struct Fixture {
    config: String,
    /// The same model described by an older or remote-code config.
    config_alt: Option<String>,
    weights: Arc<[u8]>,
    reference: WeightMap,
}

fn load(name: &str) -> Fixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/{name}.safetensors"));
    let bytes = std::fs::read(path).unwrap();
    let (_, meta) = SafeTensors::read_metadata(&bytes).unwrap();
    let meta = meta.metadata().clone().unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let weights: Vec<(String, TensorView)> = st
        .tensors()
        .into_iter()
        .filter(|(k, _)| !k.starts_with("ref."))
        .collect();
    Fixture {
        config: meta["config"].clone(),
        config_alt: meta.get("config_alt").cloned(),
        weights: safetensors::serialize(weights, None).unwrap().into(),
        reference: WeightMap::from_bytes(&bytes).unwrap(),
    }
}

impl Fixture {
    fn ids(&self, key: &str) -> Vec<u32> {
        let t = self.reference.get(&format!("ref.{key}"));
        t.map(|(v, _)| v.iter().map(|&x| x as u32).collect())
            .unwrap_or_default()
    }

    fn model(&self, config: &str, task: Option<Task>, buckets: bool) -> TextEncoder {
        let b = TextEncoder::builder()
            .weight_bytes(self.weights.clone())
            .config(TextEncoderConfig::from_json(config.as_bytes()).unwrap())
            .buckets(buckets);
        match task {
            Some(t) => b.task(t),
            None => b,
        }
        .build()
        .unwrap()
    }

    /// Both rows, 30 and 17 tokens, padded to 30.
    fn run(&self, m: &mut TextEncoder) -> Vec<f32> {
        let (ids, mask, types) = (
            self.ids("input_ids"),
            self.ids("attention_mask"),
            self.ids("token_type_ids"),
        );
        let types = (!types.is_empty()).then_some(&types[..]);
        m.run(Tokens {
            ids: &ids,
            mask: &mask,
            types,
            seq: 30,
        })
        .unwrap()
    }

    /// Largest difference over the real tokens, relative to the largest value.
    fn error(&self, got: &[f32], key: &str) -> f32 {
        let (want, shape) = self.reference.get(&format!("ref.{key}")).unwrap();
        assert_eq!(got.len(), want.len(), "{key} {shape:?}");
        let mask = self.ids("attention_mask");
        let width = shape[shape.len() - 1];
        let real = |i: usize| shape.len() == 2 || mask[i / width] == 1;
        relative(
            got.iter()
                .zip(want)
                .enumerate()
                .filter(|(i, _)| real(*i))
                .map(|(_, v)| v),
        )
    }
}

fn relative<'a>(pairs: impl Iterator<Item = (&'a f32, &'a f32)>) -> f32 {
    let (mut diff, mut size) = (0f32, 0f32);
    for (a, b) in pairs {
        assert!(a.is_finite());
        diff = diff.max((a - b).abs());
        size = size.max(b.abs());
    }
    assert!(size > 0.0);
    diff / size
}

/// float32 rounding of small random models; measured at most 3.3e-6.
const TOLERANCE: f32 = 1e-5;

#[test]
fn every_variant_matches_transformers() {
    for name in ALL {
        let f = load(name);
        let mut hidden = f.model(&f.config, Some(Task::HiddenStates), false);
        let e = f.error(&f.run(&mut hidden), "hidden_states");
        eprintln!("{name:20} hidden_states {e:.1e}");
        assert!(e < TOLERANCE, "{name}: hidden states off by {e}");
        // the head the checkpoint was saved with, found from the checkpoint
        let mut m = f.model(&f.config, None, false);
        assert_eq!(
            m.task() == Task::HiddenStates,
            name.ends_with("_base"),
            "{name}: {:?}",
            m.task()
        );
        if m.task() != Task::HiddenStates {
            let e = f.error(&f.run(&mut m), "logits");
            eprintln!("{name:20} logits        {e:.1e}");
            assert!(e < TOLERANCE, "{name}: logits off by {e}");
        }
    }
}

/// GTE as the remote code's `new` with NTK-scaled frequencies, ModernBERT with the
/// fields it had before transformers 5: the same model.
#[test]
fn older_configs_describe_the_same_model() {
    let mut seen = 0;
    for name in ALL {
        let f = load(name);
        let Some(alt) = &f.config_alt else { continue };
        seen += 1;
        let e = f.error(
            &f.run(&mut f.model(alt, Some(Task::HiddenStates), false)),
            "hidden_states",
        );
        assert!(e < TOLERANCE, "{name}: {e}");
    }
    assert_eq!(seen, 4);
}

/// The short row alone, beside a longer one, and padded into a bucket. The local
/// windows of ModernBERT are laid out differently in each.
#[test]
fn padding_does_not_change_the_result() {
    for name in ALL {
        let f = load(name);
        let mut m = f.model(&f.config, None, false);
        let per_token = !matches!(m.task(), Task::SequenceClassification { .. });
        let both = f.run(&mut m);
        let row = both.len() / 2;
        let (ids, types) = (f.ids("input_ids"), f.ids("token_type_ids"));
        let ones = [1; 17];
        let alone = Tokens {
            ids: &ids[30..47],
            mask: &ones,
            types: types.get(30..47),
            seq: 17,
        };
        let one = m.run(alone).unwrap();
        let want = &both[row..][..if per_token { row / 30 * 17 } else { row }];
        assert_eq!(one.len(), want.len());
        let e = relative(one.iter().zip(want));
        assert!(e < TOLERANCE, "{name}: alone or padded differ by {e}");
        let bucketed = f.model(&f.config, None, true).run(alone).unwrap();
        assert_eq!(one.len(), bucketed.len());
        let e = relative(bucketed.iter().zip(&one));
        assert!(e < TOLERANCE, "{name}: bucketed differs by {e}");
    }
}

#[test]
fn mpnet_buckets_match() {
    let f = load("mpnet_base");
    let (want, _) = f.reference.get("ref.buckets").unwrap();
    assert_eq!(want.len(), 1023);
    for (d, &b) in (-511i64..).zip(want) {
        assert_eq!(mpnet_bucket(d), b as usize, "distance {d}");
    }
}

#[test]
fn every_tensor_is_accounted_for() {
    let f = load("mpnet_mlm");
    let cfg = TextEncoderConfig::from_json(f.config.as_bytes()).unwrap();
    let st = SafeTensors::deserialize(&f.weights).unwrap();
    let build = |edit: &dyn Fn(&mut Vec<(String, TensorView<'_>)>)| {
        let mut t = st.tensors();
        edit(&mut t);
        let b = TextEncoder::builder().config(cfg.clone());
        let bytes = safetensors::serialize(t, None).unwrap();
        b.weight_bytes(bytes).task(Task::HiddenStates).build()
    };
    let m = build(&|_| ()).unwrap();
    assert!(
        m.unread_tensors()
            .iter()
            .all(|(n, _)| n.starts_with("lm_head."))
    );
    assert!(!m.unread_tensors().is_empty());

    let q = "mpnet.encoder.layer.1.attention.attn.q.weight";
    let gone = build(&|t| t.retain(|(n, _)| n != q)).err().unwrap();
    assert!(gone.to_string().contains(q), "{gone}");
    let bent = build(&|t| {
        let bias = t
            .iter()
            .find(|(n, _)| n.ends_with("attn.q.bias"))
            .unwrap()
            .1
            .clone();
        t.iter_mut().find(|(n, _)| n == q).unwrap().1 = bias;
    });
    assert!(bent.err().unwrap().to_string().contains(q));
    let extra = build(&|t| {
        let v = t[0].1.clone();
        t.push(("mpnet.encoder.layer.2.mystery".into(), v));
    });
    assert!(extra.err().unwrap().to_string().contains("mystery"));
}

#[test]
fn bad_input_is_an_error() {
    let f = load("mpnet_base");
    let mut m = f.model(&f.config, None, true);
    let mut run = |ids: &[u32], mask: &[u32], seq| {
        m.run(Tokens {
            ids,
            mask,
            types: None,
            seq,
        })
    };
    assert!(run(&[5; 4], &[1; 4], 4).is_ok());
    assert!(run(&[5; 4], &[1; 3], 4).is_err());
    assert!(run(&[5; 4], &[1; 4], 3).is_err());
    assert!(run(&[48; 4], &[1; 4], 4).is_err(), "outside the vocabulary");
    assert!(
        run(&[5; 39], &[1; 39], 39).is_err(),
        "40 positions, two of them reserved"
    );
}
