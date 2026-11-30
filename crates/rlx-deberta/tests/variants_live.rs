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

//! Tiny random DeBERTa checkpoints of every variant the crate handles
//! against `transformers` on the same weights:
//! `RLX_DEBERTA_VARIANTS=<dir from scripts/deberta_variants_reference.py>`
//! (`RLX_TEST_DEVICE` picks the device, default cpu).
//!
//! Per variant: the tensors the crate reads (encoder + head) are exactly the
//! checkpoint's, the head is detected from `architectures`, and the output on
//! a padded two-sequence batch matches HF on every real token.

use std::collections::BTreeMap;

use rlx_deberta::{Deberta, DebertaKeys, Encoded, Head};
use serde_json::Value;

fn safetensors_names(path: &std::path::Path) -> BTreeMap<String, Vec<usize>> {
    let b = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let h: BTreeMap<String, Value> = serde_json::from_slice(&b[8..8 + n]).unwrap();
    h.into_iter()
        .filter(|(k, _)| k != "__metadata__")
        .map(|(k, v)| {
            let shape = v["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            (k, shape)
        })
        .collect()
}

#[test]
fn every_variant_matches_transformers() {
    let Some(root) = rlx_ir::env::var_os("RLX_DEBERTA_VARIANTS") else {
        eprintln!("skip: set RLX_DEBERTA_VARIANTS (scripts/deberta_variants_reference.py)");
        return;
    };
    let root = std::path::PathBuf::from(root);
    let device = rlx_ir::env::var_result("RLX_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let device = rlx_cli::parse_device(&device).unwrap();
    // CUDA's TF32 matmuls would sit above this tolerance.
    rlx_ir::env::set("RLX_CUDA_NO_TF32", "1");
    let names: Vec<String> =
        serde_json::from_slice(&std::fs::read(root.join("variants.json")).unwrap()).unwrap();
    let mut worst = 0f32;
    for name in &names {
        let dir = root.join(name);
        let reference: Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference.json")).unwrap()).unwrap();
        let mut m = Deberta::open(&dir, device).unwrap();
        let cfg = m.config().clone();

        // The tensors read are exactly the checkpoint's.
        let file = safetensors_names(&dir.join("model.safetensors"));
        let keys = DebertaKeys::detect(|k| file.contains_key(k)).unwrap();
        let mut read: BTreeMap<String, Vec<usize>> = keys.tensors(&cfg).into_iter().collect();
        read.extend(m.head().tensors(&cfg));
        // With relative attention off the reference still builds the relative
        // table's LayerNorm (`norm_rel_ebd`) and never applies it.
        let mut file = file;
        if !cfg.relative_attention {
            file.retain(|k, _| !k.starts_with(&keys.key("encoder.LayerNorm.")));
        }
        assert_eq!(read, file, "{name}: tensors read vs checkpoint");

        let want_head = reference["head"].as_str().unwrap();
        assert!(
            format!("{:?}", m.head()).starts_with(want_head),
            "{name}: head {:?}",
            m.head()
        );

        let rows = |k: &str| -> Vec<Vec<u32>> {
            reference[k]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|r| {
                            r.as_array()
                                .unwrap()
                                .iter()
                                .map(|x| x.as_u64().unwrap() as u32)
                                .collect()
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let (ids, mask, types) = (
            rows("input_ids"),
            rows("attention_mask"),
            rows("token_type_ids"),
        );
        let lens: Vec<usize> = mask
            .iter()
            .map(|m| m.iter().sum::<u32>() as usize)
            .collect();
        let seqs: Vec<Encoded> = (0..ids.len())
            .map(|r| Encoded {
                ids: ids[r][..lens[r]].to_vec(),
                token_types: types
                    .get(r)
                    .map(|t| t[..lens[r]].to_vec())
                    .unwrap_or_default(),
            })
            .collect();
        // Multiple choice: each question's choices, one score each.
        let got = match reference["choices"].as_u64() {
            Some(c) => {
                let questions: Vec<Vec<Encoded>> =
                    seqs.chunks(c as usize).map(|q| q.to_vec()).collect();
                m.choose_batch(&questions).unwrap()
            }
            None => m.forward(&seqs, m.head()).unwrap(),
        };

        let shape: Vec<usize> = reference["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        let values: Vec<f32> = reference["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let mut d = 0f32;
        for (r, g) in got.iter().enumerate() {
            // Each sequence's rows of the reference: all of a [B, labels]
            // output, the real tokens of a [B, S, width] one.
            let want: &[f32] = match m.head() {
                Head::SequenceClassification { labels } => &values[r * labels..(r + 1) * labels],
                Head::MultipleChoice => &values[r * shape[1]..(r + 1) * shape[1]],
                _ => {
                    let width = shape[2];
                    let s = shape[1];
                    &values[r * s * width..(r * s + lens[r]) * width]
                }
            };
            assert_eq!(g.len(), want.len(), "{name} row {r}");
            for (a, b) in g.iter().zip(want) {
                d = d.max((a - b).abs());
            }
        }
        // Against the output's own size too: a masked-LM head's logits come
        // through the tied 0.02-scale token table and are small.
        let size = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        let rel = d / size;
        eprintln!(
            "{name:32} {:?}: max |d| {d:.2e}, / max |ref| {rel:.1e}",
            m.head()
        );
        worst = worst.max(d);
        assert!(
            d < 1e-4 && rel < 1e-5,
            "{name}: max |d| {d} ({rel:.1e} of the output)"
        );
    }
    eprintln!("worst over {} variants: {worst:.2e}", names.len());
}
