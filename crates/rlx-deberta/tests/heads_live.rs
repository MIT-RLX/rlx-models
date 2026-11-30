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

//! A real checkpoint with a task head (or DeBERTa v1) against
//! `transformers`: `RLX_DEBERTA_DIR=<checkpoint>` and
//! `RLX_DEBERTA_HEADS_REF=<json from scripts/deberta_heads_reference.py>`
//! (`RLX_TEST_DEVICE`, default cpu). Token ids (pairs with their segments)
//! must equal the HF tokenizer's, and every output value must match.

#![cfg(feature = "tokenizer")]

use rlx_deberta::{Deberta, Encoded};
use serde_json::Value;

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .map(|a| a.iter().map(|x| x.as_u64().unwrap() as u32).collect())
        .unwrap_or_default()
}

fn u32_rows(v: &Value) -> Vec<Vec<u32>> {
    v.as_array()
        .map(|a| a.iter().map(u32s).collect())
        .unwrap_or_default()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[test]
fn heads_match_transformers() {
    let (Ok(dir), Ok(path)) = (
        rlx_ir::env::var_result("RLX_DEBERTA_DIR"),
        rlx_ir::env::var_result("RLX_DEBERTA_HEADS_REF"),
    ) else {
        eprintln!("skip: set RLX_DEBERTA_DIR and RLX_DEBERTA_HEADS_REF");
        return;
    };
    rlx_ir::env::set("RLX_CUDA_NO_TF32", "1");
    let device = rlx_ir::env::var_result("RLX_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let device = rlx_cli::parse_device(&device).unwrap();
    let r: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut m = Deberta::open(&dir, device).unwrap();
    let kind = r["kind"].as_str().unwrap();
    eprintln!("{} ({kind}): head {:?}", r["architecture"], m.head());
    let rows = r["rows"].as_array().unwrap();
    let typed = m.config().type_vocab_size > 0;
    // Token ids (and, with a token-type table, segments) as HF's.
    let check = |got: &Encoded, row: &Value, k: usize| {
        assert_eq!(
            got.ids,
            u32_rows(&row["input_ids"])[k],
            "ids of {}",
            row["input"]
        );
        if typed && row["token_type_ids"].is_array() {
            assert_eq!(got.token_types, u32_rows(&row["token_type_ids"])[k]);
        }
    };
    let mut worst = 0f32;
    let mut size = 0f32;
    for row in rows {
        let want = f32s(&row["values"]);
        size = want.iter().fold(size, |s, v| s.max(v.abs()));
        let got: Vec<f32> = match kind {
            "SequenceClassification" | "QuestionAnswering" => {
                let (a, b) = (
                    row["input"][0].as_str().unwrap(),
                    row["input"][1].as_str().unwrap(),
                );
                let e = m.tokenize_pair(a, b).unwrap();
                check(&e, row, 0);
                if kind == "QuestionAnswering" {
                    let (start, end) = m.answer_batch(&[e]).unwrap().remove(0);
                    let got: Vec<f32> =
                        start.iter().zip(&end).flat_map(|(s, e)| [*s, *e]).collect();
                    let (ans, ..) = m.answer_texts(&[(a, b)], 30).unwrap().remove(0);
                    eprintln!("answer {ans:?} (HF argmax {:?})", row["answer"]);
                    got
                } else {
                    let got = m.classify_batch(&[e]).unwrap().remove(0);
                    assert_eq!(argmax(&got), argmax(&want), "predicted label");
                    got
                }
            }
            "MultipleChoice" => {
                let ids = u32_rows(&row["input_ids"]);
                let types = u32_rows(&row["token_type_ids"]);
                let choices: Vec<Encoded> = ids
                    .iter()
                    .enumerate()
                    .map(|(k, ids)| Encoded {
                        ids: ids.clone(),
                        token_types: types.get(k).cloned().unwrap_or_default(),
                    })
                    .collect();
                // The (prompt, ending) pairs tokenize as HF's too.
                let prompt = row["input"][0].as_str().unwrap();
                for (k, ending) in row["input"][1].as_array().unwrap().iter().enumerate() {
                    check(
                        &m.tokenize_pair(prompt, ending.as_str().unwrap()).unwrap(),
                        row,
                        k,
                    );
                }
                let got = m.choose_batch(&[choices]).unwrap().remove(0);
                assert_eq!(argmax(&got), argmax(&want), "chosen ending");
                got
            }
            "MaskedLM" => {
                let ids = m.tokenize(row["input"].as_str().unwrap()).unwrap();
                check(&ids.clone().into(), row, 0);
                let got = m.masked_lm_logits_batch(&[ids]).unwrap().remove(0);
                let fills = m.fill_mask(&[row["input"].as_str().unwrap()], 3).unwrap();
                eprintln!("{}: {:?}", row["input"], fills[0][0]);
                got
            }
            _ => {
                let e: Encoded = m.tokenize(row["input"].as_str().unwrap()).unwrap().into();
                check(&e, row, 0);
                let head = m.head();
                m.forward(&[e], head).unwrap().remove(0)
            }
        };
        let d = max_abs(&got, &want);
        worst = worst.max(d);
    }
    eprintln!(
        "max |d| over {} rows: {worst:.2e} ({:.1e} of the largest value)",
        rows.len(),
        worst / size
    );
    assert!(worst < 1e-4 * size.max(1.0), "max |d| {worst}");
}
