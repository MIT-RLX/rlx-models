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

#![cfg(all(feature = "export", feature = "tokenizer"))]

//! An exported package does what the crate does: `RLX_DEBERTA_DIR=<a
//! checkpoint with tokenizer.json>` (`RLX_DEBERTA_VARIANT=rtd|mlm` for a
//! bare checkpoint's pre-training head). The 64-token pipeline entry, fed
//! padded ids as a caller would, against `Deberta::forward` with the same
//! head; an encoder's `embed` entry against `Deberta::embed_texts`; a
//! sequence classifier's `score` entry against `Deberta::classify_pairs`.

use rlx_deberta::export::{ExportOptions, export_rlxp, export_score_rlxp};
use rlx_deberta::{Deberta, Encoded, Head};
use rlx_runtime::model::Tensor;
use serde_json::json;

const TEXTS: [&str; 3] = [
    "The archive keeps letters, maps and ledgers from the harbour office.",
    "Rust guarantees memory safety without a garbage collector.",
    "東京は日本の首都です。",
];

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[test]
fn an_exported_package_matches_the_crate() {
    let Ok(dir) = rlx_ir::env::var_result("RLX_DEBERTA_DIR") else {
        eprintln!("skip: set RLX_DEBERTA_DIR");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let device = rlx_ir::env::var_result("RLX_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let variant = rlx_ir::env::var_result("RLX_DEBERTA_VARIANT")
        .ok()
        .filter(|v| !v.is_empty());
    let mut m = Deberta::open(&dir, rlx_cli::parse_device(&device).unwrap()).unwrap();
    let head = match variant.as_deref() {
        Some("rtd") => Head::ReplacedTokenDetection,
        Some("mlm") => m.masked_lm().unwrap(),
        _ => m.head(),
    };
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("deberta.rlxp");
    // Two lengths, two texts a call.
    let opts = ExportOptions {
        seqs: vec![16, 64],
        texts: 2,
        variant: variant.clone(),
        ..ExportOptions::default()
    };
    let scorer = matches!(head, Head::SequenceClassification { .. });
    let report = if scorer {
        export_score_rlxp(&dir, &out, &opts).unwrap()
    } else {
        export_rlxp(&dir, &out, &opts).unwrap()
    };
    eprintln!(
        "head {head:?}: functions {:?}, referenced {}",
        report.functions, report.referenced
    );
    rlx_text::install_model_tokenizer();
    let mut p =
        rlx_runtime::model::open_source(out.to_str().unwrap(), json!({"device": device})).unwrap();

    // The pipeline: two sequences, padded to 64.
    let seqs: Vec<Encoded> = match head {
        Head::SequenceClassification { .. } | Head::QuestionAnswering { .. } => vec![
            m.tokenize_pair("Where is the harbour office?", TEXTS[0])
                .unwrap(),
            m.tokenize_pair("What does Rust guarantee?", TEXTS[1])
                .unwrap(),
        ],
        Head::MultipleChoice => vec![
            m.tokenize_pair("A woman fills a kettle. She", "puts it on the stove.")
                .unwrap(),
            m.tokenize_pair("A woman fills a kettle. She", "plants it in the garden.")
                .unwrap(),
        ],
        _ => TEXTS[..2]
            .iter()
            .map(|t| m.tokenize(t).unwrap().into())
            .collect(),
    };
    let s = 64;
    let mut ids = vec![0i32; 2 * s];
    let mut mask = vec![0f32; 2 * s];
    let mut types = vec![0i32; 2 * s];
    for (r, e) in seqs.iter().enumerate() {
        for (i, &t) in e.ids.iter().enumerate() {
            ids[r * s + i] = t as i32;
            mask[r * s + i] = 1.0;
        }
        for (i, &t) in e.token_types.iter().enumerate() {
            types[r * s + i] = t as i32;
        }
    }
    let i32s = |name: &str, v: &[i32]| {
        Tensor::new(
            name,
            rlx_ir::DType::I32,
            vec![2, s],
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    };
    let pos: Vec<i32> = (0..2 * s).map(|i| (i % s) as i32).collect();
    let mut inputs = vec![
        i32s("input_ids", &ids),
        Tensor::f32("attention_mask", vec![2, s], &mask),
    ];
    if m.config().position_biased_input {
        inputs.push(i32s("position_ids", &pos));
    }
    if m.config().type_vocab_size > 0 {
        inputs.push(i32s("token_type_ids", &types));
    }
    let stem = match head {
        Head::None => "hidden",
        Head::QuestionAnswering { .. } => "start_end",
        Head::MultipleChoice => "choices",
        Head::MaskedLm { .. } => "mlm",
        Head::ReplacedTokenDetection => "rtd",
        _ => "logits",
    };
    let got = p
        .run(&inputs, &json!({"entry": format!("{stem}_{s}")}))
        .unwrap()
        .remove(0)
        .to_f32()
        .unwrap();
    let want = m.forward(&seqs, head).unwrap();
    // Each sequence's rows of the [2, …] output: all of a per-sequence head,
    // the real tokens of a per-token one.
    let width = got.len() / (2 * s);
    let mut d = 0f32;
    for (r, w) in want.iter().enumerate() {
        let g = match head {
            Head::SequenceClassification { labels } => &got[r * labels..(r + 1) * labels],
            Head::MultipleChoice => &got[r..r + 1],
            _ => &got[r * s * width..r * s * width + w.len()],
        };
        d = d.max(max_abs(g, w));
    }
    eprintln!("pipeline {stem}_{s}: max |d| vs the crate {d:.2e}");
    assert!(d < 1e-4, "pipeline vs crate: {d}");

    // The task-shaped entry.
    match head {
        Head::None => {
            let got = p.embed(&TEXTS, &json!({})).unwrap();
            let want = m.embed_texts(&TEXTS).unwrap();
            for (g, w) in got.iter().zip(&want) {
                let d = max_abs(g, w);
                eprintln!("embed: max |d| {d:.2e}");
                assert!(d < 1e-4, "embed vs crate: {d}");
            }
        }
        Head::SequenceClassification { .. } => {
            let query = "A man is playing a guitar on stage.";
            let passages = [
                "A person is performing music.",
                "The stage is empty.",
                "Music.",
            ];
            let got = p.score(query, &passages, &json!({})).unwrap();
            let label = m
                .labels()
                .iter()
                .position(|l| l.eq_ignore_ascii_case("entailment"))
                .unwrap_or(0);
            let pairs: Vec<(&str, &str)> = passages.iter().map(|b| (query, *b)).collect();
            let want: Vec<f32> = m
                .classify_pairs(&pairs)
                .unwrap()
                .iter()
                .map(|l| l[label])
                .collect();
            eprintln!("score {got:?} vs crate {want:?}");
            assert!(max_abs(&got, &want) < 1e-4, "{got:?} vs {want:?}");
        }
        _ => {}
    }
}
