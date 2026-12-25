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

//! A real checkpoint against transformers. Set
//!
//! - `RLX_BART_MODEL`: model directory
//! - `RLX_BART_REFERENCE`: `scripts/bart_dump_reference.py real` output for it
//!
//! Skips, saying so, when either is unset.

mod common;

use common::{Reference, metadata, rel_err};
use rlx_bart::{
    BartClassifier, BartConfig, BartModel, BartTokenizer, EarlyStopping, GenerateConfig, Task,
    TokenBatch,
};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Relative tolerance: 1e-5 against a double-precision reference, or three
/// times what torch's own float32 pass is off by where that is more. A
/// `--single` reference has that error itself, so 3e-5 there.
fn tolerance(r: &Reference<'_>, name: &str) -> f32 {
    let key = format!("torch_err.{name}");
    if r.0.tensor(&key).is_err() {
        return 3e-5;
    }
    (3.0 * r.f32s(&key)[0]).max(1e-5)
}

fn strings(v: &Value) -> Vec<String> {
    let list = v.as_array().unwrap();
    list.iter().map(|s| s.as_str().unwrap().into()).collect()
}

#[test]
fn real_checkpoint_matches_transformers() {
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(dir), Some(file)) = (var("RLX_BART_MODEL"), var("RLX_BART_REFERENCE")) else {
        eprintln!("SKIP: RLX_BART_MODEL and RLX_BART_REFERENCE are not set");
        return;
    };
    let bytes = std::fs::read(file).unwrap();
    let r = Reference(SafeTensors::deserialize(&bytes).unwrap());
    let texts: Value = serde_json::from_str(&metadata(&bytes, "texts")).unwrap();

    let cfg = BartConfig::from_file(&dir).unwrap();
    let mut tk = BartTokenizer::load(&dir, &cfg).unwrap();
    if let Some(src) = texts["src"].as_str() {
        tk.set_source_language(src).unwrap();
    }
    for case in texts["tokenizer"].as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let got = tk.encode(text).unwrap();
        assert_eq!(serde_json::json!(got), case[1], "encoding {text:?}");
        assert_eq!(tk.decode(&got).unwrap(), case[2], "decoding {text:?}");
    }
    // The first mBART ships its SentencePiece model too; both readers must agree.
    let spm = dir.join("sentencepiece.bpe.model");
    if tk.has_languages() && spm.is_file() && dir.join("tokenizer.json").is_file() {
        let only = std::env::temp_dir().join(format!("rlx-bart-spm-{}", std::process::id()));
        std::fs::create_dir_all(&only).unwrap();
        std::fs::copy(spm, only.join("sentencepiece.bpe.model")).unwrap();
        let other = BartTokenizer::load(&only, &cfg);
        std::fs::remove_dir_all(&only).unwrap();
        let other = other.unwrap();
        for case in texts["tokenizer"].as_array().unwrap() {
            let text = case[0].as_str().unwrap();
            let ids = other.encode(text).unwrap();
            assert_eq!(serde_json::json!(ids), case[1], "SentencePiece on {text:?}");
            assert_eq!(
                other.decode(&ids).unwrap(),
                case[2],
                "SentencePiece on {text:?}"
            );
        }
        println!("sentencepiece.bpe.model agrees with tokenizer.json");
    }
    match cfg.task {
        Task::Generation => generation(&dir, &r, &texts, &tk),
        Task::Classification => classification(&dir, &r, &texts, &tk),
    }
}

fn generation(dir: &Path, r: &Reference<'_>, texts: &Value, tk: &BartTokenizer) {
    let mut m = BartModel::load(dir, Device::Cpu).unwrap();
    for (name, why) in m.unused_tensors() {
        println!("not read: {name} ({why})");
    }
    let prompts = strings(&texts["prompts"]);
    let ids: Vec<Vec<u32>> = prompts.iter().map(|p| tk.encode(p).unwrap()).collect();
    let tokens = TokenBatch::pad(&ids, m.config().pad_token_id).unwrap();
    assert_eq!(tokens.ids, r.u32s("ids"), "tokenizer");

    let encoded = m.encode(&tokens).unwrap();
    // On the tokens; padding is masked wherever it could be read.
    let d = m.config().d_model;
    let attended = |hidden: &[f32]| -> Vec<f32> {
        let rows = hidden.chunks(d).zip(&tokens.keep).filter(|(_, k)| **k);
        rows.flat_map(|(row, _)| row).copied().collect()
    };
    let e = rel_err(&attended(&encoded.hidden), &attended(&r.f32s("hidden")));
    println!("encoder hidden states: relative error {e:.2e}");
    assert!(e < tolerance(r, "hidden"), "encoder: {e}");
    let logits = m.decode_logits(&encoded, &r.u32s("dec_ids")).unwrap();
    let e = rel_err(&logits, &r.f32s("logits"));
    println!("decoder logits: relative error {e:.2e}");
    assert!(e < tolerance(r, "logits"), "logits: {e}");
    drop((encoded, logits));

    let mut own = GenerateConfig::from_dir(dir).unwrap();
    if let Some(tgt) = texts["tgt"].as_str() {
        assert!(tk.target_is_forced_bos());
        own.forced_bos_token_id = Some(tk.lang_id(tgt).unwrap());
    }
    println!("the checkpoint's settings: {own:?}");
    let greedy = GenerateConfig {
        num_beams: 1,
        max_new_tokens: 40,
        ..own.clone()
    };
    let never = GenerateConfig {
        early_stopping: EarlyStopping::Never,
        num_beams: 3,
        length_penalty: 0.6,
        max_new_tokens: 40,
        ..own.clone()
    };
    let mut summarization = own.clone();
    let task = summarization.apply_task(m.config(), "summarization");
    for (name, opts) in [
        ("greedy", greedy),
        ("own", own),
        ("summarization", summarization),
        ("never", never),
    ] {
        if texts[name].is_null() {
            continue;
        }
        assert!(name != "summarization" || task.is_ok(), "{task:?}");
        let want = r.u32s(&format!("gen.{name}"));
        let lens = r.u32s(&format!("len.{name}"));
        let width = r.shape(&format!("gen.{name}"))[1];
        let want: Vec<&[u32]> = want
            .chunks(width)
            .zip(&lens)
            .map(|(row, &n)| &row[..n as usize])
            .collect();
        let (mut n, t) = (0, Instant::now());
        for (i, row) in ids.iter().enumerate() {
            let one = TokenBatch::unmasked(row.clone(), 1).unwrap();
            let got = m.generate(&one, &opts).unwrap().remove(0);
            assert_eq!(got, want[i], "{name}, prompt {i}");
            assert_eq!(tk.decode(&got).unwrap(), texts[name][i], "{name} text");
            n += got.len() - 1;
        }
        let first = t.elapsed();
        // Again for a time without graph builds.
        let t = Instant::now();
        let one = TokenBatch::unmasked(ids[ids.len() - 1].clone(), 1).unwrap();
        let last = m.generate(&one, &opts).unwrap().remove(0).len() - 1;
        println!(
            "{name}: {n} tokens identical in {first:.2?} with graph builds; the last {last} again in {:.2?}",
            t.elapsed()
        );
        // The same prompts as one padded batch.
        let got = m.generate(&tokens, &opts).unwrap();
        assert!(got.iter().zip(&want).all(|(g, w)| g == w), "{name} batch");
    }
}

fn classification(dir: &Path, r: &Reference<'_>, texts: &Value, tk: &BartTokenizer) {
    let mut m = BartClassifier::load(dir, Device::Cpu).unwrap();
    for (name, why) in m.unused_tensors() {
        println!("not read: {name} ({why})");
    }
    let pairs: Vec<Vec<u32>> = texts["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let p = strings(p);
            tk.encode_pair(&p[0], &p[1], usize::MAX).unwrap()
        })
        .collect();
    let tokens = TokenBatch::pad(&pairs, m.config().pad_token_id).unwrap();
    assert_eq!(tokens.ids, r.u32s("ids"), "pair tokenizer");
    let e = rel_err(&m.logits(&tokens).unwrap(), &r.f32s("class_logits"));
    println!("class logits: relative error {e:.2e}");
    assert!(e < tolerance(r, "class_logits"), "class logits: {e}");

    let t = Instant::now();
    let mut worst = 0f32;
    for case in texts["zero_shot"].as_array().unwrap() {
        let (text, template) = (case[0].as_str().unwrap(), case[2].as_str().unwrap());
        let labels = strings(&case[1]);
        let multi = case[3].as_bool().unwrap();
        let got = m.zero_shot(tk, text, &labels, template, multi).unwrap();
        let want = case[4].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for ((label, score), want) in got.iter().zip(want) {
            assert_eq!(*label, want[0], "order of {labels:?}");
            worst = worst.max((score - want[1].as_f64().unwrap() as f32).abs());
        }
    }
    println!(
        "zero-shot scores: absolute error {worst:.2e}, {:.2?} with graph builds",
        t.elapsed()
    );
    // The pipeline's scores are float32 themselves.
    assert!(worst < 2e-5, "zero-shot: {worst}");
}
