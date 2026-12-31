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
//! - `RLX_T5_MODEL`: model directory
//! - `RLX_T5_REFERENCE`: `scripts/t5_dump_reference.py real` output for it
//!
//! Skips, saying so, when either is unset.

mod common;

use common::{Reference, metadata, rel_err};
use rlx_runtime::Device;
use rlx_t5::{EarlyStopping, GenerateConfig, T5Encoder, T5Model, T5Tokenizer, TokenBatch};
use safetensors::SafeTensors;
use std::path::PathBuf;
use std::time::Instant;

/// Relative tolerance against the double-precision reference: 1e-5, or three
/// times what torch's own float32 pass is off by where that is more (UMT5's
/// logits: 2e-5).
fn tolerance(r: &Reference<'_>, name: &str) -> f32 {
    (3.0 * r.f32s(&format!("torch_err.{name}"))[0]).max(1e-5)
}

#[test]
fn real_checkpoint_matches_transformers() {
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(dir), Some(file)) = (var("RLX_T5_MODEL"), var("RLX_T5_REFERENCE")) else {
        eprintln!("SKIP: RLX_T5_MODEL and RLX_T5_REFERENCE are not set");
        return;
    };
    let bytes = std::fs::read(file).unwrap();
    let r = Reference(SafeTensors::deserialize(&bytes).unwrap());
    let texts: serde_json::Value = serde_json::from_str(&metadata(&bytes, "texts")).unwrap();
    let strings = |key: &str| -> Vec<String> {
        let list = texts[key].as_array().unwrap();
        list.iter().map(|s| s.as_str().unwrap().into()).collect()
    };

    let tk = T5Tokenizer::load(&dir).unwrap();
    let config = std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap();
    let config: serde_json::Value = serde_json::from_str(&config).unwrap();
    let extra_ids = config["extra_ids"].as_u64().unwrap() as u32;
    for case in texts["tokenizer"].as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let got = tk.encode(text).unwrap();
        assert_eq!(serde_json::json!(got), case[1], "encoding {text:?}");
        assert_eq!(tk.decode(&got).unwrap(), case[2], "decoding {text:?}");
        // T5 ships the SentencePiece model too; both readers must agree.
        if dir.join("tokenizer.json").is_file() {
            let spm = T5Tokenizer::from_spiece(&dir.join("spiece.model"), extra_ids).unwrap();
            assert_eq!(spm.encode(text).unwrap(), got, "spiece.model on {text:?}");
        }
    }
    let prompts = strings("prompts");
    let ids: Vec<Vec<u32>> = prompts.iter().map(|p| tk.encode(p).unwrap()).collect();
    let tokens = TokenBatch::pad(&ids, 0).unwrap();
    assert_eq!(tokens.ids, r.u32s("ids"), "tokenizer");

    let mut enc = T5Encoder::load(&dir, Device::Cpu).unwrap();
    let hidden = enc.encode(&tokens).unwrap();
    let e = rel_err(&hidden, &r.f32s("hidden"));
    println!("encoder hidden states: relative error {e:.2e}");
    assert!(e < tolerance(&r, "hidden"), "encoder: {e}");
    drop(enc);

    let mut m = T5Model::load(&dir, Device::Cpu).unwrap();
    for (name, why) in m.unused_tensors() {
        println!("not read: {name} ({why})");
    }
    let encoded = m.encode(&tokens).unwrap();
    assert_eq!(encoded.hidden, hidden, "T5Encoder and T5Model disagree");
    let logits = m.decode_logits(&encoded, &r.u32s("dec_ids")).unwrap();
    let e = rel_err(&logits, &r.f32s("logits"));
    println!("decoder logits: relative error {e:.2e}");
    assert!(e < tolerance(&r, "logits"), "logits: {e}");

    let greedy = GenerateConfig {
        max_new_tokens: 48,
        ..Default::default()
    };
    let beam4 = GenerateConfig {
        num_beams: 4,
        ..greedy.clone()
    };
    let full = GenerateConfig {
        num_beams: 3,
        length_penalty: 2.0,
        early_stopping: EarlyStopping::Full,
        no_repeat_ngram_size: 2,
        min_length: 5,
        ..greedy.clone()
    };
    for (name, opts) in [("greedy", greedy), ("beam4", beam4), ("beam3_full", full)] {
        let want = r.u32s(&format!("gen.{name}"));
        let lens = r.u32s(&format!("len.{name}"));
        let width = r.shape(&format!("gen.{name}"))[1];
        let want: Vec<&[u32]> = want
            .chunks(width)
            .zip(&lens)
            .map(|(row, &n)| &row[..n as usize])
            .collect();
        // Graph builds stay out of the timing.
        m.generate(&TokenBatch::unmasked(ids[0].clone(), 1).unwrap(), &opts)
            .unwrap();
        let (mut n, t) = (0, Instant::now());
        for (i, row) in ids.iter().enumerate() {
            let one = TokenBatch::unmasked(row.clone(), 1).unwrap();
            let got = m.generate(&one, &opts).unwrap().remove(0);
            assert_eq!(got, want[i], "{name}, prompt {i}");
            assert_eq!(tk.decode(&got).unwrap(), strings(name)[i], "{name} text");
            n += got.len() - 1;
        }
        println!("{name}: {n} tokens identical, {:.2?}", t.elapsed());
        // The same prompts as one padded batch.
        let got = m.generate(&tokens, &opts).unwrap();
        assert!(got.iter().zip(&want).all(|(g, w)| g == w), "{name} batch");
    }
}
