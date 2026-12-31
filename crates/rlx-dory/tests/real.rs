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

//! A published checkpoint against files made by `scripts/dory_dump_reference.py`. Runs with
//!
//! - `RLX_DORY_MODEL`: a directory or .gguf file,
//! - `RLX_DORY_TEXT`: output of `text`, for the tokenizer and the chat template,
//! - `RLX_DORY_LOGITS`: output of `logits` on the same checkpoint,
//! - `RLX_DORY_DRAFT`: any value, to compare speculative with plain decoding.

use std::path::PathBuf;

use rlx_dory::{Dory, Options, Request, Sequence, Text};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use serde_json::Value;

fn paths(what: &str) -> Option<[PathBuf; 2]> {
    let get = |name: &str| std::env::var_os(name).map(PathBuf::from);
    match (get("RLX_DORY_MODEL"), get(what)) {
        (Some(model), Some(file)) => Some([model, file]),
        _ => {
            eprintln!("SKIPPED: set RLX_DORY_MODEL and {what} to run this test");
            None
        }
    }
}

#[test]
fn tokenizer_and_chat_template() {
    let Some([model, file]) = paths("RLX_DORY_TEXT") else {
        return;
    };
    let text = Text::open(&model).unwrap();
    let reference: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    for t in reference["texts"].as_array().unwrap() {
        let s = t["text"].as_str().unwrap();
        let want: Vec<u32> = serde_json::from_value(t["ids"].clone()).unwrap();
        assert_eq!(text.encode(s).unwrap(), want, "{s:?}");
        assert_eq!(text.decode(&want).unwrap(), t["decoded"], "{s:?}");
        let mut stream = text.stream();
        let mut parts: Vec<String> = want.iter().map(|i| stream.push(*i).unwrap()).collect();
        parts.push(stream.finish().unwrap());
        assert_eq!(parts.concat(), t["decoded"], "{s:?}");
    }
    for c in reference["chats"].as_array().unwrap() {
        let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
        let thinking = c["thinking"].as_bool().unwrap();
        let got = text.chat(&list(&c["messages"]), thinking, &list(&c["tools"]));
        assert_eq!(got.unwrap(), c["prompt"]);
    }
}

#[test]
fn logits() {
    let Some([model, file]) = paths("RLX_DORY_LOGITS") else {
        return;
    };
    let model = Dory::open(&model, Device::Cpu).unwrap();
    let vocab = model.config().vocab;
    let bytes = std::fs::read(file).unwrap();
    let reference = SafeTensors::deserialize(&bytes).unwrap();
    let (_, meta) = SafeTensors::read_metadata(&bytes).unwrap();
    let meta = meta.metadata().as_ref().unwrap();
    let (mode, chunk) = (
        meta["mode"].parse().unwrap(),
        meta["chunk"].parse().unwrap(),
    );
    let ids = reference.tensor("ids").unwrap();
    let ids: Vec<u32> = ids
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    for (name, view) in reference.tensors() {
        let Some(loops) = name.strip_prefix("logits.") else {
            continue;
        };
        let options = Options {
            loops: Some(loops.parse().unwrap()),
            kv_cache: Some(mode),
            chunk: if chunk == 0 { 256 } else { chunk },
            room: 0,
        };
        let got = Sequence::new(&model, &options)
            .unwrap()
            .push_all(&ids)
            .unwrap();
        let words = view.data().as_chunks::<4>().0;
        let want: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(got.len(), want.len());
        let (mut largest, mut difference, mut squares, mut total) = (0f32, 0f32, 0f64, 0f64);
        for (a, b) in got.iter().zip(&want) {
            largest = largest.max(b.abs());
            difference = difference.max((a - b).abs());
            squares += f64::from(a - b).powi(2);
            total += f64::from(*b).powi(2);
        }
        let top = |row: &[f32]| rlx_runtime::samplers::argmax_logits(row);
        let pairs = got.chunks(vocab).zip(want.chunks(vocab));
        let same = pairs.filter(|(a, b)| top(a) == top(b)).count();
        let (e, r) = (difference / largest, (squares / total).sqrt());
        println!(
            "{loops} loops: largest {e:.1e}, rms {r:.1e}, same token {same} of {}",
            ids.len()
        );
        assert!(e.is_finite() && r < 0.02, "{loops} loops: rms error {r}");
        assert!(
            same * 50 >= ids.len() * 49,
            "{same} of {} tokens",
            ids.len()
        );
    }
}

#[test]
fn speculative_decoding() {
    let Some([path, _]) = paths("RLX_DORY_DRAFT") else {
        return;
    };
    let text = Text::open(&path).unwrap();
    let model = Dory::open(&path, Device::Cpu).unwrap();
    for prompt in [
        "Name three primary colours.",
        "Write a Python function that adds two numbers.",
    ] {
        let message = serde_json::json!({"role": "user", "content": prompt});
        let prompt = text.chat(&[message], false, &[]).unwrap();
        let mut r = Request {
            prompt: text.encode(&prompt).unwrap(),
            max_tokens: 48,
            ..Request::default()
        };
        let plain = model.generate(&r, &mut |_| Ok(true)).unwrap();
        println!("{:?}", text.decode(&plain.tokens).unwrap());
        let speed = |s: f64| plain.tokens.len() as f64 / s;
        println!(
            "plain: {:.2} tokens per second",
            speed(plain.decode_seconds)
        );
        for draft in [2, 3, 4] {
            r.draft = draft;
            let g = model.generate(&r, &mut |_| Ok(true)).unwrap();
            println!(
                "draft {draft}: {:.2} tokens per second, {} of {} accepted",
                speed(g.decode_seconds),
                g.accepted,
                g.drafted
            );
            assert_eq!(g.tokens, plain.tokens, "draft {draft}");
        }
    }
}
