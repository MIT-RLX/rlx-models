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

//! The released checkpoint against the authors' code. Needs `TINY_VOCA_DIR` (the checkpoint) and
//! `TINY_VOCA_REFERENCE` (made by `scripts/tiny_voca_dump_reference.py real`).

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{error, errors, read};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_tiny_voca::{Synth, TinyVoca};
use serde_json::Value;

fn folders() -> Option<(PathBuf, PathBuf)> {
    let folder = |name| std::env::var_os(name).map(PathBuf::from);
    let found = folder("TINY_VOCA_DIR").zip(folder("TINY_VOCA_REFERENCE"));
    if found.is_none() {
        eprintln!("skipped: TINY_VOCA_DIR and TINY_VOCA_REFERENCE are not set");
    }
    found
}

fn load(folder: &PathBuf, weights: &str) -> TinyVoca {
    TinyVoca::with_weights(&AssetSource::dir(folder), Some(weights), Device::Cpu).unwrap()
}

#[test]
fn text_gives_the_same_tokens() {
    let Some((folder, reference)) = folders() else {
        return;
    };
    let json = std::fs::read_to_string(reference.join("phonemes.json")).unwrap();
    let json: Value = serde_json::from_str(&json).unwrap();
    for weights in ["tiny-voca.pt", "gguf/tiny-voca-js.gguf"] {
        let mut tts = load(&folder, weights);
        let (mut wrong, mut total) = (0, 0);
        for row in json["sentences"].as_array().unwrap() {
            let got = tts.sentences(row["text"].as_str().unwrap());
            assert_eq!(serde_json::json!(got), row["sentences"], "{}", row["text"]);
        }
        for row in json["texts"].as_array().unwrap() {
            let text = row["text"].as_str().unwrap();
            let got = tts.phonemizer().phonemize(text).unwrap();
            let (ids, stress) = got
                .as_ref()
                .map(|t| (t.ids.clone(), t.stress.clone()))
                .unwrap_or_default();
            total += 1;
            if serde_json::json!(ids) != row["ids"] || serde_json::json!(stress) != row["stress"] {
                wrong += 1;
                let symbol = |i: &Value| {
                    json["symbols"][i.as_u64().unwrap() as usize]
                        .as_str()
                        .unwrap()
                };
                let want: Vec<&str> = row["ids"].as_array().unwrap().iter().map(symbol).collect();
                let got = got.map(|t| t.to_string()).unwrap_or_default();
                eprintln!("{text}\n  got  {got}\n  want {}", want.join(" "));
            }
        }
        eprintln!(
            "{weights}: {} of {total} texts with the same tokens",
            total - wrong
        );
        let (mut different, mut words) = (0, 0);
        for row in json["words"].as_array().unwrap() {
            let word = row["word"].as_str().unwrap();
            let got = tts.phonemizer().word(word).unwrap();
            words += 1;
            if serde_json::json!(got) != row["phones"] {
                different += 1;
                eprintln!("{word}: got {got:?}, want {}", row["phones"]);
            }
        }
        eprintln!(
            "{weights}: {} of {words} unknown words the same",
            words - different
        );
        assert_eq!((wrong, different), (0, 0));
    }
}

#[test]
fn tokens_give_the_same_sound() {
    let Some((folder, reference)) = folders() else {
        return;
    };
    let file = read(&std::fs::read(reference.join("speech.safetensors")).unwrap());
    let mut tts = load(&folder, "tiny-voca.pt");
    let synth = Synth::new(tts.config());
    let (mut worst, mut loudest) = ([0.0f32; 3], 0.0f32);
    for i in 0..file.cases() {
        let case = file.case(i);
        let frames = tts
            .network()
            .run(&case.tokens, case.voice, &case.options)
            .unwrap()
            .unwrap();
        let errors = errors(&frames, &case);
        let audio = synth.run(&frames, case.options.pitch_shift, case.options.seed);
        let sound = error(&audio, &case.audio);
        let alone = synth.run(&case.frames(), case.options.pitch_shift, case.options.seed);
        let alone = error(&alone, &case.audio);
        assert!(alone < 2e-4, "case {i}: sound alone {alone:e}");
        eprintln!(
            "case {i}: prosody and heads {errors:?}, audio {sound:.2e}, sound alone {alone:.2e}"
        );
        worst = std::array::from_fn(|k| worst[k].max(errors[k]));
        loudest = loudest.max(sound);

        let start = Instant::now();
        let frames = tts
            .network()
            .run(&case.tokens, case.voice, &case.options)
            .unwrap()
            .unwrap();
        let network = start.elapsed().as_secs_f64();
        let sound = synth.run(&frames, 0.0, 0);
        let all = start.elapsed().as_secs_f64();
        let seconds = sound.len() as f64 / 24_000.0;
        eprintln!(
            "  {seconds:.2} s of speech in {all:.3} s ({:.1}x real time), {network:.3} s of it the network",
            seconds / all
        );
    }
    eprintln!("worst: prosody, harmonic, noise {worst:?}, audio {loudest:.2e}");
    // the largest is a single frame of case 4; the median error of a head is 4e-7
    assert!(worst.iter().all(|e| *e < 2e-5), "{worst:?}");
    // rounding of the pitch adds up in the phase of the pulses
    assert!(loudest < 1e-2, "{loudest:e}");
}
