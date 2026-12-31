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
//! The released checkpoints against the authors' code. Needs `CHIBI_TTS_DIR` (the folder with
//! `chibi-tts/` and `chibi-yomi/` as published) and `CHIBI_TTS_REFERENCE` (made by
//! `scripts/chibi_tts_dump_reference.py real`). Each kind of weights is compared with the
//! reference run on the same values in float32.

mod common;

use std::path::{Path, PathBuf};
use std::time::Instant;

use common::{error, errors, read, snr};
use rlx_chibi_tts::{ChibiTts, Precision, Reading, Synth};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use serde_json::{Value, json};

fn folders() -> Option<(PathBuf, PathBuf)> {
    let folder = |name| std::env::var_os(name).map(PathBuf::from);
    let found = folder("CHIBI_TTS_DIR").zip(folder("CHIBI_TTS_REFERENCE"));
    if found.is_none() {
        eprintln!("skipped: CHIBI_TTS_DIR and CHIBI_TTS_REFERENCE are not set");
    }
    found
}

fn load(folder: &Path, precision: Precision) -> ChibiTts {
    let files = AssetSource::dir(folder);
    ChibiTts::with_precision(&files, Some(precision), Device::Cpu).unwrap()
}

#[test]
fn text_gives_the_same_tokens() {
    let Some((folder, reference)) = folders() else {
        return;
    };
    for precision in Precision::ALL {
        let name = precision.name();
        let rows = std::fs::read(reference.join(format!("readings-{name}.json"))).unwrap();
        let rows: Vec<Value> = serde_json::from_slice(&rows).unwrap();
        let mut tts = load(&folder, precision);
        let (mut wrong, mut total, mut beyond) = (0, 0, 0);
        for row in &rows {
            let got = tts.sentences(row["text"].as_str().unwrap());
            assert_eq!(json!(got), row["sentences"], "{}", row["text"]);
            for (sentence, want) in got.iter().zip(row["read"].as_array().unwrap()) {
                let reading = tts.reader().read(sentence).unwrap();
                if want.get("error").is_some() {
                    // the reference has no reading either; here there is still no panic
                    beyond += 1;
                    eprintln!(
                        "{name}: the reference stops at {sentence}: {}",
                        want["error"]
                    );
                    continue;
                }
                let got = match reading {
                    Reading::Read { text, kana, layer1 } => {
                        let tokens = layer1.tokens().unwrap();
                        json!({"text": text, "kana": kana, "ids": tokens.ids, "stress": tokens.pitch})
                    }
                    _ => json!({"text": want["text"], "kana": "", "ids": [], "stress": []}),
                };
                total += 1;
                if got != *want {
                    wrong += 1;
                    eprintln!("{sentence}\n  got  {got}\n  want {want}");
                }
            }
        }
        eprintln!(
            "{name}: {} of {total} sentences with the same tokens, {beyond} the reference cannot read",
            total - wrong
        );
        assert_eq!(wrong, 0);
        assert!(total > 100);
    }
}

#[test]
fn tokens_give_the_same_sound() {
    let Some((folder, reference)) = folders() else {
        return;
    };
    for precision in Precision::ALL {
        let name = precision.name();
        let file = std::fs::read(reference.join(format!("speech-{name}.safetensors"))).unwrap();
        let file = read(&file);
        let mut tts = load(&folder, precision);
        let synth = Synth::new(tts.config());
        let (mut worst, mut reading) = ([0.0f32; 3], [0.0f32; 2]);
        let mut ratios = [f64::MAX; 2];
        let texts: Vec<String> = serde_json::from_str(&file.metadata["texts"]).unwrap();
        for (i, text) in texts.iter().enumerate() {
            let got = tts.reader().logits(text).unwrap().unwrap();
            let kana = error(&got.kana, file.get(&format!("text{i}.kana")));
            let accent = error(&got.accent, file.get(&format!("text{i}.accent")));
            reading = [reading[0].max(kana), reading[1].max(accent)];
        }
        assert_eq!(file.cases(), 7);
        for i in 0..file.cases() {
            let case = file.case(i);
            let (shift, seed) = (case.options.pitch_shift, case.options.seed);
            let start = Instant::now();
            let frames = tts.network().run(&case.tokens, case.voice, &case.options);
            let frames = frames.unwrap().unwrap();
            let network = start.elapsed().as_secs_f64();
            let audio = synth.run(&frames, case.voice, shift, seed);
            let all = start.elapsed().as_secs_f64();
            let errors = errors(&frames, &case);
            let sound = snr(&audio, &case.audio);
            let alone = synth.run(&case.frames(), case.voice, shift, seed);
            let alone = snr(&alone, &case.audio);
            eprintln!(
                "{name} {i}: prosody and heads {errors:?}, audio {sound:.1} dB, sound alone {alone:.1} dB, \
                 {:.2} s in {all:.3} s, {network:.3} s of it the network",
                audio.len() as f64 / 24_000.0
            );
            worst = std::array::from_fn(|k| worst[k].max(errors[k]));
            ratios = [ratios[0].min(sound), ratios[1].min(alone)];
        }
        eprintln!(
            "{name}, worst: kana, accent {reading:?}, prosody, harmonic, noise {worst:?}, audio, sound alone {ratios:.1?} dB"
        );
        let all = reading.iter().chain(&worst);
        assert!(all.clone().all(|e| *e < 5e-5), "{reading:?} {worst:?}");
        assert!(ratios[0] > 45.0 && ratios[1] > 50.0, "{ratios:?}");
    }
}
