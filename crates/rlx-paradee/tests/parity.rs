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

//! The released checkpoint against ONNX Runtime and the authors' code. Needs `PARADEE_DIR` (the
//! checkpoint with the files of the front end) and `PARADEE_REFERENCE` (made by
//! `scripts/paradee_dump_reference.py real`).

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use common::{Reference, error};
use rlx_core::AssetSource;
use rlx_paradee::{Frames, Paradee, Synth};
use rlx_runtime::Device;

fn folders() -> Option<(PathBuf, PathBuf)> {
    let folder = |name| std::env::var_os(name).map(PathBuf::from);
    let found = folder("PARADEE_DIR").zip(folder("PARADEE_REFERENCE"));
    if found.is_none() {
        eprintln!("skipped: PARADEE_DIR and PARADEE_REFERENCE are not set");
    }
    found
}

#[test]
fn phonemes_give_the_same_sound() {
    let Some((folder, reference)) = folders() else {
        return;
    };
    let reference = Reference::read(&reference.join("speech.safetensors"));
    let cases = reference.json("cases");
    for file in ["paradee", "paradee_int8"] {
        let name = format!("onnx/{file}.onnx");
        let mut tts =
            Paradee::with_weights(&AssetSource::dir(&folder), Some(&name), Device::Cpu).unwrap();
        let voices = tts.voices();
        let mut synth = Synth::new(tts.network().sizes());
        for (i, case) in cases.as_array().unwrap().iter().enumerate() {
            let want = |name: &str| &reference.floats[&format!("{file}.{i}.{name}")][..];
            let ids = tts.tokens(case["phonemes"].as_str().unwrap());
            let voice = voices.iter().position(|v| case["voice"] == **v).unwrap();
            let speed = case["speed"].as_f64().unwrap() as f32;
            // a second time, with the graphs compiled
            tts.network().run(&ids, voice, speed).unwrap();
            let start = Instant::now();
            let frames = tts.network().run(&ids, voice, speed).unwrap();
            let sound = synth.run(&frames, want("noise"));
            let time = start.elapsed().as_secs_f64();
            let lengths: Vec<usize> = want("lengths")
                .iter()
                .map(|d| d.round_ties_even().max(1.0) as usize)
                .collect();
            assert_eq!(frames.durations, lengths, "{file} case {i}: durations");
            // the sound alone: the phase adds up what rounding does to the pitch
            let exact = Frames {
                durations: vec![],
                pitch: want("pitch").to_vec(),
                filters: want("filters").to_vec(),
                bursts: want("bursts").to_vec(),
            };
            let mut errors = vec![
                error(&frames.pitch, want("pitch")),
                error(&frames.filters, want("filters")),
                error(&frames.bursts, want("bursts")),
                error(&sound, want("sound")),
                error(&synth.run(&exact, want("noise")), want("sound")),
            ];
            let released = reference.floats.get(&format!("{file}.{i}.released"));
            errors.extend(released.map(|want| error(&sound, want)));
            assert!(errors[..3].iter().all(|e| *e < 1e-5), "{file} case {i}");
            assert!(errors[3] < 2e-3 && errors[4] < 5e-5, "{file} case {i}");
            let shown: Vec<String> = errors.iter().map(|e| format!("{e:.1e}")).collect();
            eprintln!(
                "{file} case {i}: {} ({:.2} s in {time:.3} s)",
                shown.join(" "),
                sound.len() as f64 / 24000.0
            );
        }
    }
}

/// Every phoneme of every sentence, for the texts of each language.
#[test]
fn text_gives_the_same_phonemes() {
    let Some((folder, reference)) = folders() else {
        return;
    };
    let mut tts = Paradee::from_source(&AssetSource::dir(&folder), Device::Cpu).unwrap();
    let cases = std::fs::read(reference.join("phonemes.json")).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_slice(&cases).unwrap();
    let mut counts: BTreeMap<(String, String), [usize; 3]> = BTreeMap::new();
    for case in &cases {
        let [voice, set, text] = ["voice", "set", "text"].map(|k| case[k].as_str().unwrap());
        let got = tts.phonemize(text, Some(voice)).unwrap();
        let count = counts.entry((voice.into(), set.into())).or_default();
        for (i, key) in ["phonemes", "released"].into_iter().enumerate() {
            let want = case[key].as_array().unwrap().iter();
            let want: Vec<&str> = want.map(|p| p.as_str().unwrap()).collect();
            count[i] += (got == want) as usize;
            if got != want {
                eprintln!("{voice}: {text}\n  {key} {want:?}\n  got {got:?}");
            }
        }
        count[2] += 1;
    }
    let mut wrong = 0;
    for ((voice, set), [same, released, of]) in &counts {
        eprintln!("{voice} {set}: {same} of {of} texts, {released} with the rounded network");
        wrong += of - same;
    }
    assert_eq!(wrong, 0, "texts with other phonemes");
}
