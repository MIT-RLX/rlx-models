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

//! A small random model against the reference implementation, and sizes against each other.
//! The fixture is made by `scripts/paradee_dump_reference.py fixture`.

mod common;

use std::collections::HashMap;
use std::path::Path;

use common::{Reference, error};
use rlx_core::AssetSource;
use rlx_paradee::{Frames, Paradee, Synth};
use rlx_runtime::Device;

type Files = HashMap<String, Vec<u8>>;

fn fixture() -> Reference {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    Reference::read(&folder.join("tests/fixtures/tiny.safetensors"))
}

fn files(file: &Reference) -> Files {
    let text = |name: &str| file.json(name).to_string().into_bytes();
    HashMap::from([
        ("config.json".into(), text("config")),
        ("paradee_int8.onnx".into(), file.bytes["onnx"].clone()),
        ("g2p/g2p.json".into(), text("g2p")),
        ("g2p/g2p.onnx".into(), file.bytes["g2p"].clone()),
    ])
}

fn load(files: Files) -> anyhow::Result<Paradee> {
    Paradee::from_source(&AssetSource::memory(files), Device::Cpu)
}

#[test]
fn network_and_sound_match_the_reference() {
    let file = fixture();
    let mut tts = load(files(&file)).unwrap();
    let mut synth = Synth::new(tts.network().sizes());
    for (i, case) in file.json("cases").as_array().unwrap().iter().enumerate() {
        let want = |name: &str| &file.floats[&format!("{i}.{name}")][..];
        let ids = tts.tokens(case["phonemes"].as_str().unwrap());
        let voice = tts.voices().iter().position(|v| case["voice"] == **v);
        let speed = case["speed"].as_f64().unwrap() as f32;
        // at its own size, and filled up to the next one that is kept
        for exact in [true, false] {
            tts.network().exact = exact;
            let frames = tts.network().run(&ids, voice.unwrap(), speed).unwrap();
            for (name, got) in [
                ("pitch", &frames.pitch),
                ("filters", &frames.filters),
                ("bursts", &frames.bursts),
            ] {
                let worst = error(got, want(name));
                assert!(worst < 1e-5, "case {i}, exact {exact}: {name} {worst:e}");
            }
            // the phase adds up rounding of the pitch over the whole utterance
            let worst = error(&synth.run(&frames, want("noise")), want("sound"));
            assert!(worst < 2e-3, "case {i}, exact {exact}: sound {worst:e}");
        }
        let frames = Frames {
            durations: vec![],
            pitch: want("pitch").to_vec(),
            filters: want("filters").to_vec(),
            bursts: want("bursts").to_vec(),
        };
        let worst = error(&synth.run(&frames, want("noise")), want("sound"));
        assert!(worst < 5e-5, "case {i}: sound alone {worst:e}");
    }
}

#[test]
fn french_is_read_like_the_reference() {
    let file = fixture();
    let mut tts = load(files(&file)).unwrap();
    for case in file.json("texts").as_array().unwrap() {
        let [text, want] = ["text", "phonemes"].map(|k| case[k].as_str().unwrap().to_string());
        // the reference read each as one sentence
        let got = tts.phonemize(&text, Some("ff_two")).unwrap().join(" ");
        assert_eq!(got, want, "{text}");
    }
    let got = tts.phonemize("les [chats](/ʃa/), les chats", Some("ff_two"));
    assert_eq!(got.unwrap(), ["le ʃa, le ʁa"]);
}

#[test]
fn speech_comes_sentence_by_sentence() {
    let file = fixture();
    let mut tts = load(files(&file)).unwrap();
    let text = "les chats. les chats? ...\nles";
    let speak = |tts: &mut Paradee, most: usize| {
        let mut blocks = vec![];
        tts.speak_streaming(text, Some("FF_TWO"), &mut |block| {
            blocks.push(block.to_vec());
            blocks.len() < most
        })
        .unwrap();
        blocks
    };
    let all = speak(&mut tts, 9);
    assert_eq!(all.len(), 4);
    assert_eq!(speak(&mut tts, 2), all[..2]);
    assert_eq!(tts.speak(text, Some("ff_two")).unwrap(), all.concat());
    tts.options.speed = 2.0;
    let fast = tts.speak(text, Some("ff_two")).unwrap();
    assert!(fast.len() < all.concat().len());
    // long phonemes go in pieces
    let long = "abc def ".repeat(100);
    let size = tts.speak_phonemes(&long, None).unwrap().len();
    assert!(size > tts.speak_phonemes(&long[..400], None).unwrap().len());
}

#[test]
fn mistakes_are_errors() {
    let file = fixture();
    let mut tts = load(files(&file)).unwrap();
    let text = |result: anyhow::Result<Vec<f32>>| format!("{:#}", result.unwrap_err());
    assert!(text(tts.speak("les", Some("nobody"))).contains("af_one, ff_two"));
    assert!(text(tts.speak("  ", Some("ff_two"))).contains("nothing"));
    assert!(text(tts.speak_phonemes("", None)).contains("no phonemes"));
    // English needs more files, which phonemes do not
    assert!(text(tts.speak("hello", None)).contains("us_gold.json"));
    assert!(tts.speak_phonemes("abc", None).is_ok());
    for speed in [0.1, 5.0, f32::NAN] {
        tts.options.speed = speed;
        assert!(text(tts.speak_phonemes("abc", None)).contains("speed"));
    }

    let failure = |edit: &dyn Fn(&mut Files)| {
        let mut files = files(&file);
        edit(&mut files);
        let error = load(files).err();
        error.map(|e| format!("{e:#}")).unwrap_or_default()
    };
    let without = |name: &str| failure(&|f| drop(f.remove(name)));
    assert!(without("paradee_int8.onnx").contains("paradee.onnx"));
    assert!(!without("config.json").is_empty());
    let cut = failure(&|f| f.get_mut("paradee_int8.onnx").unwrap().truncate(300_000));
    assert!(cut.contains("paradee_int8.onnx"), "{cut}");
    // another network under this name
    let other = failure(&|f| {
        let bytes = f["g2p/g2p.onnx"].clone();
        f.insert("paradee_int8.onnx".into(), bytes);
    });
    assert!(other.contains("reading paradee_int8.onnx"), "{other}");
}
