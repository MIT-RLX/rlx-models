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
//! Tiny random models against the reference implementation, and the ways to load and run them
//! against each other. The fixture is made by `scripts/chibi_tts_dump_reference.py fixture`.

mod common;

use std::collections::HashMap;

use common::{Reference, error, errors, read, snr};
use rlx_chibi_tts::reading::{Kana, Mora, Words, layer1, marked};
use rlx_chibi_tts::text;
use rlx_chibi_tts::{
    ChibiTts, Config, Network, Options, Precision, Reader, Reading, Synth, Weights, YomiConfig,
};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::Value;

const WORDS: &str = "chibi-yomi-words 2\npush\tプッシュ\n";

fn fixture() -> Reference {
    read(include_bytes!("fixtures/tiny.safetensors"))
}

fn json(file: &Reference, name: &str) -> Value {
    serde_json::from_str(&file.metadata[name]).unwrap()
}

fn config(file: &Reference) -> Config {
    Config::read(&json(file, "tts")).unwrap()
}

fn network(file: &Reference) -> Network {
    Network::new(config(file), file.weights("tts."), Device::Cpu).unwrap()
}

#[test]
fn voice_matches_the_reference() {
    let file = fixture();
    let synth = Synth::new(&config(&file));
    let mut network = network(&file);
    assert_eq!(file.cases(), 3);
    for i in 0..file.cases() {
        let case = file.case(i);
        let (shift, seed) = (case.options.pitch_shift, case.options.seed);
        for exact in [true, false] {
            network.exact = exact;
            let frames = network.run(&case.tokens, case.voice, &case.options);
            let frames = frames.unwrap().unwrap();
            let worst = errors(&frames, &case).into_iter().fold(0.0, f32::max);
            assert!(worst < 1e-5, "case {i}, exact {exact}: {worst:e}");
            let audio = synth.run(&frames, case.voice, shift, seed);
            let ratio = snr(&audio, &case.audio);
            assert!(ratio > 50.0, "case {i}, exact {exact}: audio {ratio:.1} dB");
        }
        let audio = synth.run(&case.frames(), case.voice, shift, seed);
        let ratio = snr(&audio, &case.audio);
        assert!(ratio > 60.0, "case {i}: sound alone {ratio:.1} dB");
    }
}

/// The moras of a marked reading, those in `longs` said as long vowels.
fn moras(kana: &Kana, reading: &str, longs: &Value) -> Vec<Mora> {
    let mut out: Vec<Mora> = vec![];
    for part in reading.split_inclusive(['\'', '/', '_']) {
        let plain = part.trim_end_matches(['\'', '/', '_']);
        out.extend(kana.moras(plain).into_iter().map(|kana| Mora {
            kana,
            ..Default::default()
        }));
        let last = out.last_mut().unwrap();
        match part.chars().next_back() {
            Some('\'') => last.fall = true,
            Some('/') => last.boundary = 1,
            Some('_') => last.boundary = 2,
            _ => {}
        }
    }
    for at in longs.as_array().unwrap() {
        out[at.as_u64().unwrap() as usize].long = true;
    }
    out
}

#[test]
fn text_rules_match_the_reference() {
    let rules = json(&fixture(), "rules");
    let rows = |name: &str| rules[name].as_array().unwrap().clone();
    for row in rows("sentences") {
        let got = text::sentences(&text::finished(row[0].as_str().unwrap()));
        assert_eq!(serde_json::json!(got), row[1], "{}", row[0]);
    }
    for row in rows("shorter") {
        let got = text::shorter(row[0].as_str().unwrap());
        assert_eq!(serde_json::json!(got), row[1], "{}", row[0]);
    }
    assert!(text::shorter("あ").is_empty());
    // unlike the reference, a voiced mark stays with its kana
    assert_eq!(
        text::shorter("か\u{3099}か\u{3099}か\u{3099}"),
        ["か\u{3099}か\u{3099}", "か\u{3099}"]
    );
    assert_eq!(text::shorter("ｶﾞｶﾞｶﾞ"), ["ｶﾞｶﾞ", "ｶﾞ"]);
    assert_eq!(
        text::shorter("か\u{3099}\u{3099}").concat().chars().count(),
        3
    );
    assert!(
        text::shorter("か\u{3099}\u{3099}")
            .iter()
            .all(|p| !p.is_empty())
    );
    let kana = Kana::default();
    let mut words = Words::default();
    for row in rows("words") {
        let (word, reading) = (row[0].as_str().unwrap(), row[1].as_str().unwrap());
        words.add(&kana, word, reading).unwrap();
    }
    for (word, reading) in [
        ("abc", "ア"),
        ("two  words", "ア"),
        ("word", "あ"),
        ("word", "ーア"),
        ("word", ""),
    ] {
        assert!(words.add(&kana, word, reading).is_err(), "{word} {reading}");
    }
    for row in rows("prepared") {
        assert_eq!(
            words.prepare(row[0].as_str().unwrap()),
            row[1],
            "{}",
            row[0]
        );
    }
    for row in rows("said") {
        let reading = row[1].as_str().unwrap();
        let moras = moras(&kana, reading, &row[2]);
        assert_eq!(marked(&moras), reading);
        let got = layer1(&kana, row[0].as_str().unwrap(), &moras).unwrap();
        let got = got.tokens().unwrap();
        assert_eq!(
            serde_json::json!([got.ids, got.pitch]),
            serde_json::json!([row[3], row[4]]),
            "{reading}"
        );
    }
    // where the reference gives an error: a ー after nothing is left out
    let said = |reading| layer1(&kana, "。", &moras(&kana, reading, &serde_json::json!([])));
    assert_eq!(said("ー/ハ'シ"), said("ハ'シ"));
    assert_eq!(
        said("ー/ッ").unwrap().symbols,
        ["<bos>", "cl", "_", "<eos>"]
    );
    assert_eq!(said("ー"), None);
}

#[test]
fn reader_matches_the_reference() {
    let file = fixture();
    let config = YomiConfig::read(&json(&file, "yomi")).unwrap();
    let mut reader = Reader::new(config, file.weights("yomi."), WORDS, Device::Cpu).unwrap();
    let (texts, moras) = (json(&file, "texts"), json(&file, "moras"));
    for (i, text) in texts.as_array().unwrap().iter().enumerate() {
        for exact in [true, false] {
            reader.exact = exact;
            let got = reader.logits(text.as_str().unwrap()).unwrap().unwrap();
            assert_eq!(serde_json::json!(got.moras), moras[i]);
            let worst = error(&got.kana, file.get(&format!("text{i}.kana")));
            assert!(worst < 1e-5, "{text}, exact {exact}: kana {worst:e}");
            let worst = error(&got.accent, file.get(&format!("text{i}.accent")));
            assert!(worst < 1e-5, "{text}, exact {exact}: accent {worst:e}");
        }
    }
    // the model has 24 positions
    assert!(reader.logits(&"天".repeat(25)).unwrap().is_none());
    assert!(reader.logits(&"天".repeat(24)).unwrap().is_some());
}

/// The fixture's models as `model.safetensors` and `config.json` in two folders.
fn published(file: &Reference) -> HashMap<String, Vec<u8>> {
    let mut out = HashMap::from([("chibi-yomi/words.tsv".to_string(), WORDS.into())]);
    for (folder, name) in [("chibi-tts", "tts"), ("chibi-yomi", "yomi")] {
        let prefix = format!("{name}.");
        let own = file.tensors.iter();
        let own = own.filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?, v)));
        let own: Vec<(&str, Vec<usize>, Vec<u8>)> = own
            .map(|(k, (s, v))| {
                (
                    k,
                    s.clone(),
                    v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            })
            .collect();
        let views = own.iter().map(|(name, shape, raw)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), raw);
            (*name, view.unwrap())
        });
        let bytes = safetensors::serialize(views, None).unwrap();
        out.insert(format!("{folder}/model.safetensors"), bytes);
        let config = json(file, name).to_string().into_bytes();
        out.insert(format!("{folder}/config.json"), config);
    }
    out
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

fn value(out: &mut Vec<u8>, value: &Value) {
    let kind = |v: &Value| match v {
        Value::Bool(_) => 7u32,
        Value::String(_) => 8,
        Value::Number(n) if n.is_u64() => 4,
        Value::Number(_) => 12,
        _ => panic!("{v}"),
    };
    let one = |out: &mut Vec<u8>, v: &Value| match v {
        Value::String(s) => string(out, s),
        Value::Bool(b) => out.push(*b as u8),
        v if v.is_u64() => out.extend((v.as_u64().unwrap() as u32).to_le_bytes()),
        v => out.extend(v.as_f64().unwrap().to_le_bytes()),
    };
    if let Value::Array(items) = value {
        out.extend(9u32.to_le_bytes());
        out.extend(kind(&items[0]).to_le_bytes());
        out.extend((items.len() as u64).to_le_bytes());
        items.iter().for_each(|v| one(out, v));
    } else {
        out.extend(kind(value).to_le_bytes());
        one(out, value);
    }
}

/// A 32-value block of Q8_0 or Q4_1, and the values it holds.
fn block(values: &[f32], four: bool) -> Vec<u8> {
    let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
    if !four {
        let scale = values.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
        let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let codes = values.iter().map(|v| (v * inverse).round() as i8 as u8);
        return half(scale).into_iter().chain(codes).collect();
    }
    let low = values.iter().fold(f32::MAX, |m, v| m.min(*v));
    let high = values.iter().fold(f32::MIN, |m, v| m.max(*v));
    let scale = (high - low) / 15.0;
    let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let code = |v: f32| ((v - low) * inverse + 0.5).min(15.0) as u8;
    let codes = (0..16).map(|i| code(values[i]) | code(values[i + 16]) << 4);
    let head = half(scale).into_iter().chain(half(low));
    head.chain(codes).collect()
}

/// One of the fixture's models as the GGUF file the authors publish, packed.
fn gguf(file: &Reference, folder: &str, name: &str, four: bool) -> Vec<u8> {
    let prefix = format!("{name}.");
    let mut pairs = vec![
        ("general.architecture".to_string(), Value::from(folder)),
        ("chibi.layout".to_string(), Value::from(2)),
    ];
    for (key, value) in json(file, name).as_object().unwrap() {
        match value {
            Value::Object(group) => {
                let group = group.iter();
                pairs.extend(group.map(|(k, v)| (format!("{folder}.{key}.{k}"), v.clone())));
            }
            value if key != "model" => pairs.push((format!("{folder}.{key}"), value.clone())),
            _ => {}
        }
    }
    let plain = [
        "stress.",
        "voices.",
        "accent.fall",
        "accent.boundary",
        "accent.long",
        "yomi.out.",
    ];
    let (mut infos, mut data, mut count) = (vec![], vec![], 0u64);
    for (full, (shape, values)) in &file.tensors {
        let Some(name) = full.strip_prefix(&prefix) else {
            continue;
        };
        let (mut shape, mut values) = (shape.clone(), values.clone());
        if shape.len() == 3 && shape[1] == 1 {
            shape = vec![shape[0], shape[2]];
        } else if shape.len() == 3 {
            let (inputs, taps) = (shape[1], shape[2]);
            let row = |r: &[f32]| -> Vec<f32> {
                let at = (0..taps).flat_map(|t| (0..inputs).map(move |i| i * taps + t));
                at.map(|at| r[at]).collect()
            };
            values = values.chunks_exact(inputs * taps).flat_map(row).collect();
            shape = vec![shape[0], inputs * taps];
        }
        let packed = shape.len() == 2
            && shape[1].is_multiple_of(32)
            && !plain.iter().any(|p| full.contains(p));
        let kind = [0u32, if four { 3 } else { 8 }][packed as usize];
        string(&mut infos, name);
        infos.extend((shape.len() as u32).to_le_bytes());
        for size in shape.iter().rev() {
            infos.extend((*size as u64).to_le_bytes());
        }
        infos.extend(kind.to_le_bytes());
        infos.extend((data.len() as u64).to_le_bytes());
        if packed {
            values
                .as_chunks::<32>()
                .0
                .iter()
                .for_each(|v| data.extend(block(v, four)));
        } else {
            values.iter().for_each(|v| data.extend(v.to_le_bytes()));
        }
        data.resize(data.len().next_multiple_of(32), 0);
        count += 1;
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend((pairs.len() as u64).to_le_bytes());
    for (name, v) in &pairs {
        string(&mut out, name);
        value(&mut out, v);
    }
    out.extend(infos);
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend(data);
    out
}

#[test]
fn packed_weights_give_the_values_they_hold() {
    let file = fixture();
    for four in [false, true] {
        let name = |model: &str| format!("{model}-int{}.gguf", if four { 4 } else { 8 });
        let mut files = HashMap::from([("words.tsv".to_string(), WORDS.into())]);
        for (folder, short) in [("chibi-tts", "tts"), ("chibi-yomi", "yomi")] {
            files.insert(name(folder), gguf(&file, folder, short, four));
        }
        let bytes = files[&name("chibi-tts")].clone();
        let packed = rlx_gguf::GgufFile::from_bytes(bytes).unwrap();
        // the same weights widened to f32
        let mut wide = Weights::default();
        for (name, tensor) in &packed.tensors {
            let (raw, count) = (packed.tensor_bytes(tensor).unwrap(), tensor.n_elements());
            let values = rlx_gguf::dequant_typed(tensor.dtype, raw, count, name).unwrap();
            let shape = tensor.shape.iter().rev().copied().collect();
            wide.insert(name, shape, values).unwrap();
        }
        let mut wide = Network::new(config(&file), wide, Device::Cpu).unwrap();
        let mut tts = ChibiTts::from_source(&AssetSource::memory(files), Device::Cpu).unwrap();
        assert_eq!(tts.weights()[1], name("chibi-yomi"));
        let case = file.case(1);
        let run = |network: &mut Network| {
            let frames = network.run(&case.tokens, case.voice, &case.options);
            frames.unwrap().unwrap()
        };
        let (got, want) = (run(tts.network()), run(&mut wide));
        assert_eq!(got.durations, want.durations);
        assert!(error(&got.harmonic, &want.harmonic) < 1e-5);
        assert!(error(&got.noise, &want.noise) < 1e-5);
        // and the packing is heard: these are not the unpacked weights
        assert!(got.durations != case.durations || error(&got.noise, &case.noise) > 1e-5);
        assert!(!tts.speak("天気いい。", None).unwrap().is_empty());
    }
}

#[test]
fn speaks_and_goes_on_after_an_error_or_a_stop() {
    let file = fixture();
    let files = AssetSource::memory(published(&file));
    let mut tts = ChibiTts::from_source(&files, Device::Cpu).unwrap();
    assert_eq!(
        (tts.sample_rate(), tts.voices()),
        (24_000, vec!["one".into(), "two".into()])
    );
    let text = "今日はいい天気。気天日今？";
    let whole = tts.speak(text, None).unwrap();
    let mut blocks = vec![];
    let mut keep = |block: &[f32]| {
        blocks.push(block.to_vec());
        true
    };
    tts.speak_streaming(text, Some("one"), &mut keep).unwrap();
    assert_eq!((blocks.len(), blocks.concat()), (2, whole.clone()));
    // the voices differ
    assert_ne!(tts.speak(text, Some("two")).unwrap(), whole);

    for text in ["", "  \n", "。。。", "!?"] {
        assert!(tts.speak(text, None).is_err(), "{text:?}");
    }
    assert!(tts.speak(text, Some("three")).is_err());
    tts.options.speed = f32::NAN;
    assert!(tts.speak(text, None).is_err());
    tts.options = Options::default();
    let mut calls = 0;
    let mut stop = |_: &[f32]| {
        calls += 1;
        false
    };
    tts.speak_streaming(text, None, &mut stop).unwrap();
    assert_eq!(calls, 1);
    assert_eq!(tts.speak(text, None).unwrap(), whole);

    // longer than the reader's 24 characters, than the voice's 80 tokens and 600 frames
    let long = tts.speak(&"天気".repeat(200), None).unwrap();
    assert!(long.len() > 600 * tts.config().hop, "{}", long.len());
    // any characters at all: silence is an error, never a panic
    for text in [
        "😀👨‍👩‍👧",
        "\u{0}天\u{202e}",
        "ｶﾞ㍿ⅷ",
        "\u{3099}\u{309a}ー",
        "a\u{301}́日",
        "𠮷野家🈁",
    ] {
        let _ = tts.speak(text, None);
    }
    assert_eq!(tts.speak(text, None).unwrap(), whole);
}

#[test]
fn every_utterance_has_its_own_noise_and_a_limited_level() {
    let mut file = fixture();
    // raise the gains, the last outputs of the harmonic head
    let gains = config(&file).hop / config(&file).synth_hop;
    let bias = file.tensors.get_mut("tts.vocoder.harmonic.bias").unwrap();
    bias.1.iter_mut().rev().take(gains).for_each(|v| *v += 4.0);
    let files = AssetSource::memory(published(&file));
    let mut tts = ChibiTts::from_source(&files, Device::Cpu).unwrap();
    let Reading::Read { layer1, .. } = tts.reader().read("天気いい。").unwrap() else {
        panic!("nothing was read");
    };
    let tokens = layer1.tokens().unwrap();
    let raw = [0, 1].map(|i| tts.speak_tokens(&tokens, None, i).unwrap().unwrap());
    assert!(raw[0] != raw[1]);
    let loudest = |sound: &[f32]| sound.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let limited = |sound: &[f32]| -> Vec<f32> {
        let loudest = loudest(sound);
        assert!(loudest > 1.0, "{loudest}");
        sound.iter().map(|v| v * (0.99 / loudest)).collect()
    };
    let text = "天気いい。天気いい。";
    let mut blocks = vec![];
    let mut keep = |block: &[f32]| {
        blocks.push(block.to_vec());
        true
    };
    tts.speak_streaming(text, None, &mut keep).unwrap();
    assert!(blocks == [limited(&raw[0]), limited(&raw[1])]);
    assert!(tts.speak(text, None).unwrap() == limited(&raw.concat()));
}

#[test]
fn checkpoints_are_checked() {
    let file = fixture();
    let load = |weights: Weights| {
        let error = Network::new(config(&file), weights, Device::Cpu).err();
        error.map(|e| format!("{e:#}")).unwrap_or_default()
    };
    let weights = || file.weights("tts.");
    let mut extra = weights();
    extra.insert("mel_head.weight", vec![1], vec![0.0]).unwrap();
    assert!(load(extra).contains("mel_head.weight"));
    let mut wrong = weights();
    let stress = ("stress.weight", vec![3, 32], vec![0.0; 96]);
    wrong.insert(stress.0, stress.1, stress.2).unwrap();
    assert!(load(wrong).contains("stress.weight: expected [4, 32]"));
    let mut broken = weights();
    let bias = vec![f32::NAN; 2];
    broken.insert("duration.out.bias", vec![2], bias).unwrap();
    assert!(load(broken).contains("not finite"));
    assert!(load(Weights::default()).contains("no tensor"));

    // a damaged number of layers is noticed before anything is made for each
    let layers = |edit: &dyn Fn(&mut Config)| {
        let mut config = config(&file);
        edit(&mut config);
        let error = Network::new(config, weights(), Device::Cpu).err();
        format!("{:#}", error.unwrap())
    };
    assert!(layers(&|c| c.encoder_layers = 1000).contains("layers in the settings"));
    assert!(layers(&|c| c.prosody_layers = 1000).contains("layers in the settings"));
    assert!(layers(&|c| c.acoustic_layers = 1000).contains("layers in the settings"));
    let layers = |edit: &dyn Fn(&mut YomiConfig)| {
        let mut config = YomiConfig::read(&json(&file, "yomi")).unwrap();
        edit(&mut config);
        let error = Reader::new(config, file.weights("yomi."), WORDS, Device::Cpu).err();
        format!("{:#}", error.unwrap())
    };
    assert!(layers(&|c| c.layers = 1000).contains("layers in the settings"));
    assert!(layers(&|c| c.slot_layers = 1000).contains("layers in the settings"));
    assert!(layers(&|c| c.accent_layers = 1000).contains("layers in the settings"));

    let voice = |edit: &dyn Fn(&mut Value)| {
        let mut json = json(&file, "tts");
        edit(&mut json);
        format!("{:#}", Config::read(&json).unwrap_err())
    };
    assert!(voice(&|j| j["input"]["symbols"][5] = "|".into()).contains("symbols"));
    assert!(voice(&|j| j["synth_hop"] = 100.into()).contains("hop"));
    assert!(voice(&|j| j["speakers"] = 2.into()).contains("speakers"));
    assert!(voice(&|j| j["model"] = "tiny-voca".into()).contains("tiny-voca"));
    let mut yomi = json(&file, "yomi");
    yomi["activation"] = "gelu".into();
    assert!(format!("{:#}", YomiConfig::read(&yomi).unwrap_err()).contains("gelu"));

    // missing and cut files are errors, wherever they are cut
    let all = published(&file);
    let open = |files| ChibiTts::from_source(&AssetSource::memory(files), Device::Cpu).err();
    assert!(open(all.clone()).is_none());
    for name in all.keys() {
        let mut files = all.clone();
        files.remove(name);
        assert!(open(files).is_some(), "without {name}");
        let size = all[name].len();
        for cut in [0, 5, size / 2, size - 1] {
            let mut files = all.clone();
            files.get_mut(name).unwrap().truncate(cut);
            // a shorter dictionary can be a whole one
            assert!(
                open(files).is_some() || name.ends_with(".tsv"),
                "{name} cut at {cut}"
            );
        }
    }
    let whole = gguf(&file, "chibi-tts", "tts", true);
    for cut in (0..whole.len()).step_by(whole.len() / 40) {
        let mut files = all.clone();
        files.insert("chibi-tts-int4.gguf".into(), whole[..cut].to_vec());
        assert!(open(files).is_some(), "GGUF cut at {cut}");
    }
    // an offset that is not aligned; it follows the name, the rank, one size and the type
    let name = b"duration.out.bias";
    let at = whole.windows(name.len()).position(|w| w == name).unwrap();
    let mut files = all.clone();
    let mut moved = whole;
    moved[at + name.len() + 4 + 8 + 4] += 1;
    files.insert("chibi-tts-int4.gguf".into(), moved);
    let error = format!("{:#}", open(files).unwrap());
    assert!(error.contains("duration.out.bias: "), "{error}");
    let float = Some(Precision::Int8);
    let error = ChibiTts::with_precision(&AssetSource::memory(all), float, Device::Cpu).err();
    assert!(format!("{:#}", error.unwrap()).contains("chibi-tts-int8.gguf"));
}

#[test]
fn options_and_tokens_are_checked() {
    let file = fixture();
    let mut network = network(&file);
    let case = file.case(0);
    let speed = |speed| Options {
        speed,
        ..Default::default()
    };
    assert!(network.run(&case.tokens, 0, &speed(0.1)).is_err());
    assert!(network.run(&case.tokens, 0, &speed(f32::NAN)).is_err());
    assert!(network.run(&case.tokens, 2, &speed(1.0)).is_err());
    let mut tokens = case.tokens.clone();
    tokens.ids[0] = 53;
    assert!(network.run(&tokens, 0, &speed(1.0)).is_err());
    // more frames than the model has
    let short = Config {
        max_frames: 5,
        ..config(&file)
    };
    let mut network = Network::new(short, file.weights("tts."), Device::Cpu).unwrap();
    assert!(network.run(&case.tokens, 0, &speed(1.0)).unwrap().is_none());
}
