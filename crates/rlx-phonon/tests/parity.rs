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

//! Against reference values made by `scripts/phonon_dump_reference.py`: whole tiny models here,
//! and the published checkpoint when `RLX_PHONON_DIR` (its folder) and `RLX_PHONON_REFERENCE`
//! (the script's `real` output) are set.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use rlx_core::AssetSource;
use rlx_phonon::config::Config;
use rlx_phonon::flow_lm::FlowLmModel;
use rlx_phonon::mimi::Decoder;
use rlx_phonon::normalize::normalize;
use rlx_phonon::voice::{self, Voice};
use rlx_phonon::weights::Weights;
use rlx_phonon::{Options, Phonon};
use rlx_runtime::Device;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

const FILES: [&str; 4] = [
    "config.json",
    "tokenizer.model",
    "default-voice.safetensors",
    "voices/ready.safetensors",
];

struct Fixture(HashMap<String, (Dtype, Vec<u8>)>);

impl Fixture {
    fn open(path: impl AsRef<Path>) -> Self {
        let bytes = std::fs::read(path).unwrap();
        let file = SafeTensors::deserialize(&bytes).unwrap();
        let tensors = file.tensors().into_iter();
        Self(
            tensors
                .map(|(k, v)| (k, (v.dtype(), v.data().to_vec())))
                .collect(),
        )
    }
    fn tiny(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        Self::open(dir.join(format!("{name}.safetensors")))
    }
    fn bytes(&self, name: &str) -> &[u8] {
        &self.0[name].1
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        let (dtype, raw) = &self.0[name];
        assert_eq!(*dtype, Dtype::F32);
        raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    fn tokens(&self) -> Vec<u32> {
        self.bytes("tokens")
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    fn json(&self, name: &str) -> Value {
        serde_json::from_slice(self.bytes(name)).unwrap()
    }
    /// The model's files, with the weights in `weights`.
    fn files(&self, weights: &str) -> AssetSource {
        let names = FILES.iter().chain([&weights]);
        let files = names.filter(|n| self.0.contains_key(**n));
        AssetSource::memory(
            files
                .map(|n| (n.to_string(), self.bytes(n).to_vec()))
                .collect(),
        )
    }
}

/// The largest difference, relative to the largest reference value.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    worst.fold(
        0f32,
        |m, v| if v.is_nan() { f32::INFINITY } else { m.max(v) },
    ) / peak
}

struct Run {
    latents: Vec<f32>,
    hidden: Vec<f32>,
    eos: Vec<f32>,
}

/// Latents from fixed noise, the prompt fed `rows` rows at a time.
fn generate(files: &AssetSource, weights: &str, fx: &Fixture, capacity: usize, rows: usize) -> Run {
    let cfg = Config::parse(&files.read_to_string("config.json").unwrap()).unwrap();
    let w = Weights::from_bytes(&files.read(weights).unwrap()).unwrap();
    let mut lm = FlowLmModel::with_capacity(&cfg, w, Device::Cpu, capacity).unwrap();
    let voice = files.read("default-voice.safetensors").unwrap();
    let d = cfg.flow_lm.d_model;
    let Voice::Latents(x) = voice::read(&voice, &cfg.voice_exts, d, cfg.voice_dim).unwrap() else {
        panic!("the default voice holds latents");
    };
    let mut prompt = lm.project_voice(&x, cfg.voice_dim).unwrap();
    prompt.extend(lm.embed(&fx.tokens()).unwrap());
    let mut cache = lm.new_cache();
    for part in prompt.chunks(rows * d) {
        lm.prefill(&mut cache, part).unwrap();
    }
    let mut prev = lm.bos.clone();
    let mut run = Run {
        latents: vec![],
        hidden: vec![],
        eos: vec![],
    };
    for noise in fx.f32("noise").chunks_exact(cfg.flow_lm.ldim) {
        let step = lm.step(&mut cache, &prev, noise).unwrap();
        run.latents.extend(&step.latent);
        run.hidden.extend(step.hidden);
        run.eos.push(step.eos);
        prev = step.latent;
    }
    run
}

/// Every output of the language model, fed its own latents, against a reference that recomputes
/// the whole sequence for each frame.
fn check_lm(files: &AssetSource, weights: &str, fx: &Fixture, kind: &str, tol: f32) {
    let run = generate(files, weights, fx, 256, usize::MAX / 1024);
    for (name, got) in [
        ("hidden", &run.hidden),
        ("eos", &run.eos),
        ("latents", &run.latents),
    ] {
        let e = error(got, &fx.f32(&format!("{kind}.{name}")));
        println!("{weights} {name}: {e:.1e}");
        assert!(e < tol, "{weights} {name}: {e:e}");
    }
}

#[test]
fn language_model_matches_transformers() {
    for (name, weights, kind) in [
        ("phonon", "model.safetensors", "float"),
        ("phonon", "model.q8.gguf", "q8"),
        ("drifting", "model.safetensors", "float"),
    ] {
        let fx = Fixture::tiny(name);
        check_lm(&fx.files(weights), weights, &fx, kind, 1e-5);
    }
}

#[test]
fn prompt_blocks_and_cache_size_do_not_matter() {
    let fx = Fixture::tiny("phonon");
    let files = fx.files("model.safetensors");
    let a = generate(&files, "model.safetensors", &fx, 256, 1000);
    for (capacity, rows) in [(256, 1), (300, 7), (128, 1000)] {
        let b = generate(&files, "model.safetensors", &fx, capacity, rows);
        let e = error(&b.hidden, &a.hidden).max(error(&b.latents, &a.latents));
        assert!(e < 1e-5, "capacity {capacity}, {rows} rows: {e:e}");
    }
}

/// Whole texts to audio against the authors' runtime: text rules, chunks, noise, end of speech,
/// codec and fade.
///
/// Each frame is made from the last, so rounding grows along a chunk; `exact` samples are held
/// to `tol` and the rest are only reported.
fn check_audio(tts: &mut Phonon, fx: &Fixture, voices: &[Option<&str>], exact: usize, tol: f32) {
    for (i, text) in fx.json("texts").as_array().unwrap().iter().enumerate() {
        let text = text.as_str().unwrap();
        let start = Instant::now();
        let mut first = None;
        let mut audio = vec![];
        let voice = voices.get(i).copied().flatten();
        tts.speak_streaming(text, voice, &mut |block| {
            first.get_or_insert(start.elapsed());
            audio.extend_from_slice(block);
            true
        })
        .unwrap();
        let took = start.elapsed().as_secs_f32();
        let want = fx.f32(&format!("audio.{i}"));
        assert_eq!(audio.len(), want.len(), "text {i}: length");
        let exact = exact.min(want.len());
        let e = error(&audio[..exact], &want[..exact]);
        println!(
            "text {i}: error {e:.1e} in {exact} samples, {:.1e} in {}, {took:.2} s, first block {:.0} ms",
            error(&audio, &want),
            audio.len(),
            first.unwrap().as_secs_f32() * 1e3
        );
        assert!(e < tol, "text {i}: {e:e}");
    }
}

#[test]
fn audio_matches_the_runtime() {
    for name in ["phonon", "grouped", "drifting", "pocket"] {
        println!("{name}");
        let fx = Fixture::tiny(name);
        let mut tts = Phonon::from_source(&fx.files("model.safetensors"), Device::Cpu).unwrap();
        assert_eq!(tts.voices(), ["default", "ready"]);
        check_audio(&mut tts, &fx, &[None, Some("ready")], usize::MAX, 2e-5);
    }
}

#[test]
fn codec_block_size_does_not_matter() {
    for name in ["phonon", "grouped"] {
        let fx = Fixture::tiny(name);
        let files = fx.files("model.safetensors");
        let cfg = Config::parse(&files.read_to_string("config.json").unwrap()).unwrap();
        let w = Weights::from_bytes(&files.read("model.safetensors").unwrap()).unwrap();
        let latents: Vec<f32> = (0..11 * 8).map(|i| (i as f32 * 1.7).sin()).collect();
        let decode = |frames: usize| {
            let mut mimi = Decoder::new(&cfg, &w, frames, Device::Cpu).unwrap();
            let once = |m: &mut Decoder| -> Vec<f32> {
                let blocks = latents.chunks(frames * 8);
                blocks.flat_map(|b| m.decode(b).unwrap()).collect()
            };
            let a = once(&mut mimi);
            mimi.reset();
            assert_eq!(a, once(&mut mimi), "a reset stream starts over");
            a
        };
        let whole = decode(11);
        for frames in [1, 2, 4] {
            let e = error(&decode(frames), &whole);
            assert!(e < 1e-5, "{name}, {frames} frames: {e:e}");
        }
    }
}

fn check_text(fx: &Fixture) {
    let cases = fx.json("cases");
    let cases = cases.as_array().unwrap();
    let mut wrong = 0;
    for case in cases {
        let (text, want) = (case[0].as_str().unwrap(), case[1].as_str().unwrap());
        let got = normalize(text);
        if got != want {
            wrong += 1;
            if wrong <= 20 {
                println!("{text:?}\n  want {want:?}\n  got  {got:?}");
            }
        }
    }
    println!("{} texts, {wrong} differ", cases.len());
    assert_eq!(wrong, 0);
}

#[test]
fn text_is_normalized_like_the_runtime() {
    check_text(&Fixture::tiny("text"));
    if let Some(path) = std::env::var_os("RLX_PHONON_TEXT") {
        check_text(&Fixture::open(path));
    }
}

/// Letters whose lower case has another length in UTF-8.
#[test]
fn letters_that_change_length_are_no_time() {
    for c in ['\u{1E9E}', '\u{212A}', '\u{212B}'] {
        normalize(&format!("open at STRA{c}:00am"));
    }
    assert_eq!(normalize("open at 9:00AM"), normalize("open at 9 AM"));
}

#[test]
fn stopping_and_options() {
    let fx = Fixture::tiny("phonon");
    let mut tts = Phonon::from_source(&fx.files("model.safetensors"), Device::Cpu).unwrap();
    let mut blocks = 0;
    tts.speak_streaming("Hello there.", None, &mut |_| {
        blocks += 1;
        blocks < 3
    })
    .unwrap();
    assert_eq!(blocks, 3);

    let base = Options::default();
    let a = tts.speak("Hello there.", None, &base).unwrap();
    // After a stopped and a finished call the state is clean.
    assert_eq!(a, tts.speak("Hello there.", None, &base).unwrap());
    let seed = Options {
        seed: 1,
        ..base.clone()
    };
    assert_ne!(a, tts.speak("Hello there.", None, &seed).unwrap());
    let nan = Options {
        temperature: f32::NAN,
        ..base
    };
    assert!(tts.speak("Hello there.", None, &nan).is_err());
    for text in ["", " \n", "😀"] {
        let e = tts.speak_streaming(text, None, &mut |_| true).unwrap_err();
        assert!(e.to_string().contains("empty"), "{text:?}: {e}");
    }
    let e = tts
        .speak_streaming("hi", Some("nobody"), &mut |_| true)
        .unwrap_err();
    assert!(e.to_string().contains("ready"), "{e}");
}

fn config_error(fx: &Fixture, change: impl Fn(&mut Value)) -> String {
    let mut cfg = fx.json("config.json");
    change(&mut cfg);
    format!("{:#}", Config::parse(&cfg.to_string()).unwrap_err())
}

#[test]
fn unsupported_configs_are_refused() {
    let fx = Fixture::tiny("phonon");
    for (change, says) in [
        (
            (|c: &mut Value| c["flow_lm"]["flow_type"] = "euler".into()) as fn(&mut Value),
            "flow_type",
        ),
        (|c| c["flow_lm"]["gelu"] = "relu".into(), "gelu"),
        (|c| c["flow_lm"]["num_kv_heads"] = 3.into(), "heads"),
        (|c| c["flow_lm"]["d_model"] = Value::Null, "d_model"),
        (|c| c["prefix_sinks"] = 4.into(), "prefix_sinks"),
        (|c| c["audio_delay"] = 2.into(), "audio_delay"),
        (|c| c["conditioners"][0]["name"] = "mood".into(), "mood"),
        (|c| c["fuser"]["sum"] = Value::Array(vec![]), "fuser.sum"),
        (|c| c["mimi"]["frame_rate"] = 12.0.into(), "frames/s"),
        (|c| c["mimi"]["channels"] = 2.into(), "mono"),
    ] {
        let e = config_error(&fx, change);
        assert!(e.contains(says), "{says}: {e}");
    }
}

#[test]
fn every_tensor_is_accounted_for() {
    let fx = Fixture::tiny("phonon");
    let bytes = fx.bytes("model.safetensors");
    let file = SafeTensors::deserialize(bytes).unwrap();
    let load = |edit: &dyn Fn(&mut Vec<(String, safetensors::tensor::TensorView)>)| {
        let mut tensors = file.tensors();
        edit(&mut tensors);
        let weights = safetensors::serialize(tensors, None).unwrap();
        let mut files: HashMap<String, Vec<u8>> = FILES
            .iter()
            .map(|n| (n.to_string(), fx.bytes(n).to_vec()))
            .collect();
        files.insert("model.safetensors".into(), weights);
        Phonon::from_source(&AssetSource::memory(files), Device::Cpu)
            .map_err(|e| format!("{e:#}"))
            .map(|_| ())
    };
    assert_eq!(load(&|_| {}), Ok(()));
    let missing = load(&|t| t.retain(|(k, _)| k != "flow_lm.out_norm.bias")).unwrap_err();
    assert!(missing.contains("flow_lm.out_norm.bias"), "{missing}");
    let extra = load(&|t| {
        let copy = t[0].1.clone();
        t.push(("flow_lm.new_thing".into(), copy));
    })
    .unwrap_err();
    assert!(extra.contains("flow_lm.new_thing"), "{extra}");
    let shape = load(&|t| {
        let other = t
            .iter()
            .find(|(k, _)| k == "flow_lm.bos_emb")
            .unwrap()
            .1
            .clone();
        let at = t
            .iter()
            .position(|(k, _)| k == "flow_lm.out_norm.bias")
            .unwrap();
        t[at].1 = other;
    })
    .unwrap_err();
    assert!(shape.contains("the config asks for"), "{shape}");

    // What is left unread has a reason.
    let w = Weights::from_bytes(bytes).unwrap();
    let cfg = Config::parse(std::str::from_utf8(fx.bytes("config.json")).unwrap()).unwrap();
    Decoder::new(&cfg, &w, 1, Device::Cpu).unwrap();
    let lm = FlowLmModel::with_capacity(&cfg, w, Device::Cpu, 64).unwrap();
    let unused = lm.weights().unused();
    // Eight of the loss weighting; one each of the text, speaker count and duration conditions.
    assert_eq!(unused.len(), 11);
    assert!(
        unused
            .iter()
            .all(|(k, _)| k.contains(".w_s_t.") || k.ends_with("learnt_padding")),
        "{unused:?}"
    );
}

#[test]
fn voices_of_another_model_are_refused() {
    let fx = Fixture::tiny("phonon");
    let bytes = fx.bytes("voices/ready.safetensors");
    assert!(voice::read(bytes, &["cafe@1".into()], 32, 16).is_ok());
    assert!(voice::read(bytes, &[], 32, 16).is_ok());
    let e = voice::read(bytes, &["beef@2".into()], 32, 16).unwrap_err();
    assert!(e.to_string().contains("another model"), "{e}");
    let e = voice::read(bytes, &[], 64, 16).unwrap_err();
    assert!(e.to_string().contains("width of 64"), "{e}");
}

#[test]
fn published_checkpoint() {
    let (Some(dir), Some(reference)) = (
        std::env::var_os("RLX_PHONON_DIR"),
        std::env::var_os("RLX_PHONON_REFERENCE"),
    ) else {
        println!("skipped: set RLX_PHONON_DIR and RLX_PHONON_REFERENCE");
        return;
    };
    let files = AssetSource::from_path(Path::new(&dir));
    let fx = Fixture::open(reference);
    check_text(&fx);
    for (weights, kind, tol) in [
        ("model.safetensors", "float", 1e-5),
        ("model.q8.gguf", "q8", 2e-5),
        ("model.q4k.gguf", "q4k", 1e-4),
    ] {
        check_lm(&files, weights, &fx, kind, tol);
    }
    let weights = "model.safetensors";
    let mut tts = Phonon::from_source_with(&files, weights, Device::Cpu).unwrap();
    // The first four seconds.
    check_audio(&mut tts, &fx, &[], 96_000, 1e-2);
}
