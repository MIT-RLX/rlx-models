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

//! Against the reference, on tiny random models that ship with the tests.

mod common;

use common::{FIXTURES, Reference, close};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_zonos3::codec::Decoder;
use rlx_zonos3::config::Config;
use rlx_zonos3::lm::{Cache, Lm};
use rlx_zonos3::voice::Speaker;
use rlx_zonos3::weights::Weights;
use rlx_zonos3::{Level, Options, SpeakerMode, Zonos3, dsp};
use serde_json::Value;

/// Both sides compute in f32; ten layers of rounding are 1.4e-5 at worst.
const TOLERANCE: f32 = 3e-5;

fn references() -> impl Iterator<Item = (&'static str, Reference<'static>, Config)> {
    FIXTURES.into_iter().map(|(name, bytes)| {
        let r = Reference::new(bytes);
        let config = Config::parse(&r.meta["config"]).expect("a config");
        (name, r, config)
    })
}

/// The rows of a prompt, embedded as the reference does: a speaker and the conditions stand in
/// for the first rows.
fn embedded(lm: &Lm, cfg: &Config, r: &Reference, key: &str) -> Vec<f32> {
    let (d, n) = (cfg.lm.dim, cfg.lm.n_codebooks);
    let mut rows = lm.embed(&r.ints(&format!("lm.{key}.rows"))).expect("rows");
    let last = cfg.lm.conditions[1].buckets;
    let (lead, buckets) = match key {
        "codes" => (r.shape("ref.codes")[0] + n - 1, [1, last, 2]),
        "embedding" => (1, [1, last, 2]),
        _ => (0, [0, 1, 2].map(|i| cfg.lm.conditions[i].buckets)),
    };
    if key == "embedding" {
        rows[..d].copy_from_slice(&lm.speaker(&r.f32("ref.embedding")).expect("a speaker"));
    }
    for (i, bucket) in buckets.into_iter().enumerate() {
        let at = (lead + i) * d;
        rows[at..at + d].copy_from_slice(&lm.condition(i, bucket).expect("a condition"));
    }
    rows
}

#[test]
fn language_model_is_the_references_cached_and_whole() {
    for (name, r, cfg) in references() {
        let files = r.package();
        let w = Weights::safetensors(&files["model.safetensors"], &cfg.cuts()).expect("weights");
        let mut lm = Lm::new(&cfg.lm, &w, Device::Cpu).expect("a model");
        let d = cfg.lm.dim;
        for key in ["codes", "embedding", "plain"] {
            let rows = embedded(&lm, &cfg, &r, key);
            let want = r.f32(&format!("lm.{key}.logits"));
            let vocab = want.len() / (rows.len() / d);
            let mut cache = lm.new_cache();
            let mut got = Vec::new();
            for row in rows.chunks_exact(d) {
                let hidden = lm.feed(&mut cache, row).expect("a step");
                got.extend(lm.logits(&hidden).expect("logits"));
            }
            close(&format!("{name} {key} row by row"), &got, &want, TOLERANCE);

            // All rows but a few at once, in padded chunks, then the rest from what they left.
            let cut = rows.len() / d - 3;
            let mut cache: Cache = lm.new_cache();
            let hidden = lm.feed(&mut cache, &rows[..cut * d]).expect("a prompt");
            let mut got = lm.logits(&hidden).expect("logits");
            for row in rows[cut * d..].chunks_exact(d) {
                let hidden = lm.feed(&mut cache, row).expect("a step");
                got.extend(lm.logits(&hidden).expect("logits"));
            }
            let want = &want[(cut - 1) * vocab..];
            close(&format!("{name} {key} in chunks"), &got, want, TOLERANCE);
        }
    }
}

#[test]
fn codec_is_the_references_whole_and_streamed() {
    for (name, r, cfg) in references() {
        let files = r.package();
        let w = Weights::safetensors(&files["model.safetensors"], &cfg.cuts()).expect("weights");
        let (codes, want) = (r.ints("codec.codes"), r.f32("codec.audio"));
        let n = cfg.lm.n_codebooks;
        for frames in [1, 4, 30] {
            let mut decoder = Decoder::new(&cfg.codec, &w, frames, Device::Cpu).expect("a codec");
            for sizes in [&[23][..], &[1, 2, 4, 8, 8], &[5, 1, 17]] {
                decoder.reset();
                let (mut got, mut at) = (Vec::new(), 0);
                for size in sizes {
                    got.extend(
                        decoder
                            .push(&codes[at * n..(at + size) * n])
                            .expect("audio"),
                    );
                    at += size;
                    // Nothing that is due is held back for long.
                    let head = cfg.codec.n_ffts.iter().max().expect("a branch") / 2;
                    let late = head + cfg.codec.fir_kernel + 2 * cfg.codec.resample_orig + 40;
                    assert!(got.len() + late >= at * cfg.codec.hop, "{} {at}", got.len());
                }
                got.extend(decoder.finish());
                let what = format!("{name} codec, {frames} frames a run, {sizes:?}");
                close(&what, &got, &want, TOLERANCE);
            }
        }
        let mut loud = r.f32("stage.in");
        dsp::output_stage(&mut loud, 1.0, cfg.generation.output_limit_dbfs);
        // The reference's has a fade over the last millisecond.
        let kept = loud.len() - 44;
        close(
            &format!("{name} output stage"),
            &loud[..kept],
            &r.f32("stage.out")[..kept],
            1e-6,
        );
    }
}

#[test]
fn speaker_encoder_is_the_references() {
    let r = Reference::new(FIXTURES[0].1);
    let tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
    let mono = r.f32("speaker.mono.wav");
    let rate = |key: &str| r.meta[key].parse().expect("a rate");
    let got = tts.embed_speaker(&[&mono], rate("speaker.mono.rate"));
    close(
        "mono",
        &got.expect("mono"),
        &r.f32("speaker.mono.embedding"),
        1e-4,
    );
    let stereo = r.f32("speaker.stereo.wav");
    let (left, right) = stereo.split_at(stereo.len() / 2);
    let got = tts.embed_speaker(&[left, right], rate("speaker.stereo.rate"));
    close(
        "stereo",
        &got.expect("stereo"),
        &r.f32("speaker.stereo.embedding"),
        1e-4,
    );

    assert!(tts.embed_speaker(&[], 16_000).is_err());
    assert!(tts.embed_speaker(&[&mono[..100]], 16_000).is_err());
    assert!(tts.embed_speaker(&[&mono], 0).is_err());
    assert!(tts.embed_speaker(&[left, &right[1..]], 16_000).is_err());
    assert!(tts.embed_speaker(&[&[f32::NAN; 4000]], 16_000).is_err());
}

fn options(tts: &Zonos3, take: &Value) -> Options {
    let mut o = tts.options();
    let over = &take["sampling"];
    let real = |key: &str, x: &mut f32| {
        if let Some(v) = over[key].as_f64() {
            *x = v as f32;
        }
    };
    let whole = |key: &str, x: &mut usize| {
        if let Some(v) = over[key].as_u64() {
            *x = v as usize;
        }
    };
    let s = &mut o.sampling;
    real("temperature", &mut s.temperature);
    real("top_p", &mut s.top_p);
    real("min_p", &mut s.min_p);
    real("repetition_penalty", &mut s.repetition_penalty);
    whole("topk", &mut s.topk);
    whole("repetition_window", &mut s.repetition_window);
    whole("repetition_codebooks", &mut s.repetition_codebooks);
    o.cfg_scale = take["cfg"].as_f64().expect("a scale") as f32;
    o.seed = take["seed"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .expect("a seed");
    // The reference counts rows; the last codebook of a frame comes some rows after the first.
    o.max_frames = Some(60 - (tts.config().lm.n_codebooks - 1));
    if take["prompt"] == "plain" {
        o.silence_frames = 0;
    } else {
        o.conditions = vec![
            ("loudness".into(), Level::Bucket(1)),
            // Between the edges 12 and 20.
            ("speaking_rate".into(), Level::Value(12.0)),
        ];
    }
    o
}

#[test]
fn takes_are_the_references_for_the_same_seeds() {
    for (name, r, cfg) in references() {
        let mut tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
        let count: usize = r.meta["takes"].parse().expect("a count");
        for t in 0..count {
            let take = r.json(&format!("take{t}"));
            let mut o = options(&tts, &take);
            let mut blocks: Vec<Vec<f32>> = Vec::new();
            let mut keep = |b: &[f32]| {
                blocks.push(b.to_vec());
                true
            };
            match take["prompt"].as_str().expect("a prompt") {
                "plain" => tts.speak_as("Take.", &Speaker::Nobody, &o, &mut keep),
                "embedding" => {
                    o.mode = Some(SpeakerMode::Embedding);
                    tts.speak_streaming_with("Take.", None, &o, &mut keep)
                }
                _ => tts.speak_streaming_with("Take.", Some("ref"), &o, &mut keep),
            }
            .expect("a take");
            let want = r.ints(&format!("take{t}.codes"));
            assert_eq!(tts.last_codes(), want, "{name} take {t}");

            // The stream is a decode of the whole without the silence before it.
            let files = r.package();
            let w = Weights::safetensors(&files["model.safetensors"], &cfg.cuts()).expect("w");
            let mut decoder = Decoder::new(&cfg.codec, &w, 30, Device::Cpu).expect("a codec");
            let mut whole = decoder.push(&want).expect("audio");
            whole.extend(decoder.finish());
            dsp::output_stage(&mut whole, o.headroom_db, cfg.generation.output_limit_dbfs);
            let silence = o.silence_frames.min(whole.len() / cfg.codec.hop);
            let audio = blocks.concat();
            assert_eq!(audio.is_empty(), want.is_empty());
            if !audio.is_empty() {
                // The first block is out as soon as there is a frame of speech.
                let frames = want.len() / cfg.lm.n_codebooks;
                assert!(
                    blocks.len() > 1 || frames < silence + 4,
                    "{name} take {t}, one block"
                );
                let whole = &whole[silence * cfg.codec.hop..];
                close(&format!("{name} take {t}"), &audio, whole, TOLERANCE);
            }
        }
    }
}

#[test]
fn a_request_leaves_no_trace_in_the_next() {
    let r = Reference::new(FIXTURES[0].1);
    let mut tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
    let mut o = tts.options();
    o.max_frames = Some(20);
    let want = tts.speak("Hello.", None, &o).expect("speech");
    assert!(!want.is_empty());

    let mut calls = 0;
    let mut stop = |_: &[f32]| {
        calls += 1;
        false
    };
    tts.speak_streaming_with("Another text.", None, &o, &mut stop)
        .expect("a stopped request is no error");
    assert_eq!(calls, 1);
    assert_eq!(tts.speak("Hello.", None, &o).expect("speech"), want);

    let bad = |change: &dyn Fn(&mut Options)| {
        let mut o = o.clone();
        change(&mut o);
        o
    };
    let long = "a".repeat(3000);
    for (text, o) in [
        ("", o.clone()),
        (" \n\t ", o.clone()),
        ("\u{e000}x\u{e001}", o.clone()),
        (&long, o.clone()),
        ("x", bad(&|o| o.language = "tlh".into())),
        ("x", bad(&|o| o.sampling.temperature = f32::NAN)),
        ("x", bad(&|o| o.sampling.top_p = -1.0)),
        ("x", bad(&|o| o.cfg_scale = f32::INFINITY)),
        ("x", bad(&|o| o.silence_frames = 31)),
        ("x", bad(&|o| o.max_frames = Some(0))),
        (
            "x",
            bad(&|o| o.conditions = vec![("pitch".into(), Level::Bucket(0))]),
        ),
        (
            "x",
            bad(&|o| o.conditions = vec![("fmax".into(), Level::Bucket(99))]),
        ),
    ] {
        let e = tts.speak(text, None, &o).expect_err("a bad request");
        assert!(!e.to_string().is_empty());
        assert_eq!(
            tts.speak("Hello.", None, &bad(&|_| ())).expect("speech"),
            want
        );
    }
    assert!(tts.speak("x", Some("nobody"), &o).is_err());
    let speakers = [
        Speaker::Codes(vec![]),
        Speaker::Codes(vec![1, 2]),
        Speaker::Codes(vec![1, 2, 20]),
        Speaker::Embedding(vec![0.0; 3]),
        Speaker::Embedding(vec![f32::NAN; 12]),
    ];
    for speaker in speakers {
        assert!(tts.speak_as("x", &speaker, &o, &mut |_| true).is_err());
    }
    for text in [
        "\u{202e}\u{1f9d1}\u{200d}\u{1f680}\u{0301}",
        "\0",
        "<|bos|>",
        "x\u{ffff}",
    ] {
        tts.speak(text, None, &o)
            .expect("odd text is read as it is");
    }
    assert_eq!(tts.speak("Hello.", None, &o).expect("speech"), want);
}

#[test]
fn context_and_seeds_matter() {
    let r = Reference::new(FIXTURES[1].1);
    let mut tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
    let mut o = tts.options();
    o.max_frames = Some(12);
    // Some takes of a random model end before they begin.
    let mut plain = Vec::new();
    while plain.is_empty() {
        o.seed += 1;
        plain = tts.speak("Hi.", None, &o).expect("speech");
    }
    let mut warm = o.clone();
    warm.decode_context = true;
    let audio = tts.speak("Hi.", None, &warm).expect("speech");
    assert_eq!(audio.len(), plain.len());
    assert_ne!(audio, plain, "the context has no effect");
    let mut other = o.clone();
    other.seed += 1;
    assert_ne!(tts.speak("Hi.", None, &other).expect("speech"), plain);
}

#[test]
fn a_limit_is_the_length_of_the_speech() {
    for (name, r, cfg) in references() {
        let mut tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
        for (frames, silence) in [(1, 3), (2, 3), (7, 3), (1, 0), (7, 0)] {
            let mut o = tts.options();
            o.max_frames = Some(frames);
            o.silence_frames = silence;
            // Some takes of a random model end before the limit, none after it.
            let lengths: Vec<usize> = (0..20)
                .map(|seed| {
                    o.seed = seed;
                    tts.speak("Hi.", None, &o).expect("speech").len()
                })
                .collect();
            assert_eq!(
                lengths.iter().max(),
                Some(&(frames * cfg.codec.hop)),
                "{name}: {frames} frames after {silence}"
            );
        }
        let mut o = tts.options();
        o.max_frames = Some(usize::MAX);
        tts.speak("Hi.", None, &o).expect("no limit to speak of");
    }
}

/// A text the model has no rows left for must not look like one that was read.
#[test]
fn speech_that_does_not_fit_is_an_error() {
    let r = Reference::new(FIXTURES[1].1);
    let mut tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
    let mut o = tts.options();
    o.normalize = false;
    let conditions = tts.config().lm.conditions.len();
    // The conditions, the text with a token at each end, and the silence.
    let around = conditions + 2 + o.silence_frames;
    let whole = tts.config().lm.max_seqlen;
    let mut say = |left: usize, o: &Options| {
        let text = "a".repeat(whole - around - left);
        let mut samples = 0;
        let said = tts.speak_as(&text, &Speaker::Nobody, o, &mut |block| {
            samples += block.len();
            true
        });
        (said.map_err(|e| e.to_string()), samples)
    };

    let (said, samples) = say(0, &o);
    assert!(said.expect_err("no rows").contains("rows"));
    assert_eq!(samples, 0);

    let mut cut = 0;
    for seed in 0..12 {
        o.seed = seed;
        o.max_frames = None;
        let (said, samples) = say(6, &o);
        if let Err(e) = said {
            assert!(e.contains("rows"), "{e}");
            // What there is was handed out.
            cut += usize::from(samples > 0);
        }
        // A limit that was asked for is no error.
        o.max_frames = Some(2);
        say(6, &o).0.expect("a short take");
    }
    assert!(cut > 0, "every take ended by itself");
}

#[test]
fn the_context_is_the_part_of_the_recording_that_was_read() {
    let r = Reference::new(FIXTURES[1].1);
    let mut tts = Zonos3::from_source(&r.source(), Device::Cpu).expect("a model");
    let (n, most) = (
        tts.config().lm.n_codebooks,
        tts.config().lm.reference_max_frames,
    );
    let mut o = tts.options();
    o.decode_context = true;
    o.max_frames = Some(5);
    let codes: Vec<i32> = (0..(most + 40) * n).map(|i| (i * i % 19) as i32).collect();
    let mut say = |codes: &[i32]| {
        let mut audio = Vec::new();
        let speaker = Speaker::Codes(codes.to_vec());
        tts.speak_as("Hi.", &speaker, &o, &mut |block| {
            audio.extend_from_slice(block);
            true
        })
        .expect("speech");
        audio
    };
    let cut = say(&codes[..most * n]);
    assert!(!cut.is_empty());
    assert_eq!(say(&codes), cut);
}

#[test]
fn damaged_files_are_errors() {
    let r = Reference::new(FIXTURES[1].1);
    let good = r.package();
    let load = |files: std::collections::HashMap<String, Vec<u8>>| {
        Zonos3::from_source(&AssetSource::memory(files), Device::Cpu).map(|_| ())
    };
    load(good.clone()).expect("the files are good");
    for name in [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "voices.safetensors",
    ] {
        let whole = &good[name];
        for len in [0, 1, whole.len() / 2, whole.len() - 1] {
            let mut files = good.clone();
            files.insert(name.to_string(), whole[..len].to_vec());
            assert!(load(files).is_err(), "{name} cut to {len}");
        }
    }
    let mut files = good.clone();
    files.remove("model.safetensors");
    assert!(load(files).is_err());

    // A tensor too few, one too many and one of another shape.
    let edited = |edit: &dyn Fn(&mut Vec<(String, safetensors::tensor::TensorView)>)| {
        let mut tensors = r.model();
        edit(&mut tensors);
        let mut files = good.clone();
        let bytes = safetensors::serialize(tensors, None).expect("weights");
        files.insert("model.safetensors".into(), bytes);
        load(files)
            .expect_err("wrong tensors")
            .chain()
            .map(|e| e.to_string() + " ")
            .collect::<String>()
    };
    let drop = |name: &'static str| edited(&move |t| t.retain(|(n, _)| n != name));
    for name in [
        "lm.out_norm.weight",
        "codec.head.mixer.weight",
        "lm.layers.0.attention.A_log",
    ] {
        assert!(drop(name).contains("has no"), "{name}");
    }
    let odd = edited(&|t| {
        let one = t[0].1.clone();
        t.push(("lm.surprise".into(), one));
    });
    assert!(odd.contains("lm.surprise"), "{odd}");
    let swapped = edited(&|t| {
        let i = t
            .iter()
            .position(|(n, _)| n == "lm.out_norm.weight")
            .expect("a norm");
        let j = t
            .iter()
            .position(|(n, _)| n == "lm.speaker_projection.weight")
            .expect("a matrix");
        t[i].1 = t[j].1.clone();
    });
    assert!(swapped.contains("the config asks for"), "{swapped}");

    // A config that asks for what is not there.
    for (from, to) in [
        ("\"n_layers\": 2", "\"n_layers\": 3"),
        ("\"n_heads\": 2", "\"n_heads\": 3"),
        ("\"zonos3_mini\"", "\"zonos2\""),
        ("\"head_hop\": 8", "\"head_hop\": 9"),
        ("\"dim\": 16", "\"dim\": 0"),
        ("\"dim\": 16", "\"dim\": 99999999999"),
    ] {
        let config = String::from_utf8(good["config.json"].clone()).expect("UTF-8");
        assert!(config.contains(from), "{from}");
        let mut files = good.clone();
        files.insert(
            "config.json".into(),
            config.replacen(from, to, 1).into_bytes(),
        );
        assert!(load(files).is_err(), "{to}");
    }
}
