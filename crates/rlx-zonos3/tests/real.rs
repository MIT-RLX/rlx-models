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

//! The published weights against the reference's output for them.
//!
//! ```sh
//! python scripts/zonos3_dump_reference.py real ZONOS3-Mini-hf real.safetensors --wav clip.wav
//! python scripts/zonos3_dump_reference.py text ZONOS3-Mini-hf texts.json texts.txt
//! RLX_ZONOS3_DIR=ZONOS3-Mini-hf RLX_ZONOS3_REFERENCE=real.safetensors \
//!     RLX_ZONOS3_TEXTS=texts.json cargo test --release -p rlx-zonos3 --test real -- --nocapture
//! ```
//!
//! `RLX_ZONOS3_GGUF=folder,folder` compares the tensors of GGUF pairs with the package's.

mod common;

use common::{Reference, close, error};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_zonos3::checkpoint::Checkpoint;
use rlx_zonos3::codec::Decoder;
use rlx_zonos3::config::Config;
use rlx_zonos3::lm::Lm;
use rlx_zonos3::tokenizer::Tokenizer;
use rlx_zonos3::weights::Weights;
use rlx_zonos3::{Level, SpeakerMode, Zonos3, dsp, speaker};

fn var(name: &str) -> Option<String> {
    let value = std::env::var(name).ok();
    if value.is_none() {
        println!("{name} is not set: this test compared nothing");
    }
    value
}

#[test]
fn tokens_are_the_references() {
    let (Some(dir), Some(texts)) = (var("RLX_ZONOS3_DIR"), var("RLX_ZONOS3_TEXTS")) else {
        return;
    };
    let file = std::fs::read_to_string(format!("{dir}/tokenizer.json")).expect("a tokenizer");
    let mut tokenizers = vec![Tokenizer::from_json(&file, 0, None).expect("a tokenizer")];
    if let Some(folders) = var("RLX_ZONOS3_GGUF") {
        for folder in folders.split(',') {
            let files = AssetSource::from_path(folder);
            let gguf = Checkpoint::open(&files, None).expect("the GGUF pair");
            tokenizers.push(gguf.tokenizer);
        }
    }
    let texts = std::fs::read_to_string(texts).expect("the texts");
    let texts: Vec<serde_json::Value> = serde_json::from_str(&texts).expect("a list");
    let mut tokens = 0;
    for v in &texts {
        let text = v["text"].as_str().expect("a text");
        let want = v["ids"].as_array().expect("ids").iter();
        let want: Vec<u64> = want.filter_map(serde_json::Value::as_u64).collect();
        for tokenizer in &tokenizers {
            let got = tokenizer.encode(text).into_iter().map(u64::from);
            assert_eq!(got.collect::<Vec<_>>(), want, "{text:?}");
        }
        tokens += want.len();
    }
    println!(
        "{} tokenizers, {} texts, {tokens} tokens",
        tokenizers.len(),
        texts.len()
    );
}

#[test]
fn package_gives_the_references_logits_codes_and_audio() {
    let (Some(dir), Some(path)) = (var("RLX_ZONOS3_DIR"), var("RLX_ZONOS3_REFERENCE")) else {
        return;
    };
    let bytes = std::fs::read(path).expect("the reference");
    let r = Reference::new(&bytes);
    let cases: Vec<String> = serde_json::from_str(&r.meta["cases"]).expect("the cases");
    let files = AssetSource::from_path(&dir);
    logits(&files, &r, &cases);

    let mut tts = Zonos3::from_source_with(&files, "model.safetensors", Device::Cpu);
    let tts = tts.as_mut().expect("a model");
    for name in &cases {
        let case = r.json(name);
        let text = |key: &str| case[key].as_str().expect("a string");
        let mut o = tts.options();
        o.normalize = false;
        o.seed = case["seed"].as_u64().expect("a seed");
        o.cfg_scale = case["cfg"].as_f64().expect("a scale") as f32;
        o.mode = Some(match text("mode") {
            "reference" => SpeakerMode::Reference,
            _ => SpeakerMode::Embedding,
        });
        let names: Vec<String> = (tts.config().lm.conditions.iter())
            .map(|c| c.name.clone())
            .collect();
        let buckets = case["conditions"].as_array().expect("buckets").iter();
        o.conditions = (names.into_iter())
            .zip(buckets.map(|b| Level::Bucket(b.as_u64().expect("a bucket") as usize)))
            .collect();
        let audio = tts.speak(text("text"), Some(text("voice")), &o);
        let audio = audio.expect("speech");
        let want = r.ints(&format!("{name}.codes"));
        assert_eq!(tts.last_codes(), want, "{name}");
        let whole = r.f32(&format!("{name}.waveform"));
        let skipped = o.silence_frames * tts.config().codec.hop;
        close(
            &format!("{name}: {} codes, audio", want.len()),
            &audio,
            &whole[skipped..],
            1e-3,
        );
        // The output stage alone.
        let mut raw = r.f32(&format!("{name}.audio"));
        dsp::output_stage(
            &mut raw,
            o.headroom_db,
            tts.config().generation.output_limit_dbfs,
        );
        close(&format!("{name}: output stage"), &raw, &whole, 1e-5);
    }

    if let Some(rate) = r.meta.get("speaker.rate") {
        let (clip, want) = (r.f32("speaker.wav"), r.f32("speaker.embedding"));
        let got = tts.embed_speaker(&[&clip], rate.parse().expect("a rate"));
        close(
            "speaker embedding",
            &got.expect("an embedding"),
            &want,
            1e-3,
        );
    }
}

fn logits(files: &AssetSource, r: &Reference, cases: &[String]) {
    let config = files.read_to_string("config.json").expect("a config");
    let cfg = Config::parse(&config).expect("a config");
    let bytes = files.read("model.safetensors").expect("weights");
    let mut w = Weights::safetensors(&bytes, &cfg.cuts()).expect("weights");
    w.name_last_query(2 * cfg.lm.n_layers).expect("a query");
    let mut lm = Lm::new(&cfg.lm, &w, Device::Cpu).expect("a language model");
    let voices = files.read("voices.safetensors").expect("voices");
    let voices = Reference::new(&voices);
    let (d, width) = (cfg.lm.dim, cfg.lm.n_codebooks + 1);
    for name in cases {
        let case = r.json(name);
        let voice = case["voice"].as_str().expect("a voice");
        let ids = [
            r.ints(&format!("{name}.prompt")),
            r.ints(&format!("{name}.rows")),
        ];
        let prompt = ids[0].len() / width;
        let mut rows = lm.embed(&ids.concat()).expect("rows");
        let lead = match case["mode"].as_str() {
            Some("reference") => {
                voices.shape(&format!("{voice}.codes"))[0].min(cfg.lm.reference_max_frames) + width
                    - 2
            }
            _ => {
                let e = voices.f32(&format!("{voice}.embedding"));
                rows[..d].copy_from_slice(&lm.speaker(&e).expect("a speaker"));
                1
            }
        };
        for (i, bucket) in case["conditions"]
            .as_array()
            .expect("buckets")
            .iter()
            .enumerate()
        {
            let bucket = bucket.as_u64().expect("a bucket") as usize;
            let row = lm.condition(i, bucket).expect("a condition");
            rows[(lead + i) * d..(lead + i + 1) * d].copy_from_slice(&row);
        }
        let kept = r.ints(&format!("{name}.kept"));
        let want = r.f32(&format!("{name}.logits"));
        let mut cache = lm.new_cache();
        let (mut got, mut fed) = (Vec::new(), 0);
        // Whole chunks where nothing in between is compared.
        for &k in &kept {
            let hidden = lm.feed(&mut cache, &rows[fed * d..(k as usize + 1) * d]);
            got.extend(lm.logits(&hidden.expect("a step")).expect("logits"));
            fed = k as usize + 1;
        }
        let (n, vocab) = (kept.len(), want.len() / kept.len());
        let same = (0..got.len() / cfg.lm.audio_vocab())
            .filter(|i| {
                let at = i * cfg.lm.audio_vocab()..(i + 1) * cfg.lm.audio_vocab();
                best(&got[at.clone()]) == best(&want[at])
            })
            .count();
        println!(
            "{name}: {prompt} prompt rows, {n} rows compared, error {:.1e}, {same} of {} same best",
            error(&got, &want),
            n * vocab / cfg.lm.audio_vocab(),
        );
        assert!(error(&got, &want) < 2e-2);
    }
}

#[test]
fn gguf_files_hold_the_packages_weights() {
    let (Some(dir), Some(folders)) = (var("RLX_ZONOS3_DIR"), var("RLX_ZONOS3_GGUF")) else {
        return;
    };
    let files = AssetSource::from_path(&dir);
    let package = Checkpoint::open(&files, Some("model.safetensors")).expect("the package");
    let last = 2 * package.config.lm.n_layers;
    let mut want = package.weights().expect("weights");
    want.name_last_query(last).expect("a query");
    for folder in folders.split(',') {
        let files = AssetSource::from_path(folder);
        let gguf = Checkpoint::open(&files, None).expect("the GGUF pair");
        assert_eq!(gguf.config.lm.n_layers, package.config.lm.n_layers);
        let mut got = gguf.weights().expect("weights");
        got.name_last_query(last).expect("a query");
        let (mut compared, mut worst) = (0, (0.0, String::new()));
        for key in got.names().filter(|k| want.has(k)) {
            let shape = want.shape(key).expect("a shape");
            let a = got.f32(key, shape).expect("a tensor");
            let b = want.f32(key, shape).expect("a tensor");
            // Root mean square, for blocks round every value.
            let square = |x: f32| f64::from(x) * f64::from(x);
            let far: f64 = a.iter().zip(&b).map(|(a, b)| square(a - b)).sum();
            let size: f64 = b.iter().map(|b| square(*b)).sum();
            let e = (far / size.max(1e-30)).sqrt();
            compared += 1;
            if e > worst.0 {
                worst = (
                    e,
                    format!("{key} {:?}", got.get(key, shape).expect("a tensor").kind),
                );
            }
        }
        let alone = |a: &Weights, b: &Weights| -> Vec<String> {
            let ours = a.names().filter(|k| !b.has(k) && !k.starts_with("spk."));
            ours.map(str::to_string).collect()
        };
        println!(
            "{folder}: {compared} tensors, largest error {:.1e} in {}, only there {:?}, only in the package {:?}",
            worst.0,
            worst.1,
            alone(&got, &want),
            alone(&want, &got),
        );
        assert!(worst.0 < 0.15 && compared > 200);
    }
}

/// The GGUF pairs' codec and speaker encoder, on the reference's codes and clip.
#[test]
fn gguf_pairs_give_the_references_audio_and_embedding() {
    let (Some(folders), Some(path)) = (var("RLX_ZONOS3_GGUF"), var("RLX_ZONOS3_REFERENCE")) else {
        return;
    };
    let bytes = std::fs::read(path).expect("the reference");
    let r = Reference::new(&bytes);
    let mut embeddings = 0;
    for folder in folders.split(',') {
        let files = AssetSource::from_path(folder);
        let pair = Checkpoint::open(&files, None).expect("the GGUF pair");
        let (cfg, w) = (&pair.config, pair.weights().expect("weights"));
        let mut decoder = Decoder::new(&cfg.codec, &w, 4, Device::Cpu).expect("a codec");
        let mut audio = decoder.push(&r.ints("hello.codes")).expect("audio");
        audio.extend(decoder.finish());
        close(
            &format!("{folder}: audio"),
            &audio,
            &r.f32("hello.audio"),
            1e-2,
        );
        if w.has("spk.fe.dense_w") {
            let rate = r.meta["speaker.rate"].parse().expect("a rate");
            let clip = r.f32("speaker.wav");
            let got = speaker::embed(&cfg.speaker, &w, &[&clip], rate, Device::Cpu);
            let got = got.expect("an embedding");
            close(
                &format!("{folder}: embedding"),
                &got,
                &r.f32("speaker.embedding"),
                1e-3,
            );
            embeddings += 1;
        }
    }
    println!("{embeddings} speaker encoders");
}

fn best(x: &[f32]) -> usize {
    (0..x.len())
        .max_by(|&a, &b| x[a].total_cmp(&x[b]))
        .unwrap_or(0)
}
