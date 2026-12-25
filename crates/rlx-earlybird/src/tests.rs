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

//! Against fixtures from `scripts/earlybird_dump_reference.py`: two tiny random models,
//! one packed, one float with an output layer and a projection of its own. With
//! `RLX_EARLYBIRD_REFERENCE` set, the same for the released checkpoint.

use std::path::{Path, PathBuf};

use rlx_core::AssetSource;
use rlx_runtime::Device;
use safetensors::SafeTensors;
use serde_json::Value;

use super::*;

struct Reference {
    bytes: Vec<u8>,
    meta: std::collections::HashMap<String, String>,
}

impl Reference {
    fn read(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (_, m) = SafeTensors::read_metadata(&bytes).unwrap();
        let meta = m.metadata().clone().unwrap_or_default();
        Self { bytes, meta }
    }

    fn has(&self, name: &str) -> bool {
        SafeTensors::deserialize(&self.bytes)
            .unwrap()
            .tensor(name)
            .is_ok()
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let data = st.tensor(name).unwrap().data().to_vec();
        data.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    fn pcm(&self, i: usize) -> Vec<f32> {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let data = st.tensor(&format!("pcm.{i}")).unwrap().data().to_vec();
        data.chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes(b.try_into().unwrap())) / 32768.0)
            .collect()
    }

    /// Per recording, the state after each step.
    fn updates(&self) -> Vec<Vec<Update>> {
        let v: Vec<Vec<Value>> = serde_json::from_str(&self.meta["updates"]).unwrap();
        let ids = |v: &Value| -> Vec<u32> {
            let a = v.as_array().unwrap().iter();
            a.map(|x| x.as_u64().unwrap() as u32).collect()
        };
        let probs = |v: &Value| -> Vec<f32> {
            let a = v.as_array().unwrap().iter();
            a.map(|x| x.as_f64().unwrap() as f32).collect()
        };
        let update = |u: &Value| Update {
            tokens: ids(&u["tokens"]),
            probs: probs(&u["probs"]),
            guess: ids(&u["guess"]),
            guess_probs: probs(&u["guess_probs"]),
            text: u["text"].as_str().unwrap().to_string(),
        };
        v.iter().map(|r| r.iter().map(update).collect()).collect()
    }
}

struct Update {
    tokens: Vec<u32>,
    probs: Vec<f32>,
    guess: Vec<u32>,
    guess_probs: Vec<f32>,
    text: String,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.safetensors"))
}

const TINY: [&str; 2] = ["tiny_packed", "tiny_float"];

fn tiny_files(name: &str) -> AssetSource {
    let f = Reference::read(&fixture(name));
    let weights = if f.meta.contains_key("earlybird") {
        "earlybird.safetensors"
    } else {
        "model.safetensors"
    };
    files(&f.meta["config"], &f.meta["tokenizer"], weights, f.bytes)
}

fn files(config: &str, tokenizer: &str, weights: &str, bytes: Vec<u8>) -> AssetSource {
    AssetSource::memory(
        [
            ("config.json", config.as_bytes().to_vec()),
            ("tokenizer.json", tokenizer.as_bytes().to_vec()),
            (weights, bytes),
        ]
        .map(|(name, data)| (name.to_string(), data))
        .into(),
    )
}

fn tiny(name: &str) -> (Earlybird, Reference) {
    let model = Earlybird::from_source(&tiny_files(name), Device::Cpu).unwrap();
    (model, Reference::read(&fixture(&format!("{name}_ref"))))
}

/// Largest difference relative to the largest reference value.
fn error(ours: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(ours.len(), reference.len());
    let top = reference.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    let d = ours.iter().zip(reference);
    d.fold(0.0f32, |a, (x, y)| a.max((x - y).abs())) / top
}

/// Cross-attention keys and values of a recording, layer by layer, feeding `encoder`.
fn hear(
    ck: &Checkpoint,
    encoder: &mut Encoder,
    decoder: &mut Decoder,
    pcm: &[f32],
) -> (Vec<Vec<f32>>, usize) {
    let mut state = encoder.state();
    let (mut all, mut frames) = (Vec::new(), 0);
    for chunk in pcm.chunks(encoder.samples()) {
        let step = encoder.run(ck, &mut state, chunk).unwrap();
        decoder.hear(&step).unwrap();
        frames = step.total;
        all.resize(step.kv.len(), Vec::new());
        for (all, new) in all.iter_mut().zip(&step.kv) {
            let width = decoder.width();
            let skip = (-step.first).max(0) as usize;
            let at = (step.first + skip as isize) as usize;
            all.truncate(at * width);
            all.extend_from_slice(&new[skip * width..]);
            all.truncate(frames * width);
        }
    }
    (all, frames)
}

/// Logits of `inputs`, `rows` tokens per pass.
fn logits(m: &mut Earlybird, inputs: &[u32], frames: usize, rows: usize) -> Vec<f32> {
    let (d, v) = (m.cfg.hidden, m.cfg.vocab);
    let mut out = Vec::new();
    for (i, part) in inputs.chunks(rows).enumerate() {
        let hidden = m.decoder.hidden(&m.ck, part, i * rows, frames).unwrap();
        for (r, h) in hidden.chunks_exact(d).take(part.len()).enumerate() {
            // Any row of the output layer will do, and the layer for a single one.
            let mut x = vec![0.0; ROWS * d];
            x[r * d..(r + 1) * d].copy_from_slice(h);
            let y = m.decoder.logits(&x).unwrap();
            let y = &y[r * v..(r + 1) * v];
            assert!(error(&m.decoder.logits(h).unwrap(), y) < 1e-5);
            out.extend_from_slice(y);
        }
    }
    out
}

/// Encoder (in short and long steps) and decoder (cached, in passes of any size)
/// against the stock model run whole. Returns the largest errors of the two.
fn check_network(m: &mut Earlybird, r: &Reference, i: usize) -> [f32; 2] {
    let pcm = r.pcm(i);
    let last = r.updates()[i].pop().unwrap();
    let mut inputs = vec![m.cfg.bos];
    inputs.extend(&last.tokens);
    inputs.push(m.cfg.eos);
    inputs.extend(&last.guess);
    let bulk = Encoder::new(&m.ck, &m.cfg, BULK_FRAMES, Device::Cpu).unwrap();
    let live = Encoder::new(&m.ck, &m.cfg, LIVE_FRAMES, Device::Cpu).unwrap();
    let mut worst = [0.0f32; 2];
    for mut encoder in [bulk, live] {
        let (kv, frames) = hear(&m.ck, &mut encoder, &mut m.decoder, &pcm);
        for (l, kv) in kv.chunks_exact(2).enumerate() {
            for (name, ours) in ["k", "v"].iter().zip(kv) {
                let e = error(ours, &r.floats(&format!("{i}.cross.{l}.{name}")));
                worst[0] = worst[0].max(e);
            }
        }
        for rows in [ROWS, 3, 1] {
            let ours = logits(m, &inputs, frames, rows);
            for name in ["logits", "whole_logits"] {
                worst[1] = worst[1].max(error(&ours, &r.floats(&format!("{i}.{name}"))));
            }
        }
    }
    worst
}

fn close(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
}

/// Stream a recording without settling words, every update as in the reference.
/// Returns the largest difference of a probability.
fn check_stream(m: &mut Earlybird, pcm: &[f32], updates: &[Update]) -> f32 {
    m.set_fix_after(None);
    let mut worst = 0.0f32;
    for (step, u) in pcm.chunks(STEP).zip(updates) {
        let (fixed, rest) = m.push(step).unwrap();
        if step.len() < STEP {
            break;
        }
        let h = &m.stream.as_ref().unwrap().segment.hyp;
        assert_eq!((fixed.as_str(), rest.as_str()), ("", u.text.trim_end()));
        assert_eq!((&h.tokens, &h.guess), (&u.tokens, &u.guess), "{:?}", u.text);
        for (a, b) in h
            .probs
            .iter()
            .zip(&u.probs)
            .chain(h.guess_probs.iter().zip(&u.guess_probs))
        {
            worst = worst.max((a - b).abs());
        }
    }
    let last = &updates[updates.len() - 1].text;
    assert_eq!(&m.finish().unwrap(), last);
    worst
}

#[test]
fn tiny_networks_match_transformers() {
    for name in TINY {
        let (mut m, r) = tiny(name);
        let [encoder, decoder] = check_network(&mut m, &r, 0);
        println!("{name}: encoder {encoder:.1e}, decoder {decoder:.1e}");
        assert!(
            encoder < 1e-5 && decoder < 1e-5,
            "{name}: {encoder} {decoder}"
        );
    }
}

#[test]
fn tiny_streams_match_the_reference() {
    for name in TINY {
        let (mut m, r) = tiny(name);
        let updates = &r.updates()[0];
        assert!(
            updates.iter().any(|u| !u.guess.is_empty()),
            "{name} never guesses"
        );
        let worst = check_stream(&mut m, &r.pcm(0), updates);
        println!("{name}: probabilities within {worst:.1e}");
        assert!(worst < 1e-3, "{name}: {worst}");
        let last = &updates[updates.len() - 1];
        assert_eq!(m.transcribe(&r.pcm(0)).unwrap(), last.text);
        let probs: Vec<f32> = m.words().iter().map(|w| w.confidence).collect();
        let theirs = words(&m.tokenizer, &last.tokens, &last.probs, 0);
        let theirs: Vec<f32> = theirs.iter().map(|w| w.confidence).collect();
        assert!(
            close(&probs, &theirs, PROB_TOLERANCE),
            "{probs:?} {theirs:?}"
        );
    }
}

/// The decoder may leave this much uncertain, see `decoder::PROB_ERROR`; what it
/// leaves out in practice is far less.
const PROB_TOLERANCE: f32 = 0.05;

#[test]
fn chunk_size_does_not_matter() {
    for name in TINY {
        let (mut m, r) = tiny(name);
        let pcm = r.pcm(0);
        for fix_after in [None, Some(0.4)] {
            m.set_fix_after(fix_after);
            // Updates come once per call, so compare calls that end on the same steps.
            let mut run = |sizes: &[usize]| {
                let (mut at, mut seen, mut i) = (0, Vec::new(), 0);
                while at < pcm.len() {
                    let end = (at + sizes[i % sizes.len()]).min(pcm.len());
                    let text = m.push(&pcm[at..end]).unwrap();
                    if at / STEP != end / STEP {
                        seen.push((end / STEP, text, m.guess().to_vec()));
                    }
                    (at, i) = (end, i + 1);
                }
                (seen, m.finish().unwrap())
            };
            let whole = run(&[STEP]);
            assert_eq!(run(&[160]), whole);
            assert_eq!(run(&[1, 700, 579]), whole);
        }
    }
}

#[test]
fn settled_text_stays() {
    let mut settled = 0;
    for name in TINY {
        let (mut m, r) = tiny(name);
        let pcm = r.pcm(0);
        for wait in [0.1, 0.4, 1.0] {
            m.set_fix_after(Some(wait));
            let mut last = String::new();
            for step in pcm.chunks(STEP) {
                let (fixed, rest) = m.push(step).unwrap();
                assert!(fixed.starts_with(&last), "{last:?} became {fixed:?}");
                let text = format!("{fixed}{rest}");
                let shown: Vec<&str> = m.words().iter().map(|w| w.text.as_str()).collect();
                assert_eq!(text.replace(' ', ""), shown.concat().replace(' ', ""));
                last = fixed;
            }
            settled += usize::from(!last.is_empty());
            let text = m.finish().unwrap();
            assert!(text.starts_with(&last), "{last:?} became {text:?}");
        }
    }
    assert!(settled >= 3, "only {settled} of 6 streams settled any text");
}

#[test]
fn never_settling_can_be_said_with_infinity() {
    let (mut m, r) = tiny("tiny_packed");
    m.set_fix_after(Some(f32::INFINITY));
    for step in r.pcm(0).chunks(STEP) {
        assert_eq!(m.push(step).unwrap().0, "");
    }
}

#[test]
fn a_broken_sample_counts_as_silence() {
    let (mut m, r) = tiny("tiny_packed");
    let mut pcm = r.pcm(0);
    pcm[3000] = 0.0;
    let whole = m.transcribe(&pcm).unwrap();
    assert!(!whole.is_empty());
    m.push(&pcm).unwrap();
    let live = m.finish().unwrap();
    for bad in [f32::NAN, f32::INFINITY] {
        pcm[3000] = bad;
        assert_eq!(m.transcribe(&pcm).unwrap(), whole);
        m.push(&pcm).unwrap();
        assert_eq!(m.finish().unwrap(), live);
    }
}

#[test]
fn streams_are_independent_and_guarded() {
    let (mut m, r) = tiny("tiny_packed");
    let pcm = r.pcm(0);
    assert_eq!(m.finish().unwrap(), "");
    m.push(&pcm[..2000]).unwrap();
    assert!(m.transcribe(&pcm).is_err());
    m.finish().unwrap();
    assert_eq!(m.transcribe(&[]).unwrap(), "");
    let worst = check_stream(&mut m, &pcm, &r.updates()[0]);
    assert!(worst < PROB_TOLERANCE);
    m.set_guess_words(0);
    m.push(&pcm[..16000]).unwrap();
    assert!(m.guess().is_empty() && !m.words().is_empty());
}

#[test]
fn long_audio_starts_afresh_at_a_pause() {
    let mut pause = Pause::default();
    let (loud, quiet) = (vec![0.5; STEP], vec![0.001; STEP]);
    let steps = LONG / STEP;
    for _ in 0..steps + 10 {
        assert!(!pause.after(&loud, LONG));
    }
    for _ in 1..PAUSE_STEPS {
        assert!(!pause.after(&quiet, LONG));
    }
    assert!(pause.after(&quiet, LONG));
    let mut pause = Pause::default();
    let cut = (1..).find(|_| pause.after(&loud, LONG)).unwrap();
    assert_eq!(cut, LONGEST.div_ceil(STEP));
}

#[test]
fn wrong_checkpoints_are_refused() {
    let f = Reference::read(&fixture("tiny_float"));
    let config = f.meta["config"].clone();
    let load = |config: &str, weights: Vec<u8>| {
        let files = files(config, &f.meta["tokenizer"], "model.safetensors", weights);
        Earlybird::from_source(&files, Device::Cpu).map(|_| ())
    };
    load(&config, f.bytes.clone()).unwrap();
    // A name that is not expected stands for one that is missing.
    let renamed = |from: &str, to: &str| {
        let at = f
            .bytes
            .windows(from.len())
            .position(|w| w == from.as_bytes())
            .unwrap();
        let mut b = f.bytes.clone();
        b[at..at + to.len()].copy_from_slice(to.as_bytes());
        b
    };
    assert!(load(&config, renamed("conv1.bias", "conv9.bias")).is_err());
    let mut other: Value = serde_json::from_str(&config).unwrap();
    other["encoder_config"]["num_hidden_layers"] = 2.into();
    assert!(load(&other.to_string(), f.bytes.clone()).is_err());
    let mut other: Value = serde_json::from_str(&config).unwrap();
    other["intermediate_size"] = 48.into();
    assert!(load(&other.to_string(), f.bytes.clone()).is_err());
    assert!(load(&config, f.bytes[..f.bytes.len() / 2].to_vec()).is_err());
    for (key, at) in [("vocab_size", ""), ("num_hidden_layers", "encoder_config")] {
        let mut other: Value = serde_json::from_str(&config).unwrap();
        let side = if at.is_empty() {
            &mut other
        } else {
            &mut other[at]
        };
        side[key] = (1u64 << 50).into();
        assert!(load(&other.to_string(), f.bytes.clone()).is_err(), "{key}");
    }
}

/// The released checkpoint: `RLX_EARLYBIRD_REFERENCE` is a file written by
/// `earlybird_dump_reference.py real`, `RLX_EARLYBIRD_DIR` the model's folder.
#[test]
fn released_checkpoint_matches_the_reference() {
    let env = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(dir), Some(file)) = (env("RLX_EARLYBIRD_DIR"), env("RLX_EARLYBIRD_REFERENCE")) else {
        println!("SKIPPED: set RLX_EARLYBIRD_DIR and RLX_EARLYBIRD_REFERENCE");
        return;
    };
    let r = Reference::read(&file);
    let mut m = Earlybird::from_source(&AssetSource::from_path(dir), Device::Cpu).unwrap();
    let (mut steps, mut same, mut audio) = (0, 0, 0.0);
    for (i, updates) in r.updates().iter().enumerate() {
        if r.has(&format!("{i}.logits")) {
            let [encoder, decoder] = check_network(&mut m, &r, i);
            println!("{i}: encoder {encoder:.1e}, decoder {decoder:.1e}");
            assert!(encoder < 1e-5 && decoder < 1e-5, "{encoder} {decoder}");
        }
        let pcm = r.pcm(i);
        let worst = check_stream(&mut m, &pcm, updates);
        let last = &updates[updates.len() - 1].text;
        assert_eq!(&m.transcribe(&pcm).unwrap(), last);
        assert!(worst < PROB_TOLERANCE, "{i}: {worst}");
        // And with words settling, as by default.
        m.set_fix_after(Some(FIX_AFTER));
        for step in pcm.chunks(STEP) {
            m.push(step).unwrap();
        }
        let text = m.finish().unwrap();
        same += usize::from(&text == last);
        if &text != last {
            println!("{i}: settled {text:?}\n   reference {last:?}");
        }
        steps += updates.len();
        audio += pcm.len() as f64 / SAMPLE_RATE as f64;
        println!(
            "{i}: {} updates equal, probabilities within {worst:.1e}",
            updates.len()
        );
    }
    println!("{audio:.1} s, {steps} updates equal; settling words: {same} final texts equal");
}
