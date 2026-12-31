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

//! Against scripts/miskal_dump_reference.py, on small random models in the published formats
//! and, with `MISKAL_REAL` and `MISKAL_REFERENCE`, on the published weights.

use std::collections::HashMap;

use safetensors::SafeTensors;

use super::*;
use crate::model::{INNER, Step};
use crate::net::Outputs;

/// The three random models. `published` has the published English model's options and a
/// language model beside it, `factorized` one built in; `other` has the remaining options.
const ALL: [&str; 3] = ["published", "factorized", "other"];

fn read(name: &str) -> Vec<u8> {
    let p = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(p).unwrap()
}

fn open(name: &str) -> Model {
    open_with(name, Ints::Never)
}

fn open_with(name: &str, ints: Ints) -> Model {
    let lm = (name == "published").then(|| read("published.tlm"));
    let file = read(&format!("{name}.fry"));
    Model::new(&file, lm.as_deref(), Device::Cpu, ints).unwrap()
}

/// What the reference was run with.
fn settings(name: &str) -> Decoding {
    Decoding {
        loops: 4,
        ..Decoding::preset(name != "factorized", name == "published").thorough()
    }
}

struct Reference(Vec<u8>);

impl Reference {
    fn new(name: &str) -> Reference {
        Reference(read(&format!("{name}.safetensors")))
    }
    fn bytes(&self, name: &str) -> Vec<u8> {
        let f = SafeTensors::deserialize(&self.0).unwrap();
        f.tensor(name).expect(name).data().to_vec()
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        let b = self.bytes(name);
        let b = b.as_chunks().0.iter();
        b.map(|&c| f32::from_le_bytes(c)).collect()
    }
    fn f64(&self, name: &str) -> Vec<f64> {
        let b = self.bytes(name);
        let b = b.as_chunks().0.iter();
        b.map(|&c| f64::from_le_bytes(c)).collect()
    }
    fn ids(&self, name: &str) -> Vec<i32> {
        let b = self.bytes(name);
        let b = b.as_chunks().0.iter();
        b.map(|&c| i32::from_le_bytes(c)).collect()
    }
    fn tokens(&self, name: &str) -> Vec<u32> {
        self.ids(name).iter().map(|&i| i as u32).collect()
    }
    /// The proposals and their scores.
    fn scored(&self, prefix: &str) -> HashMap<Vec<u32>, f64> {
        let ids = self.ids(&format!("{prefix}cands"));
        let mut texts: Vec<Vec<u32>> = ids
            .split(|&i| i < 0)
            .map(|s| s.iter().map(|&i| i as u32).collect())
            .collect();
        texts.pop();
        let scores = self.f64(&format!("{prefix}scores"));
        texts.into_iter().zip(scores).collect()
    }
}

fn pcm(b: &[u8]) -> Vec<f32> {
    let s = b.as_chunks().0.iter().map(|&c| i16::from_le_bytes(c));
    s.map(|x| f32::from(x) / 32768.0).collect()
}

/// Root mean square of the difference over that of `want`.
fn error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut d, mut w) = (0.0, 0.0);
    for (g, x) in got.iter().zip(want) {
        d += f64::from(g - x).powi(2);
        w += f64::from(*x).powi(2);
    }
    (d / w).sqrt()
}

fn compare(got: &HashMap<Vec<u32>, f64>, want: &HashMap<Vec<u32>, f64>) -> f64 {
    let mut worst = 0.0f64;
    for (text, w) in want {
        let Some(g) = got.get(text) else {
            panic!("{text:?} not proposed");
        };
        // a text longer than the sound has 1e30 taken off
        worst = worst.max((g - w).abs() / w.abs().max(1.0));
    }
    assert_eq!(got.len(), want.len());
    worst
}

#[test]
fn encoder_matches_the_reference_at_any_size() {
    for name in ALL {
        let (r, mut m) = (Reference::new(name), open(name));
        let x = pcm(&r.bytes("pcm"));
        // the frames it has, and more: padding must not be heard
        let t = r.f32("enc").len() / m.cfg.dim;
        for size in [t, t + 1, 40] {
            let (got, out) = m.run_encoder(&x, 4, Outputs::Everything, &[size]).unwrap();
            assert_eq!(got, t);
            let core = 2 + 2 + 1;
            for (i, n) in [(2, "stem"), (3, "prelude"), (core, "loop2"), (8, "enc")] {
                let e = error(&out[i], &r.f32(n));
                assert!(e < 1e-5, "{name} {size} {n}: {e:e}");
            }
        }
    }
}

#[test]
fn features_match_the_reference() {
    for name in ALL {
        let r = Reference::new(name);
        let w = container::Weights::open(&read(&format!("{name}.fry"))).unwrap();
        let mel = mel::Mel::new(&config::Config::parse(&w.config).unwrap());
        let x = pcm(&r.bytes("pcm"));
        let e = error(&mel.run(&x), &r.f32("mel"));
        assert!(e < 1e-6, "{name}: {e:e}");
    }
}

#[test]
fn decoding_matches_the_reference() {
    for name in ALL {
        let (r, mut m) = (Reference::new(name), open(name));
        let x = pcm(&r.bytes("pcm"));
        let o = settings(name);
        let (ids, scored) = search::decode(&mut m, &x, &o).unwrap();
        let worst = compare(&scored.into_iter().collect(), &r.scored(""));
        assert!(worst < 2e-3, "{name}: {worst:e}");
        assert_eq!(ids, r.tokens("ids"), "{name}");
    }
}

#[test]
fn greedy_matches_the_reference() {
    for name in ALL {
        let (r, mut m) = (Reference::new(name), open(name));
        let x = pcm(&r.bytes("pcm"));
        let got = search::greedy(&mut m, &x, &settings(name)).unwrap();
        assert_eq!(got, r.tokens("greedy"), "{name}");
        assert_eq!(settings(name).greedy().blank_bias, 0.0);
    }
}

/// The browser's way to multiply rounds activations to 16 bits.
#[test]
fn integer_products_decode_the_same() {
    for name in ALL {
        let (r, mut m) = (Reference::new(name), open_with(name, Ints::Always));
        let x = pcm(&r.bytes("pcm"));
        let t = r.f32("enc").len() / m.cfg.dim;
        let (_, out) = m.run_encoder(&x, 4, Outputs::Everything, &[t]).unwrap();
        let e = error(&out[8], &r.f32("enc"));
        assert!(e < 3e-4 && e > 1e-6, "{name}: {e:e}");
        let (ids, scored) = search::decode(&mut m, &x, &settings(name)).unwrap();
        let worst = compare(&scored.into_iter().collect(), &r.scored(""));
        assert!(worst < 2e-2, "{name}: {worst:e}");
        assert_eq!(ids, r.tokens("ids"), "{name}");
    }
}

#[test]
fn language_model_steps_match_the_reference() {
    for (name, which) in [("published", model::OUTER), ("factorized", INNER)] {
        let (r, mut m) = (Reference::new(name), open(name));
        let (ids, want) = (r.tokens("lm_ids"), r.f32("lm"));
        let v = m.classes();
        let window = m.lms[which].as_ref().unwrap().window;
        assert!(ids.len() > window, "the window is passed");
        let mut past: Vec<Vec<f32>> = vec![];
        for (at, want) in want.chunks(v).enumerate() {
            let token = if at == 0 { v as u32 - 1 } else { ids[at - 1] };
            let from = (past.len() + 1).saturating_sub(window);
            let step = || Step {
                token,
                at,
                past: past[from..].iter().map(|p| &p[..]).collect(),
            };
            // alone, and beside a hypothesis with no past
            let first = Step {
                token: 1,
                at: 0,
                past: vec![],
            };
            let mut one = m.step(which, &[step()]).unwrap().swap_remove(0);
            let two = m.step(which, &[first, step()]).unwrap().swap_remove(1);
            for out in [&mut one, &mut two.clone()] {
                model::normalize(&mut out[0]);
                let e = error(&out[0], want);
                assert!(e < 3e-6, "{name} {at}: {e:e}");
            }
            past.push(two[1].clone());
        }
    }
}

fn source(change: impl FnOnce(&mut HashMap<String, Vec<u8>>)) -> AssetSource {
    let letters: Vec<String> = (0..40).map(|i| format!("\u{2581}w{i}")).collect();
    let pieces: Vec<(&str, u8)> = letters.iter().map(|s| (s.as_str(), 1)).collect();
    let mut f = HashMap::from([
        ("config.json".to_string(), br#"{"language":"en"}"#.to_vec()),
        ("m.fry".to_string(), read("published.fry")),
        ("lm.tlm".to_string(), read("published.tlm")),
        ("spm.model".to_string(), text::tests::model(&pieces)),
    ]);
    change(&mut f);
    AssetSource::memory(f)
}

fn failure(change: impl FnOnce(&mut HashMap<String, Vec<u8>>)) -> String {
    match Miskal::from_source(&source(change), Device::Cpu) {
        Ok(_) => panic!("loaded"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn transcribes_streams_and_recovers() {
    let mut m = Miskal::from_source(&source(|_| {}), Device::Cpu).unwrap();
    assert!(m.has_language_model() && m.decoding().lm_weight == 0.3);
    let r = Reference::new("published");
    let x = pcm(&r.bytes("pcm"));
    m.set_decoding(settings("published"));
    m.set_live_decoding(settings("published"));
    let want: Vec<String> = r.tokens("ids").iter().map(|i| format!("w{i}")).collect();
    assert_eq!(m.transcribe(&x).unwrap(), want.join(" "));
    assert_eq!(m.transcribe(&[]).unwrap(), "");
    assert_eq!(m.transcribe(&vec![0.0; 50 * SAMPLE_RATE]).unwrap(), "");
    assert_eq!(m.transcribe(&[0.1]).unwrap().contains('?'), false);
    // a stream, with a recording and an error in the middle of it
    let (a, b) = x.split_at(7000);
    m.push(a).unwrap();
    let mut bad = x.clone();
    bad[5] = f32::NAN;
    assert!(m.push(&bad).unwrap_err().to_string().contains("sample 5"));
    assert!(m.transcribe(&bad).is_err());
    assert_eq!(m.transcribe(&x).unwrap(), want.join(" "));
    m.push(b).unwrap();
    assert_eq!(m.finish().unwrap(), want.join(" "));
    assert_eq!(m.finish().unwrap(), "", "nothing pushed since");
    // settings that make no sense are errors, and only once
    m.set_decoding(Decoding {
        beam: 0,
        ..settings("published")
    });
    assert!(m.transcribe(&x).is_err());
    m.set_decoding(settings("published").greedy());
    assert!(!m.transcribe(&x).unwrap().is_empty());
}

#[test]
fn long_recordings_are_cut_where_it_is_quiet() {
    let mut x = vec![0.5; 45 * SAMPLE_RATE];
    let from = 30 * SAMPLE_RATE;
    x[from..from + SAMPLE_RATE / 5].fill(0.0);
    let at = quietest(&x, 25 * SAMPLE_RATE, 40 * SAMPLE_RATE);
    assert_eq!(at, from + SAMPLE_RATE / 20);
    // pieces of 40 s fit the published models with the largest offset
    assert!(40 * SAMPLE_RATE + 853 <= open("published").longest());
}

#[test]
fn recordings_are_cut_for_models_with_short_frames() {
    // 40 ms each, and so 20 s in the largest graph
    let mut m = Miskal::from_source(
        &source(|f| {
            f.insert("m.fry".into(), read("other.fry"));
            f.remove("lm.tlm");
        }),
        Device::Cpu,
    )
    .unwrap();
    assert_eq!(m.model.longest(), 512 * 640 - 1);
    m.set_decoding(m.decoding().clone().greedy());
    let x: Vec<f32> = (0..30 * SAMPLE_RATE)
        .map(|i| (i as f32 * 0.05).sin() * 0.1)
        .collect();
    m.transcribe(&x).unwrap();
    // the longest sound that is not cut fits, one longer by two rows does not
    let n = m.model.longest();
    m.model.encode(&x[..n], 1).unwrap();
    assert!(m.model.encode(&x[..n + 320], 1).is_err());
}

#[test]
fn the_language_is_known_without_a_config() {
    let load = |name: &str, lm: bool| {
        let files = source(|f| {
            f.remove("config.json");
            let w = f.remove("m.fry").unwrap();
            f.insert(name.into(), w);
            if !lm {
                f.remove("lm.tlm");
            }
        });
        let m = Miskal::from_source(&files, Device::Cpu).unwrap();
        m.decoding().clone()
    };
    assert_eq!(load("m.fry", true), Decoding::preset(true, true));
    assert_eq!(load("miskal-en.fry", false), Decoding::preset(true, false));
    assert_eq!(
        load("miskal-tr.lct2", false),
        Decoding::preset(false, false)
    );
}

#[test]
fn very_quiet_speech_is_raised() {
    assert_eq!(audible(&[0.1; 1000]), Some(1.0));
    assert_eq!(audible(&[0.0; 1000]), None);
    let mut x = vec![1e-5; 16000];
    assert_eq!(audible(&x), None, "no louder moments");
    x[3200..4800].fill(1e-3);
    assert_eq!(audible(&x), Some(32.0));
}

#[test]
fn every_tensor_is_read_and_bad_files_are_errors() {
    assert!(failure(|f| drop(f.remove("m.fry"))).contains("no weights"));
    assert!(failure(|f| drop(f.remove("spm.model"))).contains("SentencePiece"));
    let config = |s: &str| s.as_bytes().to_vec();
    let other = config(r#"{"model_type":"x"}"#);
    let e = failure(|f| drop(f.insert("config.json".into(), other)));
    assert!(e.contains("for x"), "{e}");
    let few = text::tests::model(&[("a", 1)]);
    let e = failure(|f| drop(f.insert("spm.model".into(), few)));
    assert!(e.contains("1 pieces, the recogniser 40"), "{e}");
    let fry = read("published.fry");
    // a language model in place of the recogniser, and the other way round
    failure(|f| drop(f.insert("m.fry".into(), read("published.tlm"))));
    failure(|f| drop(f.insert("lm.tlm".into(), fry.clone())));
    for (name, step) in [("m.fry", 2999), ("lm.tlm", 499)] {
        let whole = match name {
            "m.fry" => fry.clone(),
            _ => read("published.tlm"),
        };
        for n in (0..whole.len()).step_by(step) {
            failure(|f| drop(f.insert(name.into(), whole[..n].to_vec())));
        }
    }
    let mut w = container::Weights::open(&fry).unwrap();
    let e = w.finish().unwrap_err().to_string();
    assert!(e.contains("nothing reads"), "{e}");
    let e = w.codes("head.weight", &[41, 63]).unwrap_err().to_string();
    assert!(e.contains("[41, 64], expected [41, 63]"), "{e}");
    let e = w.floats("head.weights", &[1]).unwrap_err().to_string();
    assert!(e.contains("missing"), "{e}");
}

#[test]
fn damaged_files_do_not_panic() {
    // one byte wrong anywhere is an error, or a model that differs a little
    for name in ["published.fry", "published.tlm"] {
        let whole = read(name);
        for i in (0..whole.len()).step_by(whole.len() / 150) {
            let mut b = whole.clone();
            b[i] ^= 0x55;
            if let Ok(mut w) = container::Weights::open(&b)
                && name.ends_with("fry")
                && let Ok(c) = config::Config::parse(&w.config)
            {
                let _ = net::Encoder::load(&mut w, &c);
                let _ = net::Transducer::load(&mut w, &c);
            }
        }
    }
}

/// `MISKAL_REAL`: a folder with a published model; `MISKAL_REFERENCE`: what
/// `miskal_dump_reference.py dump` made of it; `MISKAL_WAVS`: the folder of its sounds.
#[test]
fn published_weights_match_the_reference() {
    let var = |n: &str| std::env::var(n).ok();
    let (Some(dir), Some(file), Some(wavs)) = (
        var("MISKAL_REAL"),
        var("MISKAL_REFERENCE"),
        var("MISKAL_WAVS"),
    ) else {
        println!("not run: MISKAL_REAL, MISKAL_REFERENCE and MISKAL_WAVS are not set");
        return;
    };
    let files = AssetSource::from_path(dir);
    let r = Reference(std::fs::read(file).unwrap());
    let f = SafeTensors::deserialize(&r.0).unwrap();
    let names = f.names();
    let mut sounds: Vec<&str> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".greedy"))
        .collect();
    sounds.sort();
    assert!(!sounds.is_empty());
    // rlx's kernels, then integer products, which round the activations to 16 bits; scores are
    // sums over all frames in f32, here and in the reference
    let limits = [(Ints::Never, 1e-5, 2e-3), (Ints::Always, 1e-3, 5e-3)];
    for (ints, limit, scores_limit) in limits {
        let mut m = Miskal::open(&files, Device::Cpu, ints).unwrap();
        let mut largest = HashMap::new();
        for n in &sounds {
            let x = pcm(&std::fs::read(format!("{wavs}/{n}")).unwrap()[44..]);
            let get = |k: &str| r.f32(&format!("{n}.{k}"));
            let turn = format!("{n}.loop");
            let loops = names.iter().filter(|k| k.starts_with(&turn)).count();
            let t = get("enc").len() / m.model.cfg.dim;
            let (all, size) = (Outputs::Everything, [t.next_multiple_of(32)]);
            let (_, out) = m.model.run_encoder(&x, loops, all, &size).unwrap();
            let last = get(&format!("loop{loops}"));
            let mut errors = vec![
                ("stem", error(&out[2], &get("stem"))),
                ("prelude", error(&out[3], &get("prelude"))),
                ("last loop", error(&out[3 + loops], &last)),
                ("encoder", error(&out[4 + loops], &get("enc"))),
            ];
            let mut d = m.decoding.clone().greedy();
            d.loops = loops;
            let ids = search::greedy(&mut m.model, &x, &d).unwrap();
            assert_eq!(ids, r.tokens(&format!("{n}.greedy")), "{n}");
            let d = m.decoding.clone().thorough();
            let (ids, scored) = search::decode(&mut m.model, &x, &d).unwrap();
            assert_eq!(ids, r.tokens(&format!("{n}.ids")), "{n}");
            let e = compare(&scored.into_iter().collect(), &r.scored(&format!("{n}.")));
            errors.push(("scores", e));
            println!("{ints:?} {n}: {t} frames, {errors:?}");
            for (k, e) in errors {
                let x: &mut f64 = largest.entry(k).or_default();
                *x = x.max(e);
            }
        }
        println!("{ints:?}, largest: {largest:?}");
        let scores = largest.remove("scores").unwrap();
        assert!(scores < scores_limit && largest.values().all(|&e| e < limit));
    }
}
