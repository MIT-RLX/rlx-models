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

//! Against the authors' runtime (`scripts/tinyasr_dump_reference.py`), with weights widened to
//! f32 there: its own integer kernels also round the activations.
//!
//! `tests/fixtures` holds small random models of each architecture, as packs, with what the
//! reference made of them. `TINYASR_PARITY=DIR` adds real packs.

use std::path::Path;

use rlx_runtime::Device;
use safetensors::{Dtype, SafeTensors};

use super::*;
use crate::pack::gunzip;
use crate::vad::{CHUNK, Vad, VadState};
use crate::{DEFAULT_BEAM, Event, Pace, TinyAsr, Word};

const FIXTURES: [&str; 3] = ["rnnt", "tdt", "zap"];

struct Case {
    raw: Vec<u8>,
    name: String,
}

impl Case {
    fn open(path: &Path) -> Case {
        Case {
            raw: std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            name: path.display().to_string(),
        }
    }
    fn small(name: &str) -> Case {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        Case::open(&dir.join(format!("{name}.safetensors")))
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        let st = SafeTensors::deserialize(&self.raw).unwrap();
        let t = st.tensor(name).unwrap();
        match t.dtype() {
            Dtype::F32 => t
                .data()
                .as_chunks()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            Dtype::I16 => t
                .data()
                .as_chunks()
                .0
                .iter()
                .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
                .collect(),
            d => panic!("{name}: {d:?}"),
        }
    }
    /// (id, frame, log-probability) of each token.
    fn tokens(&self, name: &str) -> Vec<[f32; 3]> {
        let v = self.f32(name);
        v.as_chunks().0.to_vec()
    }
    fn json(&self, name: &str) -> serde_json::Value {
        let st = SafeTensors::deserialize(&self.raw).unwrap();
        let raw = gunzip(st.tensor(&format!("json.{name}")).unwrap().data()).unwrap();
        serde_json::from_slice(&raw).unwrap()
    }
    fn lang(&self, m: &Model) -> usize {
        let (_, meta) = SafeTensors::read_metadata(&self.raw).unwrap();
        let lang = &meta.metadata().as_ref().unwrap()["lang"];
        m.langs.iter().position(|l| l.code == *lang).unwrap()
    }
    fn model(&self) -> Model {
        let st = SafeTensors::deserialize(&self.raw).unwrap();
        let tzf = gunzip(st.tensor("tzf").unwrap().data()).unwrap();
        Model::new(Pack::parse(&tzf).unwrap(), Device::Cpu).unwrap()
    }
}

/// Largest difference over the largest reference value.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let most = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    let off = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    off.fold(0f32, |a, v| if v.is_nan() { f32::NAN } else { a.max(v) }) / most
}

/// Same tokens at the same frames; the largest difference of a log-probability.
fn same_tokens(got: &[Token], want: &[[f32; 3]], what: &str) -> f32 {
    let g: Vec<(u32, u32)> = got.iter().map(|t| (t.id, t.frame)).collect();
    let w: Vec<(u32, u32)> = want.iter().map(|t| (t[0] as u32, t[1] as u32)).collect();
    assert_eq!(g, w, "{what}");
    let off = got.iter().zip(want).map(|(a, b)| (a.logp - b[2]).abs());
    off.fold(0f32, f32::max)
}

fn live(m: &mut Model, pcm: &[f32], lang: usize, piece: usize) -> (Vec<f32>, Vec<Token>) {
    let mut s = Stream::new(m, lang).unwrap();
    s.keep = Some(vec![]);
    let mut toks = vec![];
    for x in pcm.chunks(piece) {
        toks.extend(s.accept(m, x).unwrap());
    }
    toks.extend(s.finish(m).unwrap());
    (s.keep.unwrap(), toks)
}

/// Every network output of `c` against the reference; prints the errors.
fn compare(m: &mut Model, c: &Case, lang: usize, most: f32) {
    let pcm = c.f32("pcm");
    let e = m.encode(&pcm, lang).unwrap().unwrap();
    let enc = error(&e.enc, &c.f32("enc"));
    let (kept, toks) = live(m, &pcm, lang, 640);
    let stream = error(&kept, &c.f32("live"));
    println!("{}: encoder {enc:.1e}, live encoder {stream:.1e}", c.name);
    assert!(enc < most && stream < most, "{}", c.name);
    let g = m.search(&e, lang, 1).unwrap();
    let b = m.search(&e, lang, DEFAULT_BEAM).unwrap();
    let logp = [
        same_tokens(&g, &c.tokens("tok_greedy"), "greedy"),
        same_tokens(&b, &c.tokens("tok_beam"), "beam"),
        same_tokens(&toks, &c.tokens("tok_live"), "live"),
    ];
    let p = m.finished(&e, lang).unwrap().unwrap_or(-1.0);
    let eou = (p - c.f32("eou")[0]).abs();
    println!(
        "  {} tokens the same ({} live); log-probabilities {logp:?}, end of turn {eou:.1e}",
        b.len(),
        toks.len()
    );
    assert!(logp.iter().all(|&v| v < 40.0 * most) && eou < 10.0 * most);
}

/// The text and the times, to 1 ms.
fn same_words(got: &[Word], want: &serde_json::Value, what: &str) {
    let want = want.as_array().unwrap();
    let text = |w: &serde_json::Value| w[0].as_str().unwrap().to_string();
    let g: Vec<&str> = got.iter().map(|w| w.text.as_str()).collect();
    let w: Vec<String> = want.iter().map(text).collect();
    assert_eq!(g, w, "{what}");
    for (g, w) in got.iter().zip(want) {
        let near =
            |a: f32, b: &serde_json::Value| (f64::from(a) - b.as_f64().unwrap()).abs() < 1e-3;
        let same = near(g.start, &w[1]) && near(g.end, &w[2]) && w[3].as_bool() == Some(g.join);
        assert!(same, "{what}: {g:?}, reference {w}");
    }
}

/// The words of a recording, and every event of the same sound as a live stream, with and
/// without saving CPU.
fn compare_text(t: &mut TinyAsr, c: &Case, pcm: &[f32]) {
    t.lang = c.lang(&t.models.asr);
    let file = c.json("file");
    same_words(&t.transcribe_words(pcm).unwrap(), &file, &c.name);
    for low_cpu in [false, true] {
        let live = c.json(if low_cpu { "low" } else { "live" });
        let live = live.as_array().unwrap();
        let rtf = if low_cpu { 0.5 } else { 0.1 };
        t.set_pace(Pace {
            clock: None,
            rtf,
            low_cpu,
        });
        let mut n = 0;
        let mut check = |i: usize, events: &[Event]| {
            for e in events {
                let at = format!("{} live, low CPU {low_cpu}, piece {i}, event {n}", c.name);
                let w = &live[n];
                assert_eq!(
                    w["push"].as_u64(),
                    Some(i as u64),
                    "{at}: {e:?}, reference {w}"
                );
                match e {
                    Event::Commit(words) => same_words(words, &w["commit"], &at),
                    Event::Partial { open, tail } => {
                        same_words(open, &w["open"], &at);
                        same_words(tail, &w["tail"], &at);
                    }
                    Event::Eou { p, .. } => {
                        let off = f64::from(*p) - w["eou"][1].as_f64().unwrap();
                        assert!(off.abs() < 1e-3, "{at}: {p}, reference {w}");
                    }
                }
                n += 1;
            }
        };
        let pieces = pcm.chunks(1280);
        let last = pieces.len();
        for (i, x) in pieces.enumerate() {
            check(i, &t.push_events(x).unwrap());
        }
        check(last, &t.finish_events().unwrap().1);
        assert_eq!(n, live.len(), "{}", c.name);
        println!("  {n} live events the same, low CPU {low_cpu}");
    }
}

#[test]
fn small_models_match_the_reference() {
    for name in FIXTURES {
        let c = Case::small(name);
        let mut m = c.model();
        let lang = c.lang(&m);
        compare(&mut m, &c, lang, 1e-5);
        let mut t = TinyAsr::new(m, Vad::Given(c.f32("vad")));
        compare_text(&mut t, &c, &c.f32("pcm").repeat(3));
    }
}

#[test]
fn features_match_the_reference() {
    let c = Case::small("rnnt");
    let pcm = c.f32("pcm");
    let want = c.f32("fbank");
    let f = Fbank::new().frames(&pcm, 0, want.len() / BINS);
    assert!(error(&f, &want) < 1e-6);
}

/// A graph for more frames gives the same, whatever follows the end.
#[test]
fn longer_graphs_change_nothing() {
    for name in FIXTURES {
        let c = Case::small(name);
        let mut m = c.model();
        let pcm = &c.f32("pcm")[..20000];
        let feats = m.fbank.frames(pcm, 0, Fbank::num_frames(pcm.len()));
        let tc = Encoder::frames(feats.len() / BINS);
        let a = m.encode_feats(&feats, 0, false, tc.next_multiple_of(m.enc.step()));
        let b = m.encode_feats(&feats, 0, false, 3 * tc.next_multiple_of(m.enc.step()));
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!(a.t, b.t);
        let e = error(&b.enc, &a.enc);
        println!("{name}: {e:.1e}");
        assert!(e < 5e-6, "{name}: {e}");
    }
}

#[test]
fn pieces_of_any_size_stream_the_same() {
    let c = Case::small("tdt");
    let mut m = c.model();
    let pcm = c.f32("pcm");
    let (a, ta) = live(&mut m, &pcm, 1, pcm.len());
    let (b, tb) = live(&mut m, &pcm, 1, 777);
    assert_eq!(a, b);
    assert_eq!(ta.len(), tb.len());
}

/// Whatever is heard, a stream keeps a bounded piece of it.
#[test]
fn a_stream_forgets_what_it_is_done_with() {
    let c = Case::small("rnnt");
    let sound = c.f32("pcm");
    for (what, vad, pcm) in [
        ("silence, no VAD", 1.0, vec![0.0; 16000]),
        ("sound, no VAD", 1.0, sound.clone()),
        ("silence", 0.0, vec![0.0; 16000]),
        ("sound the VAD takes for silence", 0.0, sound),
    ] {
        let mut t = TinyAsr::new(c.model(), Vad::Given(vec![vad; 8000]));
        let mut most = 0;
        for piece in pcm
            .iter()
            .copied()
            .cycle()
            .take(150 * 16000)
            .collect::<Vec<_>>()
            .chunks(16000)
        {
            t.push(piece).unwrap();
            most = most.max(t.live.as_ref().unwrap().session.kept());
        }
        println!("{what}: {} s kept at most", most / 16000);
        assert!(most <= 80 * 16000, "{what}: {} s", most / 16000);
        t.finish().unwrap();
    }
}

#[test]
fn the_tentative_text_goes_directly_after_the_fixed() {
    let c = Case::small("rnnt");
    let mut t = TinyAsr::new(c.model(), Vad::Given(vec![0.0]));
    t.push(&[]).unwrap();
    let word = |text: &str, join| Word {
        text: text.into(),
        start: 0.0,
        end: 0.0,
        join,
    };
    let live = t.live.as_mut().unwrap();
    live.tentative = vec![word("Two", false), word("three", false)];
    assert_eq!(t.live_text(), ("".into(), "Two three".into()));
    let live = t.live.as_mut().unwrap();
    live.fixed = vec![word("One.", false)];
    assert_eq!(t.live_text(), ("One.".into(), " Two three".into()));
    let live = t.live.as_mut().unwrap();
    live.tentative[0].join = true;
    assert_eq!(t.live_text(), ("One.".into(), "Two three".into()));
}

#[test]
fn wrong_files_are_errors() {
    let c = Case::small("zap");
    let st = SafeTensors::deserialize(&c.raw).unwrap();
    let tzf = gunzip(st.tensor("tzf").unwrap().data()).unwrap();
    let load = |change: &dyn Fn(&mut Pack)| {
        let mut p = Pack::parse(&tzf).unwrap();
        change(&mut p);
        Model::new(p, Device::Cpu)
            .map(|_| ())
            .map_err(|e| format!("{e:#}"))
    };
    load(&|_| {}).unwrap();
    let gone = "encoder.encoders.1.layers.0.norm.scale";
    let e = load(&|p| drop(p.tensors.remove(gone))).unwrap_err();
    assert!(e.contains(gone), "{e}");
    let e = load(&|p| {
        let t = p.take("encoder.out_norm.eps").unwrap();
        p.tensors.insert("something.else".into(), t);
    })
    .unwrap_err();
    assert!(e.contains("encoder.out_norm.eps"), "{e}");
    let e = load(&|p| {
        p.cfg.insert("encoder_dim.1".into(), 40);
    })
    .unwrap_err();
    assert!(e.contains("expected"), "{e}");
    let e = load(&|p| {
        p.text.insert("arch".into(), "conformer".into());
        p.cfg.remove("arch");
    })
    .unwrap_err();
    assert!(e.contains("conformer"), "{e}");
}

/// `DIR` from `tinyasr_dump_reference.py net`: for each `NAME.safetensors`, the model it
/// was made with as `NAME.tzf` or the directory `NAME` of a float32 checkpoint; and
/// `silero_vad.onnx`.
#[test]
fn real_models_match_the_reference() {
    let Ok(dir) = std::env::var("TINYASR_PARITY") else {
        println!("skipped: TINYASR_PARITY is not set");
        return;
    };
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no references in {dir}");
    for f in names {
        let c = Case::open(&f);
        let at = f.with_extension("");
        let pack = if at.is_dir() {
            Pack::open(&rlx_core::AssetSource::dir(at)).unwrap()
        } else {
            let raw = std::fs::read(f.with_extension("tzf")).unwrap();
            Pack::parse(&gunzip(&raw).unwrap()).unwrap()
        };
        let mut m = Model::new(pack, Device::Cpu).unwrap();
        let lang = c.lang(&m);
        compare(&mut m, &c, lang, 2e-5);
        let (pcm, probs) = (c.f32("pcm"), c.f32("vad"));
        let mut vad = Vad::open(&rlx_core::AssetSource::dir(&dir), &m.target()).unwrap();
        assert!(vad.listens(), "no silero_vad.onnx in {dir}");
        let mut st = VadState::new();
        let got: Vec<f32> = pcm
            .as_chunks::<CHUNK>()
            .0
            .iter()
            .map(|x| vad.chunk(&mut st, x))
            .collect();
        let e = error(&got, &probs);
        println!("  speech probabilities {e:.1e}");
        // rounding in the spectrum goes round and round in its LSTM; what counts is ≥ 0.5
        assert!(e < 1e-3);
        compare_text(&mut TinyAsr::new(m, vad), &c, &pcm);
    }
}
