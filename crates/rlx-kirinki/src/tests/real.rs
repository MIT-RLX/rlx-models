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

//! Against the authors' pipeline on the published weights. Set `RLX_KIRINKI_MODEL` to a copy of
//! the repository and `RLX_KIRINKI_REF` to files of `kirinki_dump_reference.py real`, parted by
//! colons.

use super::*;
use crate::mel::WINDOW;

fn load(name: &str) -> Option<String> {
    let v = std::env::var(name).ok();
    if v.is_none() {
        eprintln!("skipped: {name} is not set");
    }
    v
}

/// Largest difference and the largest value there should be.
fn worst(name: &str, got: &[f32], want: &[f32], limit: f32) {
    assert_eq!(got.len(), want.len(), "{name}");
    let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    let (diff, top) = (
        diff.fold(0.0, f32::max),
        want.iter().fold(0f32, |m, v| m.max(v.abs())),
    );
    let square = |v: f32| f64::from(v) * f64::from(v);
    let err: f64 = got.iter().zip(want).map(|(a, b)| square(a - b)).sum();
    let all: f64 = want.iter().map(|v| square(*v)).sum();
    let part = (err / all).sqrt();
    eprintln!("  {name}: at most {diff:.2e} off (largest {top:.3}), {part:.2e} relative");
    assert!(diff <= limit * top, "{name}: {diff} of {top}");
}

/// The authors' cuts of a long recording: windows of 15 s every 13 s, each giving the tokens up to
/// the middle of what it shares with the next.
fn their_windows(m: &mut Kirinki, pcm: &[f32]) -> String {
    let (mut all, mut start) = (vec![], 0);
    loop {
        let end = (start + WINDOW).min(pcm.len());
        let last = end == pcm.len();
        let e = m.all.asr.encode(&pcm[start..end]).unwrap();
        all.extend(m.all.asr.search(&e).unwrap().into_iter().filter(|t| {
            let at = t.frame * asr::FRAME;
            (start == 0 || at >= 16_000) && (last || at < WINDOW - 16_000)
        }));
        if last {
            return join(&words(&m.all.pieces, &all));
        }
        start += 13 * 16_000;
    }
}

fn compare(files: &AssetSource, raw: &[u8]) {
    let st = safetensors::SafeTensors::deserialize(raw).unwrap();
    let (_, meta) = safetensors::SafeTensors::read_metadata(raw).unwrap();
    let meta = meta.metadata().clone().unwrap();
    let kind = match &meta["weights"][..] {
        "nemo" => Weights::Float,
        "coreml" => Weights::CoreMl,
        w => panic!("weights {w}"),
    };
    for int8 in [false, true] {
        eprintln!("{kind:?}, int8 {int8}");
        let options = Options {
            weights: Some(kind),
            int8,
        };
        let mut m = Kirinki::with_options(files, Device::Cpu, options).unwrap();
        // rounding to int8 moves the numbers, f32 must not
        let limit = |f: f32| if int8 { 1.0 } else { f };
        for i in 0..meta["n"].parse().unwrap() {
            let f = |k: &str| weights::f32s(st.tensor(&format!("{i}.{k}")).unwrap().data());
            let n = |k: &str| -> Vec<usize> {
                let t = st.tensor(&format!("{i}.{k}")).unwrap();
                let v = t.data().as_chunks::<4>().0.iter();
                v.map(|c| i32::from_le_bytes(*c) as usize).collect()
            };
            let pcm = f("whole");
            eprintln!(" recording {i}, {:.1} s", pcm.len() as f32 / 16000.0);
            let mel = m.all.asr.mel(&pcm[..pcm.len().min(WINDOW)]);
            // the reference's Fourier transform is in f32; the quietest bands feel it
            worst("mel", &mel, &f("mel"), 1e-3);
            let e = m.all.asr.encode_mel(&f("mel")).unwrap();
            worst("encoder", &e.rows, &f("encoder"), limit(2e-4));
            if kind == Weights::Float {
                worst("ctc", &m.all.asr.ctc(&e).unwrap(), &f("ctc"), limit(2e-4));
            }
            let zero = vec![0.0; 640];
            let p = m.all.asr.predict(1024, &zero, &zero).unwrap();
            worst("lstm", &p[1], &f("pred0"), limit(1e-5));
            let tokens = m.all.asr.search(&e).unwrap();
            if !int8 {
                let ids: Vec<_> = tokens.iter().map(|t| t.id).collect();
                let at: Vec<_> = tokens.iter().map(|t| t.frame).collect();
                assert_eq!(ids, n("tokens"));
                assert_eq!(at, n("times"));
            }
            let tagger = m.all.tagger.as_mut().unwrap();
            let raw = &meta[&format!("{i}.raw")];
            let words: Vec<_> = edit::split(raw).into_iter().take(110).collect();
            let (ids, first) = tagger.encode(&words);
            assert_eq!(ids[..], n("ids")[..ids.len()]);
            let want: Vec<_> = n("first").iter().map(|&p| (p < 192).then_some(p)).collect();
            assert_eq!(first, want);
            worst(
                "tagger",
                &tagger.scores(&ids).unwrap(),
                &f("logits"),
                limit(2e-4),
            );
            for (style, key) in [
                (Style::Raw, "raw"),
                (Style::Numbers, "itn"),
                (Style::Clean, "text"),
            ] {
                m.set_style(style).unwrap();
                let got = if pcm.len() <= WINDOW {
                    m.transcribe(&pcm).unwrap()
                } else {
                    let raw = their_windows(&mut m, &pcm);
                    m.finish_text(&raw).unwrap()
                };
                let want = &meta[&format!("{i}.{key}")];
                if int8 && got != *want {
                    eprintln!("  {key} differs:\n    {got}\n    {want}");
                } else {
                    assert_eq!(got, *want);
                }
            }
        }
    }
}

/// Time of the parts, the best of five: `RLX_KIRINKI_MODEL` and `RLX_KIRINKI_TIME` set.
#[test]
fn how_long() {
    let (Some(dir), Some(_)) = (load("RLX_KIRINKI_MODEL"), load("RLX_KIRINKI_TIME")) else {
        return;
    };
    let files = AssetSource::from_path(dir);
    let mut m = Kirinki::from_source(&files, Device::Cpu).unwrap();
    let time = |f: &mut dyn FnMut()| -> f64 {
        let mut one = || {
            let t0 = std::time::Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1000.0
        };
        one();
        (0..5).map(|_| one()).fold(f64::INFINITY, f64::min)
    };
    for t in [26, 51, 101, asr::MAX_FRAMES] {
        let pcm: Vec<f32> = (0..t * asr::FRAME - 1000)
            .map(|i| (i as f32 * 0.05).sin() * (i as f32 * 0.0003).sin() * 0.1)
            .collect();
        let mel = m.all.asr.mel(&pcm);
        let a = time(&mut || drop(m.all.asr.mel(&pcm)));
        let b = time(&mut || drop(m.all.asr.encode_mel(&mel).unwrap()));
        eprintln!("{t} frames: features {a:.1} ms, encoder {b:.1} ms");
    }
    let zero = vec![0.0; 640];
    let a = time(&mut || drop(m.all.asr.predict(3, &zero, &zero).unwrap()));
    eprintln!("prediction step {a:.2} ms");
    let words = vec!["word"; 90];
    let tagger = m.all.tagger.as_mut().unwrap();
    for n in [40, 90] {
        let (ids, _) = tagger.encode(&words[..n]);
        let a = time(&mut || drop(tagger.scores(&ids).unwrap()));
        eprintln!("tagger, {n} words: {a:.1} ms");
    }
}

/// Lines of the authors' number rules, more than the repository holds: `RLX_KIRINKI_ITN` names a
/// file of `kirinki_dump_reference.py itn`.
#[test]
fn as_the_number_rules() {
    let Some(path) = load("RLX_KIRINKI_ITN") else {
        return;
    };
    let text = std::fs::read_to_string(path).unwrap();
    let mut bad = 0;
    for l in text.lines() {
        let (from, want) = l.split_once('\t').unwrap();
        let got = format_numbers(from);
        if got != want {
            bad += 1;
            if bad < 20 {
                eprintln!("{from}\n  got  {got}\n  want {want}");
            }
        }
    }
    assert_eq!(bad, 0, "of {}", text.lines().count());
}

#[test]
fn as_the_reference() {
    let (Some(dir), Some(refs)) = (load("RLX_KIRINKI_MODEL"), load("RLX_KIRINKI_REF")) else {
        return;
    };
    let files = AssetSource::from_path(dir);
    for path in refs.split(':') {
        compare(&files, &std::fs::read(path).unwrap());
    }
}
