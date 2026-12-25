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

//! Small random networks against NeMo and transformers (`kirinki_dump_reference.py tiny`), and
//! the live stream with a recognizer that reads words off the samples.

use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::bail;
use safetensors::SafeTensors;

use super::*;
use crate::weights::Tensors;

mod real;
mod stream;

const ASR: &[u8] = include_bytes!("../tests/fixtures/asr.safetensors");
const EDIT: &[u8] = include_bytes!("../tests/fixtures/edit.safetensors");

fn floats(raw: &[u8], name: &str) -> Vec<f32> {
    let st = SafeTensors::deserialize(raw).unwrap();
    weights::f32s(st.tensor(name).unwrap().data())
}

fn ints(raw: &[u8], name: &str) -> Vec<i32> {
    let st = SafeTensors::deserialize(raw).unwrap();
    let v = st.tensor(name).unwrap();
    let v = v.data().as_chunks::<4>().0.iter();
    v.map(|c| i32::from_le_bytes(*c)).collect()
}

/// Largest difference, as a part of the largest value.
fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    diff.fold(0.0, f32::max) / top
}

/// The checkpoint's tensors under its own names, folded as those of the `.nemo` file.
fn tensors(pack: bool) -> Tensors<'static> {
    let mut t = Tensors::new(pack);
    let raw = Rc::new(Cow::Borrowed(ASR));
    weights::safetensors(&mut t, raw, |n| {
        let inside = !n.starts_with("out.");
        inside.then(|| weights::torch_name(n)).flatten()
    })
    .unwrap();
    t
}

fn model(pack: bool) -> Model {
    let mut t = tensors(pack);
    weights::fold(&mut t, asr::MAX_FRAMES).unwrap();
    Model::load(t, 10, Target::new(Device::Cpu)).unwrap()
}

/// The features the reference script gives the encoder.
fn features(frames: usize) -> Vec<f32> {
    let row = |i: usize| {
        let i = i as f64;
        (0..mel::BANDS).map(move |b| {
            let b = b as f64;
            ((0.1 * i * (b + 1.0)).sin() + (0.03 * i * i + b).cos()) as f32
        })
    };
    (0..frames).flat_map(row).collect()
}

#[test]
fn encoder_of_every_length() {
    let mut m = model(false);
    for (name, frames) in [("long", 320), ("short", 93)] {
        let want = floats(ASR, &format!("out.{name}"));
        // padding must not change a thing, whichever graph takes the audio
        for t in [40, 51, 101, asr::MAX_FRAMES] {
            let e = m.encode_in(&features(frames), t).unwrap();
            assert_eq!(e.frames, frames.div_ceil(8));
            let err = off(&e.rows, &want);
            assert!(err < 2e-5, "{name} in {t}: {err}");
        }
    }
    assert!(m.encode_mel(&[]).is_err());
    assert!(m.encode_mel(&features(1505)).is_err());
}

#[test]
fn search_and_ctc() {
    let mut m = model(false);
    let e = m.encode_mel(&features(320)).unwrap();
    let got = m.search(&e).unwrap();
    let ids: Vec<i32> = got.iter().map(|t| t.id as i32).collect();
    let times: Vec<i32> = got.iter().map(|t| t.frame as i32).collect();
    assert_eq!(ids, ints(ASR, "out.tokens"));
    assert_eq!(times, ints(ASR, "out.times"));
    let y = m.ctc(&e).unwrap();
    let want = floats(ASR, "out.ctc");
    assert!(off(&y, &want) < 2e-5);
    // greedy CTC by hand
    let mut last = 10;
    let mut ids = vec![];
    for row in want.chunks(11) {
        let k = asr::best(row);
        if k != last && k != 10 {
            ids.push(k);
        }
        last = k;
    }
    let got: Vec<usize> = m.ctc_search(&e).unwrap().iter().map(|t| t.id).collect();
    assert_eq!(got, ids);
}

#[test]
fn int8_is_near() {
    let mut m = model(true);
    let e = m.encode_mel(&features(93)).unwrap();
    let err = off(&e.rows, &floats(ASR, "out.short"));
    assert!((1e-5..0.05).contains(&err), "{err}");
}

#[test]
fn mel_features() {
    let n = 5000;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let i = f64::from(i);
            ((0.0001 * i * i).sin() * 0.3 + (1.7 * i).sin() * 0.01) as f32
        })
        .collect();
    let got = mel::Mel::new().features(&pcm);
    let err = off(&got, &floats(ASR, "out.mel"));
    assert!(err < 2e-5, "{err}");
}

#[test]
fn bad_tensors_are_errors() {
    let load = |change: &dyn Fn(&mut Tensors<'static>)| {
        let mut t = tensors(false);
        change(&mut t);
        let r = weights::fold(&mut t, asr::MAX_FRAMES);
        let r = r.and_then(|()| Model::load(t, 10, Target::new(Device::Cpu)));
        format!("{:#}", r.err().expect("an error"))
    };
    let lose = |name: &'static str| {
        load(&move |t| {
            let d = t.dims(name).unwrap().to_vec();
            t.take(name, &d).unwrap();
        })
    };
    for name in [
        "embed",
        "layers_1_self_attn_linear_q_weight",
        "layers_0_conv_batch_norm_running_var",
        "joint_pred_bias",
        "pre_encode_conv_3_bias",
    ] {
        let e = lose(name);
        assert!(e.contains(name) && e.contains("missing"), "{e}");
    }
    let shape = |name: &'static str, dims: Vec<usize>, v: f32| {
        load(&move |t| {
            let d = t.dims(name).unwrap().to_vec();
            t.take(name, &d).unwrap();
            let n = dims.iter().product();
            t.add(name, dims.clone(), move || Ok(vec![v; n])).unwrap();
        })
    };
    let e = shape("layers_1_self_attn_linear_k_weight", vec![32, 31], 0.0);
    assert!(e.contains("[32, 31]"), "{e}");
    for dims in [vec![], vec![32], vec![32, 1, 0]] {
        let e = shape("layers_0_conv_depthwise_conv_weight", dims, 0.0);
        assert!(e.contains("not a convolution"), "{e}");
    }
    let e = shape("joint_enc_bias", vec![32], f32::NAN);
    assert!(e.contains("not finite"), "{e}");
    let e = load(&|t| t.add("layers_9_what", vec![1], || Ok(vec![0.0])).unwrap());
    assert!(e.contains("unknown tensors: layers_9_what"), "{e}");
}

fn tagger() -> (Tagger, Vec<String>) {
    let (_, meta) = SafeTensors::read_metadata(EDIT).unwrap();
    let meta = meta.metadata().clone().unwrap();
    let vocab: HashMap<String, usize> = meta["vocab"]
        .split('\n')
        .enumerate()
        .map(|(i, w)| (w.to_string(), i))
        .collect();
    let mut t = Tensors::new(false);
    weights::safetensors(&mut t, Rc::new(Cow::Borrowed(EDIT)), |n| {
        (!n.starts_with("out.")).then(|| n.replace('.', "_"))
    })
    .unwrap();
    let m = Tagger::new(&mut t, vocab, 0.65, 2, Target::new(Device::Cpu)).unwrap();
    t.done().unwrap();
    let lines = meta["lines"].split('\n').map(str::to_string).collect();
    (m, lines)
}

#[test]
fn tagger_as_the_reference() {
    let (mut m, lines) = tagger();
    assert_eq!(lines.len(), 6);
    for (i, l) in lines.iter().enumerate() {
        let (ids, first) = m.encode(&edit::split(l));
        let ids32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        assert_eq!(ids32, ints(EDIT, &format!("out.{i}.ids")), "{l}");
        let first: Vec<i32> = first.iter().map(|f| f.map_or(-1, |f| f as i32)).collect();
        assert_eq!(first, ints(EDIT, &format!("out.{i}.first")), "{l}");
        if i == 0 || i == 3 {
            let err = off(
                &m.scores(&ids).unwrap(),
                &floats(EDIT, &format!("out.{i}.scores")),
            );
            assert!(err < 2e-5, "line {i}: {err}");
        }
    }
}

/// The whole with small networks: nonsense for text, but nothing may break it.
fn small() -> Kirinki {
    let all = Parts {
        asr: model(true),
        pieces: ["▁a", "b", "▁the", "▁so", ".", "▁", "ly", ",", "▁re", "al"]
            .map(String::from)
            .into(),
        tagger: Some(tagger().0),
        style: Style::Clean,
    };
    Kirinki {
        all,
        weights: Weights::Float,
        live: None,
        pace: 0.125,
    }
}

#[test]
fn odd_audio_and_odd_text() {
    let mut m = small();
    let noise = |n: usize| -> Vec<f32> {
        let f = |i: usize| ((i * i) as f32 * 0.37).sin() * 0.2;
        (0..n).map(f).collect()
    };
    for n in [0, 1, 159, 160, 319, 320, 5000, 240_000, 240_001] {
        m.transcribe(&noise(n)).unwrap();
    }
    m.transcribe(&vec![0.0; 40_000]).unwrap();
    assert!(!m.transcribe_raw(&noise(500_000)).unwrap().is_empty());
    for bad in [f32::NAN, f32::INFINITY, 1e30] {
        let mut x = noise(4000);
        x[1234] = bad;
        let e = m.transcribe(&x).unwrap_err().to_string();
        assert!(e.contains("sample 1234"), "{e}");
    }
    let long = "supercalifragilistic".repeat(5000);
    for t in [
        "",
        " ",
        "\n",
        "um",
        "a \u{0}\u{fffd} b",
        "\u{301}\u{301} \u{202e}x",
        &long,
    ] {
        m.finish_text(t).unwrap();
        m.finish_text(&format!("{t} {t} so {t}")).unwrap();
    }
    m.finish_text(&"the so real ".repeat(3000)).unwrap();
}

#[test]
fn a_bad_push_changes_nothing() {
    let x: Vec<f32> = (0..60_000).map(|i| (i as f32 * 0.21).sin() * 0.2).collect();
    let mut a = small();
    let mut want = vec![];
    for c in x.chunks(4000) {
        want.push(a.push(c).unwrap());
    }
    let end = a.finish().unwrap();
    let mut b = small();
    for (c, want) in x.chunks(4000).zip(want) {
        assert!(b.push(&[0.1, f32::NAN]).is_err());
        assert_eq!(b.push(c).unwrap(), want);
    }
    assert_eq!(b.finish().unwrap(), end);
    assert_eq!(b.finish().unwrap(), "");
}

#[test]
fn a_failed_finish_can_be_repeated() {
    let x: Vec<f32> = (0..60_000).map(|i| (i as f32 * 0.21).sin() * 0.2).collect();
    let mut m = small();
    m.push(&x).unwrap();
    let want = m.finish().unwrap();
    assert!(!want.is_empty());

    // numbers so large that the output is not finite
    let mut t = tensors(false);
    let d = t.dims("joint_enc_weight").unwrap().to_vec();
    t.take("joint_enc_weight", &d).unwrap();
    let n = d.iter().product();
    t.add("joint_enc_weight", d, move || Ok(vec![f32::MAX; n]))
        .unwrap();
    weights::fold(&mut t, asr::MAX_FRAMES).unwrap();
    let mut broken = Model::load(t, 10, Target::new(Device::Cpu)).unwrap();

    m.push(&x).unwrap();
    std::mem::swap(&mut m.all.asr, &mut broken);
    assert!(m.finish().is_err());
    std::mem::swap(&mut m.all.asr, &mut broken);
    assert_eq!(m.finish().unwrap(), want);
    assert_eq!(m.finish().unwrap(), "");

    m.push(&x).unwrap();
    m.reset();
    assert_eq!(m.finish().unwrap(), "");
}

#[test]
fn a_new_style_shows_at_once() {
    let x: Vec<f32> = (0..60_000).map(|i| (i as f32 * 0.21).sin() * 0.2).collect();
    let mut m = small();
    let (settled, rest) = m.push(&x).unwrap();
    assert_eq!(settled, "");
    m.set_clean(false).unwrap();
    let (_, raw) = m.push(&[]).unwrap();
    assert_eq!(raw, m.live_raw());
    assert_ne!(raw, rest, "the style makes no difference here");
}

#[test]
fn styles_and_missing_files() {
    let mut m = small();
    assert_eq!(m.style(), Style::Clean);
    m.set_clean(false).unwrap();
    assert_eq!(m.finish_text("um  twenty two").unwrap(), "um  twenty two");
    m.set_style(Style::Numbers).unwrap();
    assert_eq!(m.finish_text("um twenty two").unwrap(), "um 22");
    assert!(m.set_threshold(1.5).is_err() && m.set_pace(0.0).is_err());
    m.all.tagger = None;
    assert!(m.set_clean(true).is_err());
    assert_eq!(m.style(), Style::Numbers);

    let files = |names: &[(&str, &[u8])]| {
        let f = names.iter().map(|(n, b)| (n.to_string(), b.to_vec()));
        let r = Kirinki::from_source(&AssetSource::memory(f.collect()), Device::Cpu);
        format!("{:#}", r.err().expect("an error"))
    };
    assert!(files(&[]).contains("no weights"));
    let e = files(&[("Preprocessor.mlmodelc/model.mil", b"")]);
    assert!(e.contains("weight.bin"), "{e}");
    let e = files(&[("onnx/encoder.int8.onnx", b"\x3a\x7f")]);
    assert!(e.contains("ends early"), "{e}");
}

#[test]
fn pieces_to_words() {
    let p = ["▁Do", "n", "'", "t", "▁", "go", "."].map(String::from);
    let t = |id, frame, end| Token { id, frame, end };
    let got = words(
        &p,
        &[
            t(1, 0, 1),
            t(0, 1, 2),
            t(1, 2, 3),
            t(2, 3, 3),
            t(3, 3, 5),
            t(4, 6, 6),
            t(4, 7, 7),
            t(5, 8, 9),
            t(6, 9, 10),
        ],
    );
    let text: Vec<_> = got.iter().map(|w| &w.text[..]).collect();
    assert_eq!(text, ["n", "Don't", "go."]);
    assert_eq!((got[1].start, got[1].end), (0.08, 0.4));
    assert_eq!((got[2].start, got[2].end), (0.56, 0.8));
}
