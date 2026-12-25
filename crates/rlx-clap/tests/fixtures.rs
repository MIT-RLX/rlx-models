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

//! Tests that need no checkpoint: tiny random models and the feature extractor against
//! `transformers` (`scripts/clap_dump_reference.py tiny`), equivalences, errors.

mod common;

use std::collections::HashMap;

use common::{Dump, error};
use rlx_clap::{
    Clap, ClapConfig, ClapTokenizer, Crop, FeatureExtractor, Features, Towers, weights,
};
use rlx_core::weight_map::WeightMap;

const MODELS: [&str; 3] = ["unfused", "fused", "options"];

fn config(d: &Dump) -> ClapConfig {
    ClapConfig::from_json(d.meta("config")).expect("config")
}

/// Makes 41 frames, as the dumped spectrograms have.
fn extractor(c: &ClapConfig) -> FeatureExtractor {
    let mels = c.audio.num_mel_bins;
    let mode = if c.audio.enable_fusion {
        "fusion"
    } else {
        "rand_trunc"
    };
    let s = serde_json::json!({
        "sampling_rate": 8000, "hop_length": 200, "max_length_s": 1, "fft_window_size": 256,
        "frequency_max": 3800, "feature_size": mels, "truncation": mode,
    });
    FeatureExtractor::from_json(&s.to_string()).expect("features")
}

fn build(d: &Dump, batch: usize, len: usize) -> Clap {
    let c = config(d);
    let f = extractor(&c);
    Clap::builder()
        .audio_batch(batch)
        .text_batch(batch)
        .text_len(len)
        .build_from(c, Some(f), None, &mut d.weight_map())
        .expect("build")
}

fn clips(d: &Dump) -> Vec<Features> {
    let (mel, longer) = (d.floats("mel"), d.floats("longer"));
    let per = mel.len() / longer.len();
    let one = |(m, l): (&[f32], &f32)| Features {
        mel: m.to_vec(),
        longer: *l > 0.0,
    };
    mel.chunks_exact(per).zip(&longer).map(one).collect()
}

fn texts(d: &Dump) -> Vec<Vec<u32>> {
    let (ids, mask) = (d.floats("ids"), d.floats("mask"));
    let rows = ids.chunks_exact(11).zip(mask.chunks_exact(11));
    let one = |(i, m): (&[f32], &[f32])| {
        let kept = i.iter().zip(m).filter(|(_, m)| **m > 0.0);
        kept.map(|(i, _)| *i as u32).collect()
    };
    rows.map(one).collect()
}

/// Both published forms and one with every option changed; full and partial batches;
/// texts padded to several lengths.
#[test]
fn matches_transformers() {
    for name in MODELS {
        let d = Dump::fixture(&format!("tiny_{name}"));
        for (batch, len) in [(1, 11), (2, 13), (4, 17)] {
            let mut m = build(&d, batch, len);
            let a = m.encode_features(&clips(&d)).expect("audio");
            let t = m.encode_ids(&texts(&d)).expect("text");
            let z = m.classify(&a, &t).expect("classify");
            let ratio = m.logit_scale_text() / m.logit_scale_audio();
            let per_text: Vec<f32> = (0..t.len())
                .flat_map(|j| z.logits.iter().map(move |r| r[j] * ratio))
                .collect();
            let e = [
                ("audio_embeds", &a.data),
                ("text_embeds", &t.data),
                ("logits_per_audio", &z.logits.concat()),
                ("logits_per_text", &per_text),
            ]
            .map(|(k, v)| error(v, &d.floats(k)));
            eprintln!(
                "{name}, batch {batch}, {len} tokens: {}",
                e.map(|e| format!("{e:.1e}")).join(", ")
            );
            assert!(e.iter().all(|e| *e < 1e-5), "{name}: {e:?}");
            for p in &z.probs {
                assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            }
        }
    }
}

/// A single tower gives what the whole model gives, and refuses the other's input.
#[test]
fn single_towers() {
    let d = Dump::fixture("tiny_unfused");
    let tower = |t: Towers| {
        let c = config(&d);
        let f = (t == Towers::Audio).then(|| extractor(&c));
        let b = Clap::builder().towers(t).text_len(11);
        b.build_from(c, f, None, &mut d.weight_map())
            .expect("build")
    };
    let (mut a, mut t) = (tower(Towers::Audio), tower(Towers::Text));
    let audio = a.encode_features(&clips(&d)).expect("audio");
    let text = t.encode_ids(&texts(&d)).expect("text");
    assert!(error(&audio.data, &d.floats("audio_embeds")) < 1e-5);
    assert!(error(&text.data, &d.floats("text_embeds")) < 1e-5);
    assert!(a.encode_ids(&texts(&d)).is_err());
    assert!(t.encode_features(&clips(&d)).is_err());
    assert!(t.sampling_rate().is_err());
}

/// The flag of a fusion model matters, and only through the crops.
#[test]
fn fusion_flag() {
    let d = Dump::fixture("tiny_fused");
    let mut m = build(&d, 1, 11);
    let mut c = clips(&d).remove(0);
    let mut run = |c: &Features| {
        m.encode_features(std::slice::from_ref(c))
            .expect("run")
            .data
    };
    let mixed = run(&c);
    c.longer = false;
    let whole = run(&c);
    assert!(error(&whole, &mixed) > 0.01);
    let quarter = c.mel.len() / 4;
    c.mel[quarter..].fill(0.0);
    assert_eq!(run(&c), whole);
}

#[test]
fn bad_input() {
    let d = Dump::fixture("tiny_unfused");
    let mut m = build(&d, 1, 8);
    let text = |m: &mut Clap, ids: &[u32]| m.encode_ids(&[ids]).map(|_| ());
    assert!(text(&mut m, &[]).is_err());
    assert!(text(&mut m, &[3; 9]).is_err());
    assert!(text(&mut m, &[40]).is_err());
    assert!(text(&mut m, &[39; 8]).is_ok());
    assert!(m.encode_texts(&["x"]).is_err(), "no tokenizer");
    assert!(m.encode_audio(&[vec![]]).is_err());
    assert!(m.encode_audio(&[[f32::NAN; 9000]]).is_err());
    assert!(m.encode_audio(&[[0.1; 9000]]).is_ok());
    assert!(m.zero_shot(&[[0.1; 9000]], &["a"], "no braces").is_err());
}

/// Every way to fill a short clip and to cut a long one.
#[test]
fn features_match_transformers() {
    let d = Dump::fixture("features");
    let pcm = d.floats("pcm");
    for (c, sizes) in [
        ("repeatpad", &[3000, 8000, 20000][..]),
        ("repeat", &[3000, 8000, 20000]),
        ("pad", &[3000, 8000, 20000]),
        ("fusion", &[3000, 8100, 8200, 9000, 20000]),
    ] {
        let f = FeatureExtractor::from_json(d.meta(c)).expect("config");
        for &n in sizes {
            let crops: &[f64] = match n {
                20000 => &[0.0, 0.3, 1.0],
                9000 => &[0.0, 1.0],
                _ => &[0.0],
            };
            for &at in crops {
                let y = f.extract(&pcm[..n], Crop::Fraction(at)).expect("run").mel;
                let want = d.floats(&format!("{c}_{n}_{at:.1}"));
                // of equal copies one is stored, and the shrunk clip once
                let y = match (y.len() / want.len(), c) {
                    (4, "fusion") => {
                        assert_eq!(y, y[..want.len()].repeat(4));
                        &y[..want.len()]
                    }
                    _ => &y[y.len() - want.len()..],
                };
                let e = error(y, &want);
                eprintln!("{c}, {n} samples, crop {at}: {e:.1e}");
                assert!(e < 1e-6, "{c} {n} {at}: {e}");
            }
        }
    }
}

#[test]
fn crops() {
    let d = Dump::fixture("features");
    let pcm = d.floats("pcm");
    let f = FeatureExtractor::from_json(d.meta("repeatpad")).expect("config");
    let at = |c: Crop| f.extract(&pcm, c);
    assert_eq!(
        at(Crop::default()).expect("run"),
        at(Crop::Samples(0)).expect("run")
    );
    let end = at(Crop::Samples(12_000)).expect("run");
    assert_eq!(at(Crop::Fraction(1.0)).expect("run"), end);
    assert_eq!(
        f.extract(&pcm[12_000..], Crop::default()).expect("run"),
        end
    );
    assert!(at(Crop::Samples(12_001)).is_err());
    assert!(at(Crop::Fraction(1.1)).is_err());
    assert!(at(Crop::Frames([0; 3])).is_err());

    // 101 frames, 41 in the window: 61 positions in thirds of 21, 20 and 20
    let f = FeatureExtractor::from_json(d.meta("fusion")).expect("config");
    let at = |c: Crop| f.extract(&pcm, c);
    let last = at(Crop::Frames([20, 40, 60])).expect("run");
    assert_eq!(at(Crop::Fraction(1.0)).expect("run"), last);
    assert!(at(Crop::Frames([0, 0, 61])).is_err());
    assert!(at(Crop::Samples(0)).is_err());
}

#[test]
fn bad_checkpoints() {
    type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;
    let d = Dump::fixture("tiny_fused");
    let fails = |f: &dyn Fn(&mut Tensors)| {
        let mut w = d.weights();
        f(&mut w);
        let r = weights::check(&config(&d), &WeightMap::from_tensors(w));
        r.err().map(|e| format!("{e:#}")).unwrap_or_default()
    };
    assert_eq!(fails(&|_| {}), "");
    let bias = "text_projection.linear1.bias";
    assert!(fails(&|w| drop(w.remove(bias))).contains(bias));
    assert!(fails(&|w| drop(w.insert("x.y".into(), (vec![0.0], vec![1])))).contains("x.y"));
    let table =
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.relative_position_bias_table";
    let short = fails(&|w| {
        let t = w.get_mut(table).expect("table");
        t.0.truncate(50);
        t.1 = vec![25, 2];
    });
    assert!(short.contains("[25, 2], expected [49, 2]"), "{short}");
}

/// The names and shapes in the header of `laion/clap-htsat-fused`.
#[test]
fn fused_manifest() {
    let c = r#"{"model_type": "clap", "audio_config": {"enable_fusion": true}}"#;
    let c = ClapConfig::from_json(c).expect("config");
    let mut got: Vec<String> = weights::expected_tensors(&c)
        .into_iter()
        .map(|(k, s)| {
            let s: Vec<String> = s.iter().map(usize::to_string).collect();
            format!("{k} {}", s.join("x"))
        })
        .collect();
    let all: Vec<&str> = include_str!("fixtures/clap-htsat-fused.tensors")
        .lines()
        .collect();
    let name = |l: &str| l.split(' ').next().unwrap_or_default().to_string();
    let (unused, mut want): (Vec<&str>, Vec<&str>) =
        (all.iter()).partition(|l| weights::unused_reason(&name(l)).is_some());
    assert_eq!((want.len(), unused.len()), (458, 19));
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
}

#[test]
fn configs() {
    let c = |text: &str, audio: &str, top: &str| {
        let s = format!(
            r#"{{"model_type": "clap", "text_config": {{{text}}}, "audio_config": {{{audio}}}{top}}}"#
        );
        ClapConfig::from_json(&s)
    };
    let d = c("", "", "").expect("defaults");
    assert_eq!((d.audio.hidden_size(), d.text.max_tokens()), (768, 512));
    assert_eq!(
        (d.audio.grid(0), d.audio.grid(3), d.audio.frames()),
        (64, 8, 1024)
    );
    for (text, audio, top) in [
        (r#""hidden_act": "relu""#, "", ""),
        (r#""position_embedding_type": "relative_key""#, "", ""),
        (r#""num_attention_heads": 5"#, "", ""),
        ("", r#""window_size": 7"#, ""),
        ("", r#""hidden_size": 1024"#, ""),
        ("", r#""depths": [2, 2]"#, ""),
        ("", r#""spec_size": 100"#, ""),
        ("", r#""patch_stride": [4, 2]"#, ""),
        ("", r#""flatten_patch_embeds": false"#, ""),
        (
            "",
            r#""enable_fusion": true, "fusion_type": "channel_map""#,
            "",
        ),
        ("", r#""num_mel_bins": -1"#, ""),
        ("", "", r#", "projection_hidden_act": "tanh""#),
        (
            "",
            "",
            r#", "architectures": ["ClapTextModelWithProjection"]"#,
        ),
    ] {
        assert!(c(text, audio, top).is_err(), "{text}{audio}{top}");
    }
    assert!(ClapConfig::from_json(r#"{"model_type": "clip"}"#).is_err());
    let f = |s: &str| FeatureExtractor::from_json(s);
    assert_eq!(f("{}").expect("defaults").frames(), 1001);
    assert!(f(r#"{"truncation": "none"}"#).is_err());
    assert!(f(r#"{"padding": "constant"}"#).is_err());
    assert!(f(r#"{"top_db": 80}"#).is_err());
    assert!(
        f(r#"{"feature_size": 32}"#).is_err(),
        "fusion is made for 64"
    );
}

#[test]
fn tokenizer() {
    let vocab: serde_json::Map<String, serde_json::Value> =
        ["<s>", "<pad>", "</s>", "a", "b", "Ġ", "ab"]
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), i.into()))
            .collect();
    let special = |id: usize, t: &str| {
        serde_json::json!({"id": id, "content": t, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true})
    };
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [special(0, "<s>"), special(1, "<pad>"), special(2, "</s>")],
        "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0},
        "padding": {"strategy": {"Fixed": 9}, "direction": "Right", "pad_to_multiple_of": null,
            "pad_id": 1, "pad_type_id": 0, "pad_token": "<pad>"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
        "model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
    });
    let bytes = json.to_string().into_bytes();
    let t = ClapTokenizer::from_json(&bytes, 6).expect("tokenizer");
    assert_eq!(t.encode("ab a").expect("ids"), [0, 6, 5, 3, 2]);
    assert_eq!(t.encode("").expect("ids"), [0, 2]);
    assert_eq!(t.encode("aaaaaaaa").expect("ids"), [0, 3, 3, 3, 3, 2]);
    assert!(ClapTokenizer::from_json(b"{}", 6).is_err());
}
