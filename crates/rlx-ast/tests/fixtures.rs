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
//! `transformers` (`scripts/ast_dump_reference.py tiny`), equivalences, errors.

mod common;

use std::collections::HashMap;

use common::{Dump, error};
use rlx_ast::{Activation, AstConfig, AudioClassifier, FeatureExtractor, Scores, graph, load_wav};
use rlx_core::weight_map::WeightMap;

fn config(d: &Dump) -> AstConfig {
    AstConfig::from_json(d.meta("config")).expect("config")
}

fn build(d: &Dump, batch: usize) -> AudioClassifier {
    let c = config(d);
    let f = FeatureExtractor::new(16_000, c.num_mel_bins, c.max_length, None).expect("features");
    AudioClassifier::builder()
        .batch(batch)
        .build_from(c, f, &mut d.weight_map())
        .expect("build")
}

/// Published form and a variant with every option changed; full and partial batches.
#[test]
fn matches_transformers() {
    for name in ["gelu", "relu"] {
        let d = Dump::fixture(&format!("tiny_{name}"));
        for batch in [1, 2, 3] {
            let mut m = build(&d, batch);
            let y = m.logits_from_features(&d.floats("features")).expect("run");
            let e = error(&y.concat(), &d.floats("logits"));
            eprintln!("{name}, batch {batch}: {e:.1e}");
            assert!(e < 1e-5, "{name}: {e}");
        }
    }
}

/// The reference has two implementations: numpy in f64, as here, and torchaudio in f32,
/// whose rounded mel triangles put it up to 1.3e-5 from numpy's on these clips.
#[test]
fn features_match_transformers() {
    let d = Dump::fixture("features");
    for c in ["plain", "speech", "raw"] {
        let f = FeatureExtractor::from_json(d.meta(c)).expect("config");
        for clip in ["short", "long", "one_frame", "quiet", "gap"] {
            let y = f.extract(&d.floats(&format!("pcm_{clip}"))).expect("run");
            let numpy = error(&y, &d.floats(&format!("numpy_{c}_{clip}")));
            let torchaudio = error(&y, &d.floats(&format!("{c}_{clip}")));
            eprintln!("{c} {clip}: numpy {numpy:.1e}, torchaudio {torchaudio:.1e}");
            assert!(numpy < 1e-6, "{c} {clip}: {numpy}");
            assert!(torchaudio < 2e-5, "{c} {clip}: {torchaudio}");
        }
        assert!(f.extract(&[0.1; 399]).is_err());
        assert!(f.extract(&[f32::NAN; 400]).is_err());
    }
}

fn wav(format: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
    let block = channels * bits / 8;
    let mut b = b"RIFF".to_vec();
    b.extend((36 + data.len() as u32).to_le_bytes());
    b.extend(b"WAVEfmt \x10\0\0\0");
    b.extend(format.to_le_bytes());
    b.extend(channels.to_le_bytes());
    b.extend(rate.to_le_bytes());
    b.extend((rate * block as u32).to_le_bytes());
    b.extend(block.to_le_bytes());
    b.extend(bits.to_le_bytes());
    b.extend(b"data");
    b.extend((data.len() as u32).to_le_bytes());
    b.extend(data);
    b
}

/// WAV reading, down-mixing and resampling.
#[test]
fn wav_files() {
    let d = Dump::fixture("features");
    let pcm = &d.floats("pcm_long")[..3000];
    let dir = std::env::temp_dir().join(format!("rlx-ast-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("folder");
    let p = dir.join("a.wav");
    for rate in [44_100, 48_000, 8_000] {
        // left and right differ, their mean is the clip
        let stereo: Vec<u8> = pcm
            .iter()
            .flat_map(|v| [v + 0.125, v - 0.125])
            .flat_map(f32::to_le_bytes)
            .collect();
        std::fs::write(&p, wav(3, 32, 2, rate, &stereo)).expect("write");
        let e = error(
            &load_wav(&p, 16_000).expect("wav"),
            &d.floats(&format!("resampled_{rate}")),
        );
        eprintln!("{rate} Hz: {e:.1e}");
        assert!(e < 1e-5, "{rate}: {e}");
    }
    let int: Vec<u8> = [0i16, 16384, -32768]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&p, wav(1, 16, 1, 16_000, &int)).expect("write");
    let got = load_wav(&p, 16_000).expect("wav");
    std::fs::write(&p, wav(1, 24, 1, 16_000, &int)).expect("write");
    let bad = load_wav(&p, 16_000);
    std::fs::remove_dir_all(&dir).expect("clean up");
    assert_eq!(got, [0.0, 0.5, -1.0]);
    assert!(format!("{:#}", bad.expect_err("24 bits")).contains("24-bit"));
}

#[test]
fn scores_and_order() {
    let d = Dump::fixture("tiny_gelu");
    let m = build(&d, 1);
    let p = m.top_k(&[0.0, 3.0, -1.0, 1.0, 2.0], 2);
    assert_eq!((p[0].class, p[0].label.as_str()), (1, "class 1"));
    assert_eq!(p[1].class, 4);
    assert!((p[0].score - 0.6364).abs() < 1e-4);
    let sum: f32 = m
        .top_k(&[0.0, 3.0, -1.0, 1.0, 2.0], 9)
        .iter()
        .map(|p| p.score)
        .sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert_eq!(Scores::Sigmoid.apply(&[0.0]), [0.5]);
    assert_eq!(Scores::Raw.apply(&[7.0]), [7.0]);
}

#[test]
fn bad_checkpoints() {
    type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;
    let d = Dump::fixture("tiny_gelu");
    let fails = |f: &dyn Fn(&mut Tensors)| {
        let mut w = d.weights();
        f(&mut w);
        let r = graph::build(&config(&d), &mut WeightMap::from_tensors(w), 1);
        r.err().map(|e| format!("{e:#}")).unwrap_or_default()
    };
    assert_eq!(fails(&|_| {}), "");
    let bias = "classifier.dense.bias";
    assert!(fails(&|w| drop(w.remove(bias))).contains(bias));
    assert!(fails(&|w| drop(w.insert("x.y".into(), (vec![0.0], vec![1])))).contains("x.y"));
    let pos = "audio_spectrogram_transformer.embeddings.position_embeddings";
    let short = fails(&|w| {
        let t = w.get_mut(pos).expect("positions");
        t.0.truncate(9 * 32);
        t.1 = vec![1, 9, 32];
    });
    assert!(short.contains("[1, 10, 32], got [1, 9, 32]"), "{short}");
}

/// The names and shapes in the header of the AudioSet checkpoint.
#[test]
fn audioset_manifest() {
    let labels: serde_json::Map<String, serde_json::Value> =
        (0..527).map(|i| (i.to_string(), "x".into())).collect();
    let c = serde_json::json!({"model_type": "audio-spectrogram-transformer", "id2label": labels});
    let c = AstConfig::from_json(&c.to_string()).expect("config");
    assert_eq!(c.grid(), [12, 101]);
    let mut got: Vec<String> = graph::tensors(&c)
        .expect("tensors")
        .into_iter()
        .map(|(k, s)| {
            let s: Vec<String> = s.iter().map(usize::to_string).collect();
            format!("{k} {}", s.join("x"))
        })
        .collect();
    let mut want: Vec<&str> = include_str!("fixtures/ast-finetuned-audioset.tensors")
        .lines()
        .collect();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(want.len(), 203);
    assert_eq!(got, want);
}

#[test]
fn configs() {
    let c = |extra: &str| {
        let s = format!(r#"{{"model_type": "audio-spectrogram-transformer"{extra}}}"#);
        AstConfig::from_json(&s)
    };
    let d = c("").expect("defaults");
    assert_eq!(d.labels, ["LABEL_0", "LABEL_1"]);
    assert_eq!(
        (d.hidden_act, d.scores),
        (Activation::Gelu, Scores::Softmax)
    );
    let m = c(r#", "problem_type": "multi_label_classification""#).expect("multi");
    assert_eq!(m.scores, Scores::Sigmoid);
    for (bad, why) in [
        (r#", "architectures": ["ASTModel"]"#, "ASTModel"),
        (r#", "hidden_act": "mish""#, "mish"),
        (r#", "patch_size": [16, 16]"#, "patch_size"),
        (r#", "num_attention_heads": 7"#, "7 heads"),
        (r#", "head_dim": 32"#, "head_dim"),
        (r#", "max_length": 15"#, "larger than"),
        (r#", "time_stride": 0"#, "strides"),
        (r#", "id2label": {"0": "a", "2": "b"}"#, "no 1"),
        (r#", "quantization_config": {"bits": 4}"#, "quantized"),
    ] {
        let e = format!("{:#}", c(bad).expect_err(bad));
        assert!(e.contains(why), "{bad}: {e}");
    }
    assert!(AstConfig::from_json(r#"{"model_type": "vit"}"#).is_err());
    let f = FeatureExtractor::from_json;
    assert_eq!(f("{}").expect("defaults").max_length, 1024);
    assert!(f(r#"{"feature_extractor_type": "WhisperFeatureExtractor"}"#).is_err());
    assert!(f(r#"{"std": 0}"#).is_err());
}
