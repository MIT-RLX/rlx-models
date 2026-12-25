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

//! Tests that need no checkpoint: tiny random models, preprocessing and tokenizer
//! against `transformers` (`scripts/clip_dump_reference.py tiny`), equivalences, errors.

mod common;

use std::path::PathBuf;

use common::{Dump, error};
use rlx_clip::{
    Activation, Clip, ClipBuilder, ClipConfig, ClipTokenizer, Embeddings, ImageProcessor, Towers,
    weights,
};
use rlx_core::weight_map::WeightMap;
use safetensors::tensor::{Dtype, TensorView};

/// Float32 rounding of a 2-layer model is about 1e-6 here.
const TOL: f32 = 1e-5;

fn build(d: &Dump, b: ClipBuilder) -> Clip {
    let cfg = ClipConfig::from_json(d.meta("config")).expect("config");
    b.build_from(cfg, d.weight_map(), None, None)
        .expect("build")
}

fn near(what: &str, got: &[f32], want: &[f32]) {
    let e = error(got, want);
    eprintln!("{what}: {e:.1e}");
    assert!(e < TOL, "{what}: {e}");
}

/// Both activations, both pooling rules, single towers, full and partial batches.
#[test]
fn matches_transformers() {
    for (name, image, text) in [
        ("openai", true, true),
        ("gelu", true, true),
        ("text", false, true),
        ("vision", true, false),
    ] {
        let d = Dump::fixture(&format!("tiny_{name}"));
        for batch in [1, 3, 8] {
            let mut m = build(&d, Clip::builder().image_batch(batch).text_batch(batch));
            let (mut i, mut t) = (None, None);
            if image {
                let y = m.encode_pixels(&d.floats("pixels")).expect("images");
                near(
                    &format!("{name} image_embeds, batch {batch}"),
                    &y.data,
                    &d.floats("image_embeds"),
                );
                i = Some(y);
            }
            if text {
                let y = m.encode_ids(&d.ids("ids")).expect("texts");
                near(
                    &format!("{name} text_embeds, batch {batch}"),
                    &y.data,
                    &d.floats("text_embeds"),
                );
                t = Some(y);
            }
            if let (Some(i), Some(t)) = (&i, &t) {
                let z = m.classify(i, t).expect("classify");
                near(
                    &format!("{name} logits, batch {batch}"),
                    &z.logits.concat(),
                    &d.floats("logits_per_image"),
                );
                for p in &z.probs {
                    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
                }
            } else {
                // a single-tower file stores no scale, and has no other tower
                assert_eq!(m.logit_scale(), None);
                assert!(m.encode_pixels(&[]).is_err() || m.encode_ids::<Vec<u32>>(&[]).is_err());
            }
        }
    }
}

/// Padding, its value, and the length of the graph do not change an embedding.
#[test]
fn padded_equals_unpadded() {
    for (name, eos) in [("openai", 98), ("gelu", 50)] {
        let d = Dump::fixture(&format!("tiny_{name}"));
        let bare: Vec<Vec<u32>> = d
            .ids("ids")
            .iter()
            .map(|s| s[..=s.iter().position(|&i| i == eos).expect("eos")].to_vec())
            .collect();
        assert_eq!(
            bare.iter().map(Vec::len).collect::<Vec<_>>(),
            [16, 2, 5, 9],
            "{name}"
        );
        let mut m = build(&d, Clip::builder().towers(Towers::Text).text_batch(4));
        let full = m.encode_ids(&bare).expect("bare");
        near(name, &full.data, &d.floats("text_embeds"));
        let padded: Vec<Vec<u32>> = bare
            .iter()
            .map(|s| [s.as_slice(), &[7; 16]].concat()[..16].to_vec())
            .collect();
        assert_eq!(m.encode_ids(&padded).expect("padded"), {
            // same graph, same pooled positions: only rows after the end differ
            full.clone()
        });

        let mut short = build(
            &d,
            Clip::builder()
                .towers(Towers::Text)
                .text_batch(4)
                .text_len(9),
        );
        let y = short.encode_ids(&bare[1..]).expect("short");
        near(name, &y.data, &full.data[full.dim..]);
        let long = short.encode_ids(&bare[..1]).expect_err("too long");
        assert!(long.to_string().contains("16 tokens"), "{long}");
    }
}

/// Changing a token after the end changes nothing; before it, everything.
#[test]
fn attention_is_causal() {
    let d = Dump::fixture("tiny_gelu");
    let mut m = build(&d, Clip::builder().towers(Towers::Text));
    let mut run = |ids: [u32; 6]| m.encode_ids(&[ids]).expect("ids").data;
    let a = run([97, 5, 50, 6, 7, 8]);
    assert_eq!(a, run([97, 5, 50, 60, 70, 80]));
    assert!(error(&run([97, 6, 50, 6, 7, 8]), &a) > 1e-2);
}

#[test]
fn preprocessing_is_bit_exact() {
    let d = Dump::fixture("preprocess");
    for config in ["clip", "padded", "exact"] {
        let p = ImageProcessor::from_json(d.meta(config)).expect("config");
        for name in [
            "wide", "tall", "tower", "small", "square", "grey", "rgba", "la", "rgb16", "rgba16",
        ] {
            let im = image::load_from_memory(&d.bytes(&format!("png_{name}"))).expect("png");
            let (h, w, px) = p.process(&im).expect("process");
            let k = format!("{config}_{name}");
            assert_eq!(d.shape(&k), [3, h, w], "{k}");
            let want = d.floats(&k);
            let off = px.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{k}: {off} of {} values differ", want.len());
        }
    }
}

#[test]
fn processor_configs() {
    let p = |s: &str| ImageProcessor::from_json(s);
    assert_eq!(p("{}").expect("defaults"), ImageProcessor::new(224));
    for bad in [
        r#"{"size": {"longest_edge": 224}}"#,
        r#"{"size": 0}"#,
        r#"{"resample": 0}"#,
        r#"{"do_pad": true}"#,
        r#"{"do_convert_rgb": false}"#,
        r#"{"image_mean": [0.5]}"#,
    ] {
        assert!(p(bad).is_err(), "{bad}");
    }
    let grey = image::DynamicImage::new_luma16(8, 8);
    assert!(ImageProcessor::new(4).process(&grey).is_err());
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rlx-clip-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).expect("scratch folder");
    d
}

/// `tokenizer.json` and `vocab.json` + `merges.txt` both give `CLIPTokenizer`'s ids.
#[test]
fn tokenizer_matches_transformers() {
    let d = Dump::fixture("tokenizer");
    let (texts, want): (Vec<String>, Vec<Vec<u32>>) = (d.json("texts"), d.json("ids"));
    let dir = scratch("vocab");
    for f in ["vocab.json", "merges.txt"] {
        std::fs::write(dir.join(f), d.bytes(f)).expect("write");
    }
    let from_vocab = ClipTokenizer::from_dir(&dir, 77);
    std::fs::remove_dir_all(&dir).expect("clean up");
    let from_json = ClipTokenizer::from_json(&d.bytes("tokenizer.json"), 77);
    for tk in [from_vocab.expect("vocab"), from_json.expect("json")] {
        for (t, want) in texts.iter().zip(&want) {
            assert_eq!(&tk.encode(t).expect("encode"), want, "{t:?}");
        }
    }
    assert_eq!(want.iter().map(Vec::len).max(), Some(77), "no text is cut");
}

fn save(path: PathBuf, w: &[(&String, &(Vec<f32>, Vec<usize>))]) {
    let bytes: Vec<Vec<u8>> = w
        .iter()
        .map(|(_, (v, _))| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let views = w.iter().zip(&bytes).map(|((k, (_, s)), b)| {
        let v = TensorView::new(Dtype::F32, s.clone(), b).expect("view");
        (k.as_str(), v)
    });
    std::fs::write(path, safetensors::serialize(views, None).expect("bytes")).expect("write");
}

/// A model folder, with the weights in one file or in shards.
#[test]
fn loads_folders() {
    let d = Dump::fixture("tiny_openai");
    let w = d.weights();
    let w: Vec<_> = w.iter().collect();
    let want = d.floats("image_embeds");
    for sharded in [false, true] {
        let dir = scratch(if sharded { "sharded" } else { "single" });
        std::fs::write(dir.join("config.json"), d.meta("config")).expect("write");
        if sharded {
            let (a, b) = w.split_at(w.len() / 2);
            let mut map = serde_json::Map::new();
            for (part, f) in [(a, "a.safetensors"), (b, "b.safetensors")] {
                save(dir.join(f), part);
                map.extend(part.iter().map(|(k, _)| (k.to_string(), f.into())));
            }
            let index = serde_json::json!({ "weight_map": map }).to_string();
            std::fs::write(dir.join("model.safetensors.index.json"), index).expect("write");
            // a stray file is not part of the model
            std::fs::write(dir.join("other.safetensors"), b"junk").expect("write");
        } else {
            save(dir.join("model.safetensors"), &w);
        }
        let m = Clip::open(&dir);
        std::fs::remove_dir_all(&dir).expect("clean up");
        let mut m = m.expect("open");
        near(
            "folder",
            &m.encode_pixels(&d.floats("pixels")).expect("run").data,
            &want,
        );
        assert!(m.tokenize("x").is_err(), "there is no tokenizer");
    }
}

#[test]
fn bad_checkpoints() {
    let d = Dump::fixture("tiny_openai");
    let cfg = ClipConfig::from_json(d.meta("config")).expect("config");
    let fails = |f: &dyn Fn(&mut std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>)| {
        let mut w = d.weights();
        f(&mut w);
        let w = WeightMap::from_tensors(w);
        let r = Clip::builder().build_from(cfg.clone(), w, None, None);
        r.err().map(|e| format!("{e:#}")).unwrap_or_default()
    };
    // the one kind of tensor that is not read
    assert_eq!(
        fails(&|w| {
            for k in weights::UNUSED {
                w.insert(k.into(), (vec![0.0], vec![1, 1]));
            }
        }),
        ""
    );
    assert!(fails(&|w| drop(w.remove("logit_scale"))).contains("logit_scale is missing"));
    assert!(fails(&|w| drop(w.insert("x.y".into(), (vec![0.0], vec![1])))).contains("x.y is unk"));
    let swapped = fails(&|w| {
        w.get_mut("text_projection.weight")
            .expect("key")
            .1
            .reverse()
    });
    assert!(swapped.contains("[32, 24], expected [24, 32]"), "{swapped}");
}

#[test]
fn configs() {
    let c = |s: &str| ClipConfig::from_json(s);
    // laion/CLIP-ViT-B-32-laion2B-s34B-b79K, the keys that differ from the defaults
    let laion = c(r#"{"architectures": ["CLIPModel"], "model_type": "clip", "projection_dim": 512,
        "text_config": {"eos_token_id": 2, "hidden_act": "gelu"}, "text_config_dict": {"hidden_act": "gelu"},
        "vision_config": {"hidden_act": "gelu"}, "vision_config_dict": {"hidden_act": "gelu"}}"#)
    .expect("laion");
    let t = laion.text.expect("text");
    assert_eq!(t.hidden_act, Activation::Gelu);
    // `*_dict` replaces every key, with defaults where it is silent
    assert_eq!(t.eos_token_id, 49407);

    // a lone tower described by the whole model's config
    let text = c(
        r#"{"architectures": ["CLIPTextModelWithProjection"], "model_type": "clip",
        "projection_dim": 9, "text_config": {"projection_dim": 768}}"#,
    )
    .expect("text");
    assert_eq!((text.projection_dim(), text.vision), (768, None));

    for (bad, why) in [
        (r#"{"model_type": "siglip"}"#, "siglip"),
        (
            r#"{"architectures": ["CLIPForImageClassification"], "model_type": "clip"}"#,
            "ForImage",
        ),
        (
            r#"{"model_type": "clip", "quantization_config": {"bits": 4}}"#,
            "quantized",
        ),
        (
            r#"{"model_type": "clip", "text_config": {"hidden_act": "gelu_new"}}"#,
            "gelu_new",
        ),
        (
            r#"{"model_type": "clip", "text_config": {"eos_token_id": [1, 2]}}"#,
            "text_config",
        ),
        (
            r#"{"model_type": "clip", "text_config": {"num_attention_heads": 7}}"#,
            "7 heads",
        ),
        (
            r#"{"model_type": "clip_vision_model", "num_channels": 4}"#,
            "num_channels",
        ),
        (
            r#"{"model_type": "clip_vision_model", "image_size": [224, 336]}"#,
            "square",
        ),
    ] {
        let e = format!("{:#}", c(bad).expect_err(bad));
        assert!(e.contains(why), "{bad}: {e}");
    }
}

/// The names and shapes in the header of openai/clip-vit-large-patch14's
/// `model.safetensors` are exactly what its config makes the loader expect.
#[test]
fn large_patch14_manifest() {
    let cfg = ClipConfig::from_json(
        r#"{"architectures": ["CLIPModel"], "model_type": "clip", "projection_dim": 768,
            "text_config_dict": {"hidden_size": 768, "intermediate_size": 3072,
                "num_attention_heads": 12, "num_hidden_layers": 12, "projection_dim": 768},
            "vision_config_dict": {"hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 16,
                "num_hidden_layers": 24, "patch_size": 14, "projection_dim": 768}}"#,
    )
    .expect("config");
    let mut want: Vec<String> = include_str!("fixtures/clip-vit-large-patch14.tensors")
        .lines()
        .filter(|l| !weights::UNUSED.contains(&l.split(' ').next().unwrap_or("")))
        .map(str::to_string)
        .collect();
    let mut got: Vec<String> = weights::expected_tensors(&cfg)
        .into_iter()
        .map(|(k, s)| {
            let s: Vec<String> = s.iter().map(usize::to_string).collect();
            format!("{k} {}", s.join("x"))
        })
        .collect();
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(want.len(), 590);
    assert_eq!(got, want);
}

#[test]
fn similarities() {
    let e = |data: &[f32]| Embeddings {
        dim: 2,
        data: data.to_vec(),
    };
    let c = e(&[3.0, 4.0, 1.0, 0.0])
        .cosine(&e(&[0.0, 2.0]))
        .expect("cosine");
    assert!((c[0][0] - 0.8).abs() < 1e-6 && c[1][0] == 0.0);
    let other = Embeddings {
        dim: 1,
        data: vec![1.0],
    };
    assert!(e(&[1.0, 1.0]).cosine(&other).is_err());
}
