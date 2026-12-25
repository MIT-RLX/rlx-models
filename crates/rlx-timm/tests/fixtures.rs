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

//! Tiny random models of every architecture variant against transformers and timm,
//! and the behaviour that needs no checkpoint.

mod common;

use std::collections::HashMap;
use std::path::PathBuf;

use common::{Reference, relative};
use rlx_core::weight_map::WeightMap;
use rlx_timm::config::{
    Block, EfficientNetConfig, Layout, ResNetConfig, Stage, VitConfig, timm_efficientnetv2,
    timm_resnet, timm_vit,
};
use rlx_timm::preprocess::{CropOffset, Resize};
use rlx_timm::{Arch, ClassifierConfig, ImageClassifier, Preprocess, Resampler, Scores};
use serde_json::{Value, json};

fn fixture(name: &str) -> Reference {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    Reference::open(&dir.join(format!("{name}.safetensors")))
}

type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

fn weights(r: &Reference) -> Tensors {
    let t = r.tensors();
    t.tensors()
        .into_iter()
        .filter_map(|(k, v)| {
            let data = match v.dtype() {
                safetensors::Dtype::F32 => r.floats(&k),
                _ => vec![0.0; v.shape().iter().product()],
            };
            Some((
                k.strip_prefix("w.")?.to_string(),
                (data, v.shape().to_vec()),
            ))
        })
        .collect()
}

fn plain(h: usize, w: usize) -> Preprocess {
    Preprocess {
        resize: Resize::Exact([h, w]),
        filter: rlx_core::image_preprocess::Filter::Bicubic,
        resampler: Resampler::Pillow,
        crop: None,
        crop_offset: CropOffset::Floor,
        scale: 1.0 / 255.0,
        mean: [0.5; 3],
        std: [0.5; 3],
    }
}

fn with_arch(arch: Arch, h: usize, w: usize) -> ClassifierConfig {
    ClassifierConfig {
        arch,
        input: [h, w],
        num_classes: 5,
        labels: None,
        scores: Scores::Softmax,
        preprocess: plain(h, w),
    }
}

fn hf(r: &Reference, h: usize, w: usize) -> ClassifierConfig {
    let config = r.meta("config");
    // a square crop for the processors that only make those; ViTs take any size
    let pre = match config["model_type"].as_str() {
        Some("vit") => json!({"size": {"height": h, "width": w}}),
        _ => json!({"size": h}),
    };
    ClassifierConfig::from_json(&config, Some(&pre), false).expect("config")
}

fn effnet(first: Block, same_padding: bool, bn_eps: f64) -> Arch {
    let stage = |block, stride, expand, channels| Stage {
        block,
        repeats: 2,
        stride,
        expand,
        channels,
    };
    Arch::EfficientNet(EfficientNetConfig {
        stem: 8,
        stages: vec![
            stage(first, 1, 1, 8),
            stage(Block::FusedMbConv, 2, 4, 8),
            stage(Block::MbConv, 2, 4, 16),
            stage(Block::MbConv, 1, 6, 16),
        ],
        head: 24,
        bn_eps,
        same_padding,
    })
}

fn cases() -> Vec<(&'static str, ClassifierConfig)> {
    let resnet = |bottleneck, c: [usize; 4]| {
        Arch::ResNet(ResNetConfig {
            layout: Layout::Timm,
            stem: 64,
            stages: c.into_iter().zip([1, 2, 1, 1]).collect(),
            bottleneck,
            stride_in_1x1: false,
            first_stage_stride: 1,
        })
    };
    let vit = Arch::Vit(VitConfig {
        image: [16, 24],
        patch: [8, 8],
        width: 16,
        depth: 2,
        heads: 2,
        mlp: 64,
        ..timm_vit("vit_tiny_patch16_224").expect("name")
    });
    let mut out = vec![];
    for (name, h, w) in [
        ("hf_vit", 16, 24),
        ("hf_vit_model", 16, 24),
        ("hf_resnet_basic", 26, 26),
        ("hf_resnet_bottleneck", 26, 26),
    ] {
        out.push((name, hf(&fixture(name), h, w)));
    }
    out.push((
        "timm_resnet_basic",
        with_arch(resnet(false, [8, 8, 8, 12]), 25, 32),
    ));
    out.push((
        "timm_resnet_bottleneck",
        with_arch(resnet(true, [16, 32, 32, 32]), 25, 32),
    ));
    // one even and one odd side: 'same' padding is uneven on the even one only
    out.push((
        "timm_effnet_tf",
        with_arch(effnet(Block::Conv, true, 1e-3), 32, 29),
    ));
    out.push((
        "timm_effnet_rw",
        with_arch(effnet(Block::FusedMbConv, false, 1e-5), 32, 29),
    ));
    out.push(("timm_vit", with_arch(vit, 16, 24)));
    out
}

fn load(cfg: &ClassifierConfig, w: Tensors, batch: usize) -> anyhow::Result<ImageClassifier> {
    ImageClassifier::builder()
        .batch(batch)
        .build_from(cfg.clone(), &mut WeightMap::from_tensors(w))
}

#[test]
fn outputs_match_the_reference() {
    for (name, cfg) in cases() {
        let r = fixture(name);
        let px = r.floats("pixels");
        // three images: one by one, a full and a padded run, one padded run
        for batch in [1, 2, 4] {
            let y = load(&cfg, weights(&r), batch)
                .unwrap_or_else(|e| panic!("{name}: {e:#}"))
                .run_pixels(&px)
                .expect("run");
            assert_eq!(y.n, 3, "{name}");
            for (key, got) in [
                ("features", &y.features),
                ("logits", &y.logits),
                ("pooled", &y.pooled),
            ] {
                if !r.has(key) {
                    assert!(got.is_empty(), "{name} {key}");
                    continue;
                }
                let e = relative(got, &r.floats(key));
                eprintln!("{name} batch {batch} {key}: {e:.1e}");
                assert!(e < 1e-5, "{name} batch {batch} {key}: {e}");
            }
        }
    }
}

/// Every tensor counts: a missing, misshapen or unknown one is an error, and those
/// that are not read are on the list with a reason.
#[test]
fn checkpoint_errors() {
    for (name, cfg) in cases() {
        let r = fixture(name);
        let want = rlx_timm::graph::tensors(&cfg).expect("tensors");
        let have = weights(&r);
        for (k, s) in &want {
            assert_eq!(&have[k].1, s, "{name} {k}");
        }
        let unread = have.keys().filter(|k| !want.iter().any(|w| w.0 == **k));
        for k in unread {
            assert!(rlx_timm::graph::unused_reason(k).is_some(), "{name} {k}");
        }
        let fails = |f: &dyn Fn(&mut Tensors)| {
            let mut w = weights(&r);
            f(&mut w);
            load(&cfg, w, 1)
                .err()
                .map(|e| format!("{e:#}"))
                .unwrap_or_default()
        };
        let key = &want[want.len() / 2].0;
        assert!(fails(&|w| drop(w.remove(key))).contains(key), "{name}");
        assert!(
            fails(&|w| w.get_mut(key).expect("key").1.push(1)).contains(key),
            "{name}"
        );
        let extra = |w: &mut Tensors| drop(w.insert("other.weight".into(), (vec![0.0], vec![1])));
        assert!(fails(&extra).contains("other.weight"), "{name}");
    }
}

/// Names and shapes of the full-size architectures, by a hash of timm's own.
#[test]
fn full_size_manifests() {
    let list = fixture("preprocess").meta("manifests");
    let list = list.as_array().expect("list");
    assert_eq!(list.len(), 22);
    for m in list {
        let name = m[0].as_str().expect("name");
        let arch = None
            .or_else(|| timm_vit(name).map(Arch::Vit))
            .or_else(|| timm_resnet(name).map(Arch::ResNet))
            .or_else(|| timm_efficientnetv2(name).map(Arch::EfficientNet))
            .unwrap_or_else(|| panic!("{name}"));
        let side = match &arch {
            Arch::Vit(v) => v.image[0],
            _ => 224,
        };
        let mut c = with_arch(arch, side, side);
        c.num_classes = 1000;
        let mut lines: Vec<String> = rlx_timm::graph::tensors(&c)
            .expect("tensors")
            .into_iter()
            .map(|(k, s)| {
                let s: Vec<String> = s.iter().map(usize::to_string).collect();
                format!("{k}:{}\n", s.join("x"))
            })
            .collect();
        lines.sort();
        let hash = lines.concat().bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        assert_eq!(
            json!([name, lines.len(), format!("{hash:016x}")]),
            *m,
            "{name}"
        );
    }
}

/// Resize, crop and normalisation of each processor, Pillow's and torchvision's.
#[test]
fn preprocessing_matches_the_reference() {
    // written with Pillow 13
    let r = fixture("preprocess");
    let cases = r.meta("cases");
    let cases = cases.as_array().expect("cases");
    assert_eq!(cases.len(), 9);
    for (i, c) in cases.iter().enumerate() {
        let mut p = match c[0].as_str() {
            Some("timm") => Preprocess::timm(&c[1], false),
            Some(kind) => Preprocess::hugging_face(kind, &c[1]),
            None => panic!("{c}"),
        }
        .expect("config");
        if c[2] == "torchvision" {
            p.resampler = Resampler::Torchvision;
        }
        for j in 0..3 {
            let (rgb, w, h) = r.rgb(&format!("rgb_{j}"));
            let got = p.apply(&rgb, w, h).expect("image");
            let e = relative(&got, &r.floats(&format!("case_{i}_{j}")));
            // one 8-bit level is 4e-3 or more
            assert!(e < 1e-6, "case {i} {c}, image {j} ({w}x{h}): {e}");
        }
    }
}

/// Both Pillow orders are the same bilinear resize up to one 8-bit level, and only
/// differ on images that shrink mostly in height.
#[test]
fn pillow_versions() {
    let r = fixture("preprocess");
    let p = Preprocess {
        filter: rlx_core::image_preprocess::Filter::Bilinear,
        ..plain(24, 24)
    };
    let old = Preprocess {
        resampler: Resampler::Pillow12,
        ..p.clone()
    };
    for (j, tall) in [(0, false), (1, true), (2, false)] {
        let (rgb, w, h) = r.rgb(&format!("rgb_{j}"));
        let (a, b) = (p.apply(&rgb, w, h), old.apply(&rgb, w, h));
        let (a, b) = (a.expect("new"), b.expect("old"));
        assert_eq!(a != b, tall, "{w}x{h}");
        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs());
        assert!(d.fold(0.0, f32::max) < 1.01 * 2.0 / 255.0);
    }
}

fn timm_json(name: &str) -> Value {
    json!({
        "architecture": name, "num_classes": 3,
        "pretrained_cfg": {
            "input_size": [3, 224, 224], "test_input_size": [3, 288, 288],
            "crop_pct": 0.95, "test_crop_pct": 1.0, "interpolation": "bicubic",
            "crop_mode": "center", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]
        }
    })
}

#[test]
fn timm_configs() {
    let get = |v: &Value, test| ClassifierConfig::from_json(v, None, test);
    let mut v = timm_json("resnet18");
    let c = get(&v, false).expect("config");
    assert_eq!(
        (c.input, c.preprocess.resize),
        ([224; 2], Resize::Shortest(235))
    );
    assert_eq!(c.label(2), "class 2");
    let t = get(&v, true).expect("config");
    assert_eq!(
        (t.input, t.preprocess.resize),
        ([288; 2], Resize::Shortest(288))
    );

    v["label_names"] = json!(["n01", "n02", "n03"]);
    assert_eq!(get(&v, false).expect("config").label(1), "n02");
    v["label_descriptions"] = json!({"n02": "goldfish"});
    let c = get(&v, false).expect("config");
    assert_eq!((c.label(0), c.label(1)), ("n01".into(), "goldfish".into()));
    v["num_classes"] = json!(4);
    assert!(get(&v, false).is_err(), "3 names for 4 classes");

    for (path, bad) in [
        ("/architecture", json!("resnet50d")),
        ("/architecture", json!("vit_base_patch16_clip_224")),
        ("/architecture", json!("tf_efficientnetv2_rw_s")),
        ("/pretrained_cfg/crop_mode", json!("border")),
        ("/pretrained_cfg/interpolation", json!("random")),
        ("/pretrained_cfg/input_size", json!([1, 224, 224])),
        ("/pretrained_cfg/crop_pct", json!(1.2)),
    ] {
        let mut v = timm_json("resnet18");
        *v.pointer_mut(path).expect("path") = bad.clone();
        assert!(get(&v, false).is_err(), "{path} = {bad}");
    }
    let mut v = timm_json("resnet18");
    v["model_args"] = json!({"output_stride": 8});
    assert!(get(&v, false).is_err(), "model_args");
    let mut v = timm_json("vit_base_patch16_224");
    assert!(get(&v, false).is_ok());
    assert!(get(&v, true).is_err(), "a ViT at another size");
    v["global_pool"] = json!("avg");
    assert!(get(&v, false).is_err(), "global_pool");
}

#[test]
fn hugging_face_configs() {
    let vit = fixture("hf_vit").meta("config");
    let pre = json!({"size": {"height": 16, "width": 24}});
    let get = |v: &Value, p: &Value| ClassifierConfig::from_json(v, Some(p), false);
    let c = get(&vit, &pre).expect("config");
    assert_eq!((c.num_classes, c.label(4)), (5, "LABEL_4".into()));
    assert!(ClassifierConfig::from_json(&vit, None, false).is_err());
    let with = |k: &str, x: Value| {
        let mut v = vit.clone();
        v[k] = x;
        v
    };
    for (k, x) in [
        ("hidden_act", json!("relu")),
        ("num_channels", json!(1)),
        ("architectures", json!(["ViTForMaskedImageModeling"])),
        ("model_type", json!("deit")),
        ("num_attention_heads", json!(3)),
        ("problem_type", json!("regression")),
        ("id2label", json!({"0": "a", "2": "b"})),
    ] {
        assert!(get(&with(k, x.clone()), &pre).is_err(), "{k} = {x}");
    }
    let c = get(
        &with("problem_type", json!("multi_label_classification")),
        &pre,
    );
    assert_eq!(c.expect("config").scores, Scores::Sigmoid);
    for p in [
        json!({"size": 32}),
        json!({"size": {"shortest_edge": 16}}),
        json!({"size": {"height": 16, "width": 24}, "resample": 0}),
        json!({"size": {"height": 16, "width": 24}, "image_processor_type": "BlipImageProcessor"}),
    ] {
        assert!(get(&vit, &p).is_err(), "{p}");
    }
    // from 384 on a ConvNext processor squashes instead of cropping
    let p = Preprocess::hugging_face("resnet", &json!({"size": 384})).expect("config");
    assert_eq!((p.resize, p.crop), (Resize::Exact([384; 2]), None));
}

#[test]
fn images_to_labels() {
    let r = fixture("hf_vit");
    let mut cfg = hf(&r, 16, 24);
    let img = |v: u8| {
        let f = move |x, y| image::Rgb([v, (x * 9) as u8, (y * 7) as u8]);
        image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(31, 20, f))
    };
    let images = [img(10), img(200)];
    let mut m = load(&cfg, weights(&r), 2).expect("build");
    let y = m.run(&images).expect("run");
    let best = m.classify(&images, 3).expect("classify");
    assert_eq!((best.len(), best[0].len()), (2, 3));
    for (b, row) in best.iter().zip(y.logits.as_chunks::<5>().0) {
        assert!(b.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(row.iter().all(|v| *v <= row[b[0].class]));
        assert_eq!(b[0].label, format!("LABEL_{}", b[0].class));
        let sum: f32 = row.iter().map(|v| (v - row[b[0].class]).exp()).sum();
        assert!((b[0].score - 1.0 / sum).abs() < 1e-6);
    }
    let f = m.features(&images).expect("features");
    assert_eq!(f.concat(), y.features);
    assert!(m.run_pixels(&[0.0; 7]).is_err());

    cfg.scores = Scores::Sigmoid;
    let mut m = load(&cfg, weights(&r), 1).expect("build");
    let b = &m.classify(&images[..1], 1).expect("classify")[0][0];
    assert!((b.score - 1.0 / (1.0 + (-y.logits[b.class]).exp())).abs() < 1e-5);

    let r = fixture("hf_vit_model");
    let mut m = load(&hf(&r, 16, 24), weights(&r), 1).expect("build");
    assert!(m.classify(&images, 1).is_err(), "no classifier");
    assert_eq!(m.features(&images).expect("features").len(), 2);
}
