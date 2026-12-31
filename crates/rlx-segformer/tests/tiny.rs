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

//! Command line.
//! Tiny random models against transformers, the processor and post-processing against
//! transformers, and the behaviour that needs no checkpoint.

mod common;

use std::collections::HashMap;
use std::path::PathBuf;

use common::{Reference, relative};
use image::{DynamicImage, Rgb, RgbImage};
use rlx_core::weight_map::WeightMap;
use rlx_segformer::postprocess::color;
use rlx_segformer::{
    Head, Preprocess, Resampler, Resize, Segformer, SegformerConfig, Segmentation, open_image,
    weights,
};
use serde_json::{Value, json};

const MODELS: [&str; 3] = ["segmentation", "three_stages", "classification"];

fn fixture(name: &str) -> Reference {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    Reference::open(&dir.join(format!("{name}.safetensors")))
}

type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

fn tensors(r: &Reference) -> Tensors {
    let names: Vec<String> = r.tensors().names().iter().map(|k| k.to_string()).collect();
    names
        .iter()
        .filter_map(|k| {
            let name = k.strip_prefix("w.")?.to_string();
            let shape = r.shape(k);
            let data = if name == weights::UNUSED {
                vec![0.0]
            } else {
                r.floats(k)
            };
            Some((name, (data, shape)))
        })
        .collect()
}

fn config(r: &Reference) -> SegformerConfig {
    SegformerConfig::from_json(&r.meta("config")).expect("config")
}

fn load(r: &Reference, w: Tensors, pre: &Value, batch: usize) -> anyhow::Result<Segformer> {
    let pre = Preprocess::from_json(pre).expect("preprocessor");
    Segformer::builder()
        .batch(batch)
        .build_from(config(r), pre, &mut WeightMap::from_tensors(w))
}

#[test]
fn logits_match_the_reference() {
    for name in MODELS {
        let r = fixture(name);
        for batch in [1, 2, 4] {
            let mut m = load(&r, tensors(&r), &json!({}), batch).expect("build");
            // the second size recompiles the same model
            for i in (0..).take_while(|i| r.has(&format!("pixels_{i}"))) {
                let s = r.shape(&format!("pixels_{i}"));
                let y = m
                    .run_pixels(&r.floats(&format!("pixels_{i}")), [s[2], s[3]])
                    .expect("run");
                let key = format!("logits_{i}");
                let mut shape = vec![y.n, y.classes];
                if r.shape(&key).len() == 4 {
                    shape.extend(y.grid);
                }
                assert_eq!(shape, r.shape(&key), "{name}");
                let e = relative(&y.data, &r.floats(&key));
                eprintln!("{name} batch {batch} {s:?}: {e:.1e}");
                // the config's unused layer_norm_eps, 1e-6, would give 6e-6
                assert!(e < 2e-6, "{name} batch {batch} {s:?}: {e}");
            }
        }
    }
}

/// A missing, misshapen or unknown tensor is an error; the one unread tensor is named.
#[test]
fn checkpoint_errors() {
    for name in MODELS {
        let r = fixture(name);
        let want = weights::tensors(&config(&r));
        let have = tensors(&r);
        for (k, s) in &want {
            assert_eq!(&have[k].1, s, "{name} {k}");
        }
        let unread: Vec<&String> = have
            .keys()
            .filter(|k| !want.iter().any(|w| w.0 == **k))
            .collect();
        assert!(unread.iter().all(|k| *k == weights::UNUSED), "{unread:?}");
        let fails = |f: &dyn Fn(&mut Tensors)| {
            let mut w = tensors(&r);
            f(&mut w);
            load(&r, w, &json!({}), 1)
                .err()
                .map(|e| format!("{e:#}"))
                .unwrap_or_default()
        };
        for (key, _) in [&want[0], &want[want.len() / 2], &want[want.len() - 1]] {
            assert!(fails(&|w| drop(w.remove(key))).contains(key), "{name}");
            let grow = |w: &mut Tensors| w.get_mut(key).expect("key").1.push(1);
            assert!(fails(&grow).contains(key), "{name}");
        }
        let extra = |w: &mut Tensors| drop(w.insert("other.weight".into(), (vec![0.0], vec![1])));
        assert!(fails(&extra).contains("other.weight"), "{name}");
    }
}

/// Names and shapes of published B0 to B5 checkpoints, by a hash of their headers.
#[test]
fn published_manifests() {
    let list = fixture("processing").meta("manifests");
    let list = list.as_array().expect("list");
    assert_eq!(list.len(), 6);
    for m in list {
        let c = SegformerConfig::from_json(&m[1]).unwrap_or_else(|e| panic!("{}: {e:#}", m[0]));
        let mut lines: Vec<String> = weights::tensors(&c)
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
        let got = json!([lines.len(), format!("{hash:016x}")]);
        assert_eq!(got, json!([m[2], m[3]]), "{}", m[0]);
    }
}

#[test]
fn preprocessing_matches_the_reference() {
    let r = fixture("processing");
    let cases = r.meta("cases");
    let cases = cases.as_array().expect("cases");
    assert_eq!(cases.len(), 6);
    for (i, c) in cases.iter().enumerate() {
        let mut p = Preprocess::from_json(c).expect("config");
        for j in 0..3 {
            let (rgb, s) = r.bytes(&format!("rgb_{j}"));
            for (name, how) in [
                ("torchvision", Resampler::Torchvision),
                ("pillow", Resampler::Pillow),
            ] {
                p.resampler = how;
                let (got, to) = p.apply(&rgb, s[0], s[1]).expect("image");
                let key = format!("{name}_{i}_{j}");
                if !r.has(&key) {
                    assert!(name == "pillow" && i >= 2);
                    continue;
                }
                assert_eq!([3, to[0], to[1]], r.shape(&key)[..], "{c}, {s:?}");
                let e = relative(&got, &r.floats(&key));
                // one 8-bit level is 1e-3 or more
                assert!(e < 1e-6, "{key} {c}, {s:?}: {e}");
            }
            let (map, s) = r.bytes(&format!("labels_{j}"));
            let map: Vec<u32> = map.into_iter().map(u32::from).collect();
            let (got, to) = p.labels(&map, s[0], s[1]).expect("labels");
            let (want, shape) = r.bytes(&format!("reduced_{i}_{j}"));
            assert_eq!(to[..], shape[..]);
            assert!(got.into_iter().eq(want.into_iter().map(u32::from)), "{c}");
        }
    }
}

#[test]
fn postprocessing_matches_the_reference() {
    let r = fixture("processing");
    let cases: Vec<[usize; 4]> = serde_json::from_value(r.meta("post")).expect("cases");
    assert_eq!(cases.len(), 4);
    for (i, [h, w, th, tw]) in cases.into_iter().enumerate() {
        let y = r.floats(&format!("post_{i}"));
        let got = Segmentation::from_logits(&y, 6, [h, w], [th, tw]).expect("logits");
        let (want, _) = r.bytes(&format!("post_map_{i}"));
        let want: Vec<u32> = want.into_iter().map(u32::from).collect();
        assert_eq!(got.classes, want, "{h}x{w} to {th}x{tw}");
        assert_eq!((got.height, got.width), (th, tw));
    }
    assert!(Segmentation::from_logits(&[0.0; 5], 2, [1, 3], [1, 3]).is_err());
}

/// Images of different sizes in one call: the same maps as one by one, at each image's
/// own size.
#[test]
fn segments_mixed_sizes() {
    let r = fixture("segmentation");
    let img = |w: u32, h: u32, v: u8| {
        let f = move |x, y| Rgb([(x * y) as u8 ^ v, (x * x) as u8, (y * y * 3) as u8]);
        DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, f))
    };
    let images = [img(90, 60, 9), img(91, 60, 200), img(50, 70, 30)];
    let pre = json!({"size": {"shortest_edge": 40}});
    let mut m = load(&r, tensors(&r), &pre, 2).expect("build");
    let all = m.segment(&images).expect("segment");
    assert_eq!(all.len(), 3);
    for (im, a) in images.iter().zip(&all) {
        assert_eq!(
            (im.width() as usize, im.height() as usize),
            (a.width, a.height)
        );
        let one = load(&r, tensors(&r), &pre, 1)
            .expect("build")
            .segment(std::slice::from_ref(im))
            .expect("segment");
        // float noise between batch sizes may flip a pixel on a class border
        let off = one[0]
            .classes
            .iter()
            .zip(&a.classes)
            .filter(|(a, b)| a != b);
        assert!(off.count() <= 2);
        assert!(a.shares().len() > 1, "a constant map tests nothing");
    }
    assert!(m.classify(&images, 1).is_err(), "no classifier");
    assert!(m.run_pixels(&[0.0; 7], [32, 32]).is_err());
    // stage 0 pools 8x8, so it needs 8 tokens a side
    let e = m
        .run_pixels(&[0.0; 3 * 24 * 64], [24, 64])
        .expect_err("small");
    assert!(format!("{e:#}").contains("too small"), "{e:#}");
}

#[test]
fn classifies() {
    let r = fixture("classification");
    let im = DynamicImage::ImageRgb8(RgbImage::from_fn(60, 40, |x, y| {
        Rgb([(x * 4) as u8, (y * 6) as u8, 90])
    }));
    let images = [im.clone(), im.rotate90(), im];
    let pre = json!({"size": {"height": 32, "width": 48}});
    let mut m = load(&r, tensors(&r), &pre, 2).expect("build");
    let best = m.classify(&images, 3).expect("classify");
    assert_eq!(best.len(), 3);
    assert_eq!(best[0][0].class, best[2][0].class);
    for b in &best {
        assert_eq!(b.len(), 3);
        assert!(b.windows(2).all(|w| w[0].score >= w[1].score));
        assert_eq!(b[0].label, format!("LABEL_{}", b[0].class));
    }
    let all = &m.classify(&images[..1], 9).expect("classify")[0];
    let sum: f32 = all.iter().map(|p| p.score).sum();
    assert!(all.len() == 5 && (sum - 1.0).abs() < 1e-6);
    assert!(m.segment(&images).is_err(), "no decode head");
}

#[test]
fn configs() {
    let base = json!({
        "model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"],
        "id2label": {"0": "wall", "1": "sky"}
    });
    let get = |v: &Value| SegformerConfig::from_json(v);
    let c = get(&base).expect("the defaults are B0");
    assert_eq!(
        (c.num_classes, c.head),
        (2, Head::Segmentation { width: 256 })
    );
    assert_eq!((c.label(1), c.label(9)), ("sky".into(), "class 9".into()));
    let s = c.stages[2];
    assert_eq!((s.width, s.heads, s.reduction, s.mlp), (160, 5, 2, 640));
    assert_eq!(
        c.grids([512, 1024]).expect("grids"),
        [[128, 256], [64, 128], [32, 64], [16, 32]]
    );
    assert!(c.grids([28, 64]).is_err());
    for (k, x) in [
        ("model_type", json!("vit")),
        ("architectures", json!(["SegformerModel"])),
        ("hidden_act", json!("relu")),
        ("num_channels", json!(4)),
        ("depths", json!([2, 2, 2])),
        ("num_encoder_blocks", json!(5)),
        ("num_attention_heads", json!([1, 2, 7, 8])),
        ("sr_ratios", json!([8, 4, 2, 0])),
        ("mlp_ratios", json!([4, 4, 4, 2.5])),
        ("id2label", json!({"0": "a", "2": "b"})),
    ] {
        let mut v = base.clone();
        v[k] = x.clone();
        assert!(get(&v).is_err(), "{k} = {x}");
    }
}

#[test]
fn preprocessor_configs() {
    let get = |v: &Value| Preprocess::from_json(v);
    // the file of nvidia/segformer-b0-finetuned-ade-512-512
    let old = get(&json!({
        "do_normalize": true, "do_resize": true,
        "feature_extractor_type": "SegformerFeatureExtractor",
        "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
        "reduce_labels": true, "resample": 2, "size": 512
    }))
    .expect("config");
    let mut new = get(&json!({"do_reduce_labels": true})).expect("config");
    assert_eq!(old, new);
    assert_eq!(old.resize, Resize::Exact([512, 512]));
    new.reduce_labels = false;
    let both = json!({"do_reduce_labels": false, "reduce_labels": true});
    assert_eq!(get(&both).expect("config"), new);
    assert_eq!(
        get(&json!({"size": [3, 5]})).expect("config").resize,
        Resize::Exact([3, 5])
    );
    for v in [
        json!({"image_processor_type": "ViTImageProcessor"}),
        json!({"size": {"height": 5}}),
        json!({"size": {"height": 5, "width": 5, "depth": 5}}),
        json!({"size": 0}),
        json!({"size": 7.5}),
        json!({"resample": 0}),
        json!({"do_center_crop": true}),
        json!({"do_pad": true}),
        json!({"do_resize": "yes"}),
        json!({"image_std": [1, 0, 1]}),
        json!({"rescale_factor": 0}),
    ] {
        assert!(get(&v).is_err(), "{v}");
    }
    // a strip that would shrink to nothing
    let p = get(&json!({"size": {"max_height": 10, "max_width": 10}})).expect("config");
    assert!(p.output_size([1, 1000]).is_err());
}

#[test]
fn pictures() {
    let map = Segmentation {
        height: 2,
        width: 3,
        classes: vec![0, 4, 4, 4, 1, 1],
    };
    let shares = map.shares();
    assert_eq!(shares.iter().map(|s| s.0).collect::<Vec<_>>(), [4, 1, 0]);
    assert!((shares[0].1 - 0.5).abs() < 1e-12);
    let labels = map.label_image().expect("labels").to_luma8();
    assert_eq!((labels.width(), labels.height()), (3, 2));
    assert_eq!(labels.as_raw()[..], [0, 4, 4, 4, 1, 1]);
    let photo = RgbImage::from_pixel(3, 2, Rgb([100, 0, 255]));
    assert_eq!(map.overlay(&photo, 0.0).expect("overlay"), photo);
    let full = map.overlay(&photo, 1.0).expect("overlay");
    assert_eq!(full.get_pixel(1, 0).0, color(4));
    let half = map.overlay(&photo, 0.5).expect("overlay");
    // class 0 is VOC's first colour after black, (128, 0, 0)
    assert_eq!(half.get_pixel(0, 0).0, [114, 0, 128]);
    assert!(map.overlay(&RgbImage::new(2, 3), 0.5).is_err());
    let all: std::collections::HashSet<_> = (0..255).map(color).collect();
    assert_eq!(all.len(), 255);
    let wide = Segmentation {
        height: 1,
        width: 1,
        classes: vec![300],
    };
    assert_eq!(
        wide.label_image().expect("labels").to_luma16().as_raw()[..],
        [300]
    );
}

/// The CLI end to end on a checkpoint folder.
#[test]
fn command_line() {
    let dir = std::env::temp_dir().join(format!("rlx-segformer-{}", std::process::id()));
    let (model, out) = (dir.join("model"), dir.join("out"));
    std::fs::create_dir_all(&model).expect("temp dir");
    let r = fixture("segmentation");
    let w = tensors(&r);
    let bytes: HashMap<&String, Vec<u8>> = w
        .iter()
        .map(|(k, (v, _))| (k, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = w.iter().map(|(k, (_, s))| {
        let f32 = safetensors::Dtype::F32;
        let v = safetensors::tensor::TensorView::new(f32, s.clone(), &bytes[k]);
        (k.as_str(), v.expect("view"))
    });
    let st = safetensors::serialize(views, None).expect("serialize");
    std::fs::write(model.join("model.safetensors"), st).expect("write");
    let config = r.meta("config").to_string();
    std::fs::write(model.join("config.json"), config).expect("write");
    let pre = r#"{"size": 64, "feature_extractor_type": "SegformerFeatureExtractor"}"#;
    std::fs::write(model.join("preprocessor_config.json"), pre).expect("write");
    let photo = dir.join("photo.png");
    RgbImage::from_fn(50, 40, |x, y| Rgb([(x * 5) as u8, (y * 6) as u8, 70]))
        .save(&photo)
        .expect("write");
    let text = |p: &PathBuf| p.to_str().expect("path").to_string();
    let args = |more: &[&str]| -> Vec<String> {
        let mut a = vec![
            "--model-dir".into(),
            text(&model),
            "--image".into(),
            text(&photo),
        ];
        a.extend(["--out-dir".into(), text(&out)]);
        a.extend(more.iter().map(|s| s.to_string()));
        a
    };
    rlx_segformer::cli::run(&args(&["--size", "48x64"])).expect("run");
    let labels = image::open(out.join("photo.labels.png")).expect("labels");
    let over = image::open(out.join("photo.overlay.png")).expect("overlay");
    for im in [&labels, &over] {
        assert_eq!((im.width(), im.height()), (50, 40));
    }
    let mut m = Segformer::builder()
        .model_dir(&model)
        .size([48, 64])
        .build()
        .expect("build");
    let map = &m
        .segment(&[open_image(&photo).expect("photo")])
        .expect("run")[0];
    assert_eq!(
        labels.to_luma8(),
        map.label_image().expect("labels").to_luma8()
    );
    for bad in [
        ["--size", "0x9"],
        ["--alpha", "2"],
        ["--resize", "cv2"],
        ["--image", &text(&photo)],
    ] {
        assert!(rlx_segformer::cli::run(&args(&bad)).is_err(), "{bad:?}");
    }
    std::fs::remove_dir_all(&dir).expect("temp dir");
}
