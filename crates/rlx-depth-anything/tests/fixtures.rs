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

//! Tiny random models of every variant against transformers, and the behaviour that
//! needs no checkpoint.

mod common;

use std::collections::HashMap;
use std::path::PathBuf;

use common::{Reference, relative};
use rlx_depth_anything::config::Reassemble;
use rlx_depth_anything::graph::{self, positions, tensors, unused_reason};
use rlx_depth_anything::{
    Depth, DepthAnything, DepthAnythingConfig, DepthKind, Preprocess, Resampler, Weights,
};
use serde_json::{Value, json};

const MODELS: [&str; 3] = ["relative", "metric", "swiglu"];

fn fixture(name: &str) -> Reference {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    Reference::open(&dir.join(format!("{name}.safetensors")))
}

type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

fn weights(r: &Reference) -> Tensors {
    let names: Vec<String> = r.tensors().names().iter().map(|s| s.to_string()).collect();
    names
        .iter()
        .filter_map(|k| {
            let name = k.strip_prefix("w.")?.to_string();
            Some((name, (r.floats(k), r.shape(k))))
        })
        .collect()
}

fn config(r: &Reference) -> DepthAnythingConfig {
    DepthAnythingConfig::from_json(&r.meta("config")).expect("config")
}

fn load(cfg: &DepthAnythingConfig, w: Tensors) -> anyhow::Result<DepthAnything> {
    let p = Preprocess::from_json(&json!({"ensure_multiple_of": cfg.backbone.patch}))?;
    DepthAnything::builder().build_from(cfg.clone(), p, Weights::from_tensors(w))
}

fn sizes(r: &Reference) -> impl Iterator<Item = (usize, [usize; 2])> {
    (0..)
        .map_while(|i| {
            let key = format!("pixels_{i}");
            r.has(&key).then(|| r.shape(&key))
        })
        .map(|s| [s[2], s[3]])
        .enumerate()
}

fn flat(maps: &[Depth]) -> Vec<f32> {
    maps.iter().flat_map(|m| m.data.clone()).collect()
}

/// The position table's own grid, wide, tall and cut inputs; one of them a batch.
#[test]
fn depth_matches_the_reference() {
    for name in MODELS {
        let r = fixture(name);
        let mut m = load(&config(&r), weights(&r)).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        // twice: compiled, then from the cache or compiled again after eviction
        for round in 0..2 {
            for (i, size) in sizes(&r) {
                let y = m
                    .run_pixels(&r.floats(&format!("pixels_{i}")), size)
                    .expect("run");
                let want = r.shape(&format!("depth_{i}"));
                assert_eq!([y.len(), y[0].height, y[0].width], want[..], "{name} {i}");
                let e = relative(&flat(&y), &r.floats(&format!("depth_{i}")));
                eprintln!("{name} {size:?} round {round}: {e:.1e}");
                assert!(e < 1e-5, "{name} {size:?}: {e}");
            }
        }
    }
}

#[test]
fn positions_match_the_reference() {
    for name in MODELS {
        let r = fixture(name);
        let v = config(&r).backbone;
        let table = r.floats("w.backbone.embeddings.position_embeddings");
        for (i, [h, w]) in sizes(&r) {
            let got = positions(&v, &table, [h / v.patch, w / v.patch]);
            let e = relative(&got, &r.floats(&format!("pos_{i}")));
            assert!(e < 1e-6, "{name} {h}x{w}: {e}");
        }
    }
}

#[test]
fn a_batch_equals_its_images() {
    let r = fixture("metric");
    let mut m = load(&config(&r), weights(&r)).expect("load");
    let (px, s) = (r.floats("pixels_1"), r.shape("pixels_1"));
    let size = [s[2], s[3]];
    let both = m.run_pixels(&px, size).expect("run");
    assert_eq!(both.len(), 2);
    for (one, want) in px.chunks_exact(px.len() / 2).zip(&both) {
        let y = m.run_pixels(one, size).expect("run");
        assert!(relative(&y[0].data, &want.data) < 1e-6);
    }
}

/// A missing, misshapen or unknown tensor is an error; the graph reads exactly the
/// listed ones; the rest is on the list of unused ones with a reason.
#[test]
fn every_tensor_counts() {
    for name in MODELS {
        let r = fixture(name);
        let cfg = config(&r);
        let want = tensors(&cfg);
        let all = weights(&r);
        let have = all.clone();
        for (k, s) in &want {
            assert_eq!(&have[k].1, s, "{name} {k}");
        }
        let unread: Vec<&String> = have
            .keys()
            .filter(|k| !want.iter().any(|w| w.0 == **k))
            .collect();
        assert!(!unread.is_empty(), "{name}");
        for k in unread {
            assert!(unused_reason(&cfg, k).is_some(), "{name} {k}");
        }
        let side = cfg.backbone.patch * 3;
        let built =
            graph::build(&cfg, &Weights::from_tensors(have), 1, [side, side]).expect("build");
        let names: Vec<&String> = want.iter().map(|w| &w.0).collect();
        assert_eq!(built.read.iter().collect::<Vec<_>>(), names, "{name}");

        let fails = |f: &dyn Fn(&mut Tensors)| {
            let mut w = all.clone();
            f(&mut w);
            load(&cfg, w)
                .err()
                .map(|e| format!("{e:#}"))
                .unwrap_or_default()
        };
        for (key, _) in &want {
            assert!(
                fails(&|w| drop(w.remove(key))).contains(key),
                "{name} {key}"
            );
        }
        let key = &want[want.len() / 2].0;
        assert!(
            fails(&|w| w.get_mut(key).expect("key").1.push(1)).contains(key),
            "{name}"
        );
        for extra in ["other.weight", "backbone.encoder.layer.9.norm1.weight"] {
            let add = |w: &mut Tensors| drop(w.insert(extra.into(), (vec![0.0], vec![1])));
            assert!(fails(&add).contains(extra), "{name}");
        }
    }
}

/// The `config.json` of depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf,
/// without its null and metadata entries.
fn released() -> Value {
    json!({
        "architectures": ["DepthAnythingForDepthEstimation"],
        "backbone": null,
        "backbone_config": {
            "architectures": ["Dinov2Model"], "hidden_size": 384, "image_size": 518,
            "model_type": "dinov2", "num_attention_heads": 6,
            "out_features": ["stage3", "stage6", "stage9", "stage12"],
            "out_indices": [3, 6, 9, 12], "patch_size": 14, "reshape_hidden_states": false,
        },
        "backbone_kwargs": null, "depth_estimation_type": "metric",
        "fusion_hidden_size": 64, "head_hidden_size": 32, "head_in_index": -1,
        "initializer_range": 0.02, "max_depth": 20, "model_type": "depth_anything",
        "neck_hidden_sizes": [48, 96, 192, 384], "patch_size": 14,
        "reassemble_factors": [4, 2, 1, 0.5], "reassemble_hidden_size": 384,
        "use_pretrained_backbone": false, "use_timm_backbone": false,
    })
}

#[test]
fn config_values() {
    let c = DepthAnythingConfig::from_json(&released()).expect("config");
    assert_eq!(c.backbone.taps, [3, 6, 9, 12]);
    assert_eq!(
        (c.backbone.depth, c.backbone.mlp, c.backbone.grid),
        (12, 1536, 37)
    );
    assert_eq!(c.neck[3], (384, Reassemble::Down(2)));
    assert_eq!(
        (c.kind, c.max_depth, c.head_in),
        (DepthKind::Metric, 20.0, 3)
    );

    // everything left out: transformers' defaults, the V1 small model
    let d =
        DepthAnythingConfig::from_json(&json!({"model_type": "depth_anything"})).expect("defaults");
    assert_eq!(d.backbone.taps, [9, 10, 11, 12]);
    assert_eq!((d.kind, d.max_depth), (DepthKind::Relative, 1.0));
    assert_eq!(
        (d.neck, d.backbone.grid, d.backbone.width),
        (c.neck, 37, 384)
    );

    let v = config(&fixture("swiglu"));
    assert_eq!((v.head_in, v.backbone.taps), (2, vec![0, 1, 3, 4]));
}

#[test]
fn unsupported_configs_are_errors() {
    for (key, value) in [
        ("model_type", json!("prompt_depth_anything")),
        ("backbone", json!("vit_small_patch14_dinov2")),
        ("use_timm_backbone", json!(true)),
        ("patch_size", json!(16)),
        ("reassemble_hidden_size", json!(768)),
        ("reassemble_factors", json!([4, 2, 1])),
        ("reassemble_factors", json!([4, 2.5, 1, 0.5])),
        ("neck_hidden_sizes", json!([48, 96, 192])),
        ("head_in_index", json!(4)),
        ("depth_estimation_type", json!("disparity")),
        ("max_depth", json!("far")),
        ("max_depth", json!(0)),
        ("backbone_config.model_type", json!("dinov2_with_registers")),
        ("backbone_config.hidden_act", json!("relu")),
        ("backbone_config.num_channels", json!(4)),
        ("backbone_config.image_size", json!([518, 700])),
        ("backbone_config.num_attention_heads", json!(5)),
        ("backbone_config.reshape_hidden_states", json!(true)),
        ("backbone_config.out_indices", json!([3, 6, 9, 11])),
        (
            "backbone_config.out_features",
            json!(["stage3", "stage6", "stage9", "stage13"]),
        ),
    ] {
        let mut c = released();
        let at = match key.split_once('.') {
            Some((a, b)) => &mut c[a][b],
            None => &mut c[key],
        };
        *at = value.clone();
        assert!(DepthAnythingConfig::from_json(&c).is_err(), "{key} {value}");
    }
}

#[test]
fn preprocessing_matches_the_reference() {
    let r = fixture("processing");
    for (c, case) in r
        .meta("cases")
        .as_array()
        .expect("cases")
        .iter()
        .enumerate()
    {
        for (kind, resampler) in [
            ("torchvision", Resampler::Torchvision),
            ("pillow", Resampler::Pillow),
        ] {
            let mut p = Preprocess::from_json(case).expect("processor");
            p.resampler = resampler;
            for i in 0..3 {
                let (rgb, h, w) = r.rgb(&format!("rgb_{i}"));
                let key = format!("case_{c}_{kind}_{i}");
                let (got, [oh, ow]) = p.apply(&rgb, h, w).expect("image");
                assert_eq!(vec![3, oh, ow], r.shape(&key), "{key}");
                let e = relative(&got, &r.floats(&key));
                assert!(e < 1e-6, "{key}: {e}");
            }
        }
    }
}

#[test]
fn network_sizes_match_the_reference() {
    let p = Preprocess::from_json(&json!({
        "size": {"height": 518, "width": 518}, "keep_aspect_ratio": true, "ensure_multiple_of": 14,
    }))
    .expect("processor");
    let sizes = fixture("processing").meta("sizes");
    let sizes = sizes.as_array().expect("sizes");
    assert_eq!(sizes.len(), 9);
    for s in sizes {
        let n = |i: usize| s[i].as_u64().expect("side") as usize;
        assert_eq!(
            p.output_size(n(0), n(1)).expect("size"),
            [n(2), n(3)],
            "{s}"
        );
    }
    let mut squash = p.clone();
    squash.size = Some([6, 518]);
    squash.keep_aspect_ratio = false;
    assert!(squash.output_size(100, 100).is_err());
}

#[test]
fn unsupported_processors_are_errors() {
    for p in [
        json!({"image_processor_type": "ViTImageProcessor"}),
        json!({"do_pad": true, "size_divisor": 14}),
        json!({"resample": 1}),
        json!({"size": {"shortest_edge": 518}}),
        json!({"image_std": [1, 0, 1]}),
        json!({"ensure_multiple_of": 0}),
    ] {
        assert!(Preprocess::from_json(&p).is_err(), "{p}");
    }
}

#[test]
fn post_processing_matches_the_reference() {
    let r = fixture("processing");
    let s = r.shape("depth");
    let depth = Depth {
        height: s[0],
        width: s[1],
        data: r.floats("depth"),
    };
    for i in 0..4 {
        let key = format!("post_{i}");
        let s = r.shape(&key);
        let got = depth.resized(s[0], s[1]);
        let e = relative(&got.data, &r.floats(&key));
        assert!(e < 1e-6, "{key}: {e}");
    }
}

#[test]
fn sixteen_bit_images() {
    let d = Depth {
        height: 1,
        width: 4,
        data: vec![-0.5, 0.0, 1.2346, 80.0],
    };
    assert_eq!(d.range(), (-0.5, 80.0));
    assert_eq!(d.to_luma16(0.0, 1000.0).into_raw(), [0, 0, 1235, 65535]);
}

/// The command on a tiny model saved as a folder: both files, and their contents.
#[test]
fn command_line() {
    let r = fixture("metric");
    let dir = std::env::temp_dir().join(format!("rlx-depth-anything-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let t = r.tensors();
    let model = t
        .tensors()
        .into_iter()
        .filter_map(|(k, v)| Some((k.strip_prefix("w.")?.to_string(), v)));
    std::fs::write(
        path("model.safetensors"),
        safetensors::serialize(model, None).expect("serialize"),
    )
    .expect("write");
    std::fs::write(path("config.json"), r.meta("config").to_string()).expect("write");
    let p = json!({"size": {"height": 20, "width": 20}, "keep_aspect_ratio": true, "ensure_multiple_of": 4});
    std::fs::write(path("preprocessor_config.json"), p.to_string()).expect("write");
    let (rgb, h, w) = fixture("processing").rgb("rgb_0");
    let im = image::RgbImage::from_raw(w as u32, h as u32, rgb.clone()).expect("image");
    im.save(path("in.png")).expect("save");

    let run = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        rlx_depth_anything::cli::run(&args)
    };
    let (dir_s, input) = (dir.to_string_lossy().into_owned(), path("in.png"));
    let (png, raw) = (path("depth.png"), path("depth.f32"));
    let base = ["--model-dir", &dir_s, "--image", &input];
    run(&[&base[..], &["--out", &png, "--raw", &raw]].concat()).expect("run");

    let want = DepthAnything::builder()
        .model_dir(&dir)
        .build()
        .expect("load")
        .predict_rgb(&rgb, h, w)
        .expect("predict");
    let bytes = std::fs::read(&raw).expect("raw");
    let got: Vec<f32> = bytes
        .as_chunks()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(got, want.data);
    let image = image::open(&png).expect("png");
    let image = image.as_luma16().expect("16-bit grey");
    assert_eq!(*image, want.to_luma16(0.0, 1000.0));

    run(&[&base[..], &["--out", &png, "--normalize"]].concat()).expect("run");
    let image = image::open(&png).expect("png");
    let px = image.as_luma16().expect("16-bit grey").as_raw();
    assert_eq!((px.iter().min(), px.iter().max()), (Some(&0), Some(&65535)));

    assert!(run(&base[..2]).is_err());
    assert!(run(&[&base[..], &["--normalize", "--png-scale", "100"]].concat()).is_err());
    std::fs::remove_dir_all(&dir).expect("cleanup");
}
