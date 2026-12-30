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

//! Files and requests: the command line, both layouts, half precision, and what is refused.

mod common;

use std::path::Path;

use common::*;
use half::f16;
use rlx_runtime::Device;
use rlx_sdxl::{Checkpoint, Files, Hold, Model, Prediction, Request, SchedulerConfig, Sdxl, cli};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::{Value, json};

fn run(args: &[&str]) -> Result<(), String> {
    let args: Vec<String> = args.iter().map(ToString::to_string).collect();
    cli::run(&args).map_err(|e| format!("{e:#}"))
}

fn pixels(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().to_rgb8().into_raw()
}

/// The arguments of the case "plain" of the pipeline fixture.
const PLAIN: [&str; 12] = [
    "--prompt",
    "fox",
    "--steps",
    "3",
    "--width",
    "56",
    "--height",
    "80",
    "--seed",
    "100",
    "--guidance",
    "5",
];

fn draw(model: &Path, more: &[&str], out: &Path) -> Result<(), String> {
    let (model, out) = (model.to_str().unwrap(), out.to_str().unwrap());
    let args = ["--model", model, "--output", out];
    run(&[&args, &PLAIN[..], more].concat())
}

/// Write tensors in f16.
fn write_half(path: &Path, tensors: &Tensors) {
    let half = |v: &Vec<f32>| -> Vec<u8> {
        let bytes = v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes());
        bytes.collect()
    };
    let all: Vec<_> = tensors.iter().map(|(n, (s, v))| (n, s, half(v))).collect();
    let views = all.iter().map(|(n, s, b)| {
        let view = TensorView::new(Dtype::F16, s.to_vec(), b).unwrap();
        (n.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, path).unwrap();
}

#[test]
fn command_line() {
    let want = Reference::new(PIPELINE).bytes("plain");
    let dir = TempDir::new();
    let out = dir.join("out.png");
    write_model(&dir.join("layout"), false);
    draw(&dir.join("layout"), &[], &out).unwrap();
    let layout = pixels(&out);
    let (max, mean) = pixel_diff(&layout, &want);
    assert!(max <= 1 && mean < 0.01, "{max} {mean}");

    // The single file of the original code gives the same but for another second text encoder:
    // the made weights go by the name. With that of the layout the picture is the same.
    write_single(&dir.join("single"));
    let single = dir.join("single/model.safetensors");
    let config = dir.join("single/config");
    let second = dir.join("layout/text_encoder_2");
    let more = [
        "--config",
        config.to_str().unwrap(),
        "--text-encoder-2",
        second.to_str().unwrap(),
    ];
    draw(&single, &more, &out).unwrap();
    assert_eq!(pixels(&out), layout);
    draw(&single, &more[..2], &out).unwrap();
    assert_ne!(pixels(&out), layout);

    // Several pictures are numbered, and each is as if drawn alone.
    draw(
        &dir.join("layout"),
        &["--count", "2", "--prompt", "dog"],
        &out,
    )
    .unwrap();
    assert_eq!(pixels(&dir.join("out-1.png")), layout);
    let four: Vec<_> = (1..=4)
        .map(|i| pixels(&dir.join(&format!("out-{i}.png"))))
        .collect();
    assert!(four[1] != four[0] && four[2] != four[0] && four[3] != four[2]);
    assert!(!dir.join("out-5.png").exists());
}

/// f16 files stay f16 in memory and give what the same values give in f32.
#[test]
fn half_precision() {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let full = dir.join("unet/diffusion_pytorch_model.safetensors");
    let half = dir.join("unet/diffusion_pytorch_model.fp16.safetensors");
    let tensors = weights(UNET, "base");
    write_half(&half, &tensors);
    let name = "down_blocks.0.resnets.0.conv1.weight";
    let held = |hold: Hold| {
        let files = Files {
            model: Some(dir.0.clone()),
            ..Files::default()
        };
        let m = Model::open(&files, hold, &mut |_| ()).unwrap();
        m.unet_weights.held(name).unwrap()
    };
    // With both there, the full precision is taken.
    assert_eq!(held(Hold::Stored), rlx_ir::DType::F32);
    std::fs::remove_file(&full).unwrap();
    assert_eq!(held(Hold::Stored), rlx_ir::DType::F16);
    assert_eq!(held(Hold::F32), rlx_ir::DType::F32);

    let out = dir.join("out.png");
    draw(&dir.0, &[], &out).unwrap();
    let kept = pixels(&out);
    draw(&dir.0, &["--f32"], &out).unwrap();
    let (max, _) = pixel_diff(&pixels(&out), &kept);
    assert!(max <= 1, "{max}");
    // f32 rounded to f16 when it is loaded is the same as rounded in the file, but for the
    // text encoders, which are now rounded too.
    std::fs::remove_file(&half).unwrap();
    write_safetensors(&full, &tensors);
    draw(&dir.0, &["--f16"], &out).unwrap();
    let (max, _) = pixel_diff(&pixels(&out), &kept);
    assert!(max <= 3, "{max}");
}

#[test]
fn shards() {
    let dir = TempDir::new();
    let tensors = weights(UNET, "base");
    let (mut a, mut b) = (Tensors::new(), Tensors::new());
    let mut map = serde_json::Map::new();
    for (i, (n, t)) in tensors.iter().enumerate() {
        let part = if i % 2 == 0 { &mut a } else { &mut b };
        part.insert(n.clone(), t.clone());
        map.insert(n.clone(), json!(["a.safetensors", "b.safetensors"][i % 2]));
    }
    write_safetensors(&dir.join("a.safetensors"), &a);
    write_safetensors(&dir.join("b.safetensors"), &b);
    write_json(
        &dir.join("m.safetensors.index.json"),
        &json!({ "weight_map": map }),
    );
    let ck = Checkpoint::open(&dir.0).unwrap();
    assert_eq!(ck.names().count(), tensors.len());
    for (n, (shape, v)) in &tensors {
        assert_eq!(ck.shape(n).unwrap(), shape);
        assert_eq!(&ck.floats(n).unwrap(), v);
    }
    std::fs::remove_file(dir.join("b.safetensors")).unwrap();
    let e = Checkpoint::open(&dir.0).err().unwrap().to_string();
    assert!(e.contains("shard b.safetensors is missing"), "{e}");
}

fn error(files: &Files) -> String {
    let e = Model::open(files, Hold::Stored, &mut |_| ()).err();
    format!("{:#}", e.expect("this should fail"))
}

/// What opening the small model says after a change to the tensors of a part.
fn changed(part: &str, fixture: &[u8], key: &str, change: impl Fn(&mut Tensors)) -> String {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let mut tensors = weights(fixture, key);
    change(&mut tensors);
    let path = dir.join("changed.safetensors");
    write_safetensors(&path, &tensors);
    let mut files = Files {
        model: Some(dir.0.clone()),
        config: Some(dir.0.clone()),
        ..Files::default()
    };
    match part {
        "unet" => files.unet = Some(path),
        "vae" => files.vae = Some(path),
        _ => files.text_encoder = Some(path),
    }
    error(&files)
}

#[test]
fn wrong_tensors() {
    let name = "mid_block.attentions.0.proj_in.weight";
    let e = changed("unet", UNET, "base", |t| drop(t.remove(name)));
    assert!(e.contains(&format!("no tensor {name}")), "{e}");
    let e = changed("unet", UNET, "base", |t| {
        t.insert(name.into(), (vec![24, 12], vec![0.0; 288]));
    });
    assert!(e.contains("has shape [24, 12], expected [24, 24]"), "{e}");
    let e = changed("unet", UNET, "base", |t| {
        t.insert("controlnet.weight".into(), (vec![1], vec![0.0]));
    });
    assert!(
        e.contains("1 tensors of the unet") && e.contains("controlnet"),
        "{e}"
    );
    let e = changed("vae", VAE, "vae", |t| {
        drop(t.remove("encoder.conv_out.bias"));
    });
    assert!(e.contains("no tensor encoder.conv_out.bias"), "{e}");
    let e = changed("vae", VAE, "vae", |t| {
        t.insert("decoder.extra".into(), (vec![1], vec![0.0]));
        t.insert("model_ema.decay".into(), (vec![1], vec![0.0]));
    });
    assert!(
        e.contains("1 tensors of the vae") && e.contains("decoder.extra"),
        "{e}"
    );
    let e = changed("text", TEXT, "one", |t| {
        drop(t.remove("text_model.encoder.layers.1.mlp.fc1.bias"));
    });
    assert!(e.contains("layers.1.mlp.fc1.bias"), "{e}");
}

/// Without settings of its own a tokenizer pads as published: with the end token for the first
/// encoder and with 0 for the second.
#[test]
fn padding() {
    let dir = TempDir::new();
    write_single(&dir.0);
    let words = dir.join("config/tokenizer");
    for file in ["special_tokens_map.json", "tokenizer_config.json"] {
        let _ = std::fs::remove_file(words.join(file));
    }
    let model = Model::open(
        &Files {
            model: Some(dir.join("model.safetensors")),
            tokenizer: Some(words),
            config: Some(dir.join("config")),
            ..Files::default()
        },
        Hold::Stored,
        &mut |_| (),
    )
    .unwrap();
    let first = model.text.unwrap().tokenizer.encode("fox").unwrap().0;
    let second = model.text_2.tokenizer.encode("fox").unwrap().0;
    assert_eq!(first[..3], second[..3]);
    assert_eq!(first[2], 49407);
    assert!(first[3..] == [49407; 74] && second[3..] == [0; 74]);
}

#[test]
fn wrong_files() {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let model = Files {
        model: Some(dir.0.clone()),
        ..Files::default()
    };
    // Cut off, not a safetensors file, not there.
    let path = dir.join("unet/diffusion_pytorch_model.safetensors");
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
    assert!(error(&model).contains("is the download complete?"));
    for bad in [&b""[..], b"PK\x03\x04 this is a zip file", &bytes[..100]] {
        std::fs::write(&path, bad).unwrap();
        assert!(error(&model).contains("not a safetensors file"));
    }
    std::fs::remove_file(&path).unwrap();
    assert!(error(&model).contains("no .safetensors file"));
    // A header whose sizes do not fit its shapes.
    let header = r#"{"conv_in.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,4]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend([0; 4]);
    std::fs::write(&path, file).unwrap();
    assert!(error(&model).contains("malformed header entry"));
    // A LoRA is no model, and a single file needs a tokenizer.
    let made = made(&metadata(LORA, "files")["kohya"]);
    write_safetensors(&path, &made);
    assert!(error(&model).contains("no unet of SDXL in it"));

    write_single(&dir.join("single"));
    let e = error(&Files {
        model: Some(dir.join("single/model.safetensors")),
        ..Files::default()
    });
    assert!(e.contains("the settings are needed"), "{e}");
    // Notes on the training that some single files have.
    let noted = |notes: &[&str]| {
        let mut tensors = original();
        for n in notes {
            tensors.insert(n.to_string(), (vec![0], vec![]));
        }
        write_safetensors(&dir.join("single/noted.safetensors"), &tensors);
        Files {
            model: Some(dir.join("single/noted.safetensors")),
            config: Some(dir.join("single/config")),
            ..Files::default()
        }
    };
    let files = noted(&["v_pred", "ztsnr"]);
    let scheduler = Model::open(&files, Hold::Stored, &mut |_| ()).unwrap();
    let scheduler = scheduler.scheduler;
    assert!(scheduler.prediction == Prediction::Velocity && scheduler.zero_snr);
    assert!(error(&noted(&["edm_vpred.sigma_max"])).contains("EDM"));
    std::fs::remove_dir_all(dir.join("single/config/tokenizer")).unwrap();
    let e = error(&Files {
        model: Some(dir.join("single/model.safetensors")),
        config: Some(dir.join("single/config")),
        ..Files::default()
    });
    assert!(e.contains("no tokenizer"), "{e}");
}

/// Settings that change the network must not be passed over.
#[test]
fn wrong_settings() {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let model = Files {
        model: Some(dir.0.clone()),
        ..Files::default()
    };
    for (part, fixture, key, set, value, want) in [
        ("unet", UNET, "base", "in_channels", json!(9), "inpainting"),
        (
            "unet",
            UNET,
            "base",
            "use_linear_projection",
            json!(false),
            "use_linear_projection",
        ),
        (
            "unet",
            UNET,
            "base",
            "encoder_hid_dim",
            json!(8),
            "encoder_hid_dim",
        ),
        (
            "unet",
            UNET,
            "base",
            "norm_num_groups",
            json!(5),
            "channels in 5 groups",
        ),
        (
            "unet",
            UNET,
            "base",
            "attention_head_dim",
            json!([1, 2]),
            "for 3 levels",
        ),
        (
            "unet",
            UNET,
            "base",
            "layers_per_block",
            json!(-1),
            "layers_per_block",
        ),
        (
            "unet",
            UNET,
            "base",
            "block_out_channels",
            Value::Null,
            "block_out_channels",
        ),
        ("unet", UNET, "base", "norm_eps", json!("x"), "norm_eps"),
        ("unet", UNET, "base", "norm_eps", json!(0), "norm_eps"),
        (
            "vae",
            VAE,
            "vae",
            "latents_mean",
            json!([0.1]),
            "latents_mean",
        ),
        (
            "vae",
            VAE,
            "vae",
            "use_quant_conv",
            json!(false),
            "use_quant_conv",
        ),
        (
            "vae",
            VAE,
            "vae",
            "scaling_factor",
            json!(0),
            "scaling_factor",
        ),
        (
            "text_encoder",
            TEXT,
            "one",
            "model_type",
            json!("t5"),
            "expected clip_text_model",
        ),
        (
            "text_encoder",
            TEXT,
            "one",
            "max_position_embeddings",
            json!(64),
            "64 tokens",
        ),
    ] {
        let path = dir.join(part).join("config.json");
        let good = std::fs::read(&path).unwrap();
        let mut config = metadata(fixture, key)["config"].clone();
        config[set] = value;
        write_json(&path, &config);
        let e = error(&model);
        assert!(e.contains(want), "{set}: {e}");
        std::fs::write(&path, good).unwrap();
    }
    let index = dir.join("tokenizer/special_tokens_map.json");
    write_json(&index, &json!({ "pad_token": "x" }));
    assert!(error(&model).contains("padding with x"));

    let scheduler = |change: Value| {
        let mut c = json!({ "_class_name": "EulerDiscreteScheduler" });
        let c = c.as_object_mut().unwrap();
        c.extend(change.as_object().unwrap().clone());
        SchedulerConfig::from_json(c)
            .err()
            .map(|e| format!("{e:#}"))
    };
    assert_eq!(scheduler(json!({})), None);
    for (change, want) in [
        (json!({ "_class_name": "PNDMScheduler" }), "PNDMScheduler"),
        (json!({ "use_beta_sigmas": true }), "use_beta_sigmas"),
        (json!({ "solver_order": 3 }), "solver_order 3"),
        (
            json!({ "algorithm_type": "sde-dpmsolver++" }),
            "algorithm_type",
        ),
        (json!({ "beta_end": 2.0 }), "betas"),
        (json!({ "beta_schedule": "cosine" }), "beta_schedule"),
        (json!({ "prediction_type": "flow" }), "prediction_type"),
        (json!({ "num_train_timesteps": 1 }), "training steps"),
        (json!({ "steps_offset": "1" }), "steps_offset"),
        (json!({ "use_karras_sigmas": "yes" }), "use_karras_sigmas"),
        (json!({ "rescale_betas_zero_snr": 1 }), "zero_snr"),
        (json!({ "timestep_spacing": 3 }), "timestep_spacing"),
    ] {
        let e = scheduler(change).expect(want);
        assert!(e.contains(want), "{want}: {e}");
    }
}

/// What `save_pretrained` of diffusers 0.43 writes for DPM-Solver++: Python's JSON has -Infinity.
#[test]
fn scheduler_of_diffusers() {
    let dir = TempDir::new();
    let path = dir.join("scheduler_config.json");
    let read = |clip: &str, zero_snr: bool| {
        let text = format!(
            r#"{{"_class_name": "DPMSolverMultistepScheduler", "algorithm_type": "dpmsolver++",
            "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085,
            "final_sigmas_type": "zero", "flow_shift": 1.0, "lambda_min_clipped": {clip},
            "rescale_betas_zero_snr": {zero_snr}, "solver_order": 2, "solver_type": "midpoint",
            "trained_betas": null, "use_karras_sigmas": true, "variance_type": null}}"#
        );
        std::fs::write(&path, text).unwrap();
        SchedulerConfig::from_file(&path).map_err(|e| format!("{e:#}"))
    };
    let plain = read("null", false).unwrap();
    assert!(plain.karras);
    assert_eq!(read("-Infinity", false).unwrap(), plain);
    // Below the noise of any timestep it changes nothing; above it diffusers leaves steps out.
    assert_eq!(read("-5.1", false).unwrap(), plain);
    for (clip, zero_snr) in [("-5.1", true), ("-1.0", false), ("\"low\"", false)] {
        let e = read(clip, zero_snr).unwrap_err();
        assert!(e.contains("lambda_min_clipped"), "{clip}: {e}");
    }
}

#[test]
fn wrong_loras() {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let path = dir.join("lora.safetensors");
    let key = "lora_unet_mid_block_attentions_0_proj_in";
    let try_one = |list: &[(&str, &[usize])], note: Option<&str>| {
        let shapes = list.iter().map(|(n, s)| {
            let name = n.replace('$', key);
            (name.clone(), (s.to_vec(), synth(&name, s)))
        });
        let note = note.map(|n| ("lora_adapter_metadata", n.to_string()));
        write_with_note(&path, &shapes.collect(), note);
        error(&Files {
            model: Some(dir.0.clone()),
            loras: vec![(path.clone(), 1.0)],
            ..Files::default()
        })
    };
    let (down, up): ((&str, &[usize]), (&str, &[usize])) = (
        ("$.lora_down.weight", &[2, 24]),
        ("$.lora_up.weight", &[24, 2]),
    );
    let cases: [(&[(&str, &[usize])], &str); 8] = [
        (&[], "no layers"),
        (&[down], "only one half"),
        (&[down, ("$.lora_up.weight", &[24, 3])], "ranks 2 and 3"),
        (&[down, ("$.lora_up.weight", &[16, 2])], "for 24 outputs"),
        (
            &[("$.lora_down.weight", &[2, 9]), up],
            "made for another model",
        ),
        (&[down, up, ("$.dora_scale", &[24, 1])], "cannot"),
        (&[("$.hada_w1_a", &[24, 2])], "LoHa"),
        (
            &[
                ("lora_unet_x.lora_down.weight", &[2, 2]),
                ("lora_unet_x.lora_up.weight", &[2, 2]),
            ],
            "1 of 1 layers are not in this model: lora_unet_x",
        ),
    ];
    for (list, want) in cases {
        let e = try_one(list, None);
        let want = if want == "cannot" {
            "dora_scale is not of a LoRA"
        } else {
            want
        };
        assert!(e.contains(want), "{want}: {e}");
    }
    // Nothing in the first of three convolutions.
    let e = try_one(
        &[
            ("$.lora_down.weight", &[2, 0]),
            up,
            ("$.lora_mid.weight", &[2, 2, 3, 3]),
        ],
        None,
    );
    assert!(e.contains(key), "{e}");
    let e = try_one(&[down, up], Some(r#"{"unet.use_rslora": true}"#));
    assert!(e.contains("unet.use_rslora"), "{e}");
}

#[test]
fn wrong_requests() {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let out = dir.join("out.png");
    for (more, want) in [
        (&["--steps", "0"][..], "0 steps"),
        (&["--steps", "x"], "--steps x"),
        (&["--width", "57"], "57x80"),
        (&["--height", "0"], "56x0"),
        (&["--guidance", "nan"], "guidance NaN"),
        (
            &["--guidance", "1", "--negative-prompt", "x"],
            "no effect without guidance",
        ),
        (&["--guidance-rescale", "2"], "rescaled by 2"),
        (&["--strength", "0.5"], "needs --image"),
        (&["--refiner-start", "0.5"], "needs --refiner"),
        (&["--clip-skip", "2"], "layers skipped"),
        (&["--count", "0"], "--count 0"),
        (&["--scheduler", "heun"], "expected one of euler"),
        (&["--crop", "5"], "as in 1024x768"),
        (&["--lora", "none.safetensors=x"], "--lora x"),
        (
            &["--lora", "none.safetensors=0.5"],
            "none.safetensors: no such file",
        ),
        (&["--f16", "--f32"], "exclude"),
        (&["--sampler", "x"], "unknown argument --sampler"),
        (&["--vae"], "--vae needs a value"),
        (&["--device", "abacus"], "abacus"),
        (&["--image", "none.png"], "none.png"),
    ] {
        let e = draw(&dir.0, more, &out).unwrap_err();
        assert!(e.contains(want), "{more:?}: {e}");
    }
    let picture = dir.join("in.png");
    image::RgbImage::new(16, 16).save(&picture).unwrap();
    let picture = picture.to_str().unwrap();
    for strength in ["0", "0.1", "1.5"] {
        let e = draw(&dir.0, &["--image", picture, "--strength", strength], &out);
        let e = e.unwrap_err();
        assert!(
            e.contains("is left to take") || e.contains("expected 0 to 1"),
            "{e}"
        );
    }
    // The base is not its own refiner.
    let base = dir.0.to_str().unwrap();
    let e = draw(&dir.0, &["--refiner", base], &out).unwrap_err();
    assert!(e.contains("not the refiner of this model"), "{e}");
    assert!(draw(&dir.0, &[], &dir.join("none/out.png")).is_err());
    assert!(draw(&dir.0, &[], &dir.join("out.jpg")).is_err());
    assert!(!out.exists());
    run(&["--help"]).unwrap();
}

/// A prompt that is too long is cut, with a message, and the log says what is not used.
#[test]
fn messages() {
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let files = Files {
        model: Some(dir.0.clone()),
        ..Files::default()
    };
    let mut lines = Vec::new();
    let mut log = |s: &str| lines.push(s.to_string());
    let model = Sdxl::open(&files, None, Hold::Stored, Device::Cpu, &mut log).unwrap();
    // The last layer of the first text encoder and its norm are for other uses.
    let unused = lines.iter().filter(|l| l.starts_with("not used"));
    let own = |l: &&String| !l.contains("layers.2.") && !l.contains("final_layer_norm");
    assert_eq!(lines.iter().filter(|l| l.contains("layers.2.")).count(), 16);
    assert_eq!(unused.clone().count(), 18);
    assert_eq!(unused.filter(own).count(), 0);

    let mut lines = Vec::new();
    let request = |prompt: String| Request {
        prompts: vec![prompt],
        width: 16,
        height: 16,
        steps: 1,
        ..Request::default()
    };
    let mut log = |s: &str| lines.push(s.to_string());
    let long = model
        .generate(&request("fox ".repeat(80)), &mut log)
        .unwrap();
    let cut = "the last 5 tokens of a prompt were cut off";
    assert_eq!(lines.iter().filter(|l| *l == cut).count(), 2);
    let short = request("fox ".repeat(75));
    assert_eq!(model.generate(&short, &mut |_| ()).unwrap(), long);
}
