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

//! The command line, wrong requests and files, and other layouts of the weights, on the small
//! models.

mod common;

use std::collections::HashMap;
use std::path::Path;

use common::*;
use rlx_krea2::{
    Files, Krea2, LoraFile, PromptTokenizer, References, Request, States, TextEncoder, Transformer,
    Vae, cli,
};
use rlx_runtime::Device;
use safetensors::Dtype;
use safetensors::tensor::TensorView;

const CPU: Device = Device::Cpu;

fn png(path: &Path) -> Vec<u8> {
    let picture = image::open(path).unwrap();
    assert_eq!(picture.color(), image::ColorType::Rgb8);
    picture.to_rgb8().into_raw()
}

/// The command line gives the pixels of the diffusers pipeline, up to rounding.
#[test]
fn command_line() {
    let dir = TempDir::new();
    write_model(&dir.0, true);
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (lora, input, out) = (path("lora.safetensors"), path("in.png"), path("out.png"));
    write_lora(Path::new(&lora));
    let p = picture(120, 80, 0);
    let (w, h) = (p.width as u32, p.height as u32);
    image::save_buffer(&input, &p.rgb, w, h, image::ExtendedColorType::Rgb8).unwrap();
    let base = ["--model-dir", dir.0.to_str().unwrap(), "--output", &out];
    let size = ["--height", "32", "--width", "48"];
    let run = |more: &[&str]| {
        let args = [&base[..], &size, &["--prompt", "a red fox"], more].concat();
        cli::run(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    };
    let r = Reference::new(PIPELINE);
    let changed = ["--lora", &lora, "--lora-strength", "0.75", "--steps", "2"];
    for (name, args) in [
        ("turbo", &[][..]),
        ("reference", &["--reference", &input]),
        ("lora", &changed),
        ("raw", &["--schedule", "raw", "--steps", "4"]),
    ] {
        run(&[args, &["--seed", "42"]].concat()).unwrap();
        let (max, _) = pixel_diff(&png(Path::new(&out)), &r.bytes(name));
        assert!(max <= 1, "{name}: pixels differ by {max}");
    }

    // Two seeds, each as when drawn alone.
    run(&["--seed", "41", "--count", "2"]).unwrap();
    let (one, two) = (png(&dir.join("out-1.png")), png(&dir.join("out-2.png")));
    assert!(pixel_diff(&two, &r.bytes("turbo")).0 <= 1);
    assert!(pixel_diff(&one, &r.bytes("turbo")).0 > 1);

    for bad in [
        &["--steps"][..],
        &["--steps", "0"],
        &["--width", "100"],
        &["--width", "0"],
        &["--count", "0"],
        &["--guidance", "-1"],
        &["--guidance", "nan"],
        &["--negative-prompt", "blur"],
        &["--device", "abacus"],
        &["--reference", "/nowhere.png"],
        &["--reference", &lora],
        &["--schedule", "fast"],
        &["--transformer", "/nowhere"],
        &["--lora", "/nowhere"],
        &["--lora-strength", "1"],
        &["--lora", &lora, "--lora-strength", "inf"],
        &["--text-encoder", "/nowhere"],
        &["--fast", "yes"],
        &["--output", "out.jpg"],
        &["--output", "/nowhere/out.png"],
    ] {
        assert!(run(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn requests() {
    let dir = TempDir::new();
    write_model(&dir.0, true);
    let model = Krea2::open(Files::in_dir(&dir.0).unwrap(), CPU).unwrap();
    let ok = Request {
        prompts: vec!["fox".into()],
        size: Some([32, 32]),
        steps: Some(1),
        ..Request::default()
    };
    let p = picture(120, 80, 0);
    let with = |f: &dyn Fn(&mut Request)| {
        let mut r = ok.clone();
        f(&mut r);
        model.generate(&r, &mut |_| ())
    };
    let bad: [&dyn Fn(&mut Request); 8] = [
        &|r| r.prompts.clear(),
        &|r| r.size = Some([40, 32]),
        &|r| r.size = Some([usize::MAX - 15, 32]),
        &|r| r.guidance = Some(f32::INFINITY),
        &|r| r.steps = Some(1001),
        &|r| {
            r.references = vec![p.clone()];
            r.references[0].rgb.pop();
        },
        &|r| r.references = vec![picture(1, 300, 0)],
        &|r| {
            r.references = vec![p.clone()];
            r.prompts = vec!["a <|image_pad|> fox".into()];
        },
    ];
    for (i, f) in bad.iter().enumerate() {
        assert!(with(f).is_err(), "request {i}");
        assert_eq!(with(&|_| ()).unwrap().len(), 1);
    }
    // The log says which schedule was taken: it can come from the name of a file.
    let mut lines = Vec::new();
    let mut plain = ok.clone();
    plain.steps = None;
    model
        .generate(&plain, &mut |l| lines.push(l.to_string()))
        .unwrap();
    assert_eq!(lines[0], "8 steps, guidance 0, the noise levels of Turbo");
    // Any text is a prompt.
    for text in ["", " ", "\u{0}\u{202e}\u{1f98a} e\u{301}", "<|image_pad|>"] {
        let one = with(&|r| r.prompts = vec![text.into()]).unwrap();
        assert_eq!(one[0].rgb.len(), 3 * 32 * 32, "{text:?}");
    }
}

/// A prompt is cut to 512 tokens, the end of the template among them.
#[test]
fn long_prompts() {
    let dir = TempDir::new();
    write_model(&dir.0, true);
    let t = PromptTokenizer::open(&dir.join("tokenizer")).unwrap();
    let (short, cut) = t.encode("fox", &[]).unwrap();
    assert_eq!(cut, 0);
    let end = short.ids.len() - t.prefix_len() - 1;
    let (long, cut) = t.encode(&"fox ".repeat(600), &[]).unwrap();
    assert_eq!(
        (long.ids.len(), cut),
        (t.prefix_len() + 512, 600 + end - 512)
    );
    assert_eq!(
        long.ids[long.ids.len() - end..],
        short.ids[short.ids.len() - end..]
    );
    assert!(t.encode(&"fox ".repeat(9000), &[[8, 8]]).is_err());
}

fn sample() -> (States, Vec<f32>) {
    let states = States {
        len: 4,
        values: (0..4 * 3 * 64).map(|i| (i as f32).sin()).collect(),
    };
    (states, (0..6 * 16).map(|i| (i as f32).cos()).collect())
}

/// One prediction of the transformer at `path`.
fn predict(path: &Path, loras: &[&Path]) -> anyhow::Result<Vec<f32>> {
    let (states, latents) = sample();
    let mut model = Transformer::open(path, CPU)?;
    for lora in loras {
        model.add_lora(lora, 0.75)?;
    }
    let context = model.contexts(&[states])?.remove(0);
    let out = model.predict(&latents, [2, 3], 0.7, &References::default(), &context)?;
    model.unused()?;
    Ok(out)
}

/// The name of a tensor in the original code.
fn original(name: &str) -> String {
    let mut out = name.to_string();
    for (from, to) in [
        ("transformer_blocks.", "blocks."),
        ("text_fusion.", "txtfusion."),
        ("img_in.", "first."),
        ("time_embed.linear_1.", "tmlp.0."),
        ("time_embed.linear_2.", "tmlp.2."),
        ("time_mod_proj.", "tproj.1."),
        ("txt_in.norm.weight", "txtmlp.0.scale"),
        ("txt_in.linear_1.", "txtmlp.1."),
        ("txt_in.linear_2.", "txtmlp.3."),
        ("final_layer.norm.weight", "last.norm.scale"),
        ("final_layer.linear.", "last.linear."),
        ("final_layer.scale_shift_table", "last.modulation.lin"),
        ("scale_shift_table", "mod.lin"),
        ("norm_q.weight", "qknorm.qnorm.scale"),
        ("norm_k.weight", "qknorm.knorm.scale"),
        ("norm1.weight", "prenorm.scale"),
        ("norm2.weight", "postnorm.scale"),
        (".to_q.", ".wq."),
        (".to_k.", ".wk."),
        (".to_v.", ".wv."),
        (".to_out.0.", ".wo."),
        (".to_gate.", ".gate."),
        (".ff.", ".mlp."),
    ] {
        out = out.replace(from, to);
    }
    out
}

/// The value of an 8-bit float with 4 bits of exponent.
fn fp8(b: u8) -> f32 {
    let (e, m) = (i32::from(b >> 3 & 15), f32::from(b & 7) / 8.0);
    let v = match e {
        0 => m * 2f32.powi(-6),
        _ => (1.0 + m) * 2f32.powi(e - 7),
    };
    if b > 127 { -v } else { v }
}

/// ComfyUI's files: other names, behind a prefix, layers in fp8 with a scale, and two tensors
/// nothing uses.
#[test]
fn comfyui_transformer() {
    let dir = TempDir::new();
    write_part(&dir.join("a"), PIPELINE, "model.safetensors");
    write_part(&dir.join("b"), PIPELINE, "model.safetensors");
    let mut plain = weights(PIPELINE);
    let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut layers = serde_json::Map::new();
    let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    for (name, (shape, values)) in &mut plain {
        let to = format!("model.diffusion_model.{}", original(name));
        if shape.len() == 2 && name.contains("blocks.1.") && name.ends_with(".weight") {
            // Values up to 1.
            let codes: Vec<u8> = (0..values.len())
                .map(|i| (i * 37 % 256) as u8 & 0xb7)
                .collect();
            let scale = 0.125f32;
            *values = codes.iter().map(|&c| fp8(c) * scale).collect();
            let layer = to.strip_suffix(".weight").unwrap();
            layers.insert(layer.into(), serde_json::json!({"format": "float8_e4m3fn"}));
            let scale = (
                format!("{layer}.weight_scale"),
                Dtype::F32,
                vec![],
                bytes(&[scale]),
            );
            tensors.push(scale);
            tensors.push((to, Dtype::F8_E4M3, shape.clone(), codes));
        } else {
            let shape = match name.ends_with("scale_shift_table") && name.contains("blocks") {
                true => vec![values.len()],
                false => shape.clone(),
            };
            tensors.push((to, Dtype::F32, shape, bytes(values)));
        }
    }
    assert!(layers.len() > 20);
    for name in ["last.down.weight", "last.up.weight"] {
        let name = format!("model.diffusion_model.{name}");
        tensors.push((name, Dtype::F32, vec![2, 2], bytes(&[1.0; 4])));
    }
    write_safetensors(&dir.join("a/model.safetensors"), &plain);
    let write = |file: &str, layers: &serde_json::Value| {
        let views = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), TensorView::new(*d, s.clone(), b).unwrap()));
        let quant = serde_json::json!({ "layers": layers }).to_string();
        let header = HashMap::from([("_quantization_metadata".to_string(), quant)]);
        safetensors::serialize_to_file(views, Some(header), &dir.join(file)).unwrap();
    };
    write("b/model.safetensors", &layers.clone().into());
    let want = predict(&dir.join("a"), &[]).unwrap();
    assert_close("comfyui", &predict(&dir.join("b"), &[]).unwrap(), &want);

    // Another format is an error with its name.
    let first = layers.values_mut().next().unwrap();
    *first = serde_json::json!({"format": "mxfp8"});
    write("other.safetensors", &layers.into());
    let e = Transformer::open(&dir.join("other.safetensors"), CPU).err();
    assert!(format!("{:#}", e.unwrap()).contains("mxfp8"));
}

/// Files that are cut, or whose tensors are missing, of another shape or unknown.
#[test]
fn broken_files() {
    let dir = TempDir::new();
    write_model(&dir.0, true);
    let file = dir.join("transformer/diffusion_pytorch_model.safetensors");
    let good = std::fs::read(&file).unwrap();
    for len in [0, 3, 8, 200, good.len() / 2, good.len() - 1] {
        std::fs::write(&file, &good[..len]).unwrap();
        assert!(
            predict(&dir.join("transformer"), &[]).is_err(),
            "{len} bytes"
        );
    }
    let name = "transformer_blocks.1.attn.to_k.weight";
    let change = |f: &dyn Fn(&mut Tensors)| {
        let mut t = weights(PIPELINE);
        f(&mut t);
        write_safetensors(&file, &t);
        predict(&dir.join("transformer"), &[]).map_err(|e| format!("{e:#}"))
    };
    change(&|_| ()).unwrap();
    for f in [
        &(|t: &mut Tensors| drop(t.remove(name))) as &dyn Fn(&mut Tensors),
        &|t| t.get_mut(name).unwrap().0.reverse(),
        &|t| {
            t.insert(
                "transformer_blocks.1.other.weight".into(),
                (vec![1], vec![0.0]),
            );
        },
    ] {
        let e = change(f).unwrap_err();
        assert!(e.contains("transformer_blocks.1."), "{e}");
    }
    std::fs::write(&file, &good).unwrap();

    // The parts in each other's place.
    let (encoder, vae) = (dir.join("text_encoder"), dir.join("vae"));
    assert!(Transformer::open(&vae, CPU).is_err());
    assert!(Transformer::open(&encoder.join("model.safetensors"), CPU).is_err());
    assert!(Vae::open(&encoder, CPU).is_err());
    assert!(TextEncoder::open(&vae, &[1, 2, 3], CPU).is_err());
    for taps in [&[][..], &[0, 1], &[2, 1], &[4]] {
        assert!(TextEncoder::open(&encoder, taps, CPU).is_err(), "{taps:?}");
    }
    std::fs::write(dir.join("model_index.json"), "{").unwrap();
    assert!(Files::in_dir(&dir.0).is_err());
}

#[test]
fn loras() {
    let dir = TempDir::new();
    let model = dir.join("model");
    write_part(&model, PIPELINE, "model.safetensors");
    let mut comfyui = synthetic(&metadata(PIPELINE, "lora"));
    // Files of diffusers change no biases and state no alpha for a layer.
    comfyui.retain(|n, _| !n.ends_with(".diff_b") && !n.ends_with(".alpha"));
    let write = |name: &str, t: &Tensors, header: Option<&str>| {
        let path = dir.join(name);
        write_safetensors(&path, t);
        if let Some(text) = header {
            let bytes = std::fs::read(&path).unwrap();
            let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let meta = HashMap::from([("lora_adapter_metadata".to_string(), text.to_string())]);
            safetensors::serialize_to_file(st.tensors(), Some(meta), &path).unwrap();
        }
        path
    };
    let module = "diffusion_model.blocks.0.attn.wq";
    let want = predict(&model, &[&write("a.safetensors", &comfyui, None)]).unwrap();

    // The names of diffusers.
    let published = weights(PIPELINE);
    let names: HashMap<String, &String> = published.keys().map(|n| (original(n), n)).collect();
    let diffusers: Tensors = comfyui
        .iter()
        .map(|(n, t)| {
            let n = n.strip_prefix("diffusion_model.").unwrap();
            let (module, end) = n.split_once(".lora_").unwrap();
            let module = names[&format!("{module}.weight")].strip_suffix(".weight");
            let end = if end.starts_with("down") { "A" } else { "B" };
            let name = format!("transformer.{}.lora_{end}.weight", module.unwrap());
            (name, t.clone())
        })
        .collect();
    let path = write("b.safetensors", &diffusers, None);
    assert_eq!(predict(&model, &[&path]).unwrap(), want);

    // An alpha for all layers, against one for each.
    let mut each = comfyui.clone();
    for (n, (shape, _)) in &comfyui {
        if let Some(module) = n.strip_suffix(".lora_down.weight") {
            let alpha = vec![shape[0] as f32 * 0.5];
            each.insert(format!("{module}.alpha"), (vec![], alpha));
        }
    }
    let half = predict(&model, &[&write("c.safetensors", &each, None)]).unwrap();
    assert!(rel_err(&half, &want) > 1e-3);
    let header = r#"{"transformer.r": 4, "transformer.lora_alpha": 2}"#;
    let path = write("d.safetensors", &diffusers, Some(header));
    assert_eq!(predict(&model, &[&path]).unwrap(), half);
    // Half of it twice.
    let twice = predict(&model, &[&path, &path]).unwrap();
    assert_close("twice", &twice, &want);

    let header = r#"{"transformer.r": 4, "transformer.use_dora": true}"#;
    let path = write("e.safetensors", &diffusers, Some(header));
    assert!(predict(&model, &[&path]).is_err());
    let one = |v: f32| (vec![1], vec![v]);
    for (i, f) in [
        &(|t: &mut Tensors| t.clear()) as &dyn Fn(&mut Tensors),
        &|t| drop(t.remove(&format!("{module}.lora_up.weight"))),
        &|t| drop(t.insert(format!("{module}.dora_scale"), one(1.0))),
        &|t| drop(t.insert("diffusion_model.blocks.9.attn.wq.alpha".into(), one(1.0))),
        &|t| drop(t.insert(format!("{module}.diff_b"), one(1.0))),
        &|t| drop(t.insert(format!("{module}.alpha"), one(f32::NAN))),
        &|t| {
            let down = t.get_mut(&format!("{module}.lora_down.weight")).unwrap();
            *down = (vec![4, 32], vec![0.0; 4 * 32]);
        },
    ]
    .iter()
    .enumerate()
    {
        let mut t = comfyui.clone();
        f(&mut t);
        let path = write("bad.safetensors", &t, None);
        assert!(predict(&model, &[&path]).is_err(), "LoRA {i}");
    }

    // The pipeline refuses it before the long work.
    let whole = TempDir::new();
    write_model(&whole.0, true);
    let mut files = Files::in_dir(&whole.0).unwrap();
    files.text_encoder = "/nowhere".into();
    files.loras.push(LoraFile {
        path: dir.join("bad.safetensors"),
        strength: 1.0,
    });
    let request = Request {
        prompts: vec!["fox".into()],
        ..Request::default()
    };
    let e = Krea2::open(files, CPU)
        .unwrap()
        .generate(&request, &mut |_| ());
    assert!(!format!("{:#}", e.unwrap_err()).contains("nowhere"));
}
