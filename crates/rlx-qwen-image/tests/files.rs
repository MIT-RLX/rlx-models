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

//! Z-Image-Turbo text-to-image generation (6B diffusion transformer, 8 steps) on RLX.
//! The command line, wrong requests and other layouts of the weights, on the small models.

mod common;

use std::path::Path;

use common::*;
use rlx_qwen_image::{Files, QwenImage, Request, Transformer, Vae, cli};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;

fn png(path: &Path) -> Vec<u8> {
    let picture = image::open(path).unwrap();
    assert_eq!(picture.color(), image::ColorType::Rgba8);
    picture.to_rgba8().into_raw()
}

/// The command line gives the pixels of the diffusers pipeline, up to rounding.
#[test]
fn command_line() {
    let dir = TempDir::new();
    write_model(&dir.0, Some(TURBO));
    let r = Reference::new(PIPELINE);
    let out = dir.join("out.png");
    let base = ["--model-dir", dir.0.to_str().unwrap()];
    let output = ["--output", out.to_str().unwrap()];
    let run = |more: &[&str]| {
        let args = [&base[..], &output, &["--prompt", "a red fox"], more].concat();
        cli::run(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    };
    let size = ["--height", "64", "--width", "96"];

    run(&[&size[..], &["--seed", "42"]].concat()).unwrap();
    let want = r.bytes("turbo");
    let (max, _) = pixel_diff(&png(&out), &want);
    assert!(max <= 1, "pixels differ by {max}");

    // The size follows from the picture, whose opacity counts.
    let p = picture(&Reference::new(TEXT), "picture.0");
    let input = dir.join("in.png");
    let (w, h) = (p.width as u32, p.height as u32);
    image::save_buffer(&input, &p.rgba, w, h, image::ExtendedColorType::Rgba8).unwrap();
    let image = ["--image", input.to_str().unwrap(), "--image-size", "256"];
    run(&[&image[..], &["--seed", "42"]].concat()).unwrap();
    let (max, _) = pixel_diff(&png(&out), &r.bytes("edit"));
    assert!(max <= 1, "pixels differ by {max}");

    // Two seeds, each as when drawn alone.
    run(&[&size[..], &["--seed", "41", "--count", "2"]].concat()).unwrap();
    let (one, two) = (png(&dir.join("out-1.png")), png(&dir.join("out-2.png")));
    assert!(pixel_diff(&two, &want).0 <= 1);
    assert!(pixel_diff(&one, &want).0 > 1);

    for bad in [
        &["--steps"][..],
        &["--steps", "0"],
        &["--width", "100"],
        &["--width", "0"],
        &["--count", "0"],
        &["--guidance", "0.5"],
        &["--negative-prompt", "blur"],
        &["--device", "abacus"],
        &["--image", "/nowhere.png"],
        &["--image-size", "512"],
        &["--schedule", "fast"],
        &["--transformer", "/nowhere"],
        &["--fast", "yes"],
        &["--prompt", "a <|image_pad|> fox"],
        &[&image[..], &["--width", "96"]].concat(),
    ] {
        assert!(run(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn requests() {
    let dir = TempDir::new();
    write_model(&dir.0, None);
    let model = QwenImage::open(Files::in_dir(&dir.0), CPU).unwrap();
    let ok = Request {
        prompts: vec!["fox".into()],
        size: Some([32, 32]),
        steps: Some(1),
        ..Request::default()
    };
    assert_eq!(model.generate(&ok, &mut |_| ()).unwrap().len(), 1);
    let p = picture(&Reference::new(TEXT), "picture.0");
    let with = |f: &dyn Fn(&mut Request)| {
        let mut r = ok.clone();
        f(&mut r);
        model.generate(&r, &mut |_| ())
    };
    let bad: [&dyn Fn(&mut Request); 8] = [
        &|r| r.prompts.clear(),
        &|r| r.seeds.clear(),
        &|r| r.size = Some([48, 32]),
        &|r| r.guidance = f32::NAN,
        &|r| {
            r.images = vec![p.clone()];
            r.images[0].rgba.pop();
        },
        &|r| {
            r.images = vec![p.clone()];
            r.image_size = 128;
        },
        &|r| {
            r.images = vec![p.clone()];
            r.image_size = 0;
        },
        &|r| r.prompts = vec!["fox ".repeat(9000)],
    ];
    for (i, f) in bad.iter().enumerate() {
        assert!(with(f).is_err(), "request {i}");
    }
}

/// GGUF and ComfyUI files have the two halves of the feed-forward's gate in one matrix, behind a
/// prefix.
#[test]
fn joined_gate() {
    let dir = TempDir::new();
    let parts = weights(PIPELINE);
    let mut joined = Tensors::new();
    for (name, (shape, values)) in &parts {
        let to = |n: &str| format!("model.diffusion_model.{n}");
        if let Some(block) = name.strip_suffix(".gate_layer.weight") {
            let (_, second) = &parts[&format!("{block}.proj.weight")];
            let both = [&values[..], second].concat();
            let shape = vec![2 * shape[0], shape[1]];
            joined.insert(to(&format!("{block}.gate_up.weight")), (shape, both));
        } else if !name.ends_with(".img_mlp.proj.weight") {
            joined.insert(to(name), (shape.clone(), values.clone()));
        }
    }
    write_part(&dir.join("a"), PIPELINE, "model.safetensors");
    write_part(&dir.join("b"), PIPELINE, "model.safetensors");
    write_safetensors(&dir.join("b/model.safetensors"), &joined);
    let caption = rlx_qwen_image::Caption {
        states: (0..3 * 64).map(|i| (i as f32).sin()).collect(),
        len: 3,
    };
    let latents: Vec<f32> = (0..4 * 4).map(|i| (i as f32).cos()).collect();
    let [a, b] = ["a", "b"].map(|name| {
        let mut model = Transformer::open(&dir.join(name), CPU).unwrap();
        let runs = [(&caption, &[rlx_qwen_image::Part::Text(3)][..])];
        let prefixes = model.prefixes(&runs, &[]).unwrap();
        let out = model.predict(&latents, [2, 2], 0.7, &prefixes[0]).unwrap();
        assert!(model.unused().unwrap().is_empty());
        out
    });
    assert_close("joined", &a, &b);
}

/// The autoencoder of ComfyUI has the names of the original code and shapes of a video model.
#[test]
fn original_autoencoder_names() {
    let dir = TempDir::new();
    let mut tensors = Tensors::new();
    for (name, (shape, values)) in weights(VAE) {
        let mut to = name.clone();
        for (from, original) in [
            ("post_quant_conv.", "conv2."),
            ("quant_conv.", "conv1."),
            (".norm_out.", ".head.0."),
            (".conv_out.", ".head.2."),
            (".mid_block.resnets.0.", ".middle.0."),
            (".mid_block.attentions.0.", ".middle.1."),
            (".mid_block.resnets.1.", ".middle.2."),
            (".conv1.", ".residual.2."),
            (".conv2.", ".residual.6."),
            (".norm1.", ".residual.0."),
            (".norm2.", ".residual.3."),
            (".conv_shortcut.", ".shortcut."),
            (".conv_in.", ".conv1."),
            (".resnets.", ".SAMPLES."),
            ("downsampler.", "SAMPLES.1."),
            // One residual block a level, two in the decoder.
            ("upsampler.", "SAMPLES.2."),
        ] {
            to = to.replace(from, original);
        }
        let way = if to.contains("up_blocks") {
            "upsamples"
        } else {
            "downsamples"
        };
        to = to.replace("SAMPLES", way);
        to = to.replace("up_blocks", way).replace("down_blocks", way);
        let video = shape.len() == 4 && !to.contains("resample") && !to.contains(".middle.1.");
        let shape = match shape[..] {
            [o, i, h, w] if video => vec![o, i, 1, h, w],
            _ => shape,
        };
        assert!(tensors.insert(to, (shape, values)).is_none());
    }
    assert!(tensors.contains_key("decoder.upsamples.0.upsamples.2.resample.1.weight"));
    write_part(&dir.join("vae"), VAE, "model.safetensors");
    write_safetensors(&dir.join("vae/model.safetensors"), &tensors);
    let r = Reference::new(VAE);
    let vae = Vae::open(&dir.join("vae/model.safetensors"), CPU).unwrap();
    let shape = r.shape("rgba");
    let size = [shape[1], shape[2]];
    let z = vae.encode(&r.f32s("rgba"), size).unwrap();
    write_part(&dir.join("other"), VAE, "model.safetensors");
    let other = Vae::open(&dir.join("other"), CPU).unwrap();
    assert_eq!(z, other.encode(&r.f32s("rgba"), size).unwrap());
    let size = size.map(|n| n / 16);
    assert_eq!(
        vae.decode(&z, size).unwrap(),
        other.decode(&z, size).unwrap()
    );
    vae.unused().unwrap();
}
