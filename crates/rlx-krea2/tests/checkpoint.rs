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

//! Published weights against diffusers and transformers.
//!
//! Runs when `RLX_KREA2_DIR` names a directory with `transformer_turbo.gguf`,
//! `text_encoder.gguf`, `mmproj.gguf`, `vae_comfy.safetensors`, `vae/`, `tokenizer.json` and
//! what `scripts/krea2_dump_reference.py` wrote from them: `text.safetensors`, `dit.safetensors`
//! and `vae.safetensors`; with a LoRA `lora.safetensors` and `lora_dit.safetensors`; with a
//! reference picture `reference.png`, `style_lora.safetensors`, `style_text.safetensors`,
//! `reference_dit.safetensors` and with the LoRA `style_dit.safetensors`; `formats/` holds other
//! files of the weights. A test whose files are not there prints a note and passes.

mod common;

use std::path::PathBuf;

use common::{Reference, metadata, pixel_diff, rel_err};
use rlx_krea2::{
    Features, Picture, Planes, Prompt, PromptTokenizer, References, Schedule, States, TAPS,
    TextEncoder, Transformer, Vae, Vision, denoise,
};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;

/// The files, if all of them are there.
fn files<const N: usize>(names: [&str; N]) -> Option<[PathBuf; N]> {
    let Some(dir) = std::env::var_os("RLX_KREA2_DIR") else {
        println!("skipped: RLX_KREA2_DIR is not set");
        return None;
    };
    let paths = names.map(|n| PathBuf::from(&dir).join(n));
    if let Some(p) = paths.iter().find(|p| !p.exists()) {
        println!("skipped: no {}", p.display());
        return None;
    }
    Some(paths)
}

/// Root mean square difference relative to the root mean square of the reference.
fn rms_err(got: &[f32], want: &[f32]) -> f64 {
    let sum = |it: &mut dyn Iterator<Item = f32>| it.map(|v| f64::from(v).powi(2)).sum::<f64>();
    let diff = sum(&mut got.iter().zip(want).map(|(a, b)| a - b));
    (diff / sum(&mut want.iter().copied())).sqrt()
}

fn report(what: &str, got: &[f32], want: &[f32], tol: f32) {
    let e = rel_err(got, want);
    println!("{what}: largest {e:.1e}, rms {:.1e}", rms_err(got, want));
    assert!(e <= tol, "{what}: relative error {e:e}");
}

#[test]
fn token_ids() {
    let fixture = include_bytes!("fixtures/ids.safetensors");
    let r = Reference::new(fixture);
    let prompts: Vec<String> = serde_json::from_value(metadata(fixture, "prompts")).unwrap();
    for name in ["tokenizer.json", "text_encoder.gguf"] {
        let Some([path]) = files([name]) else {
            continue;
        };
        let t = PromptTokenizer::open(&path).unwrap();
        for (i, p) in prompts.iter().enumerate() {
            let (prompt, _) = t.encode(p, &[]).unwrap();
            assert_eq!(prompt.ids, r.u32s(&format!("ids.{i}")), "{name}: {p:?}");
        }
        println!("{name}: {} prompts", prompts.len());
    }
}

/// The states of a prompt about pictures, against those of the reference.
fn text(reference: &str, pictures: &[&str]) {
    let names = ["text_encoder.gguf", "tokenizer.json", reference];
    let Some([gguf, tokenizer, reference]) = files(names) else {
        return;
    };
    let data = std::fs::read(reference).unwrap();
    let r = Reference::new(&data);
    let mut features = Features::default();
    let mut sizes = Vec::new();
    for name in pictures {
        let Some([picture, mmproj]) = files([name, "mmproj.gguf"]) else {
            return;
        };
        let seen = Picture::open(&picture).unwrap().for_vision();
        sizes.push(seen.size.map(|n| n / 32));
        let vision = Vision::open(&mmproj, CPU).unwrap();
        features = vision.encode(&[seen]).unwrap();
        assert!(vision.unused().unwrap().is_empty());
        report("vision tower", &features.embeds, &r.f32s("embeds"), 1e-3);
    }
    let prompt: String = {
        let (_, m) = safetensors::SafeTensors::read_metadata(&data).unwrap();
        m.metadata().as_ref().unwrap()["prompt"].clone()
    };
    let tokenizer = PromptTokenizer::open(&tokenizer).unwrap();
    let (prompt, _) = tokenizer.encode(&prompt, &sizes).unwrap();
    assert_eq!(prompt.ids, r.u32s("ids"));
    let model = TextEncoder::open(&gguf, &TAPS, CPU).unwrap();
    let got = model.encode(&[prompt], &features).unwrap().remove(0);
    let row = TAPS.len() * model.config().hidden_size;
    let (got, want) = (
        &got.values[tokenizer.prefix_len() * row..],
        r.f32s("states"),
    );
    report("text encoder", got, &want, 1e-3);
    // The states of the first and last layers alone: they are of different size.
    let dim = model.config().hidden_size;
    for tap in [0, TAPS.len() - 1] {
        let of = |v: &[f32]| -> Vec<f32> {
            v.chunks(row)
                .flat_map(|r| &r[tap * dim..][..dim])
                .copied()
                .collect()
        };
        let what = format!("after layer {}", TAPS[tap]);
        report(&what, &of(got), &of(&want), 1e-3);
    }
    model.unused().unwrap();
}

#[test]
fn text_encoder() {
    text("text.safetensors", &[]);
    text("style_text.safetensors", &["reference.png"]);
}

/// The first step and all of them, after the states and references of the reference.
fn steps(text: &str, dit_name: &str, lora: Option<&str>) {
    let Some([gguf, text, dit]) = files(["transformer_turbo.gguf", text, dit_name]) else {
        return;
    };
    let mut model = Transformer::open(&gguf, CPU).unwrap();
    let (text, dit) = (std::fs::read(text).unwrap(), std::fs::read(dit).unwrap());
    if let Some(name) = lora {
        let Some([lora]) = files([name]) else {
            return;
        };
        let strength: f32 = serde_json::from_value(metadata(&dit, "strength")).unwrap();
        model.add_lora(&lora, strength).unwrap();
    }
    let (t, r) = (Reference::new(&text), Reference::new(&dit));
    let size: [usize; 2] = serde_json::from_value(metadata(&dit, "size")).unwrap();
    let [steps, run]: [usize; 2] =
        ["steps", "run"].map(|k| serde_json::from_value(metadata(&dit, k)).unwrap());
    let states = t.f32s("states");
    let c = model.config().clone();
    let states = States {
        len: states.len() / (c.text_taps * c.text_dim),
        values: states,
    };
    let prompts = model.contexts(&[states]).unwrap();
    let mut references = References::default();
    if t.names().contains(&"known") {
        let s = t.u32s("size.0");
        references = References {
            sizes: vec![[s[0] as usize, s[1] as usize]],
            tokens: t.f32s("known"),
        };
    }
    let noise = r.f32s("noise");
    // The vector code of torch rounds some values the other way.
    let ours = rlx_krea2::noise(42, 16, size).unwrap();
    report("noise", &ours, &noise, 1e-6);
    let got = model
        .predict(&noise, size, 1.0, &references, &prompts[0])
        .unwrap();
    report("one step", &got, &r.f32s("velocity.0"), 1e-3);
    for line in model.unused().unwrap() {
        println!("not used: {line}");
    }
    let sigmas = Schedule::turbo().sigmas(steps, size[0] * size[1]);
    let sigmas = &sigmas[..run + 1];
    let got = denoise(
        &mut model,
        noise,
        size,
        sigmas,
        &references,
        &prompts[0],
        None,
        |_| (),
    );
    let (what, got) = (format!("{run} steps"), got.unwrap());
    report(&what, &got, &r.f32s("latents"), 5e-2);
    drop(model);

    // The pictures of both, which `RLX_KREA2_PICTURES` names a directory for.
    let Some([vae]) = files(["vae_comfy.safetensors"]) else {
        return;
    };
    let vae = Vae::open(&vae, CPU).unwrap();
    let [ours, theirs] = [got, r.f32s("latents")].map(|latents| {
        let planes = vae.decode(&latents, size).unwrap();
        Picture::from_planes(&planes)
    });
    let (max, mean) = pixel_diff(&ours.rgb, &theirs.rgb);
    println!("picture: largest difference {max}, mean {mean:.2}");
    if let Some(dir) = std::env::var_os("RLX_KREA2_PICTURES") {
        for (which, picture) in [("rlx", &ours), ("reference", &theirs)] {
            let file = format!("{}.{which}.png", dit_name.trim_end_matches(".safetensors"));
            let (w, h) = (picture.width as u32, picture.height as u32);
            let path = PathBuf::from(&dir).join(file);
            image::save_buffer(path, &picture.rgb, w, h, image::ExtendedColorType::Rgb8).unwrap();
        }
    }
}

#[test]
fn transformer() {
    steps("text.safetensors", "dit.safetensors", None);
}

#[test]
fn transformer_with_lora() {
    let lora = Some("lora.safetensors");
    steps("text.safetensors", "lora_dit.safetensors", lora);
}

#[test]
fn transformer_with_reference() {
    steps("style_text.safetensors", "reference_dit.safetensors", None);
    let lora = Some("style_lora.safetensors");
    steps("style_text.safetensors", "style_dit.safetensors", lora);
}

/// The formats of ComfyUI's repository: every `krea2_*` and `qwen3vl_*` file in `formats` opens
/// and runs, with all its tensors read. Files of the published headers over zeros are enough.
#[test]
fn formats() {
    let Some([dir]) = files(["formats"]) else {
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    let start = std::time::Instant::now();
    for path in paths {
        let name = path.file_name().unwrap().to_str().unwrap();
        println!("{:.0} s: {name}", start.elapsed().as_secs_f32());
        if name.contains("mxfp8") {
            let e = format!("{:#}", Transformer::open(&path, CPU).err().unwrap());
            println!("{e}");
            assert!(e.contains("mxfp8"));
        } else if name.starts_with("krea2_") {
            let mut model = Transformer::open(&path, CPU).unwrap();
            let c = model.config().clone();
            let states = States {
                len: 3,
                values: vec![1.0; 3 * c.text_taps * c.text_dim],
            };
            let context = model.contexts(&[states]).unwrap().remove(0);
            let none = References::default();
            let out = model.predict(&[1.0; 4 * 64], [2, 2], 1.0, &none, &context);
            assert_eq!(out.unwrap().len(), 4 * 64);
            println!("{name}: not used {:?}", model.unused().unwrap());
        } else if name.starts_with("qwen3vl_") {
            let model = TextEncoder::open(&path, &TAPS, CPU).unwrap();
            let prompt = Prompt {
                ids: vec![1, 2],
                positions: vec![[0; 3], [1; 3]],
                pictures: vec![],
            };
            let out = model.encode(&[prompt], &Features::default()).unwrap();
            assert_eq!(out[0].len, 2);
            let mut rest = model.unused().unwrap();
            rest.retain(|line| !line.contains("visual."));
            println!("{name}: not used {rest:?}");
            let vision = Vision::open(&path, CPU).unwrap();
            let grey = Planes {
                size: [64, 64],
                values: vec![0.0; 3 * 64 * 64],
            };
            let features = vision.encode(&[grey]).unwrap();
            let dim = model.config().hidden_size;
            assert_eq!(features.embeds.len(), 4 * dim);
            assert_eq!(features.deepstack.len(), 3);
        }
    }
}

/// The autoencoder under both names of its tensors.
#[test]
fn autoencoder() {
    for name in ["vae_comfy.safetensors", "vae"] {
        let Some([path, dit, data]) = files([name, "dit.safetensors", "vae.safetensors"]) else {
            continue;
        };
        let (dit, data) = (std::fs::read(dit).unwrap(), std::fs::read(data).unwrap());
        let r = Reference::new(&data);
        let size: [usize; 2] = serde_json::from_value(metadata(&dit, "size")).unwrap();
        let vae = Vae::open(&path, CPU).unwrap();
        let got = vae
            .decode(&Reference::new(&dit).f32s("latents"), size)
            .unwrap();
        let want: Vec<f32> = r.f32s("rgb").iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        report("decoder", &got.values, &want, 1e-4);
        let pixels = r.bytes("pixels");
        let (max, mean) = pixel_diff(&Picture::from_planes(&got).rgb, &pixels);
        println!("pixels: largest difference {max}, mean {mean:.1e}");
        assert!(max <= 1);
        let picture = Planes {
            size: got.size,
            values: (0..3)
                .flat_map(|c| pixels.iter().skip(c).step_by(3))
                .map(|&v| f32::from(v) / 255.0 * 2.0 - 1.0)
                .collect(),
        };
        let (tokens, _) = vae.encode(&picture).unwrap();
        report("encoder", &tokens, &r.f32s("encoded"), 1e-3);
    }
}
