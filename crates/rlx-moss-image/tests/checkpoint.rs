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

//! Published weights against the reference.
//!
//! Runs when `RLX_MOSS_IMAGE_DIR` names a directory with `transformer.gguf`,
//! `text_encoder.gguf`, `vae/`, `tokenizer/` and what `scripts/moss_image_dump_reference.py` wrote
//! from them: `text.safetensors`, `dit.safetensors`, `vae.safetensors`. The full autoencoder is
//! `flux2-vae.safetensors` with `flux2-vae.reference.safetensors`. `edit/` and
//! `control/` have an adapter, `lora.safetensors`, the encoded pictures, `pictures.safetensors`,
//! and their own `text.safetensors` and `dit.safetensors`. `bf16/` and `int8/` have
//! `transformer.safetensors`, a file of ComfyUI cut to its first block, with the same two. A test
//! whose files are not there prints a note and passes.

mod common;

use std::path::{Path, PathBuf};

use common::{Reference, metadata, pixel_diff, rel_err};
use rlx_moss_image::{
    Caption, Guidance, Latent, Lora, Maps, PromptTokenizer, Schedule, Step, TextEncoder,
    Transformer, Vae, denoise, prompt,
};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;

/// The files, if all of them are there.
fn files<const N: usize>(names: [&str; N]) -> Option<[PathBuf; N]> {
    let Some(dir) = std::env::var_os("RLX_MOSS_IMAGE_DIR") else {
        println!("skipped: RLX_MOSS_IMAGE_DIR is not set");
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
    for name in ["tokenizer", "text_encoder.gguf"] {
        let Some([path]) = files([name]) else {
            continue;
        };
        let t = PromptTokenizer::open(&path).unwrap();
        for (i, p) in prompts.iter().enumerate() {
            let (ids, cut) = prompt::encode(&t, p).unwrap();
            assert_eq!(ids, r.u32s(&format!("ids.{i}")), "{name}: {p:?}");
            assert_eq!(cut > 0, i == 6);
        }
    }
}

#[test]
fn text_encoder() {
    let Some([gguf, reference]) = files(["text_encoder.gguf", "text.safetensors"]) else {
        return;
    };
    let bytes = std::fs::read(reference).unwrap();
    let r = Reference::new(&bytes);
    let model = TextEncoder::open(&gguf, CPU).unwrap();
    let ids = [r.u32s("ids.0"), r.u32s("ids.1")];
    let got = model.encode(&ids).unwrap();
    for (i, c) in got.iter().enumerate() {
        let want = r.f32s(&format!("hidden.{i}"));
        report(&format!("prompt {i}"), &c.states, &want, 1e-3);
    }
    println!("not used: {:?}", model.unused().unwrap());
}

/// One run of the reference: the refined texts, the first step and the latent images.
fn run(
    transformer: &Path,
    reference: &Path,
    loras: Vec<Lora>,
    refs: &[Latent],
    maps: &Maps,
    skip: &[usize],
) {
    let dir = reference.parent().unwrap();
    let text = std::fs::read(dir.join("text.safetensors")).unwrap();
    let text = Reference::new(&text);
    let bytes = std::fs::read(reference).unwrap();
    let r = Reference::new(&bytes);
    let shape = r.shape("noise");
    let model = Transformer::open(transformer, None, loras, CPU).unwrap();
    let tokens = [0, 1].map(|i| {
        let states = format!("hidden.{i}");
        let caption = Caption {
            len: text.shape(&states)[0],
            states: text.f32s(&states),
        };
        let got = model.embed_text(&caption).unwrap();
        report(
            &format!("text {i}"),
            &got,
            &r.f32s(&format!("tokens.{i}")),
            1e-3,
        );
        got
    });
    let lens = [0, 1].map(|i| r.shape(&format!("tokens.{i}"))[0]);
    let refs = (!refs.is_empty()).then(|| model.references(refs).unwrap());
    let size = [shape[1], shape[2]];
    let mut d = model.denoiser(size, &lens, refs, skip).unwrap();
    println!("not used: {:?}", model.unused().unwrap());
    drop(model);

    let number = |key: &str| metadata(&bytes, key);
    let steps = number("steps").as_u64().unwrap() as usize;
    let until = number("until").as_u64().unwrap() as usize;
    let sigmas = Schedule::default().sigmas(steps);
    let noise = r.f32s("noise");
    for (i, skip) in [&[][..], skip].into_iter().enumerate() {
        let step = Step {
            latent: &noise,
            control: &maps.values,
            sigma: sigmas[0],
            text: &tokens[i],
            skip,
        };
        let want = r.f32s(&format!("velocity.{i}"));
        report(
            &format!("velocity {i}"),
            &d.predict(&step).unwrap(),
            &want,
            1e-2,
        );
    }
    let g = Guidance {
        scale: number("guidance").as_f64().unwrap() as f32,
        negative_skip: skip.to_vec(),
        ..Guidance::default()
    };
    if until > 1 {
        let texts = [tokens[0].as_slice(), tokens[1].as_slice()];
        let got = denoise(&mut d, noise, &sigmas[..=until], texts, maps, &g, |_| ()).unwrap();
        let want = r.f32s(&format!("latents.{until}"));
        report(&format!("after {until} steps"), &got, &want, 5e-2);
    }
}

#[test]
fn transformer() {
    let names = ["transformer.gguf", "dit.safetensors", "text.safetensors"];
    let Some([gguf, reference, _]) = files(names) else {
        return;
    };
    run(&gguf, &reference, Vec::new(), &[], &Maps::default(), &[22]);
}

/// The files of ComfyUI, cut to their first block.
#[test]
fn comfy_files() {
    for dir in ["bf16", "int8"] {
        let names = ["transformer", "dit", "text"].map(|n| format!("{dir}/{n}.safetensors"));
        let Some([path, reference, _]) = files(names.each_ref().map(String::as_str)) else {
            continue;
        };
        println!("{dir}");
        run(&path, &reference, Vec::new(), &[], &Maps::default(), &[]);
    }
}

/// The encoded pictures of a file of the reference script.
fn latents(path: &Path) -> Vec<Latent> {
    let bytes = std::fs::read(path).unwrap();
    let r = Reference::new(&bytes);
    let one = |i: usize| {
        let name = format!("encoded.{i}");
        let shape = r.has(&name).then(|| r.shape(&name))?;
        Some(Latent {
            size: [shape[1], shape[2]],
            values: r.f32s(&name),
        })
    };
    (0..).map_while(one).collect()
}

#[test]
fn edit_lora() {
    let names = [
        "transformer.gguf",
        "edit/dit.safetensors",
        "edit/lora.safetensors",
        "edit/pictures.safetensors",
        "edit/text.safetensors",
    ];
    let Some([gguf, reference, lora, refs, _]) = files(names) else {
        return;
    };
    let lora = Lora::open(&lora, 1.0).unwrap();
    run(
        &gguf,
        &reference,
        vec![lora],
        &latents(&refs),
        &Maps::default(),
        &[22],
    );
}

#[test]
fn control_lora() {
    let names = [
        "transformer.gguf",
        "control/dit.safetensors",
        "control/lora.safetensors",
        "control/pictures.safetensors",
        "control/text.safetensors",
    ];
    let Some([gguf, reference, lora, maps, _]) = files(names) else {
        return;
    };
    let values = latents(&maps).into_iter().flat_map(|l| l.values).collect();
    let maps = Maps {
        values,
        levels: [f32::INFINITY, 0.0],
    };
    let lora = Lora::open(&lora, 1.0).unwrap();
    run(&gguf, &reference, vec![lora], &[], &maps, &[22]);
}

#[test]
fn autoencoder() {
    let names = [
        ["vae", "vae.safetensors"],
        ["flux2-vae.safetensors", "flux2-vae.reference.safetensors"],
    ];
    for [path, reference] in names.into_iter().filter_map(files) {
        compare_autoencoder(&path, &reference);
    }
}

fn compare_autoencoder(path: &Path, reference: &Path) {
    println!("{}", path.display());
    let bytes = std::fs::read(reference).unwrap();
    let r = Reference::new(&bytes);
    let vae = Vae::open(path, CPU).unwrap();
    let shape = r.shape("latents");
    let (h, w) = (shape[1], shape[2]);
    let mut got = Vec::new();
    vae.decode_each([r.f32s("latents")], [h, w], |rgb| {
        got = rgb;
        Ok(())
    })
    .unwrap();
    report("decoder", &got, &r.f32s("rgb"), 1e-3);
    let pixels = rlx_flux1::vae::rgb_to_u8(&got, 16 * h, 16 * w);
    let (max, mean) = pixel_diff(&pixels, &r.bytes("pixels"));
    println!("pixels: largest difference {max}, mean {mean:.1e}");
    assert!(max <= 1);
    let rgb: Vec<f32> = r.f32s("rgb").iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let got = vae.encode(&rgb, [16 * h, 16 * w]).unwrap();
    report("encoder", &got.values, &r.f32s("encoded"), 1e-3);
}
