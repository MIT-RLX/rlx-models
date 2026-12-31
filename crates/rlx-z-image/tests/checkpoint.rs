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

//! The published weights against diffusers and transformers.
//!
//! Runs when `RLX_Z_IMAGE_DIR` names a directory with `transformer.gguf`,
//! `text_encoder.gguf`, `vae/`, `tokenizer/` and what `scripts/z_image_dump_reference.py` wrote
//! from them: `text.safetensors`, `dit.safetensors`, `vae.safetensors`. A test whose files are
//! not there prints a note and passes.

mod common;

use std::path::PathBuf;

use common::{Reference, metadata, pixel_diff, rel_err};
use rlx_runtime::Device;
use rlx_z_image::{
    Caption, Guidance, PromptTokenizer, Shift, TextEncoder, Transformer, Vae, denoise,
};

const CPU: Device = Device::Cpu;

/// The files, if all of them are there.
fn files<const N: usize>(names: [&str; N]) -> Option<[PathBuf; N]> {
    let Some(dir) = std::env::var_os("RLX_Z_IMAGE_DIR") else {
        println!("skipped: RLX_Z_IMAGE_DIR is not set");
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
            let (ids, cut) = t.encode(p).unwrap();
            assert_eq!(ids, r.u32s(&format!("ids.{i}")), "{name}: {p:?}");
            assert_eq!(cut > 0, i == 5);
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
    let model = TextEncoder::open(&gguf, None, CPU).unwrap();
    let got = model.encode(&[r.u32s("ids")]).unwrap();
    report("text encoder", &got[0].states, &r.f32s("hidden"), 1e-4);
    println!("{} unused tensors", model.unused().unwrap().len());
}

#[test]
fn transformer() {
    let Some([gguf, reference]) = files(["transformer.gguf", "dit.safetensors"]) else {
        return;
    };
    let bytes = std::fs::read(reference).unwrap();
    let r = Reference::new(&bytes);
    let shape = r.shape("noise");
    let size = [shape[1], shape[2]];
    let caption = Caption {
        len: r.shape("cap")[0],
        states: r.f32s("cap"),
    };
    let mut model = Transformer::open(&gguf, None, CPU).unwrap();
    let got = model
        .predict(&r.f32s("noise"), size, 0.0, &caption)
        .unwrap();
    report("one step", &got, &r.f32s("velocity"), 1e-3);
    println!("{} unused tensors", model.unused().unwrap().len());

    let steps = metadata(&bytes, "steps").as_u64().unwrap() as usize;
    if steps > 0 {
        let sigmas = Shift::default().sigmas(steps, size[0] * size[1] / 4);
        let g = Guidance::default();
        let noise = r.f32s("noise");
        let got = denoise(&mut model, noise, size, &sigmas, &caption, None, &g, |_| ()).unwrap();
        report("all steps", &got, &r.f32s("latents"), 2e-2);
    }
}

#[test]
fn autoencoder() {
    let Some([dir, reference]) = files(["vae", "vae.safetensors"]) else {
        return;
    };
    let bytes = std::fs::read(reference).unwrap();
    let r = Reference::new(&bytes);
    let vae = Vae::open(&dir, None, CPU).unwrap();
    let shape = r.shape("latents");
    let (h, w) = (shape[1], shape[2]);
    let got = vae.decode(&[r.f32s("latents")], [h, w]).unwrap().remove(0);
    report("decoder", &got, &r.f32s("rgb"), 1e-4);
    let pixels = rlx_flux1::vae::rgb_to_u8(&got, 8 * h, 8 * w);
    let (max, mean) = pixel_diff(&pixels, &r.bytes("pixels"));
    println!("pixels: largest difference {max}, mean {mean:.1e}");
    assert!(max <= 1);
    let rgb: Vec<f32> = r.f32s("rgb").iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let got = vae.encode(&rgb, [8 * h, 8 * w]).unwrap();
    report("encoder", &got, &r.f32s("moments"), 1e-4);
}
