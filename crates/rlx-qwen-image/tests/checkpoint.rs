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
//! Published weights against diffusers and transformers.
//!
//! Runs when `RLX_QWEN_IMAGE_DIR` names a directory with `transformer.gguf` (of Turbo),
//! `text_encoder.gguf`, `mmproj.gguf`, `vae/`, `tokenizer.json` and what
//! `scripts/qwen_image_dump_reference.py` wrote from them: `text.safetensors`, `dit.safetensors`
//! and `vae.safetensors`, and for an edit `edit_text.safetensors` and `edit_dit.safetensors`. A
//! test whose files are not there prints a note and passes.

mod common;

use std::path::{Path, PathBuf};

use common::{Reference, metadata, pixel_diff, rel_err};
use rlx_qwen_image::{
    Caption, Part, PromptTokenizer, Schedule, TextEncoder, Transformer, Vae, denoise,
};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;

/// The files, if all of them are there.
fn files<const N: usize>(names: [&str; N]) -> Option<[PathBuf; N]> {
    let Some(dir) = std::env::var_os("RLX_QWEN_IMAGE_DIR") else {
        println!("skipped: RLX_QWEN_IMAGE_DIR is not set");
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

fn bytes(planes: &[f32], n: usize) -> Vec<u8> {
    let one = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
    (0..n)
        .flat_map(|i| (0..4).map(move |c| one(planes[c * n + i])))
        .collect()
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
    }
}

#[test]
fn text_encoder() {
    let names = ["text_encoder.gguf", "tokenizer.json", "text.safetensors"];
    let Some([gguf, tokenizer, reference]) = files(names) else {
        return;
    };
    let data = std::fs::read(reference).unwrap();
    let r = Reference::new(&data);
    let model = TextEncoder::open_vl(&gguf, CPU).unwrap();
    let got = model.encode(&[r.u32s("ids")]).unwrap();
    let skip = PromptTokenizer::open(&tokenizer).unwrap().system_len();
    let got = &got[0].states[skip * model.config().hidden_size..];
    report("text encoder", got, &r.f32s("states"), 1e-4);
}

/// The first step and all of them, after the states and latent pictures of the reference.
fn steps(what: &str, gguf: &Path, text: &Path, dit: &Path) {
    let (text, dit) = (std::fs::read(text).unwrap(), std::fs::read(dit).unwrap());
    let (t, r) = (Reference::new(&text), Reference::new(&dit));
    let size: [usize; 2] = serde_json::from_value(metadata(&dit, "size")).unwrap();
    // The runs of text and of the one picture there may be.
    let pads = t.u32s("pads");
    let slots = pads.iter().filter(|&&p| p == 1).count();
    let (known, parts) = if slots > 0 {
        let s = t.u32s("size.0");
        let at = pads.iter().position(|&p| p == 1).unwrap();
        let image = Part::Image([s[0] as usize, s[1] as usize]);
        let rest = pads.len() - at - slots;
        (
            t.f32s("known"),
            vec![Part::Text(at), image, Part::Text(rest)],
        )
    } else {
        (Vec::new(), vec![Part::Text(pads.len())])
    };
    let caption = Caption {
        len: pads.len(),
        states: t.f32s("states"),
    };
    let mut model = Transformer::open(gguf, CPU).unwrap();
    let prefix = model
        .prefixes(&[(&caption, &parts)], &known)
        .unwrap()
        .remove(0);
    let noise = r.f32s("noise");
    let got = model.predict(&noise, size, 1.0, &prefix).unwrap();
    report(
        &format!("{what}, one step"),
        &got,
        &r.f32s("velocity.0"),
        1e-3,
    );
    assert!(model.unused().unwrap().is_empty());
    let sigmas = Schedule::turbo().sigmas(8, size[0] * size[1]);
    let got = denoise(&mut model, noise, size, &sigmas, &prefix, None, |_| ()).unwrap();
    report(
        &format!("{what}, all steps"),
        &got,
        &r.f32s("latents"),
        2e-2,
    );
}

#[test]
fn transformer() {
    let names = ["transformer.gguf", "text.safetensors", "dit.safetensors"];
    if let Some([gguf, text, dit]) = files(names) {
        steps("text to image", &gguf, &text, &dit);
    }
    let names = [
        "transformer.gguf",
        "edit_text.safetensors",
        "edit_dit.safetensors",
    ];
    if let Some([gguf, text, dit]) = files(names) {
        steps("edit", &gguf, &text, &dit);
    }
}

#[test]
fn autoencoder() {
    let Some([dir, dit, reference]) = files(["vae", "dit.safetensors", "vae.safetensors"]) else {
        return;
    };
    let (dit, data) = (
        std::fs::read(dit).unwrap(),
        std::fs::read(reference).unwrap(),
    );
    let r = Reference::new(&data);
    let [h, w]: [usize; 2] = serde_json::from_value(metadata(&dit, "size")).unwrap();
    let vae = Vae::open(&dir, CPU).unwrap();
    let got = vae.decode(&Reference::new(&dit).f32s("latents"), [h, w]);
    let got: Vec<f32> = got.unwrap().iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let want = r.f32s("rgba");
    report("decoder", &got, &want, 1e-4);
    let (height, width) = (16 * h, 16 * w);
    let (max, mean) = pixel_diff(&bytes(&got, height * width), &r.bytes("pixels"));
    println!("pixels: largest difference {max}, mean {mean:.1e}");
    assert!(max <= 1);

    // The picture five times as wide and high, whole and in tiles.
    let (big_h, big_w) = (5 * height, 5 * width);
    let mut big = Vec::with_capacity(4 * big_h * big_w);
    for c in 0..4 {
        for y in 0..big_h {
            // Mirrored at every seam.
            let fold = |i: usize, n: usize| {
                if (i / n).is_multiple_of(2) {
                    i % n
                } else {
                    n - 1 - i % n
                }
            };
            let row = &want[(c * height + fold(y, height)) * width..][..width];
            big.extend((0..big_w).map(|x| row[fold(x, width)]));
        }
    }
    let z = vae.encode(&big, [big_h, big_w]).unwrap();
    let size = [5 * h, 5 * w];
    let n = big_h * big_w;
    let whole = bytes(&vae.decode(&z, size).unwrap(), n);
    let tiled = bytes(&vae.decode_tiled(&z, size).unwrap(), n);
    let (max, mean) = pixel_diff(&tiled, &whole);
    println!("tiles: largest difference {max}, mean {mean:.1e}");
    let given = pixel_diff(&whole, &bytes(&big, n));
    println!(
        "encoded and decoded: largest difference {}, mean {:.1e}",
        given.0, given.1
    );
    assert!(mean < 1.0 && given.1 < 5.0);
}
