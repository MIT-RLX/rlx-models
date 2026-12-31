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

//! Small random models against diffusers and transformers
//! (`scripts/krea2_dump_reference.py tiny`).

mod common;

use common::*;
use rlx_krea2::{
    Features, Files, Krea2, LoraFile, Picture, Planes, PromptTokenizer, References, Request,
    Schedule, TextEncoder, Transformer, Vae, Vision, denoise, noise,
};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;
const TAPS: [usize; 3] = [1, 2, 3];
/// Tokens of the pictures.
const SIZE: [usize; 2] = [2, 3];

fn given() -> [Picture; 2] {
    [picture(120, 80, 0), picture(50, 70, 1)]
}

/// The states of prompts about pictures, without the start of the template.
fn states(dir: &TempDir, texts: &[&str], pictures: &[Picture]) -> Vec<rlx_krea2::States> {
    let tokenizer = PromptTokenizer::open(&dir.join("tokenizer")).unwrap();
    let encoder = TextEncoder::open(&dir.join("text_encoder"), &TAPS, CPU).unwrap();
    let mut features = Features::default();
    let seen: Vec<Planes> = pictures.iter().map(Picture::for_vision).collect();
    if !seen.is_empty() {
        let vision = Vision::open(&dir.join("text_encoder"), CPU).unwrap();
        features = vision.encode(&seen).unwrap();
        assert!(vision.unused().unwrap().len() > 10);
    }
    let sizes: Vec<[usize; 2]> = seen.iter().map(|p| p.size.map(|n| n / 32)).collect();
    let prompts: Vec<_> = texts
        .iter()
        .map(|t| tokenizer.encode(t, &sizes).unwrap().0)
        .collect();
    let mut all = encoder.encode(&prompts, &features).unwrap();
    encoder.unused().unwrap();
    for s in &mut all {
        let start = tokenizer.prefix_len();
        s.len -= start;
        s.values
            .drain(..start * TAPS.len() * encoder.config().hidden_size);
    }
    all
}

/// The states of the text encoder, for prompts with none, one and two pictures.
#[test]
fn prompts() {
    let dir = TempDir::new();
    write_model(&dir.0, true);
    let r = Reference::new(TEXT);
    let check = |name: &str, got: &rlx_krea2::States| {
        let want = r.f32s(&format!("states.{name}"));
        assert_close(name, &got.values, &want);
    };
    // Alone, and with a longer one.
    let both = states(&dir, &["a red fox", ""], &[]);
    check("text", &both[0]);
    check("empty", &both[1]);
    check("empty", &states(&dir, &[""], &[])[0]);
    check("one", &states(&dir, &["a red fox"], &given()[..1])[0]);
    check("two", &states(&dir, &["a fox in snow"], &given())[0]);
}

/// Pictures in the sizes the networks get them, some of their pixels.
#[test]
fn resized_pictures() {
    let r = Reference::new(TEXT);
    let sizes = [(120, 80), (50, 70), (500, 400), (1200, 1000), (33, 500)];
    for (i, (w, h)) in sizes.into_iter().enumerate() {
        let p = picture(w, h, i);
        for (what, got) in [("seen", p.for_vision()), ("latent", p.for_autoencoder())] {
            let name = format!("{what}.{w}x{h}");
            let size = r.u32s(&format!("{name}.size"));
            assert_eq!(got.size.map(|n| n as u32)[..], size, "{name}");
            let some: Vec<f32> = got.values.iter().step_by(997).copied().collect();
            assert_close(&name, &some, &r.f32s(&name));
        }
    }
}

#[test]
fn autoencoder() {
    let dir = TempDir::new();
    write_part(&dir.0, VAE, "model.safetensors");
    let r = Reference::new(VAE);
    let vae = Vae::open(&dir.0, CPU).unwrap();
    let got = vae.decode(&r.f32s("tokens"), SIZE).unwrap();
    assert_eq!(got.size, [32, 48]);
    assert_close("decoded", &got.values, &r.f32s("decoded"));
    let rgb = Planes {
        size: [32, 48],
        values: r.f32s("rgb"),
    };
    let (tokens, size) = vae.encode(&rgb).unwrap();
    assert_eq!(size, SIZE);
    assert_close("encoded", &tokens, &r.f32s("encoded"));
}

#[test]
fn schedules() {
    let all = metadata(PIPELINE, "schedules");
    for (key, want) in all.as_object().unwrap() {
        let [kind, steps, tokens] = key.split('.').collect::<Vec<_>>()[..] else {
            panic!("{key}")
        };
        let schedule = match kind {
            "raw" => Schedule::raw(),
            _ => Schedule::turbo(),
        };
        let got = schedule.sigmas(steps.parse().unwrap(), tokens.parse().unwrap());
        let want: Vec<f32> = serde_json::from_value(want.clone()).unwrap();
        assert_close(key, &got, &want);
    }
}

/// The latent pictures of all steps.
#[test]
fn latents() {
    let dir = TempDir::new();
    write_model(&dir.0, true);
    write_lora(&dir.join("lora.safetensors"));
    let r = Reference::new(PIPELINE);
    let vae = Vae::open(&dir.join("vae"), CPU).unwrap();
    let run = |texts: &[&str], pictures: &[Picture], turbo, steps, guidance, lora: Option<f32>| {
        let mut model = Transformer::open(&dir.join("transformer"), CPU).unwrap();
        if let Some(strength) = lora {
            let path = dir.join("lora.safetensors");
            model.add_lora(&path, strength).unwrap();
        }
        let prompts = model.contexts(&states(&dir, texts, pictures)).unwrap();
        let mut references = References::default();
        for p in pictures {
            let (tokens, size) = vae.encode(&p.for_autoencoder()).unwrap();
            references.tokens.extend(tokens);
            references.sizes.push(size);
        }
        let schedule = match turbo {
            true => Schedule::turbo(),
            false => Schedule::raw(),
        };
        model.prepare(SIZE, &references, &prompts).unwrap();
        assert!(model.unused().unwrap().is_empty());
        let got = denoise(
            &mut model,
            noise(42, 4, SIZE).unwrap(),
            SIZE,
            &schedule.sigmas(steps, 6),
            &references,
            &prompts[0],
            prompts.get(1).map(|n| (n, guidance)),
            |_| (),
        );
        got.unwrap()
    };
    let check = |name: &str, got: &[f32]| {
        // Guidance also enlarges the rounding: in the reference 5e-6 to 8e-6, against f64.
        let tol = if ["negative", "references"].contains(&name) {
            3e-5
        } else {
            TOL
        };
        let want = r.f32s(&format!("latents.{name}"));
        assert_within(tol, name, got, &want);
    };
    let fox = ["a red fox"];
    check("turbo", &run(&fox, &[], true, 8, 0.0, None));
    let two = ["a red fox", "blur in the snow"];
    check("negative", &run(&two, &[], false, 3, 2.0, None));
    check("reference", &run(&fox, &given()[..1], true, 8, 0.0, None));
    let two = ["a fox in snow", ""];
    check("references", &run(&two, &given(), false, 2, 4.5, None));
    check("lora", &run(&fox, &[], true, 2, 0.0, Some(0.75)));
    // Another strength is another picture, and none is that of the model.
    let e = rel_err(
        &run(&fox, &[], true, 2, 0.0, Some(0.5)),
        &r.f32s("latents.lora"),
    );
    assert!(e > 1e-3, "{e}");
    let plain = run(&fox, &[], true, 2, 0.0, None);
    assert_close("none", &run(&fox, &[], true, 2, 0.0, Some(0.0)), &plain);
}

/// From prompts and pictures to pixels.
#[test]
fn pictures() {
    let dirs = [TempDir::new(), TempDir::new()];
    write_model(&dirs[0].0, false);
    write_model(&dirs[1].0, true);
    let lora = dirs[1].join("lora.safetensors");
    write_lora(&lora);
    let open = |files: Files| Krea2::open(files, CPU).unwrap();
    let [raw, turbo] = dirs.each_ref().map(|d| Files::in_dir(&d.0).unwrap());
    let mut changed = turbo.clone();
    changed.loras.push(LoraFile {
        path: lora,
        strength: 0.75,
    });
    let [raw, turbo, changed] = [raw, turbo, changed].map(open);
    let r = Reference::new(PIPELINE);
    let ask = |prompt: &str, steps: Option<usize>, guidance: Option<f32>| Request {
        prompts: vec![prompt.into()],
        seeds: vec![42],
        size: Some([32, 48]),
        steps,
        guidance,
        ..Request::default()
    };
    let mut negative = ask("a red fox", Some(3), Some(2.0));
    negative.negative_prompt = Some("blur in the snow".into());
    let mut batch = ask("a red fox in the snow", Some(2), Some(0.0));
    batch.prompts.push("fox".into());
    let mut reference = ask("a red fox", None, None);
    reference.references = given()[..1].to_vec();
    let mut references = ask("a fox in snow", Some(2), None);
    references.references = given().to_vec();
    let cases = [
        ("turbo", &turbo, ask("a red fox", None, None)),
        ("raw", &raw, ask("a red fox", Some(4), None)),
        ("negative", &raw, negative),
        ("batch", &raw, batch),
        ("reference", &turbo, reference),
        ("references", &raw, references),
        ("lora", &changed, ask("a red fox", Some(2), None)),
    ];
    for (name, model, request) in cases {
        let got = model.generate(&request, &mut |_| ()).unwrap();
        for (i, p) in got.iter().enumerate() {
            let name = match got.len() {
                1 => name.to_string(),
                _ => format!("{name}.{i}"),
            };
            assert_eq!([p.height, p.width, 3], r.shape(&name)[..], "{name}");
            let (max, mean) = pixel_diff(&p.rgb, &r.bytes(&name));
            println!("{name}: at most {max}, {mean:.4} on average");
            assert!(max <= 1 && mean < 0.01, "{name}: {max}, {mean}");
        }
    }
}
