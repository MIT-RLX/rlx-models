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
//! Small random models against diffusers and transformers
//! (`scripts/qwen_image_dump_reference.py tiny`).

mod common;

use common::*;
use rlx_qwen_image::{
    Files, Picture, PromptTokenizer, QwenImage, Request, Schedule, TextEncoder, Vae, Vision,
};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;

/// The states of the text encoder, for prompts with none, one and two pictures.
#[test]
fn prompts() {
    let dir = TempDir::new();
    write_model(&dir.0, None);
    let r = Reference::new(TEXT);
    let encoder = TextEncoder::open_vl(&dir.join("text_encoder"), CPU).unwrap();
    let vision = Vision::open(&dir.join("text_encoder"), CPU).unwrap();
    let tokenizer = PromptTokenizer::open(&dir.join("processor")).unwrap();
    let pictures: Vec<(Vec<f32>, [usize; 2])> = ["seen.0", "seen.1"]
        .iter()
        .map(|name| {
            let p = picture(&r, name);
            // Over white, as the pipeline of diffusers has it.
            let pixels = p.rgba.as_chunks::<4>().0;
            let one = |p: &[u8; 4], c: usize| {
                let a = f32::from(p[3]) / 255.0;
                let v = (f32::from(p[c]) * a + 255.0 * (1.0 - a)).round();
                v / 127.5 - 1.0
            };
            let planes = (0..3).flat_map(|c| pixels.iter().map(move |p| one(p, c)));
            (planes.collect(), [p.height, p.width])
        })
        .collect();
    let mut prompts = Vec::new();
    let cases = [
        ("text", "a red fox", 0),
        ("empty", "", 0),
        ("one", "a red fox", 1),
        ("two", "a fox in snow", 2),
    ];
    for (_, text, n) in cases {
        let shapes: Vec<[usize; 2]> = pictures[..n]
            .iter()
            .map(|(_, [h, w])| [h / 16, w / 16])
            .collect();
        let (mut prompt, _) = tokenizer.encode(text, &shapes).unwrap();
        if n > 0 {
            let p = vision.encode(&pictures[..n], tokenizer.image_token());
            prompt.pictures = Some(p.unwrap());
        }
        prompts.push(prompt);
    }
    let dim = encoder.config().hidden_size;
    let skip = tokenizer.system_len() * dim;
    for (name, prompt) in cases.iter().map(|c| c.0).zip(&prompts) {
        let alone = encoder
            .encode_prompts(std::slice::from_ref(prompt))
            .unwrap();
        let want = r.f32s(&format!("states.{name}"));
        assert_close(name, &alone[0].states[skip..], &want);
    }
    // Together, padded to the longest.
    let all = encoder.encode_prompts(&prompts).unwrap();
    for ((name, ..), c) in cases.iter().zip(&all) {
        let want = r.f32s(&format!("states.{name}"));
        assert_close(name, &c.states[skip..], &want);
    }
    encoder.unused().unwrap();
}

#[test]
fn autoencoder() {
    let dir = TempDir::new();
    let path = dir.join("vae");
    write_part(&path, VAE, "model.safetensors");
    let r = Reference::new(VAE);
    let vae = Vae::open(&path, CPU).unwrap();
    let c = vae.config().clone();
    let shape = r.shape("z");
    let size = [shape[1], shape[2]];
    let n = size[0] * size[1];
    // The tokens of a latent image and back.
    let tokens = |z: &[f32]| -> Vec<f32> {
        (0..n)
            .flat_map(|i| (0..c.z_dim).map(move |ch| (i, ch)))
            .map(|(i, ch)| (z[ch * n + i] - c.mean[ch]) / c.std[ch])
            .collect()
    };
    let got = vae.decode(&tokens(&r.f32s("z")), size).unwrap();
    let got: Vec<f32> = got.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    assert_close("decoded", &got, &r.f32s("decoded"));
    let shape = r.shape("rgba");
    let got = vae.encode(&r.f32s("rgba"), [shape[1], shape[2]]).unwrap();
    assert_close("encoded", &got, &tokens(&r.f32s("mean")));
    let unused = vae.unused().unwrap();
    assert!(unused.iter().all(|l| l.contains("time_conv")), "{unused:?}");
}

#[test]
fn schedules() {
    let all = metadata(PIPELINE, "schedules");
    for (key, want) in all.as_object().unwrap() {
        let (steps, tokens) = key.split_once('.').unwrap();
        let got = Schedule::base().sigmas(steps.parse().unwrap(), tokens.parse().unwrap());
        let want: Vec<f32> = serde_json::from_value(want.clone()).unwrap();
        assert_close(key, &got, &want);
    }
    let turbo = Schedule::turbo();
    assert_eq!(turbo.sigmas(8, 4096)[..3], [1.0, 0.978453, 0.95418]);
    assert_eq!(turbo.sigmas(8, 4096)[8], 0.0);
    assert_eq!(turbo.sigmas(2, 4096), [1.0, 0.5, 0.0]);
    // One step from noise to picture has nothing to stretch.
    assert_eq!(Schedule::base().sigmas(1, 4096), [1.0, 0.0]);
}

/// From prompts and pictures to pixels.
#[test]
fn pictures() {
    let dirs = [TempDir::new(), TempDir::new()];
    write_model(&dirs[0].0, None);
    write_model(&dirs[1].0, Some(TURBO));
    let [base, turbo] = dirs
        .each_ref()
        .map(|d| QwenImage::open(Files::in_dir(&d.0), CPU).unwrap());
    let r = Reference::new(PIPELINE);
    let text = Reference::new(TEXT);
    let given = ["picture.0", "picture.1"].map(|n| picture(&text, n));
    let size = Some([64, 96]);
    let ask = |prompt: &str, steps: Option<usize>| Request {
        prompts: vec![prompt.into()],
        seeds: vec![42],
        size,
        steps,
        image_size: 256,
        ..Request::default()
    };
    let guided = |mut r: Request, negative: &str, guidance: f32| {
        r.negative_prompt = Some(negative.into());
        r.guidance = guidance;
        r
    };
    let about = |mut r: Request, images: &[Picture]| {
        r.images = images.to_vec();
        r
    };
    let mut batch = ask("a red fox in the snow", Some(2));
    batch.prompts.push("fox".into());
    let mut edit = about(ask("a red fox", None), &given[..1]);
    edit.size = None;
    let cases = [
        ("turbo", &turbo, ask("a red fox", None)),
        ("base", &base, ask("a red fox", Some(4))),
        ("cfg", &base, guided(ask("a red fox", Some(3)), "blur", 3.0)),
        ("batch", &base, batch),
        ("edit", &turbo, edit),
        ("two", &base, about(ask("a fox in snow", Some(2)), &given)),
        (
            "edit_cfg",
            &base,
            guided(
                about(ask("a fox", Some(2)), &given[1..]),
                "blur in snow",
                2.0,
            ),
        ),
    ];
    for (name, model, request) in cases {
        let got = model.generate(&request, &mut |_| ()).unwrap();
        for (i, p) in got.iter().enumerate() {
            let name = match got.len() {
                1 => name.to_string(),
                _ => format!("{name}.{i}"),
            };
            let want = picture(&r, &name);
            assert_eq!([p.height, p.width], [want.height, want.width], "{name}");
            let (max, mean) = pixel_diff(&p.rgba, &want.rgba);
            println!("{name}: at most {max}, {mean:.4} on average");
            assert!(max <= 1 && mean < 0.01, "{name}: {max}, {mean}");
        }
    }
}
