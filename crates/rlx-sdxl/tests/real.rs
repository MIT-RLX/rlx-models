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

//! Published weights against `scripts/sdxl_dump_reference.py real`. Set SDXL_REFERENCE to its
//! output; the paths of the model are in there. Without it there is nothing to test.

mod common;

use std::time::Instant;

use common::{Reference, metadata, pixel_diff, rel_err};
use rlx_runtime::Device;
use rlx_sdxl::{
    Condition, Files, Generator, Guidance, Hold, Model, Prediction, Schedule, Solver, Spacing,
    Unet, condition, denoise, picture_to_rgb, text, to_picture, vae,
};

const CPU: Device = Device::Cpu;

fn near(what: &str, got: &[f32], want: &[f32], limit: f32) {
    let e = rel_err(got, want);
    println!("{what}: {e:.1e}");
    assert!(e <= limit, "{what}: {e:e}");
}

#[test]
fn published() {
    let Some(path) = std::env::var_os("SDXL_REFERENCE") else {
        eprintln!("SDXL_REFERENCE is not set: published weights are not tested");
        return;
    };
    let bytes = std::fs::read(path).unwrap();
    let r = Reference::new(&bytes);
    let args = metadata(&bytes, "args");
    let text_of = |key: &str| args[key].as_str().map(str::to_string);
    let number = |key: &str| args[key].as_f64().unwrap();
    let loras = args["lora"].as_array().unwrap().iter().map(|v| {
        let v = v.as_str().unwrap();
        let (file, scale) = v.split_once('=').unwrap_or((v, "1"));
        (file.into(), scale.parse().unwrap())
    });
    let files = Files {
        model: text_of("model").map(Into::into),
        config: text_of("config").map(Into::into),
        vae: text_of("vae").map(Into::into),
        loras: loras.collect(),
        ..Files::default()
    };
    let mut log = |s: &str| println!("{s}");
    let model = Model::open(&files, Hold::Stored, &mut log).unwrap();

    let guided = number("guidance") > 1.0;
    let negative = text_of("negative");
    let prompts = [
        text_of("prompt").unwrap(),
        negative.clone().unwrap_or_default(),
    ];
    let mut encoded = Vec::new();
    for (i, e) in [model.text.as_ref().unwrap(), &model.text_2]
        .into_iter()
        .enumerate()
    {
        let ids = prompts.each_ref().map(|p| e.tokenizer.encode(p).unwrap().0);
        assert_eq!(ids.concat(), r.u32s(&format!("ids.{}", i + 1)));
        encoded.push(text::encode(&e.cfg, &e.weights, &ids, &[0], i == 1, CPU).unwrap());
    }
    let join = |i: usize| -> Vec<f32> {
        let [a, b] = [0, 1].map(|t: usize| &encoded[t][i].hidden[0]);
        let rows = a.chunks(a.len() / 77).zip(b.chunks(b.len() / 77));
        rows.flat_map(|(a, b)| [a, b].concat()).collect()
    };
    let pooled = |i: usize| encoded[1][i].pooled.clone().unwrap();
    near("text", &join(0), &r.f32s("positive"), 1e-4);
    near("pooled text", &pooled(0), &r.f32s("pooled"), 1e-4);
    if negative.is_some() && guided {
        near("negative text", &join(1), &r.f32s("negative"), 1e-4);
        near("pooled", &pooled(1), &r.f32s("negative_pooled"), 1e-4);
    }

    let (width, height) = (number("width") as usize, number("height") as usize);
    let size = [height / 8, width / 8];
    let [h, w] = [height as f32, width as f32];
    let told = |context: Vec<f32>, pooled: &[f32]| -> Condition {
        condition(&model.unet, context, pooled, &[h, w, 0.0, 0.0, h, w]).unwrap()
    };
    let positive = told(r.f32s("positive"), &r.f32s("pooled"));
    let away = match guided {
        true => told(r.f32s("negative"), &r.f32s("negative_pooled")),
        false => positive.clone(),
    };
    let mut cfg = model.scheduler.clone();
    cfg.solver = match text_of("scheduler").as_deref() {
        Some("euler") => Solver::Euler,
        Some("euler-a") => Solver::EulerAncestral,
        Some("dpm++2m") => Solver::DpmPlusPlus,
        _ => Solver::Lcm,
    };
    cfg.karras = args["karras"] == true;
    if let Some(s) = text_of("spacing") {
        cfg.spacing = match s.as_str() {
            "trailing" => Spacing::Trailing,
            "leading" => Spacing::Leading,
            _ => Spacing::Linspace,
        };
    }
    assert_eq!(cfg.prediction, Prediction::Noise);
    let steps = number("steps") as usize;
    let mut schedule = Schedule::new(&cfg, steps).unwrap();
    let mut rng = Generator::new(number("seed") as u64);
    let n = 4 * size[0] * size[1];
    let mut from = 0;
    let x: Vec<f32> = match text_of("image") {
        Some(path) => {
            let picture = image::open(path).unwrap().to_rgb8();
            let picture = rlx_sdxl::Picture {
                width: picture.width() as usize,
                height: picture.height() as usize,
                rgb: picture.into_raw(),
            };
            let rgb = picture_to_rgb(&picture, width, height).unwrap();
            let start = Instant::now();
            let moments = vae::encode(&model.vae, &model.vae_weights, &rgb, [height, width], CPU);
            let moments = moments.unwrap();
            println!("encoded in {:.1} s", start.elapsed().as_secs_f32());
            near("encoder", &moments, &r.f32s("moments"), 1e-3);
            from = steps - ((steps as f64 * number("strength")) as usize).min(steps);
            let start = vae::sample(&model.vae, &moments, &mut rng);
            schedule.add_noise(&start, &rng.randn(n), from)
        }
        None => rng.randn(n).iter().map(|v| v * schedule.start()).collect(),
    };
    {
        let start = Instant::now();
        let mut unet = Unet::load(&model.unet, &model.unet_weights, size, CPU).unwrap();
        println!("loaded in {:.1} s", start.elapsed().as_secs_f32());
        let time = r.f32s("first.time")[0];
        let out = unet.predict(&r.f32s("first.in"), time, &positive).unwrap();
        near("UNet", &out, &r.f32s("first.out"), 1e-3);
        let guidance = Guidance {
            scale: number("guidance") as f32,
            rescale: 0.0,
        };
        let told = [&positive, &away];
        let range = [from, steps];
        let x = denoise(
            &mut unet,
            &mut schedule,
            range,
            guidance,
            told,
            x,
            &mut rng,
            &mut log,
        )
        .unwrap();
        near("latents after all steps", &x, &r.f32s("latents"), 2e-2);
    }
    let start = Instant::now();
    let mut decoder = vae::Decoder::load(&model.vae, &model.vae_weights, size, CPU).unwrap();
    let decoded = decoder.decode(&r.f32s("latents")).unwrap();
    println!("decoded in {:.1} s", start.elapsed().as_secs_f32());
    near("decoder", &decoded, &r.f32s("decoded"), 1e-3);
    let want = to_picture(&r.f32s("decoded"), width, height);
    let (max, mean) = pixel_diff(&to_picture(&decoded, width, height).rgb, &want.rgb);
    println!("pixels: {max} at most, {mean:.4} on average");
}
