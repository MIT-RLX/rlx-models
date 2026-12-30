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

//! Small random models against diffusers and transformers.

mod common;

use common::*;
use rlx_runtime::Device;
use rlx_sdxl::{
    Condition, Files, Generator, Guidance, Hold, Model, Picture, Request, Schedule,
    SchedulerConfig, Sdxl, Unet, condition, text, vae,
};
use serde_json::Value;

const CPU: Device = Device::Cpu;

fn open(files: &Files) -> Model {
    Model::open(files, Hold::Stored, &mut |_| ()).unwrap()
}

fn model_in(dir: &TempDir) -> Files {
    Files {
        model: Some(dir.0.clone()),
        ..Files::default()
    }
}

#[test]
fn schedulers() {
    let r = Reference::new(SCHEDULERS);
    let cases = metadata(SCHEDULERS, "cases");
    let cases = cases.as_array().unwrap();
    assert!(cases.len() > 40);
    let start = synth("start", &[16]);
    for (i, case) in cases.iter().enumerate() {
        let name = format!("{} {}", case["config"], case["steps"]);
        let cfg = SchedulerConfig::from_json(case["config"].as_object().unwrap()).unwrap();
        let steps = case["steps"].as_u64().unwrap() as usize;
        let mut s = Schedule::new(&cfg, steps).unwrap();
        let times = r.f32s(&format!("{i}.timesteps"));
        assert_close(&name, &s.timesteps, &times);
        assert_close(&name, &[s.start()], &r.f32s(&format!("{i}.start")));
        let mut x: Vec<f32> = start.iter().map(|v| v * s.start()).collect();
        let mut rng = Generator::new(i as u64);
        let path = r.f32s(&format!("{i}.path"));
        for (j, want) in path.chunks(16).enumerate() {
            let y = s.scale(&x, j);
            let out = synth(&format!("out.{j}"), &[16]);
            let e: Vec<f32> = y.iter().zip(out).map(|(y, o)| 0.7 * y + 0.3 * o).collect();
            x = s.step(&x, &e, j, &mut rng);
            assert_close(&format!("{name} step {j}"), &x, want);
        }
        let noisy = s.add_noise(
            &synth("start", &[1, 16]),
            &synth("noise", &[1, 16]),
            steps / 2,
        );
        assert_close(&name, &noisy, &r.f32s(&format!("{i}.noisy")));
    }

    let mut lcm = SchedulerConfig::published();
    lcm.solver = rlx_sdxl::Solver::Lcm;
    let all = (1..=50).flat_map(|n| Schedule::new(&lcm, n).unwrap().timesteps);
    assert_eq!(all.collect::<Vec<_>>(), r.f32s("lcm"));
}

fn check_text(model: &Model, r: &Reference, second: &str) {
    let ids: Vec<Vec<u32>> = r.u32s("ids").chunks(77).map(<[u32]>::to_vec).collect();
    let e = model.text.as_ref().unwrap();
    let one = text::encode(&e.cfg, &e.weights, &ids, &[0, 1], false, CPU).unwrap();
    let all = |of: fn(&text::Encoded) -> &[f32], t: &[text::Encoded]| -> Vec<f32> {
        t.iter().flat_map(of).copied().collect()
    };
    assert_close("first", &all(|e| &e.hidden[0], &one), &r.f32s("1.hidden"));
    assert_close("skip", &all(|e| &e.hidden[1], &one), &r.f32s("1.skip"));
    assert!(one[0].pooled.is_none());
    let e = &model.text_2;
    let two = text::encode(&e.cfg, &e.weights, &ids, &[1, 0], true, CPU).unwrap();
    let pooled = |e: &text::Encoded| -> Vec<f32> { e.pooled.clone().unwrap() };
    let pooled: Vec<f32> = two.iter().flat_map(pooled).collect();
    let hidden = all(|e| &e.hidden[1], &two);
    assert_close("second", &hidden, &r.f32s(&format!("{second}.hidden")));
    assert_close("pooled", &pooled, &r.f32s(&format!("{second}.pooled")));
}

#[test]
fn text_encoders() {
    let r = Reference::new(TEXT);
    let dir = TempDir::new();
    write_model(&dir.0, false);
    check_text(&open(&model_in(&dir)), &r, "2");
    let dir = TempDir::new();
    write_single(&dir.0);
    let files = Files {
        model: Some(dir.join("model.safetensors")),
        config: Some(dir.join("config")),
        ..Files::default()
    };
    check_text(&open(&files), &r, "open");
}

/// The condition the script gives a UNet.
fn made_condition(model: &Model) -> Condition {
    let c = &model.unet;
    let sizes = [80.0, 56.0, 3.0, 9.0, 72.0, 64.0];
    let n = if model.takes_score() { 5 } else { 6 };
    let context = synth("context", &[1, 77, c.context]);
    condition(c, context, &synth("pooled", &[24]), &sizes[..n]).unwrap()
}

fn predict(model: &Model, time: f32) -> Vec<f32> {
    let mut unet = Unet::load(&model.unet, &model.unet_weights, [10, 7], CPU).unwrap();
    let x = synth("x", &[1, 4, 10, 7]);
    unet.predict(&x, time, &made_condition(model)).unwrap()
}

#[test]
fn unets() {
    let r = Reference::new(UNET);
    for (refiner, key) in [(false, "base"), (true, "refiner")] {
        let dir = TempDir::new();
        write_model(&dir.0, refiner);
        let model = open(&model_in(&dir));
        assert_eq!(model.takes_score(), refiner);
        assert_eq!(model.text.is_none(), refiner);
        for time in [981.0, 1.0] {
            let want = r.f32s(&format!("{key}.{time}"));
            assert_close(key, &predict(&model, time), &want);
        }
        // The names of the original code, in a file of the UNet alone.
        let names = metadata(UNET, key)["names"].clone();
        let one = |(n, t)| {
            let name: &str = names[&n].as_str().unwrap();
            let name = name.strip_prefix("model.diffusion_model.").unwrap();
            (name.to_string(), t)
        };
        let tensors: Tensors = weights(UNET, key).into_iter().map(one).collect();
        write_safetensors(&dir.join("original.safetensors"), &tensors);
        let files = Files {
            unet: Some(dir.join("original.safetensors")),
            config: Some(dir.0.clone()),
            ..model_in(&dir)
        };
        let want = r.f32s(&format!("{key}.981"));
        assert_close(key, &predict(&open(&files), 981.0), &want);
    }
}

#[test]
fn autoencoder() {
    let r = Reference::new(VAE);
    let layout = TempDir::new();
    write_model(&layout.0, false);
    let single = TempDir::new();
    write_single(&single.0);
    let single = Files {
        model: Some(single.join("model.safetensors")),
        config: Some(single.join("config")),
        ..Files::default()
    };
    for model in [open(&model_in(&layout)), open_owned(&single)] {
        let (cfg, w) = (&model.vae, &model.vae_weights);
        let z = synth("z", &[1, 4, 5, 3]);
        let z: Vec<f32> = z.iter().map(|v| v * cfg.scaling).collect();
        let mut decoder = vae::Decoder::load(cfg, w, [5, 3], CPU).unwrap();
        let decoded = decoder.decode(&z).unwrap();
        assert_close("decoded", &decoded, &r.f32s("decoded"));
        let rgb = synth("rgb", &[1, 3, 40, 24]);
        let rgb: Vec<f32> = rgb.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        let moments = vae::encode(cfg, w, &rgb, [40, 24], CPU).unwrap();
        assert_close("moments", &moments, &r.f32s("moments"));
    }
}

fn open_owned(files: &Files) -> Model {
    open(files)
}

fn number(case: &Value, key: &str) -> Option<f64> {
    case[key].as_f64()
}

fn text_of(case: &Value, key: &str) -> Option<String> {
    case[key].as_str().map(str::to_string)
}

#[test]
fn pipelines() {
    let r = Reference::new(PIPELINE);
    let (base, refiner) = (TempDir::new(), TempDir::new());
    write_model(&base.0, false);
    write_model(&refiner.0, true);
    let picture = Picture {
        width: 50,
        height: 70,
        rgb: r.bytes("source"),
    };
    // As the script runs them.
    let order = [
        "plain",
        "negative",
        "ancestral",
        "lcm",
        "picture",
        "picture_dpm",
        "refined",
        "refiner",
    ];
    let cases = metadata(PIPELINE, "cases");
    assert_eq!(cases.as_object().unwrap().len(), order.len());
    for (i, name) in order.into_iter().enumerate() {
        let case = &cases[name];
        let main = if name == "refiner" { &refiner } else { &base };
        let scheduler = main.join("this.json");
        write_json(&scheduler, &case["scheduler"]);
        let files = Files {
            scheduler: Some(scheduler),
            ..model_in(main)
        };
        let second = number(case, "refiner_start").map(|_| model_in(&refiner));
        let mut log = |_: &str| ();
        let model = Sdxl::open(&files, second.as_ref(), Hold::Stored, CPU, &mut log).unwrap();
        let pair = |key: &str| -> Option<(usize, usize)> {
            serde_json::from_value(case[key].clone()).ok()
        };
        let request = Request {
            prompts: vec![text_of(case, "prompt").unwrap()],
            prompt_2: text_of(case, "prompt_2"),
            negative_prompt: text_of(case, "negative"),
            negative_prompt_2: text_of(case, "negative_2"),
            // The reference is the second picture: nothing of the first may be left over.
            seeds: vec![7, 100 + i as u64],
            width: 56,
            height: 80,
            steps: number(case, "steps").unwrap() as usize,
            guidance: Guidance {
                scale: number(case, "guidance").unwrap() as f32,
                rescale: number(case, "rescale").unwrap_or(0.0) as f32,
            },
            sizes: rlx_sdxl::Sizes {
                original: pair("original"),
                crop: pair("crop").unwrap_or_default(),
                target: pair("target"),
            },
            clip_skip: number(case, "clip_skip").unwrap_or(0.0) as usize,
            image: number(case, "strength").map(|s| (picture.clone(), s)),
            refiner_start: number(case, "refiner_start").unwrap_or(0.8),
        };
        let got = model.generate(&request, &mut log).unwrap();
        let want = r.bytes(name);
        let spread = want.iter().max().unwrap() - want.iter().min().unwrap();
        let (max, mean) = pixel_diff(&got[1].rgb, &want);
        println!("{name}: {max} {mean}, reference spans {spread}");
        assert!(spread > 20, "{name}: the reference is flat");
        assert!(max <= 1 && mean < 0.01, "{name}: {max} {mean}");
    }
}

#[test]
fn loras() {
    let r = Reference::new(LORA);
    let files = metadata(LORA, "files");
    let ids: Vec<Vec<u32>> = Reference::new(TEXT)
        .u32s("ids")
        .chunks(77)
        .map(<[u32]>::to_vec)
        .collect();
    let dir = TempDir::new();
    write_model(&dir.0, false);
    let none = r.f32s("none.unet");
    for (name, shapes) in files.as_object().unwrap() {
        let mut tensors = made(shapes);
        for (key, (_, v)) in &mut tensors {
            if key.ends_with(".alpha") {
                *v = vec![2.0];
            }
        }
        let path = dir.join(&format!("{name}.safetensors"));
        let note = metadata(LORA, "note").to_string();
        let note = (name == "peft").then_some(("lora_adapter_metadata", note));
        write_with_note(&path, &tensors, note);
        let model = open(&Files {
            loras: vec![(path, 0.8)],
            ..model_in(&dir)
        });
        let want = r.f32s(&format!("{name}.unet"));
        assert!(
            rel_err(&none, &want) > 100.0 * TOL,
            "{name} changes nothing"
        );
        assert_close(name, &predict(&model, 981.0), &want);
        if name == "mid" {
            continue;
        }
        let e = model.text.as_ref().unwrap();
        let one = text::encode(&e.cfg, &e.weights, &ids, &[0], false, CPU).unwrap();
        let e = &model.text_2;
        let two = text::encode(&e.cfg, &e.weights, &ids, &[0], true, CPU).unwrap();
        let hidden = |t: &[text::Encoded]| -> Vec<f32> {
            t.iter().flat_map(|e| e.hidden[0].clone()).collect()
        };
        assert_close(name, &hidden(&one), &r.f32s(&format!("{name}.text")));
        assert_close(name, &hidden(&two), &r.f32s(&format!("{name}.text_2")));
        let pooled: Vec<f32> = two.iter().flat_map(|e| e.pooled.clone().unwrap()).collect();
        assert_close(name, &pooled, &r.f32s(&format!("{name}.pooled")));
    }
}
