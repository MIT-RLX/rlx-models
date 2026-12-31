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

//! Requests, the command line and damaged files, with the small models.

mod common;

use std::path::Path;

use common::*;
use rlx_moss_image::{
    Control, Files, Guidance, Lora, MossImage, Picture, Request, Transformer, Vae, cli,
    reference_size,
};
use rlx_runtime::Device;

const CPU: Device = Device::Cpu;
const WEIGHTS: &str = "diffusion_pytorch_model.safetensors";

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn png(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().to_rgb8().into_raw()
}

fn save(r: &Reference, name: &str, path: &Path) {
    let shape = r.shape(name);
    let (h, w) = (shape[0] as u32, shape[1] as u32);
    let picture = image::RgbImage::from_raw(w, h, r.bytes(name)).unwrap();
    picture.save(path).unwrap();
}

/// The command line gives the pixels of the reference, up to rounding.
#[test]
fn command_line() {
    let dir = TempDir::new();
    write_model(&dir.0);
    let r = Reference::new(PIPELINE);
    let out = dir.join("out.png");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (model, output) = (path(""), path("out.png"));
    let base = [
        "--model-dir",
        &model,
        "--prompt",
        "fox",
        "--output",
        &output,
        "--height",
        "64",
        "--width",
        "96",
        "--steps",
        "4",
        "--seed",
        "42",
        "--negative-skip",
        "1",
    ];
    let run = |more: &[&str]| cli::run(&args(&[&base[..], more].concat()));
    let check = |name: &str| {
        let (max, _) = pixel_diff(&png(&out), &r.bytes(&format!("{name}.image")));
        assert!(max <= 1, "{name}: pixels differ by {max}");
    };

    run(&[]).unwrap();
    check("plain");
    run(&["--guidance", "1"]).unwrap();
    check("unguided");
    let skip = [
        "--guidance",
        "2",
        "--skip",
        "0,2",
        "--skip-scale",
        "1.5",
        "--skip-range",
        "0.25,0.75",
    ];
    run(&skip).unwrap();
    check("skip");

    save(&r, "picture", &dir.join("picture.png"));
    write_lora(&dir.0, "edit");
    // A reference of 48x32 pixels, which stays as it is.
    let picture = Picture {
        width: 48,
        height: 32,
        rgb: r.bytes("picture"),
    };
    let mut files = Files::in_dir(&dir.0);
    files.loras.push((dir.join("edit.safetensors"), 1.0));
    let edit = Request {
        prompts: vec!["fox".into()],
        seeds: vec![42],
        width: 96,
        height: 64,
        steps: 4,
        guidance: Guidance {
            negative_skip: vec![1],
            ..Guidance::default()
        },
        references: vec![picture],
        reference_pixels: 48 * 32,
        ..Request::default()
    };
    let drawn = MossImage::open(files, CPU).unwrap();
    let drawn = drawn.generate(&edit, &mut |_| ()).unwrap();
    let (max, _) = pixel_diff(&drawn[0].rgb, &r.bytes("edit.image"));
    assert!(max <= 1, "edit: pixels differ by {max}");
    let (lora, image) = (path("edit.safetensors"), path("picture.png"));
    run(&["--lora", &lora, "--image", &image, "--image-size", "39"]).unwrap();
    check("edit");

    save(&r, "color", &dir.join("color.png"));
    write_lora(&dir.0, "control");
    let (lora, color) = (path("control.safetensors"), path("color.png"));
    let control = [
        "--lora",
        &lora,
        "--color-map",
        &color,
        "--control-strength",
        "0.8",
        "--control-range",
        "0,0.6",
    ];
    run(&control).unwrap();
    check("control");

    // Two seeds, each as when drawn alone.
    run(&["--seed", "41", "--count", "2"]).unwrap();
    let want = r.bytes("plain.image");
    let (one, two) = (png(&dir.join("out-1.png")), png(&dir.join("out-2.png")));
    assert!(pixel_diff(&two, &want).0 <= 1);
    assert!(pixel_diff(&one, &want).0 > 1);

    // A directory that is not there is reported before any file of the model is opened.
    let lost = path("missing/out.png");
    let e = run(&["--transformer", "/nowhere", "--output", &lost]);
    let e = format!("{:#}", e.unwrap_err());
    assert!(e.contains("missing") && !e.contains("nowhere"), "{e}");

    for bad in [
        &["--steps"][..],
        &["--steps", "0"],
        &["--steps", "many"],
        &["--width", "100"],
        &["--width", "0"],
        &["--width", "65536"],
        &["--count", "0"],
        &["--shift", "0"],
        &["--guidance", "-1"],
        &["--guidance", "nan"],
        &["--negative-skip", "3"],
        &["--negative-skip", "x"],
        &["--skip", "1"],
        &["--skip-scale", "1"],
        &["--skip-range", "0.5,0.2"],
        &["--image", &image],
        &["--image", "/nowhere.png"],
        &["--image-size", "1"],
        &["--color-map", &color],
        &["--lora", &lora, "--color-map", &image],
        &["--control-strength", "1"],
        &["--lora", "/nowhere"],
        &["--lora", &color],
        &["--device", "abacus"],
        &["--transformer", "/nowhere"],
        &["--fast", "yes"],
    ] {
        assert!(run(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn reference_sizes() {
    assert_eq!(reference_size(48, 32, 48 * 32), [48, 32]);
    assert_eq!(reference_size(2000, 1000, 1024 * 1024), [1456, 720]);
    assert_eq!(reference_size(1, 1000, 256), [16, 512]);
}

#[test]
fn requests() {
    let dir = TempDir::new();
    write_model(&dir.0);
    let model = MossImage::open(Files::in_dir(&dir.0), CPU).unwrap();
    let ok = Request {
        prompts: vec!["fox".into()],
        width: 32,
        height: 32,
        steps: 2,
        guidance: Guidance {
            negative_skip: vec![1],
            ..Guidance::default()
        },
        ..Request::default()
    };
    let draw = |r: &Request| model.generate(r, &mut |_| ());
    let alone = draw(&ok).unwrap();
    let with = |f: fn(&mut Request)| {
        let mut r = ok.clone();
        f(&mut r);
        r
    };
    let bad: [fn(&mut Request); 10] = [
        |r| r.prompts.clear(),
        |r| r.seeds.clear(),
        |r| r.width = 0,
        |r| r.height = 24,
        |r| r.guidance.scale = f32::NAN,
        |r| r.guidance.negative_skip = vec![3],
        |r| r.guidance.skip_range = [0.0, f64::NAN],
        |r| r.shift = Some(f32::INFINITY),
        |r| r.control = Some(Control::default()),
        |r| {
            r.references.push(Picture {
                width: 32,
                height: 32,
                rgb: vec![0; 5],
            })
        },
    ];
    for (i, f) in bad.into_iter().enumerate() {
        assert!(draw(&with(f)).is_err(), "request {i}");
    }
    // An error of the caller ends the run.
    let two = with(|r| r.seeds = vec![0, 1]);
    let mut calls = 0;
    let stopped = model.generate_each(&two, &mut |_| (), &mut |i, p| {
        assert_eq!((i, &p), (0, &alone[0]));
        calls += 1;
        anyhow::bail!("disk full")
    });
    assert_eq!(stopped.unwrap_err().to_string(), "disk full");
    assert_eq!(calls, 1);

    // Any text is a prompt, and a longer one next to it does not change the first picture.
    let odd = "a\0b \u{202e}\u{1f98a}\u{301} <|im_end|> ".repeat(20);
    let mut both = with(|r| r.prompts.push(String::new()));
    both.prompts.push(odd);
    let got = draw(&both).unwrap();
    assert_eq!(got.len(), 3);
    assert!(pixel_diff(&got[0].rgb, &alone[0].rgb).0 <= 1);
    assert_ne!(got[2], alone[0]);

    // The negative prompt, the shift and the number of steps count.
    let changes: [fn(&mut Request); 3] = [
        |r| r.negative_prompt = "blur and noise".into(),
        |r| r.shift = Some(2.0),
        |r| r.steps = 3,
    ];
    for f in changes {
        assert_ne!(draw(&with(f)).unwrap(), alone);
    }
}

/// A bad autoencoder is an error before the text is encoded.
#[test]
fn autoencoder_is_checked_first() {
    let dir = TempDir::new();
    write_model(&dir.0);
    let file = dir.join("vae").join(WEIGHTS);
    let good = std::fs::read(&file).unwrap();
    let request = Request {
        prompts: vec!["fox".into()],
        width: 32,
        height: 32,
        steps: 1,
        guidance: Guidance {
            scale: 1.0,
            ..Guidance::default()
        },
        ..Request::default()
    };
    let draw = || {
        let model = MossImage::open(Files::in_dir(&dir.0), CPU).unwrap();
        let mut lines = Vec::new();
        let result = model.generate(&request, &mut |l| lines.push(l.to_string()));
        (result, lines)
    };
    let (result, lines) = draw();
    result.unwrap();
    assert!(!lines.is_empty());
    std::fs::write(&file, &good[..good.len() / 2]).unwrap();
    let (result, lines) = draw();
    assert!(result.is_err());
    assert_eq!(lines, Vec::<String>::new());
    std::fs::remove_file(&file).unwrap();
    let (result, lines) = draw();
    assert!(result.is_err());
    assert_eq!(lines, Vec::<String>::new());
}

#[test]
fn damaged_files() {
    let dir = TempDir::new();
    let file = dir.join(WEIGHTS);
    write_part(&dir.0, TRANSFORMER, WEIGHTS);
    let good = std::fs::read(&file).unwrap();
    let load = || -> anyhow::Result<()> {
        let t = Transformer::open(&dir.0, None, Vec::new(), CPU)?;
        t.embed_text(&rlx_moss_image::Caption {
            len: 1,
            states: vec![0.5; 64],
        })?;
        t.denoiser([2, 2], &[1], None, &[])?;
        t.unused().map(drop)
    };
    load().unwrap();
    for len in [0, 3, 7, 8, 100, good.len() / 2, good.len() - 1] {
        std::fs::write(&file, &good[..len]).unwrap();
        assert!(load().is_err(), "{len} bytes");
    }
    let mut huge = good.clone();
    huge[..8].fill(0xff);
    std::fs::write(&file, &huge).unwrap();
    assert!(load().is_err());
    let lora = Lora::open(&file, 1.0).err().unwrap();
    assert!(!format!("{lora:#}").is_empty());

    let all = weights(TRANSFORMER);
    let edit = |f: &dyn Fn(&mut Tensors)| {
        let mut t = all.clone();
        f(&mut t);
        write_safetensors(&file, &t);
        format!("{:#}", load().unwrap_err())
    };
    let name = "layers.1.proj.ffn_down.weight";
    let missing = edit(&|t| drop(t.remove(name)));
    assert!(missing.contains(name), "{missing}");
    let turned = edit(&|t| t.get_mut(name).unwrap().0.reverse());
    assert!(
        turned.contains(name) && turned.contains("shape"),
        "{turned}"
    );
    let extra = edit(&|t| drop(t.insert("moe.0.weight".into(), (vec![1], vec![0.0]))));
    assert!(extra.contains("moe.0.weight"), "{extra}");

    let vae = TempDir::new();
    write_part(&vae.0, VAE, WEIGHTS);
    let mut t = weights(VAE);
    t.get_mut("decoder.conv_in.weight").unwrap().0.swap(0, 1);
    write_safetensors(&vae.join(WEIGHTS), &t);
    let e = format!("{:#}", Vae::open(&vae.0, CPU).err().unwrap());
    assert!(e.contains("decoder.conv_in.weight"), "{e}");
}
