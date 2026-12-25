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

//! The whole pipeline from a model directory, and files and requests that must fail.

mod common;

use std::cell::RefCell;
use std::path::Path;

use common::*;
use rlx_runtime::Device;
use rlx_z_image::{Files, Guidance, Picture, Request, Transformer, Vae, ZImage, cli};

const CPU: Device = Device::Cpu;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn png(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().to_rgb8().into_raw()
}

/// The command line gives the pixels of the diffusers pipelines, up to rounding.
#[test]
fn command_line() {
    let dir = TempDir::new();
    write_model(&dir.0);
    let r = Reference::new(PIPELINE);
    let (model, out) = (dir.0.to_str().unwrap(), dir.join("out.png"));
    let base = [
        "--model-dir",
        model,
        "--prompt",
        "fox",
        "--output",
        out.to_str().unwrap(),
    ];
    let run = |more: &[&str]| cli::run(&args(&[&base[..], more].concat()));

    run(&["--height", "64", "--width", "96", "--seed", "42"]).unwrap();
    let want = r.bytes("turbo.image");
    let (max, _) = pixel_diff(&png(&out), &want);
    assert!(max <= 1, "pixels differ by {max}");

    // The size follows from the picture.
    let shape = r.shape("picture");
    let input = dir.join("in.png");
    let (h, w) = (shape[0] as u32, shape[1] as u32);
    let picture = image::RgbImage::from_raw(w, h, r.bytes("picture")).unwrap();
    picture.save(&input).unwrap();
    run(&["--image", input.to_str().unwrap(), "--seed", "42"]).unwrap();
    let (max, _) = pixel_diff(&png(&out), &r.bytes("img2img.image"));
    assert!(max <= 1, "pixels differ by {max}");

    // Two seeds, each as when drawn alone.
    let size = ["--height", "64", "--width", "96", "--steps", "8"];
    run(&[&size[..], &["--seed", "41", "--count", "2"]].concat()).unwrap();
    let (one, two) = (png(&dir.join("out-1.png")), png(&dir.join("out-2.png")));
    assert!(pixel_diff(&two, &want).0 <= 1);
    assert!(pixel_diff(&one, &want).0 > 1);

    // A directory that is not there is reported before any file of the model is opened.
    let lost = dir.join("missing/out.png");
    let e = run(&[
        "--transformer",
        "/nowhere",
        "--output",
        lost.to_str().unwrap(),
    ]);
    let e = format!("{:#}", e.unwrap_err());
    assert!(e.contains("missing") && !e.contains("nowhere"), "{e}");

    for bad in [
        &["--steps"][..],
        &["--steps", "0"],
        &["--steps", "many"],
        &["--width", "100"],
        &["--width", "0"],
        &["--width", "1040"],
        &["--count", "0"],
        &["--strength", "0.5"],
        &["--guidance", "-1"],
        &["--negative-prompt", "blur"],
        &["--device", "abacus"],
        &["--image", "/nowhere.png"],
        &["--transformer", "/nowhere"],
        &["--fast", "yes"],
    ] {
        assert!(run(bad).is_err(), "{bad:?}");
    }
}

fn picture() -> Picture {
    Picture {
        width: 32,
        height: 32,
        rgb: vec![90; 3 * 32 * 32],
    }
}

#[test]
fn requests() {
    let dir = TempDir::new();
    write_model(&dir.0);
    let model = ZImage::open(Files::in_dir(&dir.0), CPU).unwrap();
    let ok = Request {
        prompts: vec!["fox".into()],
        width: 32,
        height: 32,
        steps: 2,
        ..Request::default()
    };
    let draw = |r: &Request| model.generate(r, &mut |_| ());
    let alone = draw(&ok).unwrap();
    let with = |f: fn(&mut Request)| {
        let mut r = ok.clone();
        f(&mut r);
        r
    };
    let bad: [fn(&mut Request); 11] = [
        |r| r.prompts.clear(),
        |r| r.seeds.clear(),
        |r| r.width = 0,
        |r| r.height = 24,
        |r| r.height = 16 * 65,
        |r| r.negative_prompt = Some("blur".into()),
        |r| r.guidance.scale = f32::NAN,
        |r| {
            r.guidance = Guidance {
                scale: 4.0,
                truncation: -0.5,
                ..Guidance::default()
            }
        },
        |r| r.image = Some((picture(), 0.0)),
        |r| r.image = Some((picture(), 1.5)),
        |r| {
            let mut p = picture();
            p.rgb.pop();
            r.image = Some((p, 0.5));
        },
    ];
    for (i, f) in bad.into_iter().enumerate() {
        assert!(draw(&with(f)).is_err(), "request {i}");
    }
    // A picture is handed over before the next one is decoded, and an error there ends the run.
    let two = with(|r| r.seeds = vec![0, 1]);
    let events = RefCell::new(Vec::new());
    let mut log = |line: &str| {
        if line.starts_with("decoded") {
            events.borrow_mut().push(line[..12].to_string());
        }
    };
    let mut each = |i: usize, p: Picture| {
        assert_eq!(p == alone[0], i == 0);
        events.borrow_mut().push(format!("picture {i}"));
        Ok(())
    };
    model.generate_each(&two, &mut log, &mut each).unwrap();
    let want = ["decoded 1 of", "picture 0", "decoded 2 of", "picture 1"];
    assert_eq!(events.take(), want);
    let mut calls = 0;
    let stopped = model.generate_each(&two, &mut |_| (), &mut |_, _| {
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

    // Guidance towards the prompt changes the picture, and a negative prompt changes it again.
    let guided = with(|r| {
        r.guidance = Guidance {
            scale: 4.0,
            ..Guidance::default()
        }
    });
    let mut negative = guided.clone();
    negative.negative_prompt = Some("blur and noise".into());
    let (a, b) = (draw(&guided).unwrap(), draw(&negative).unwrap());
    assert_ne!(a, alone);
    assert_ne!(a, b);
}

/// A bad autoencoder is an error before the text is encoded.
#[test]
fn autoencoder_is_checked_first() {
    let dir = TempDir::new();
    write_model(&dir.0);
    let file = dir.join("vae/diffusion_pytorch_model.safetensors");
    let good = std::fs::read(&file).unwrap();
    let request = Request {
        prompts: vec!["fox".into()],
        width: 32,
        height: 32,
        steps: 1,
        ..Request::default()
    };
    let draw = || {
        let model = ZImage::open(Files::in_dir(&dir.0), CPU).unwrap();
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
    let file = dir.join("diffusion_pytorch_model.safetensors");
    write_part(&dir.0, TRANSFORMER, "diffusion_pytorch_model.safetensors");
    let good = std::fs::read(&file).unwrap();
    let size = [8, 8];
    let load = || -> anyhow::Result<()> {
        let mut t = Transformer::open(&dir.0, None, CPU)?;
        t.prepare(size, &[5])?;
        t.unused().map(|_| ())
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

    let all = weights(TRANSFORMER);
    let edit = |f: &dyn Fn(&mut Tensors)| {
        let mut t = all.clone();
        f(&mut t);
        write_safetensors(&file, &t);
        format!("{:#}", load().unwrap_err())
    };
    let name = "layers.1.feed_forward.w2.weight";
    let missing = edit(&|t| drop(t.remove(name)));
    assert!(missing.contains(name), "{missing}");
    let turned = edit(&|t| t.get_mut(name).unwrap().0.reverse());
    assert!(
        turned.contains(name) && turned.contains("shape"),
        "{turned}"
    );
    let extra = edit(&|t| drop(t.insert("siglip_embedder.0.weight".into(), (vec![1], vec![0.0]))));
    assert!(extra.contains("siglip_embedder"), "{extra}");

    // A GGUF cut short, and one that is only a name.
    let gguf = dir.join("z.gguf");
    std::fs::write(&gguf, b"GGUF").unwrap();
    assert!(Transformer::open(&gguf, None, CPU).is_err());

    let vae = TempDir::new();
    write_part(&vae.0, VAE, "diffusion_pytorch_model.safetensors");
    let file = vae.join("diffusion_pytorch_model.safetensors");
    let mut t = weights(VAE);
    t.get_mut("decoder.conv_in.weight").unwrap().0.swap(0, 1);
    write_safetensors(&file, &t);
    let e = format!("{:#}", Vae::open(&vae.0, None, CPU).err().unwrap());
    assert!(e.contains("decoder.conv_in.weight"), "{e}");
}
