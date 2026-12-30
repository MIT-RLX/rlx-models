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

//! What is refused, and that the next call works after it.

use std::collections::HashMap;

use rlx_muse_glimmer::{
    Chat, Files, Limits, Message, Options, Part, Patches, Picture, Prompt, Sampling, Setting, Text,
    Video, Vision, config, preprocess,
};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView, serialize};
use serde_json::{Value, json};

mod common;
use common::*;

#[track_caller]
fn refused<T>(got: anyhow::Result<T>, word: &str) {
    let Err(e) = got else {
        panic!("accepted, expected an error about {word}");
    };
    let e = format!("{e:#}");
    assert!(e.contains(word), "{e:?} is not about {word}");
}

#[test]
fn configs() {
    let good = note(TINY[1].1, "config");
    assert!(config::from_json(&good).is_ok());
    let with = |path: &str, v: Value| {
        let mut c = good.clone();
        *c.pointer_mut(path).unwrap_or_else(|| panic!("{path}")) = v;
        config::from_json(&c)
    };
    for (path, v) in [
        ("/model_type", json!("llama")),
        ("/text_config/hidden_size", json!(0)),
        ("/text_config/hidden_size", json!("big")),
        ("/text_config/hidden_size", json!(-4)),
        ("/text_config/num_key_value_heads", json!(3)),
        ("/text_config/hidden_activation", json!("relu")),
        ("/text_config/layer_types", json!(["sliding_attention"])),
        ("/text_config/rms_norm_eps", json!(-1.0)),
        ("/vision_config/hidden_act", json!("relu")),
        ("/vision_config/patch_size", json!(0)),
    ] {
        assert!(with(path, v.clone()).is_err(), "{path} = {v}");
    }
    let mut c = good.clone();
    c["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("hidden_size");
    refused(config::from_json(&c), "hidden_size");
    refused(config::from_json(&json!([])), "");
}

type Parts = HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

/// The tiny 1.5 repository with other weights.
fn changed(name: &str, change: impl Fn(&mut Parts)) -> Dir {
    let dir = Dir::repository(name, 1);
    let file = SafeTensors::deserialize(TINY[1].1).unwrap();
    let mut parts: Parts = file
        .tensors()
        .into_iter()
        .map(|(k, t)| (k, (t.dtype(), t.shape().to_vec(), t.data().to_vec())))
        .collect();
    change(&mut parts);
    let views = parts
        .iter()
        .map(|(k, (kind, shape, data))| (k, TensorView::new(*kind, shape.clone(), data).unwrap()));
    std::fs::write(
        dir.0.join("model.safetensors"),
        serialize(views, None).unwrap(),
    )
    .unwrap();
    dir
}

/// Open and run both networks.
fn run(dir: &Dir) -> anyhow::Result<()> {
    let mut text = Text::open(&dir.0, Device::Cpu)?;
    text.read(&text.embed(&[1, 2])?)?;
    let mut vision = Vision::open(&dir.0, Device::Cpu)?;
    let len = vision.config().patch_len();
    vision.encode(&Patches {
        height: 4,
        width: 4,
        data: vec![0.5; 16 * len],
        video: false,
    })?;
    Ok(())
}

#[test]
fn weights() {
    run(&changed("good", |_| ())).unwrap();
    let names: Vec<String> = {
        let file = SafeTensors::deserialize(TINY[1].1).unwrap();
        file.names().into_iter().map(str::to_string).collect()
    };
    // Each tensor is needed, in its shape.
    for (i, name) in names.iter().enumerate() {
        let dir = changed(&format!("missing{i}"), |parts| {
            parts.remove(name);
        });
        refused(run(&dir), "");
        let dir = changed(&format!("shape{i}"), |parts| {
            let (_, shape, data) = parts.get_mut(name).unwrap();
            let row = data.len() / shape[0];
            shape[0] += 1;
            data.extend(vec![0; row]);
        });
        refused(run(&dir), "");
    }
    let dir = changed("extra", |parts| {
        parts.insert("model.extra".into(), (Dtype::F32, vec![1], vec![0; 4]));
    });
    let text = Text::open(&dir.0, Device::Cpu).unwrap();
    refused(text.unused(), "unexpected tensor");
}

#[test]
fn broken_files() {
    let dir = Dir::repository("broken", 1);
    let gguf = bytes("15.text.gguf").1;
    let mmproj = bytes("15.mmproj.gguf").1;
    let path = dir.0.join("x.gguf");
    for part in [0, 3, 100, 5000, gguf.len() / 2, gguf.len() - 1] {
        std::fs::write(&path, &gguf[..part]).unwrap();
        assert!(Text::open(&path, Device::Cpu).is_err(), "{part} bytes");
        std::fs::write(&path, &mmproj[..part.min(mmproj.len() - 1)]).unwrap();
        assert!(Vision::open(&path, Device::Cpu).is_err(), "{part} bytes");
    }
    // Each file in the place of the other.
    std::fs::write(&path, &mmproj).unwrap();
    assert!(Text::open(&path, Device::Cpu).is_err());
    std::fs::write(&path, &gguf).unwrap();
    assert!(Vision::open(&path, Device::Cpu).is_err());

    for part in [0, 7, 1000, TINY[1].1.len() - 1] {
        std::fs::write(dir.0.join("model.safetensors"), &TINY[1].1[..part]).unwrap();
        refused(run(&dir), "");
    }
    std::fs::write(dir.0.join("config.json"), "{").unwrap();
    refused(run(&dir), "config.json");
    refused(
        Text::open("/nowhere".as_ref(), Device::Cpu).map(drop),
        "/nowhere",
    );
    let dir = Dir::repository("template", 1);
    std::fs::write(dir.0.join("chat_template.jinja"), "{% if %}").unwrap();
    assert!(Prompt::open(&dir.0, None, None).is_err());
    let png = dir.0.join("x.png");
    std::fs::write(&png, b"\x89PNG\r\n\x1a\nabc").unwrap();
    refused(Picture::open(&png), "x.png");
}

#[test]
fn network_inputs() {
    let dir = Dir::repository("inputs", 1);
    let mut text = Text::open(&dir.0, Device::Cpu).unwrap();
    let want = text.read(&text.embed(&[1, 2, 3]).unwrap()).unwrap();
    let hidden = text.config().hidden;
    assert!(text.embed(&[u32::MAX]).is_err());
    assert!(text.read(&[]).is_err());
    assert!(text.read(&vec![0.0; hidden + 1]).is_err());
    let mut bad = vec![0.0; hidden];
    bad[1] = f32::NAN;
    refused(text.read(&bad), "finite");
    text.clear();
    assert_eq!(text.read(&text.embed(&[1, 2, 3]).unwrap()).unwrap(), want);

    let mut vision = Vision::open(&dir.0, Device::Cpu).unwrap();
    let len = vision.config().patch_len();
    let patches = |height: usize, width: usize| Patches {
        height,
        width,
        data: vec![0.25; height * width * len],
        video: false,
    };
    let want = vision.encode(&patches(4, 6)).unwrap();
    for (h, w) in [(0, 4), (3, 4), (4, 5), (usize::MAX - 1, 2)] {
        let patches = Patches {
            height: h,
            width: w,
            ..patches(4, 6)
        };
        assert!(vision.encode(&patches).is_err(), "{h} x {w}");
    }
    let mut bad = patches(4, 6);
    bad.data[7] = f32::INFINITY;
    refused(vision.encode(&bad), "finite");
    // The windows of a video are averaged two by two.
    let video = Patches {
        video: true,
        ..patches(6, 4)
    };
    assert!(vision.encode(&video).is_err());
    assert_eq!(vision.encode(&patches(4, 6)).unwrap(), want);
}

/// The mmproj file of 1.0 has the sum of the two patch embeddings instead of both.
#[test]
fn one_patch_embedding() {
    let mut file = bytes("15.mmproj.gguf").1;
    let name = b"v.patch_embd.weight.1";
    let at = file.windows(name.len()).position(|w| w == name).unwrap();
    file[at + name.len() - 1] = b'9';
    let dir = Dir::new("one-embedding");
    let path = dir.0.join("mmproj.gguf");
    std::fs::write(&path, file).unwrap();
    let mut vision = Vision::open(&path, Device::Cpu).unwrap();
    assert!(!vision.takes_videos());
    let mut patches = Patches {
        height: 4,
        width: 4,
        data: vec![0.5; 16 * vision.config().patch_len()],
        video: false,
    };
    vision.encode(&patches).unwrap();
    patches.video = true;
    refused(vision.encode(&patches), "not for videos");
}

#[test]
fn pictures() {
    let (_, vision) = config::from_json(&note(TINY[1].1, "config")).unwrap();
    let limits = Limits::for_model(&vision);
    let picture = |width: usize, height: usize, bytes: usize| Picture {
        width,
        height,
        rgb: vec![9; bytes],
    };
    for bad in [
        picture(0, 3, 0),
        picture(3, 3, 26),
        picture(usize::MAX, 2, 6),
    ] {
        assert!(preprocess::picture(&bad, &vision, 9).is_err());
    }
    assert!(preprocess::picture(&picture(3, 3, 27), &vision, 0).is_err());
    // Thin pictures get one row of tokens and, as in transformers, more than the limit.
    let thin = preprocess::picture(&picture(2000, 1, 6000), &vision, 9).unwrap();
    assert_eq!((thin.height, thin.width), (2, 268));
    let video = |frames, fps| {
        let chosen = None;
        let video = Video {
            frames,
            fps,
            chosen,
        };
        preprocess::video(&video, &vision, &limits).map(drop)
    };
    let few = Video {
        frames: vec![picture(4, 4, 48)],
        fps: None,
        chosen: Some(vec![0, 9]),
    };
    assert!(preprocess::video(&few, &vision, &limits).is_err());
    assert!(video(vec![], None).is_err());
    assert!(video(vec![picture(4, 4, 48)], Some(0.0)).is_err());
    assert!(video(vec![picture(4, 4, 48)], Some(f64::NAN)).is_err());
    assert!(video(vec![picture(4, 4, 48), picture(4, 5, 60)], None).is_err());
    assert!(video(vec![picture(4, 4, 48)], Some(1e-9)).is_ok());
}

fn short() -> Options {
    Options {
        setting: Setting {
            date: Some("2026-03-04".into()),
            ..Setting::default()
        },
        sampling: Sampling {
            temperature: 0.0,
            ..Sampling::default()
        },
        max_new_tokens: 4,
    }
}

#[test]
fn conversations() {
    let dir = Dir::repository("conversations", 0);
    let files = Files {
        model: dir.0.clone(),
        ..Files::default()
    };
    let mut chat = Chat::open(&files, Device::Cpu).unwrap();
    let mut ask =
        |messages: &[Message], options: &Options| chat.answer(messages, options, &mut |_, _| true);
    let hello = [Message::new("user", "Hello")];
    let want = ask(&hello, &short()).unwrap();
    assert!(ask(&[], &short()).is_err());
    assert!(ask(&[Message::new("robot", "Hello")], &short()).is_err());
    for (temperature, top_p) in [(f32::NAN, 0.9), (-1.0, 0.9), (1.0, 0.0), (1.0, f32::NAN)] {
        let options = Options {
            sampling: Sampling {
                temperature,
                top_p,
                ..Sampling::default()
            },
            ..short()
        };
        assert!(ask(&hello, &options).is_err(), "{temperature} {top_p}");
    }
    // A text that names the places of pictures does not make any.
    for text in ["<|patch|>", "a <|image|> b"] {
        let known = chat.prompt().encode(text).unwrap().len();
        let got = chat.answer(&[Message::new("user", text)], &short(), &mut |_, _| true);
        assert!(known > 1 || got.is_err(), "{text}");
    }
    let mut ask =
        |messages: &[Message], options: &Options| chat.answer(messages, options, &mut |_, _| true);
    for text in [
        "",
        " ",
        "\0",
        "e\u{301}\u{200d}\u{1f468}\u{1f3fd}\u{202e}\u{fffd}",
    ] {
        ask(&[Message::new("user", text)], &short()).unwrap();
    }
    // Sampling with a seed can be repeated.
    let warm = Options {
        sampling: Sampling {
            seed: 7,
            ..Sampling::default()
        },
        ..short()
    };
    assert_eq!(ask(&hello, &warm).unwrap(), ask(&hello, &warm).unwrap());
    assert_eq!(ask(&hello, &short()).unwrap(), want);
    // Stopped by the caller.
    let mut count = 0;
    chat.answer(&hello, &short(), &mut |_, _| {
        count += 1;
        false
    })
    .unwrap();
    assert!(count <= 1);
    let again = chat.answer(&hello, &short(), &mut |_, _| true).unwrap();
    assert_eq!(again, want);
}

/// A language model file without an encoder takes no pictures.
#[test]
fn no_encoder() {
    let dir = Dir::repository("alone", 1);
    let model = dir.0.join("text.gguf");
    std::fs::write(&model, bytes("15.text.gguf").1).unwrap();
    let files = Files {
        model,
        tokenizer: Some(dir.0.clone()),
        template: Some(dir.0.join("chat_template.jinja")),
        ..Files::default()
    };
    let mut chat = Chat::open(&files, Device::Cpu).unwrap();
    assert!(chat.limits_mut().is_none());
    let picture = Picture {
        width: 8,
        height: 8,
        rgb: vec![3; 192],
    };
    let question = [Message::user(vec![Part::Picture(picture)])];
    assert!(chat.answer(&question, &short(), &mut |_, _| true).is_err());
    let question = [Message::new("user", "Hello")];
    chat.answer(&question, &short(), &mut |_, _| true).unwrap();
}

#[test]
fn command_line() {
    let dir = Dir::repository("cli", 1);
    let model = dir.0.to_str().unwrap();
    let run = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        rlx_muse_glimmer::cli::run(&args)
    };
    run(&["--help"]).unwrap();
    refused(run(&["--model", model, "--prompt", " "]), "empty");
    refused(run(&[]), "--model");
    refused(run(&["--model", model]), "--prompt");
    refused(run(&["--model", model, "--no-such"]), "--no-such");
    refused(run(&["--model", model, "--prompt"]), "value");
    refused(
        run(&["--model", model, "--prompt", "x", "--top-k", "x"]),
        "--top-k",
    );
    refused(
        run(&["--model", model, "--prompt", "x", "--image", "/nowhere"]),
        "/nowhere",
    );
    let frames = dir.0.join("frames");
    std::fs::create_dir(&frames).unwrap();
    for i in 0..4u8 {
        let frame = image::RgbImage::from_fn(40, 30, |x, y| image::Rgb([x as u8, y as u8, i * 60]));
        frame.save(frames.join(format!("{i}.png"))).unwrap();
    }
    let (video, picture) = (frames.to_str().unwrap(), frames.join("0.png"));
    // Of 48 frames at 24 per second the model sees four, and no other is read.
    let long = dir.0.join("long");
    std::fs::create_dir(&long).unwrap();
    for i in 0..48 {
        let path = long.join(format!("{i:02}.png"));
        match i {
            0 | 15 | 31 | 47 => drop(std::fs::copy(&picture, path).unwrap()),
            _ => std::fs::write(path, "not a picture").unwrap(),
        }
    }
    let mut args = vec!["--model", model, "--prompt", "What?", "--video"];
    args.extend([long.to_str().unwrap(), "--max-new-tokens", "1"]);
    args.extend(["--max-frame-tokens", "6"]);
    run(&args).unwrap();
    let mut args = vec![
        "--model",
        model,
        "--prompt",
        "What?",
        "--max-new-tokens",
        "3",
    ];
    args.extend([
        "--image",
        picture.to_str().unwrap(),
        "--video",
        video,
        "--video-fps",
        "2",
    ]);
    args.extend([
        "--max-image-tokens",
        "6",
        "--max-frame-tokens",
        "6",
        "--verbose",
    ]);
    run(&args).unwrap();
}
