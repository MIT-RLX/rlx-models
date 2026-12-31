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

//! Every part against diffusers / transformers on small random models.

mod common;

use common::{Fixture, TempDir, close, data, write_component, write_safetensors};
use rlx_runtime::Device;
use rlx_wan::scheduler::{Scheduler, Solver};
use rlx_wan::text::{self, Tokenizer};
use rlx_wan::weights::{Family, Store};
use rlx_wan::{
    Embeds, Geometry, Options, Picture, Request, TransformerConfig, VaeConfig, WanPaths,
    WanPipeline, WanTransformer, WanVae,
};
use safetensors::Dtype;
use std::path::PathBuf;

const CPU: Device = Device::Cpu;

fn padded(rows: Vec<f32>, width: usize) -> Vec<f32> {
    let mut v = rows;
    v.resize(512 * width, 0.0);
    v
}

fn geometry(timesteps: usize) -> Geometry {
    Geometry {
        frames: 3,
        height: 4,
        width: 6,
        timesteps,
    }
}

/// The tiny transformer `fixture` written to a directory.
fn transformer(tag: &str, fixture: &str) -> (TempDir, Fixture, TransformerConfig) {
    let f = Fixture::tiny(fixture);
    let dir = TempDir::new(tag);
    write_component(&dir.path("t"), &f.config(), &f.shapes(), "");
    let cfg = TransformerConfig::from_json(&f.config()).unwrap();
    assert_eq!(cfg.tensors(), f.shapes(), "tensor names and shapes");
    (dir, f, cfg)
}

#[test]
fn an_error_is_not_lost_after_a_nan() {
    let e = common::rel_err(&[9.0, f32::NAN, 1.0], &[1.0; 3]);
    assert!(e.is_nan(), "{e}");
    assert_eq!(common::rel_err(&[2.0, 5.0, 2.0], &[2.0; 3]), 1.5);
}

#[test]
fn transformer_matches_diffusers() {
    for (fixture, channels) in [("transformer_t2v", 4), ("transformer_i2v", 12)] {
        let (dir, f, cfg) = transformer(fixture, fixture);
        let store = Store::open(&dir.path("t"), Family::Transformer).unwrap();
        let text = padded(data("text", 7 * 32), 32);
        let x = data("latents", channels * 3 * 4 * 6);
        // One graph, then one per block.
        for (bytes, graphs) in [(usize::MAX, 1), (1, 2)] {
            let mut net = WanTransformer::compile(&store, &cfg, geometry(1), CPU, bytes).unwrap();
            assert_eq!(net.graphs(), graphs);
            let text = net.embed_text(&text).unwrap();
            let y = net.forward(&x, &[437.0], &text).unwrap();
            close(fixture, &y, &f.f32s("one"), 2e-5);
        }
    }
}

#[test]
fn per_frame_timesteps_match_diffusers() {
    let (dir, f, cfg) = transformer("frames", "transformer_t2v");
    let store = Store::open(&dir.path("t"), Family::Transformer).unwrap();
    let mut net = WanTransformer::compile(&store, &cfg, geometry(3), CPU, usize::MAX).unwrap();
    let text = net.embed_text(&padded(data("text", 7 * 32), 32)).unwrap();
    let x = data("latents", 4 * 3 * 4 * 6);
    let y = net.forward(&x, &[0.0, 437.0, 812.0], &text).unwrap();
    close("per frame", &y, &f.f32s("per_frame"), 2e-5);
    // The same time everywhere is the single-timestep network.
    let y = net.forward(&x, &[437.0; 3], &text).unwrap();
    close("equal times", &y, &f.f32s("one"), 2e-5);

    // A bad call is an error and leaves the network usable.
    assert!(net.forward(&x, &[437.0], &text).is_err());
    assert!(net.forward(&x[1..], &[437.0; 3], &text).is_err());
    let y = net.forward(&x, &[437.0; 3], &text).unwrap();
    close("after errors", &y, &f.f32s("one"), 2e-5);
}

#[test]
fn autoencoders_match_diffusers() {
    for (name, h, w) in [("vae21", 2, 3), ("vae22", 1, 2)] {
        let f = Fixture::tiny(name);
        let dir = TempDir::new(name);
        write_component(&dir.path("v"), &f.config(), &f.shapes(), "");
        let cfg = VaeConfig::from_json(&f.config()).unwrap();
        assert_eq!(cfg.tensors(), f.shapes(), "{name}: tensor names and shapes");
        let s = cfg.spatial_stride();
        let store = Store::open(&dir.path("v"), Family::Vae).unwrap();
        let vae = WanVae::new(&store, cfg, CPU).unwrap();

        let z = data("z", 4 * 3 * h * w);
        let mut chunks = Vec::new();
        vae.decode(&z, 3, h, w, |x, n| {
            chunks.push((x.to_vec(), n));
            Ok(())
        })
        .unwrap();
        assert_eq!(chunks.iter().map(|c| c.1).collect::<Vec<_>>(), [1, 4, 4]);
        // Chunks are [3, n, H, W]: join them along time.
        let plane = h * s * w * s;
        let mut video = Vec::new();
        for c in 0..3 {
            for (x, n) in &chunks {
                video.extend_from_slice(&x[c * n * plane..(c + 1) * n * plane]);
            }
        }
        close(&format!("{name} decode"), &video, &f.f32s("decoded"), 2e-5);

        // A shorter clip is the start of a longer one.
        let first: Vec<f32> = z
            .chunks(3 * h * w)
            .flat_map(|c| c[..h * w].to_vec())
            .collect();
        let mut one = Vec::new();
        vae.decode(&first, 1, h, w, |x, _| {
            one.extend_from_slice(x);
            Ok(())
        })
        .unwrap();
        assert_eq!(one, chunks[0].0, "{name}: first frame");

        let x = data("video", 3 * 9 * plane);
        let got = vae.encode(&x, 9, h * s, w * s).unwrap();
        close(&format!("{name} encode"), &got, &f.f32s("encoded"), 2e-5);

        assert!(vae.encode(&x, 8, h * s, w * s).is_err());
        assert!(vae.decode(&[f32::NAN; 8], 1, 1, 2, |_, _| Ok(())).is_err());
    }
}

/// The tiny text encoder in Comfy-Org's layout, tokenizer inside.
fn text_encoder(dir: &TempDir, f: &Fixture) -> PathBuf {
    let mut tensors = common::stored(&f.shapes(), "");
    let (dtype, shape, bytes) = f.raw("spiece_model");
    tensors.push(("spiece_model".into(), dtype, shape, bytes));
    let path = dir.path("umt5.safetensors");
    write_safetensors(&path, &tensors);
    path
}

#[test]
fn text_encoder_matches_transformers() {
    let f = Fixture::tiny("umt5");
    let dir = TempDir::new("umt5");
    let store = Store::open(&text_encoder(&dir, &f), Family::Umt5).unwrap();
    let cfg = text::encoder_config(&store).unwrap();
    assert_eq!(text::encoder_tensors(&cfg), f.shapes());
    let tok = Tokenizer::embedded(&store).unwrap();
    let ids: Vec<_> = ["prompt", "negative"]
        .map(|k| tok.encode(&text::clean(f.meta(k))))
        .to_vec();
    assert_eq!(ids, [f.ids("prompt_ids"), f.ids("negative_ids")]);
    assert_ne!(ids[0].len(), ids[1].len(), "the mask is exercised");
    // One graph, then one per layer.
    for bytes in [usize::MAX, 1] {
        let got = text::encode(&store, &cfg, &ids, CPU, bytes).unwrap();
        for (got, key) in got.iter().zip(["prompt", "negative"]) {
            assert_eq!(got.len(), 512 * 32);
            let want = padded(f.f32s(key), 32);
            close(key, got, &want, 2e-5);
        }
    }
    // Long, empty and odd prompts stay in range.
    let long = tok.encode(&"cat ".repeat(4000));
    assert_eq!((long.len(), long[511]), (512, 1));
    assert_eq!(tok.encode(""), [1]);
    for odd in [
        "\u{0130}\u{0149}ß",
        "\u{1F408}\u{200D}\u{1F469}",
        &"x".repeat(100_000),
    ] {
        let ids = tok.encode(&text::clean(odd));
        assert!(ids.len() <= 512 && ids.iter().all(|&i| i < 40), "{ids:?}");
    }
    assert!(text::encode(&store, &cfg, &[vec![40, 1]], CPU, 1).is_err());
    assert!(text::encode(&store, &cfg, &[vec![]], CPU, 1).is_err());
}

#[test]
fn schedules_match_diffusers() {
    let f = Fixture::tiny("schedules");
    for (name, solver) in [("unipc", Solver::UniPc), ("euler", Solver::Euler)] {
        for (steps, shift) in [(1, 3), (2, 5), (3, 12), (12, 3), (50, 5)] {
            let key = format!("{name}.{steps}.{shift}");
            let mut s = Scheduler::new(solver, steps, shift as f32).unwrap();
            close(
                &format!("{key} t"),
                s.timesteps(),
                &f.f32s(&format!("{key}.t")),
                1e-7,
            );
            close(
                &format!("{key} sigma"),
                s.sigmas(),
                &f.f32s(&format!("{key}.sigma")),
                1e-7,
            );
            let mut x = data("noise", 24);
            for t in s.timesteps().to_vec() {
                let v: Vec<f32> = x
                    .iter()
                    .map(|x| 0.7 * x + (x * 3.0).sin() * t / 1000.0 - 0.2)
                    .collect();
                s.step(&v, &mut x).unwrap();
            }
            close(&format!("{key} x"), &x, &f.f32s(&format!("{key}.x")), 1e-6);
        }
    }
    let noise = rlx_rng::torch::RandomState::new(1234).normal_tensor_f32(72, 0.0, 1.0);
    // PyTorch's vectorized Box-Muller differs in the last bits.
    close("randn", &noise, &f.f32s("randn"), 1e-6);
}

struct Case {
    name: &'static str,
    vae: &'static str,
    transformer: &'static str,
    /// Two experts.
    pair: bool,
    size: (usize, usize, usize),
    shift: f32,
    guidance_low: f32,
}

#[test]
fn pipelines_match_diffusers() {
    let want = Fixture::tiny("pipelines");
    let umt5 = Fixture::tiny("umt5");
    let picture = Picture {
        width: 72,
        height: 48,
        rgb: common::uniform("picture", 48 * 72 * 3)
            .into_iter()
            .map(|v| ((v as f32 + 1.0) * 127.5) as u8)
            .collect(),
    };
    let case = |name, vae, transformer, pair, size, shift, guidance_low| Case {
        name,
        vae,
        transformer,
        pair,
        size,
        shift,
        guidance_low,
    };
    for c in [
        case(
            "t2v21",
            "vae21",
            "transformer_t2v",
            false,
            (48, 32, 5),
            3.0,
            4.0,
        ),
        case(
            "t2va14b",
            "vae21",
            "transformer_t2v",
            true,
            (48, 32, 5),
            12.0,
            3.0,
        ),
        case(
            "i2va14b",
            "vae21",
            "transformer_i2v",
            true,
            (48, 32, 9),
            5.0,
            2.5,
        ),
        case(
            "t2v5b",
            "vae22",
            "transformer_t2v",
            false,
            (64, 32, 5),
            5.0,
            4.0,
        ),
        case(
            "i2v5b",
            "vae22",
            "transformer_t2v",
            false,
            (96, 64, 5),
            5.0,
            4.0,
        ),
    ] {
        let dir = TempDir::new(c.name);
        let (t, v) = (Fixture::tiny(c.transformer), Fixture::tiny(c.vae));
        write_component(&dir.path("high"), &t.config(), &t.shapes(), "");
        if c.pair {
            write_component(&dir.path("low"), &t.config(), &t.shapes(), "low:");
        }
        write_component(&dir.path("vae"), &v.config(), &v.shapes(), "");
        let paths = WanPaths {
            transformer: dir.path("high"),
            transformer_low: c.pair.then(|| dir.path("low")),
            text_encoder: text_encoder(&dir, &umt5),
            vae: dir.path("vae"),
            ..WanPaths::default()
        };
        let pipe = WanPipeline::open(paths, Options::default()).unwrap();
        let (width, height, frames) = c.size;
        let shape = want.shape(&format!("{}.latents", c.name));
        let request = Request {
            prompt: umt5.meta("prompt").into(),
            negative_prompt: umt5.meta("negative").into(),
            image: c.name.starts_with("i2v").then(|| picture.clone()),
            width,
            height,
            frames,
            steps: Some(6),
            guidance: Some(4.0),
            guidance_low: Some(c.guidance_low),
            shift: Some(c.shift),
            latents: Some(data("noise", shape.iter().product())),
            ..Request::default()
        };
        let mut lines = Vec::new();
        let x = pipe
            .sample(&request, &mut |l| lines.push(l.to_string()))
            .unwrap();
        assert_eq!(x.shape.to_vec(), shape, "{}", c.name);
        let loads = lines.iter().filter(|l| l.starts_with("loading")).count();
        assert_eq!(loads, 1 + usize::from(c.pair), "{}: {lines:?}", c.name);
        // Six guided steps through random networks add up the rounding of each.
        close(
            c.name,
            &x.data,
            &want.f32s(&format!("{}.latents", c.name)),
            3e-5,
        );

        let video = pipe.decode(&x, 16).unwrap();
        let (dtype, dims, pixels) = want.raw(&format!("{}.frames", c.name));
        assert_eq!(dtype, Dtype::U8);
        assert_eq!(dims, [video.frames(), video.height, video.width, 3]);
        let off = video
            .rgb
            .iter()
            .zip(&pixels)
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(off <= Some(1), "{}: a pixel is off by {off:?}", c.name);

        // A picture of another shape loses its edges, which is said at once.
        if c.name == "i2v5b" {
            let mut r = request.clone();
            r.image.as_mut().unwrap().height = 24;
            r.image.as_mut().unwrap().rgb.truncate(72 * 24 * 3);
            r.embeds = Some(Embeds {
                prompt: vec![],
                negative: None,
            });
            let mut lines = Vec::new();
            let log = &mut |l: &str| lines.push(l.to_string());
            assert!(pipe.sample(&r, log).is_err());
            assert!(lines[0].contains("scaled to 192x64"), "{lines:?}");
        }

        // Ready-made text states give the same latents as the encoder.
        let embeds = pipe
            .encode_text(&request.prompt, Some(&request.negative_prompt))
            .unwrap();
        let again = Request {
            embeds: Some(embeds),
            prompt: "ignored".into(),
            ..request
        };
        assert_eq!(pipe.sample(&again, &mut |_| {}).unwrap().data, x.data);
        bad_requests(&pipe, &again);
    }
}

/// Requests a model cannot run fail before any weight is read.
fn bad_requests(pipe: &WanPipeline, good: &Request) {
    let bad = |change: &dyn Fn(&mut Request), want: &str| {
        let mut r = good.clone();
        change(&mut r);
        let mut lines = 0;
        let e = pipe.sample(&r, &mut |_| lines += 1).unwrap_err();
        assert!(e.to_string().contains(want), "{want}: {e}");
        assert_eq!(lines, 0, "{want}");
    };
    bad(&|r| r.frames = 6, "multiple of 4");
    bad(&|r| r.width += 8, "multiples of");
    bad(&|r| r.height = 0, "multiples of");
    bad(&|r| r.steps = Some(0), "steps");
    bad(&|r| r.guidance = Some(f32::NAN), "guidance");
    bad(&|r| r.shift = Some(-1.0), "shift");
    bad(&|r| r.boundary = Some(1.5), "boundary");
    bad(&|r| r.latents = Some(vec![0.0; 3]), "start latents");
    bad(
        &|r| r.latents.as_mut().unwrap()[5] = f32::INFINITY,
        "not finite",
    );
    bad(
        &|r| {
            r.embeds = Some(Embeds {
                prompt: vec![0.0; 9],
                negative: None,
            })
        },
        "text states",
    );
    bad(&|r| r.embeds.as_mut().unwrap().negative = None, "negative");
}
