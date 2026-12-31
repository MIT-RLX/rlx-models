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

//! Published weights against the reference implementations.
//!
//! `WAN_REAL_DIR` names a directory with the checkpoints and the outputs of
//! `scripts/wan_dump_reference.py` under the names below; the README has the
//! commands. A part whose files are absent prints SKIP.

mod common;

use common::{Fixture, close};
use rlx_runtime::Device;
use rlx_wan::text::{self, Tokenizer};
use rlx_wan::weights::{Family, Store};
use rlx_wan::{Embeds, Options, Request, WanPaths, WanPipeline};
use rlx_wan::{Geometry, TransformerConfig, VaeConfig, WanTransformer, WanVae};
use std::path::PathBuf;
use std::time::Instant;

/// The paths of `names`, if all are there.
fn files<const N: usize>(names: [&str; N]) -> Option<[PathBuf; N]> {
    let Some(dir) = std::env::var_os("WAN_REAL_DIR").map(PathBuf::from) else {
        println!("SKIP: WAN_REAL_DIR is not set");
        return None;
    };
    let paths = names.map(|n| dir.join(n));
    if let Some(p) = paths.iter().find(|p| !p.exists()) {
        println!("SKIP: no {}", p.display());
        return None;
    }
    Some(paths)
}

fn padded(f: &Fixture, key: &str) -> Vec<f32> {
    let mut v = f.f32s(key);
    v.resize(512 * 4096, 0.0);
    v
}

fn autoencoder(weights: &str, reference: &str, latents: &str) {
    let Some([weights, reference, latents]) = files([weights, reference, latents]) else {
        return;
    };
    let (want, z) = (Fixture::open(reference), Fixture::open(latents));
    let key = if z.has("latents") { "latents" } else { "noise" };
    let [_, t, h, w] = z.shape(key).try_into().unwrap();
    let store = Store::open(&weights, Family::Vae).unwrap();
    let cfg = VaeConfig::from_index(store.index()).unwrap();
    let vae = WanVae::new(&store, cfg, Device::Cpu).unwrap();

    let t0 = Instant::now();
    let mut chunks = Vec::new();
    vae.decode(&z.f32s(key), t, h, w, |x, n| {
        chunks.push((x.to_vec(), n));
        Ok(())
    })
    .unwrap();
    println!("decode {t}x{h}x{w}: {:.1}s", t0.elapsed().as_secs_f32());
    let mut video = Vec::new();
    for c in 0..3 {
        for (x, _) in &chunks {
            let n = x.len() / 3;
            video.extend_from_slice(&x[c * n..(c + 1) * n]);
        }
    }
    let frames = want.f32s("decoded");
    close("decode", &video, &frames, 1e-4);

    let [_, t, h, w] = want.shape("decoded").try_into().unwrap();
    let t0 = Instant::now();
    let got = vae.encode(&frames, t, h, w).unwrap();
    println!("encode {t}x{h}x{w}: {:.1}s", t0.elapsed().as_secs_f32());
    close("encode", &got, &want.f32s("encoded"), 1e-4);
}

#[test]
fn wan21_autoencoder() {
    autoencoder(
        "vae21.safetensors",
        "vae21_ref.safetensors",
        "vae21_in.safetensors",
    );
}

#[test]
fn wan22_autoencoder() {
    autoencoder(
        "vae22.safetensors",
        "vae22_ref.safetensors",
        "vae22_in.safetensors",
    );
}

#[test]
fn text_encoder() {
    let Some([weights, tokenizer, reference]) =
        files(["umt5.gguf", "tokenizer", "text_ref.safetensors"])
    else {
        return;
    };
    let want = Fixture::open(reference);
    let store = Store::open(&weights, Family::Umt5).unwrap();
    let cfg = text::encoder_config(&store).unwrap();
    let ids: Vec<_> = ["prompt", "negative"]
        .map(|k| want.ids(&format!("{k}_ids")))
        .to_vec();
    for tok in [
        Tokenizer::embedded(&store),
        Tokenizer::open(&tokenizer.join("spiece.model")),
        Tokenizer::open(&tokenizer.join("tokenizer.json")),
    ] {
        let tok = tok.unwrap();
        for (k, ids) in ["prompt", "negative"].iter().zip(&ids) {
            assert_eq!(&tok.encode(&text::clean(want.meta(k))), ids, "{k}");
        }
    }
    // Ids from transformers.
    #[rustfmt::skip]
    let odd: [(&str, &[u32]); 6] = [
        ("Ünïcödé façade №5 ½ ² ㎏ Ⅳ", &[104346, 3252, 425, 229220, 87072, 2339, 284, 42956, 273,
            1670, 273, 244055, 273, 244959, 1]),
        ("日本の街角、雨の夜", &[273, 17607, 7253, 5852, 302, 9582, 343, 5161, 1]),
        ("Привет, мир! 안녕하세요 สวัสดี", &[201698, 275, 13337, 332, 6504, 79575, 61171, 273, 82242,
            29460, 6636, 1]),
        ("emoji 🦊❤️👩\u{200D}👩\u{200D}👧", &[156081, 273, 249165, 41681, 244044, 10258, 244044, 10258,
            246336, 1]),
        ("a\u{AD}b\u{200B}c \u{2026} ~ \u{FF5E}", &[289, 515, 485, 744, 425, 1224, 3280, 3280, 1]),
        ("", &[1]),
    ];
    for tok in [
        Tokenizer::embedded(&store),
        Tokenizer::open(&tokenizer.join("spiece.model")),
        Tokenizer::open(&tokenizer.join("tokenizer.json")),
    ] {
        let tok = tok.unwrap();
        for (text, ids) in odd {
            assert_eq!(tok.encode(&text::clean(text)), ids, "{text:?}");
        }
    }
    let t0 = Instant::now();
    let got = text::encode(&store, &cfg, &ids, Device::Cpu, 1 << 29).unwrap();
    println!(
        "{} + {} tokens: {:.1}s",
        ids[0].len(),
        ids[1].len(),
        t0.elapsed().as_secs_f32()
    );
    for (k, got) in ["prompt", "negative"].iter().zip(&got) {
        close(k, got, &padded(&want, k), 5e-5);
    }
}

fn first_step(weights: &str, reference: &str, per_frame: bool, t: f32) {
    let Some([weights, reference, text]) = files([weights, reference, "text_ref.safetensors"])
    else {
        return;
    };
    let (want, text) = (Fixture::open(reference), Fixture::open(text));
    let [_, frames, height, width] = want.shape("noise").try_into().unwrap();
    let geo = Geometry {
        frames,
        height,
        width,
        timesteps: if per_frame { frames } else { 1 },
    };
    let store = Store::open(&weights, Family::Transformer).unwrap();
    let cfg = TransformerConfig::from_index(store.index()).unwrap();
    let t0 = Instant::now();
    let mut net = WanTransformer::compile(&store, &cfg, geo, Device::Cpu, 1 << 28).unwrap();
    println!(
        "compile: {:.1}s in {} graphs",
        t0.elapsed().as_secs_f32(),
        net.graphs()
    );
    let states = net.embed_text(&padded(&text, "prompt")).unwrap();
    let mut ts = vec![t; geo.timesteps];
    if per_frame {
        ts[0] = 0.0;
    }
    let t0 = Instant::now();
    let got = net.forward(&want.f32s("noise"), &ts, &states).unwrap();
    println!(
        "forward, {} tokens: {:.1}s",
        geo.tokens(),
        t0.elapsed().as_secs_f32()
    );
    close("velocity", &got, &want.f32s("velocity"), 5e-5);
}

#[test]
fn t2v_first_step() {
    first_step("t2v-1.3b.gguf", "t2v_ref.safetensors", false, 999.0);
}

#[test]
fn ti2v_forward_with_per_frame_timesteps() {
    first_step("ti2v-5b.gguf", "ti2v_ref.safetensors", true, 900.0);
}

/// The whole sampling loop from the reference's noise.
#[test]
fn t2v_sampling() {
    let names = [
        "t2v-1.3b.gguf",
        "vae21.safetensors",
        "t2v_ref.safetensors",
        "text_ref.safetensors",
    ];
    let Some([transformer, vae, reference, text]) = files(names) else {
        return;
    };
    let (want, text) = (Fixture::open(reference), Fixture::open(text));
    let paths = WanPaths {
        transformer,
        vae,
        ..WanPaths::default()
    };
    let pipe = WanPipeline::open(paths, Options::default()).unwrap();
    let size: Vec<usize> = want
        .meta("size")
        .split('x')
        .map(|v| v.parse().unwrap())
        .collect();
    let number = |k: &str| want.meta(k).parse::<f32>().unwrap();
    let request = Request {
        width: size[0],
        height: size[1],
        frames: size[2],
        steps: Some(number("steps") as usize),
        guidance: Some(number("guidance")),
        shift: Some(number("shift")),
        latents: Some(want.f32s("noise")),
        embeds: Some(Embeds {
            prompt: padded(&text, "prompt"),
            negative: Some(padded(&text, "negative")),
        }),
        ..Request::default()
    };
    let x = pipe.sample(&request, &mut |l| println!("{l}")).unwrap();
    close("latents", &x.data, &want.f32s("latents"), 5e-3);
}
