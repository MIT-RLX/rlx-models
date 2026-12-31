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

//! Real weights against `transformers` (`scripts/clip_dump_reference.py real`).
//! `$RLX_CLIP_MODEL`: the checkpoint's folder; `$RLX_CLIP_FIXTURE`: the dump's.
//! Prints SKIP when either is unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Dump, error};
use image::{DynamicImage, RgbImage};
use rlx_clip::{Clip, ClipTokenizer, Embeddings, Towers};
use rlx_runtime::Device;

/// Largest error relative to the largest value. Measured: up to 3e-6; PyTorch's own
/// float32 is up to 1.2e-6 from float64.
const TOL: f32 = 1e-5;

fn env(k: &str) -> Option<PathBuf> {
    rlx_ir::env::var_os(k).map(PathBuf::from)
}

fn near(what: &str, got: &[f32], want: &[f32]) {
    let e = error(got, want);
    eprintln!("{what}: max error {e:.1e}");
    assert!(e < TOL, "{what}: {e}");
}

#[test]
fn cpu() {
    let (Some(model), Some(dump)) = (env("RLX_CLIP_MODEL"), env("RLX_CLIP_FIXTURE")) else {
        eprintln!("SKIP: RLX_CLIP_MODEL / RLX_CLIP_FIXTURE unset");
        return;
    };
    let d = Dump::open(&dump.join("reference.safetensors"));
    let texts: Vec<String> = d.json("texts");
    let ids: Vec<Vec<u32>> = d.json("ids");
    let want_text = d.floats("text_embeds");
    let n = d.shape("image_embeds")[0];

    let t = Instant::now();
    let mut m = Clip::builder()
        .model_dir(&model)
        .device(Device::Cpu)
        .image_batch(4) // 9 images, 13 texts: full and partial runs
        .text_batch(5)
        .build()
        .expect("build");
    eprintln!("load + compile: {:.2?}", t.elapsed());

    for (t, want) in texts.iter().zip(&ids) {
        assert_eq!(&m.tokenize(t).expect("tokenize"), want, "{t:?}");
    }
    eprintln!("tokenizer: {} texts, ids identical", texts.len());
    // the original files give the same tokenizer as tokenizer.json
    let vocab = std::env::temp_dir().join(format!("rlx-clip-parity-{}", std::process::id()));
    std::fs::create_dir_all(&vocab).expect("folder");
    for f in ["vocab.json", "merges.txt"] {
        std::fs::copy(model.join(f), vocab.join(f)).expect("copy");
    }
    let tk = ClipTokenizer::from_dir(&vocab, 77);
    std::fs::remove_dir_all(&vocab).expect("clean up");
    let tk = tk.expect("vocab.json + merges.txt");
    for (t, want) in texts.iter().zip(&ids) {
        assert_eq!(&tk.encode(t).expect("tokenize"), want, "{t:?}");
    }

    let images: Vec<DynamicImage> = (0..n)
        .map(|i| {
            let s = d.shape(&format!("rgb_{i}"));
            let rgb = d.bytes(&format!("rgb_{i}"));
            let im = RgbImage::from_raw(s[1] as u32, s[0] as u32, rgb);
            DynamicImage::ImageRgb8(im.expect("rgb"))
        })
        .collect();
    let want: Vec<f32> = (0..n)
        .flat_map(|i| d.floats(&format!("pixels_{i}")))
        .collect();
    let pixels = m.preprocess(&images).expect("preprocess");
    assert!(pixels == want, "pixel values are not identical");
    eprintln!("pixels: {n} images, identical");

    let t = Instant::now();
    let i = m.encode_pixels(&pixels).expect("images");
    eprintln!("{n} images: {:.2?}", t.elapsed());
    let t = Instant::now();
    let x = m.encode_texts(&texts).expect("texts");
    eprintln!("{} texts: {:.2?}", texts.len(), t.elapsed());
    near("image_embeds", &i.data, &d.floats("image_embeds"));
    near("text_embeds", &x.data, &want_text);

    let z = m.zero_shot(&images, &texts, "{}").expect("zero-shot");
    near("logits", &z.logits.concat(), &d.floats("logits_per_image"));
    let probs = d.floats("probs");
    let worst = z
        .probs
        .concat()
        .iter()
        .zip(&probs)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("probabilities: max error {worst:.1e}");
    // a logit error e moves a probability by at most e / 2, and logits are about 30
    assert!(worst < 30.0 * TOL, "{worst}");
    drop(m);

    // the same tower as a CLIPTextModelWithProjection, with its tokenizer elsewhere,
    // and a graph no longer than the texts
    let mut t = Clip::builder()
        .model_dir(dump.join("text_model"))
        .tokenizer(&model)
        .text_len(32)
        .build()
        .expect("text model");
    assert!(t.config().vision.is_none() && t.logit_scale().is_none());
    let y = t.encode_texts(&texts[..3]).expect("texts");
    near("text model alone", &y.data, &want_text[..3 * y.dim]);
    drop(t);

    // one tower of a full checkpoint
    let mut v = Clip::builder()
        .model_dir(&model)
        .towers(Towers::Image)
        .build()
        .expect("image tower");
    assert!(v.encode_texts(&texts[..1]).is_err());
    let y: Embeddings = v.encode_images(&images[..1]).expect("image");
    near(
        "image tower alone",
        &y.data,
        &d.floats("image_embeds")[..y.dim],
    );
}
