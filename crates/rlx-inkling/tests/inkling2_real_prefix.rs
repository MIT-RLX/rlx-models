// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! The released Inkling-2-Mini weights, first 6 layers (one attention-residual
//! block: five sliding-window layers and the full-attention layer 5, real
//! NVFP4 experts, the real 201k embedding and LM head), vs the plain-torch
//! reference on the same files:
//!
//! ```text
//! python3 -I scripts/inkling2_fetch_prefix.py DIR --layers 6      # 5.6 GB
//! python3 -I scripts/inkling2_reference.py run DIR --ids …         # reference.json + .f32
//! RLX_INKLING2_PREFIX_DIR=DIR cargo test -p rlx-inkling --release --test inkling2_real_prefix
//! ```
//!
//! With the vision tower too (`inkling2_fetch_prefix.py DIR --vision`, 0.64 GB)
//! and `run DIR --ids … --image-file DIR/cats_320x240.png --out
//! DIR/reference_image.json`, a real photo goes through the real 23-layer ViT
//! and projector and into the prefix (skipped when that reference is absent).

use rlx_inkling::inkling2::{Image, Inkling2Model, Inkling2Options, VisionTower};
use std::path::PathBuf;

fn dir() -> Option<PathBuf> {
    rlx_ir::env::var_result("RLX_INKLING2_PREFIX_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn dev() -> rlx_runtime::Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu)
}

/// Largest |a − b| relative to the largest |b|, over every row.
fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let m = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0f32, |d, (a, b)| d.max((a - b).abs()))
        / m
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

/// Same bound as the tiny checkpoints (f32 vs the f64 reference).
const TOL: f32 = 1e-4;

#[test]
fn real_prefix_matches_reference() {
    let Some(dir) = dir() else {
        eprintln!("skipping: set RLX_INKLING2_PREFIX_DIR");
        return;
    };
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let (ids, vocab, want) = reference_logits(&dir, &r);

    let mut m = Inkling2Model::open(
        &dir,
        Inkling2Options {
            device: dev(),
            context: 64,
            prefill_chunk: 32,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(m.cfg.unpadded_vocab, vocab);
    let all = m.forward_all(&ids).unwrap().concat();
    let e = rel_err(&all, &want);
    let same_top = (0..ids.len())
        .filter(|&i| argmax(&all[i * vocab..][..vocab]) == argmax(&want[i * vocab..][..vocab]))
        .count();
    eprintln!(
        "{:?} one run: relative error {e:e}, top-1 equal on {same_top}/{} rows",
        dev(),
        ids.len()
    );
    assert!(e < TOL, "real prefix differs from the reference: {e:e}");

    // Prefill in chunks of 32 (the prompt crosses one), then the last tokens
    // one at a time.
    m.reset();
    let split = ids.len() - 3;
    m.feed(&ids[..split]).unwrap();
    let mut last = Vec::new();
    for &id in &ids[split..] {
        last = m.feed(&[id]).unwrap();
    }
    let e = rel_err(&last, &want[want.len() - vocab..]);
    eprintln!("chunked + stepped: last row relative error {e:e}");
    assert!(e < TOL, "chunked/stepped real prefix differs: {e:e}");
}

fn reference_logits(dir: &std::path::Path, r: &serde_json::Value) -> (Vec<u32>, usize, Vec<f32>) {
    let ids: Vec<u32> = r["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let vocab = r["vocab"].as_u64().unwrap() as usize;
    let bytes = std::fs::read(dir.join(r["logits_f32"].as_str().unwrap())).unwrap();
    let want: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(want.len(), ids.len() * vocab);
    (ids, vocab, want)
}

#[test]
fn real_image_prompt_matches_reference() {
    let Some(dir) = dir() else {
        eprintln!("skipping: set RLX_INKLING2_PREFIX_DIR");
        return;
    };
    let Ok(text) = std::fs::read_to_string(dir.join("reference_image.json")) else {
        eprintln!("skipping: no reference_image.json (fetch --vision, run --image-file)");
        return;
    };
    let r: serde_json::Value = serde_json::from_str(&text).unwrap();
    let (ids, vocab, want) = reference_logits(&dir, &r);
    let want_feats: Vec<f32> = r["features"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
        })
        .collect();

    let mut tower = VisionTower::open(&dir, dev()).unwrap();
    let (prep, feats) = tower
        .encode(&Image::open(dir.join("cats_320x240.png")).unwrap())
        .unwrap();
    assert_eq!((prep.rows, prep.cols), (6, 8));
    let e = rel_err(&feats, &want_feats);
    eprintln!(
        "{:?} real ViT, 48 tiles: features relative error {e:e}",
        dev()
    );
    assert!(e < TOL, "real image features differ: {e:e}");

    let mut m = Inkling2Model::open(
        &dir,
        Inkling2Options {
            device: dev(),
            context: 128,
            prefill_chunk: 32,
            ..Default::default()
        },
    )
    .unwrap();
    let all = m.forward_all_with_images(&ids, &feats).unwrap().concat();
    let e = rel_err(&all, &want);
    let same_top = (0..ids.len())
        .filter(|&i| argmax(&all[i * vocab..][..vocab]) == argmax(&want[i * vocab..][..vocab]))
        .count();
    eprintln!(
        "image prompt ({} tokens): relative error {e:e}, top-1 equal on {same_top}/{}",
        ids.len(),
        ids.len()
    );
    assert!(e < TOL, "real image prompt differs: {e:e}");
    // In chunks of 32, so the image straddles a chunk boundary.
    m.reset();
    let last = m.feed_with_images(&ids, &feats).unwrap();
    let e = rel_err(&last, &want[want.len() - vocab..]);
    eprintln!("image prompt in chunks: last row relative error {e:e}");
    assert!(e < TOL, "chunked real image prompt differs: {e:e}");
}
