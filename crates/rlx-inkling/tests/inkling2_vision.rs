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

//! Inkling 2 vision tower on the tiny checkpoint vs
//! `scripts/inkling2_reference.py run DIR --ids 3,17,42,5,61 --image`:
//! a 20 × 21 image (padded to 3 × 3 tiles of 8 px, so the pad value and the
//! 3 × 3 position table resampled to 6 × 6 are both exercised), two ViT layers, the
//! projector, then the whole language model with the nine image rows spliced
//! in after the first token — in one run and fed in prefill chunks.

use rlx_inkling::inkling2::{Image, Inkling2Model, Inkling2Options, VisionTower};
use std::path::{Path, PathBuf};

fn dev() -> rlx_runtime::Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu)
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling2_tiny")
}

fn floats(v: &serde_json::Value) -> Vec<f32> {
    let mut out = Vec::new();
    fn walk(v: &serde_json::Value, out: &mut Vec<f32>) {
        match v {
            serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            x => out.push(x.as_f64().unwrap() as f32),
        }
    }
    walk(v, &mut out);
    out
}

/// Same noise level as the text tests (f32 vs the f64 reference).
const TOL: f32 = 1e-4;

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let m = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0f32, |d, (a, b)| d.max((a - b).abs()))
        / m
}

#[test]
fn image_prompt_matches_reference() {
    let dir = fixture();
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference_image.json")).unwrap())
            .unwrap();
    let shape: Vec<usize> = floats(&r["image_shape"])
        .iter()
        .map(|x| *x as usize)
        .collect();
    let img = Image {
        height: shape[0],
        width: shape[1],
        rgb: floats(&r["image"]).iter().map(|x| *x as u8).collect(),
    };
    let mut tower = VisionTower::open(&dir, dev()).unwrap();
    let (prep, feats) = tower.encode(&img).unwrap();
    assert_eq!((prep.rows, prep.cols), (3, 3));
    let e = rel_err(&feats, &floats(&r["features"]));
    eprintln!("vision features: rel err {e:e}");
    assert!(e < TOL, "image features differ: {e:e}");

    let ids: Vec<u32> = floats(&r["ids"]).iter().map(|x| *x as u32).collect();
    let want = floats(&r["logits"]);
    let vocab = want.len() / ids.len();
    let mut m = Inkling2Model::open(
        &dir,
        Inkling2Options {
            device: dev(),
            context: 32,
            prefill_chunk: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let all: Vec<f32> = m.forward_all_with_images(&ids, &feats).unwrap().concat();
    let e = rel_err(&all, &want);
    eprintln!("logits, one run: rel err {e:e}");
    assert!(e < TOL, "image-prompt logits differ: {e:e}");

    // Chunked prefill splits the image across chunks.
    m.reset();
    let last = m.feed_with_images(&ids, &feats).unwrap();
    let e = rel_err(&last[..vocab], &want[want.len() - vocab..]);
    eprintln!("last logits, chunks of 4: rel err {e:e}");
    assert!(e < TOL, "chunked image prefill differs: {e:e}");

    // Leftover features are an error, not a silent drop.
    m.reset();
    assert!(m.feed_with_images(&ids[..3], &feats).is_err());
}

/// With the released `tokenizer.json` (`RLX_INKLING2_TOKENIZER=PATH`): the
/// image part of the chat prompt encodes as HF `tokenizers` does, and each
/// placeholder expands to its image's tile count.
#[test]
fn image_prompt_tokens_match_released_tokenizer() {
    let Some(tok) = rlx_ir::env::var_result("RLX_INKLING2_TOKENIZER")
        .ok()
        .filter(|s| !s.is_empty())
    else {
        eprintln!("skipping: set RLX_INKLING2_TOKENIZER");
        return;
    };
    let text = rlx_inkling::chat::format_chat_with_images(
        None,
        "What is this?",
        rlx_inkling::chat::ReasoningEffort::High,
        1,
    );
    let ids = rlx_core::tokenizer::encode_prompt(Path::new(&tok), &text).unwrap();
    // HF tokenizers on the same text (after the effort header):
    let want = [
        200000, 200005, 200054, 200010, 200000, 200004, 1775, 149884, 149928, 30, 200010, 200001,
    ];
    assert!(ids.ends_with(&want), "{ids:?}");
    let ex = rlx_inkling::inkling2::expand_image_tokens(&ids, 200054, &[6]).unwrap();
    assert_eq!(ex.iter().filter(|&&t| t == 200054).count(), 6);
    assert_eq!(ex.len(), ids.len() + 5);
}
