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

//! The released checkpoint's tensor manifest (names and shapes of
//! `LoopMap()`'s state dict, 1411 tensors / 1.146 B values, dumped on torch's
//! `meta` device): every graph builds against it and reads every tensor —
//! no weights needed.

use rlx_depth_pro2::Weights;
use rlx_loopmap::runner::{build, unused_tensors};
use rlx_loopmap::train::{LossLayout, LossOptions, training_graph};
use rlx_loopmap::{Geometry, LoopMapConfig, Model};
use std::collections::HashMap;

fn released() -> Weights {
    let text = include_str!("fixtures/released_manifest.json");
    let shapes: HashMap<String, Vec<usize>> = serde_json::from_str(text).unwrap();
    Weights::from_shapes(shapes)
}

#[test]
fn released_manifest_builds_and_is_fully_read() {
    let w = released();
    assert_eq!(w.len(), 1411);
    let model = Model::new(LoopMapConfig::default(), &w).unwrap();
    assert_eq!(model.encoder.depth, 24);
    assert_eq!(model.encoder.storage_tokens, 4);
    assert_eq!(model.camera_blocks, 4);
    // 336×512 frames: the size `load_images` gives a 3:2 photo.
    let g = Geometry {
        frames: 2,
        height: 336,
        width: 512,
    };
    assert_eq!(model.tokens(g), 17 + 21 * 32);
    let unused = unused_tensors(&model, &w, g).unwrap();
    assert!(unused.is_empty(), "unread tensors: {unused:?}");
    build("pass", &model, &w, g).unwrap();
    build("encode_more", &model, &w, g).unwrap();
}

#[test]
fn released_manifest_training_graph_builds() {
    let w = released();
    let model = Model::new(LoopMapConfig::default(), &w).unwrap();
    let g = Geometry {
        frames: 2,
        height: 64,
        width: 96,
    };
    let opts = LossOptions::default();
    let built = training_graph(&model, &w, &LossLayout::new(g, &opts), &opts, true).unwrap();
    let trainable = built
        .params
        .keys()
        .filter(|n| rlx_loopmap::train::is_trainable(n))
        .count();
    assert!(trainable > 1000, "{trainable} trainable parameters");
}
