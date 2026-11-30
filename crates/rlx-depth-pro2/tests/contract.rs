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

//! The published checkpoints' contract, with no weights present.
//!
//! `tests/fixtures/config_*.json` are the four `apple/DepthPro2-*` configs
//! verbatim, and `manifest_*.json` every tensor name and shape of each
//! `model.safetensors` (read from the safetensors headers). Building a graph
//! over shape-only weights checks both directions: every tensor the graph
//! reads exists with the shape it expects, and every tensor in the
//! checkpoint is read.

use rlx_depth_pro2::config::{MlpKind, VitDims};
use rlx_depth_pro2::depth::DepthModel;
use rlx_depth_pro2::fov::FovModel;
use rlx_depth_pro2::{DepthPro2Config, Weights};
use std::collections::HashMap;

fn manifest(name: &str) -> Weights {
    let text = match name {
        "s" => include_str!("fixtures/manifest_s.json"),
        "b" => include_str!("fixtures/manifest_b.json"),
        "l" => include_str!("fixtures/manifest_l.json"),
        "h" => include_str!("fixtures/manifest_h.json"),
        "focal" => include_str!("fixtures/manifest_focal.json"),
        _ => unreachable!(),
    };
    let shapes: HashMap<String, Vec<usize>> = serde_json::from_str(text).unwrap();
    Weights::from_shapes(shapes)
}

fn config(name: &str) -> DepthPro2Config {
    let text = match name {
        "s" => include_str!("fixtures/config_s.json"),
        "b" => include_str!("fixtures/config_b.json"),
        "l" => include_str!("fixtures/config_l.json"),
        "h" => include_str!("fixtures/config_h.json"),
        _ => unreachable!(),
    };
    DepthPro2Config::from_json(text).unwrap()
}

/// What each size is, as read from its weights + config.
#[test]
fn trunk_dims_per_size() {
    let want = [
        ("s", 384, 12, 6, 1536, MlpKind::Gelu),
        ("b", 768, 12, 12, 3072, MlpKind::Gelu),
        ("l", 1024, 24, 16, 4096, MlpKind::Gelu),
        ("h", 1280, 32, 20, 5120, MlpKind::SwiGlu),
    ];
    for (name, dim, depth, heads, hidden, mlp) in want {
        let w = manifest(name);
        let d = VitDims::from_weights(&w, "encoder", &config(name).backbone_preset).unwrap();
        assert_eq!(
            (d.embed_dim, d.depth, d.num_heads, d.mlp_hidden, d.mlp),
            (dim, depth, heads, hidden, mlp),
            "{name}"
        );
        assert_eq!((d.head_dim(), d.num_prefix(), d.patch_size), (64, 5, 16));
    }
}

/// Every size's whole manifest is read, for one frame and for a clip (the
/// joint layout adds no tensors but does take a different path).
#[test]
fn depth_graph_reads_exactly_the_checkpoint() {
    for name in ["s", "b", "l", "h"] {
        let w = manifest(name);
        let model = DepthModel::new(config(name), &w).unwrap();
        for frames in [1, 3] {
            let built = model.build(&w, frames, 64, 96, false).unwrap();
            assert!(
                built.unused.is_empty(),
                "{name}, {frames} frame(s): unread {:?}",
                built.unused
            );
        }
    }
}

/// The unbuffered-streaming graph (cached cross-frame blocks) reads the
/// whole checkpoint too, with and without past cache slots.
#[test]
fn cached_graph_reads_exactly_the_checkpoint() {
    for name in ["s", "b", "l", "h"] {
        let w = manifest(name);
        let model = DepthModel::new(config(name), &w).unwrap();
        for window in [1, 3] {
            let built = model.build_cached(&w, 64, 96, window).unwrap();
            assert!(
                built.unused.is_empty(),
                "{name}, window {window}: unread {:?}",
                built.unused
            );
        }
    }
}

#[test]
fn focal_graph_reads_exactly_the_checkpoint() {
    let w = manifest("focal");
    let model = FovModel::new(&w).unwrap();
    assert_eq!((model.head_dim, model.head_depth), (248, 2));
    // Plain, cropped-to-16:9, and multi-frame.
    for (frames, h, w_) in [(1, 250, 330), (1, 200, 420), (3, 250, 330)] {
        let built = model.build(&w, frames, h, w_).unwrap();
        assert!(built.unused.is_empty(), "unread {:?}", built.unused);
    }
}

/// A shape slip must fail the build, not run: the contract test is only
/// worth something if it can fail.
#[test]
fn a_wrong_shape_is_rejected() {
    let text = include_str!("fixtures/manifest_s.json");
    let mut shapes: HashMap<String, Vec<usize>> = serde_json::from_str(text).unwrap();
    shapes.insert("decoder.convs.2.weight".into(), vec![64, 96, 3, 3]);
    let w = Weights::from_shapes(shapes);
    let model = DepthModel::new(config("s"), &w).unwrap();
    assert!(model.build(&w, 1, 64, 96, false).is_err());

    // And an extra tensor is reported as unread.
    let mut shapes: HashMap<String, Vec<usize>> = serde_json::from_str(text).unwrap();
    shapes.insert("encoder.norm.weight".into(), vec![384]);
    let w = Weights::from_shapes(shapes);
    let built = DepthModel::new(config("s"), &w)
        .unwrap()
        .build(&w, 1, 64, 96, false)
        .unwrap();
    assert_eq!(built.unused, vec!["encoder.norm.weight".to_string()]);
}
