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

//! DeepDream through torchvision's GoogLeNet (Inception v1), the original network on the Mac's GPU (Metal):
//!
//! ```text
//! just fetch-deepdream-models
//! cargo run -p rlx-deepdream --release --features metal --example metal_googlenet -- [--image photo.jpg]
//! ```
//!
//! Options: see `examples/common/mod.rs`.

mod common;

fn main() -> anyhow::Result<()> {
    common::run(common::Demo {
        name: "googlenet",
        weights: "weights/vision/googlenet-hf/model.safetensors",
        layers: &[
            "conv3",
            "inception3b",
            "inception4c",
            "inception4d:97",
            "inception5a",
        ],
        notes: &[
            "brush strokes, edges",
            "swirls and eyes",
            "dense patterns",
            "one channel: scaled creatures",
            "objects, scenes",
        ],
    })
}
