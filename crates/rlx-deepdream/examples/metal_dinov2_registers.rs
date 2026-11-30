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

//! DeepDream through DINOv2 ViT-S/14 with registers (cleaner feature maps) on the Mac's GPU (Metal):
//!
//! ```text
//! just fetch-deepdream-models
//! cargo run -p rlx-deepdream --release --features metal --example metal_dinov2_registers -- [--image photo.jpg]
//! ```
//!
//! Options: see `examples/common/mod.rs`.

mod common;

fn main() -> anyhow::Result<()> {
    common::run(common::Demo {
        name: "dinov2-registers",
        weights: "weights/vision/dinov2-reg-small",
        layers: &["block3", "block6", "block8", "block10", "block11:42"],
        notes: &[
            "textures",
            "parts",
            "parts, surfaces",
            "objects",
            "one channel",
        ],
    })
}
