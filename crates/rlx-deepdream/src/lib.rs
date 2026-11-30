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

//! DeepDream (Mordvintsev, Olah & Tyka, 2015) on RLX.
//!
//! - [`googlenet`] — torchvision's GoogLeNet trunk as an RLX graph, BatchNorm
//!   folded, cut at the deepest layer an [`Objective`] reads.
//! - [`dream`] — the octave / jitter / normalized-step loop; the image gradient
//!   is [`rlx_autodiff`] on that graph, compiled per tile shape on any
//!   [`rlx_runtime::Device`].
//! - [`image::Planar`] — the CHW image the loop works on.
//!
//! Builds for `wasm32-unknown-unknown` with `default-features = false` (no
//! `image` crate): load with [`GoogLeNet::from_bytes`], drive a
//! [`DreamRun`] with `Dreamer::tiled_gradient_async` — see
//! `crates/rlx-deepdream-web`.
//!
//! ```no_run
//! use rlx_deepdream::{DreamConfig, Dreamer, GoogLeNet, Objective, Planar};
//! # fn main() -> anyhow::Result<()> {
//! let net = GoogLeNet::open("weights/vision/googlenet/googlenet-1378be20.pth")?;
//! let objectives = Objective::parse_list("inception4c")?;
//! let mut dreamer = Dreamer::new(net, objectives, rlx_runtime::Device::Cpu)?;
//! let img = Planar::open("photo.jpg")?;
//! let out = dreamer.dream(&img, &DreamConfig::default(), |_| {})?;
//! out.save("dream.png")?;
//! # Ok(()) }
//! ```

pub mod backbone;
pub mod dream;
pub mod googlenet;
pub mod image;
pub mod source;
pub mod vit;

pub use backbone::{Backbone, Built, INPUT, Objective, load, load_bytes, load_from};
pub use dream::{DreamConfig, DreamRun, Dreamer, StepInfo, Timings};
pub use googlenet::{GoogLeNet, LAYERS};
pub use image::Planar;
pub use vit::{Family, Vit};
