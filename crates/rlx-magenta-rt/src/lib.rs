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

//! [Magenta RealTime 3](https://huggingface.co/google/magenta-realtime-3)
//! (Google DeepMind) on RLX.
//!
//! - [`spectrostream`]: the SpectroStream codec (48 kHz stereo ↔ 25 Hz RVQ
//!   codes).
//! - [`depthformer`]: the 2.3 B encoder / temporal decoder / depth decoder.
//! - [`musiccoca`]: the style model (text / audio → embedding → 12 tokens).
//! - [`a2a`]: per-frame conditioning and the accompaniment loop.

pub mod a2a;
pub mod depthformer;
pub mod musiccoca;
pub mod spectrostream;
pub mod wav;

pub use depthformer::{Depthformer, Sampling, Stream};
pub use musiccoca::MusicCoCa;
pub use spectrostream::SpectroStream;
