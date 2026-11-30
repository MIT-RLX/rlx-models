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

//! Inkling 2 (Mini) text generation — see [`rlx_inkling::inkling2::cli`].

// Decoded f32 weights are freed after loading; macOS malloc would keep them.
#[global_allocator]
static ALLOC: rlx_runtime::LargeUnmapAlloc = rlx_runtime::LargeUnmapAlloc;

rlx_macros::rlx_runner_main!(rlx_inkling::inkling2::cli::run, "rlx-inkling2");
