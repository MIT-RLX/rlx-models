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

//! Declares `rlx_colmap_rs`, the local opt-in that links the unpublished
//! colmap-rs in-process (see the README), so the gated code is checked rather
//! than flagged as an unknown cfg.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(rlx_colmap_rs)");
}
