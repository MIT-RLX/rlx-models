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

//! Decode `SyzygyResearch/Majorana-1` (1.716 bits per weight) into the stock
//! Inkling-2-Mini text checkpoint this crate runs.
//!
//! ```sh
//! cargo run -p rlx-inkling --release --example majorana_materialize -- PACKED_DIR OUT_DIR
//! ```

use std::path::PathBuf;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(packed), Some(out)) = (args.next(), args.next()) else {
        anyhow::bail!("usage: majorana_materialize PACKED_DIR OUT_DIR");
    };
    let t = Instant::now();
    rlx_inkling::inkling2::majorana::materialize(
        &PathBuf::from(packed),
        &PathBuf::from(out),
        &mut |step| eprintln!("[majorana] {step} ({:.0?})", t.elapsed()),
    )
}
