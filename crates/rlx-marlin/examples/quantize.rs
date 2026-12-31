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

//! Pack a Dory 2.0 checkpoint once: 4-bit (or 8-bit) blocks in a new directory
//! that opens like the original.
//!
//! ```text
//! cargo run -p rlx-marlin --release --example quantize -- \
//!     weights/lm/marlin-4b-dory weights/lm/marlin-4b-dory-q4 [q4|q8]
//! ```

use std::path::Path;

use anyhow::{Result, bail};
use rlx_marlin::{Dory2, Precision};
use rlx_runtime::Device;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (from, to, precision) = match args.as_slice() {
        [from, to] => (from, to, Precision::Q4),
        [from, to, p] => (from, to, p.parse()?),
        _ => bail!("usage: quantize FROM_DIR TO_DIR [q4|q8]"),
    };
    let start = std::time::Instant::now();
    let bytes = Dory2::open_with(from, Device::Cpu, precision)?.save(Path::new(to))?;
    println!(
        "{to}: {:.2} GB in {:.0?}",
        bytes as f64 / 1e9,
        start.elapsed()
    );
    Ok(())
}
