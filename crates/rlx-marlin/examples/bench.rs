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

//! Prefill and decode speed of a Dory 2.0 checkpoint.
//!
//! ```text
//! cargo run -p rlx-marlin --release --features metal --example bench -- \
//!     --weights weights/lm/marlin-4b-dory --device metal [--loops 2] [--prompt 256] [--steps 32]
//! ```

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use rlx_marlin::{Dory2, Precision};
use rlx_runtime::Device;

fn main() -> Result<()> {
    let mut weights = None;
    let (mut loops, mut prompt, mut steps) = (2usize, 256usize, 32usize);
    let mut device = Device::Cpu;
    let mut precision = Precision::Stored;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--loops" => loops = val()?.parse()?,
            "--prompt" => prompt = val()?.parse()?,
            "--steps" => steps = val()?.parse()?,
            "--precision" => precision = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => bail!("unknown argument {a}"),
        }
    }
    let mut m = Dory2::open_with(
        weights.ok_or_else(|| anyhow!("--weights DIR is required"))?,
        device,
        precision,
    )?;
    m.set_loops(loops)?;
    m.reserve(prompt + steps + 1)?;
    let ids: Vec<u32> = (0..prompt as u32).map(|i| 1000 + i * 7 % 5000).collect();
    let t = Instant::now();
    m.feed(&ids)?;
    m.feed(&[1000])?;
    println!("compile + first runs {:.1?}", t.elapsed());
    m.reset();
    let t = Instant::now();
    m.feed(&ids)?;
    let p = t.elapsed().as_secs_f64();
    println!("prefill {prompt}: {:.1} tokens/s", prompt as f64 / p);
    m.feed(&[1000])?;
    let t = Instant::now();
    for i in 1..=steps as u32 {
        m.feed(&[1000 + i])?;
    }
    let d = t.elapsed().as_secs_f64();
    println!(
        "decode {steps}: {:.1} tokens/s ({:.1} ms/token), {loops} loops on {device:?}",
        steps as f64 / d,
        d * 1e3 / steps as f64
    );
    Ok(())
}
