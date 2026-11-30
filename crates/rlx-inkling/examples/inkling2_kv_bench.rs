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

//! Decode time with the K/V cache resident in the executable vs fed from the
//! host every step.
//!
//! ```text
//! python3 -I scripts/inkling2_reference.py make-tiny /tmp/inkling2_bench --bench-cache
//! cargo run -p rlx-inkling --release --features metal --example inkling2_kv_bench -- \
//!     /tmp/inkling2_bench [--device metal] [--ctx 4096] [--prompt 64] [--steps 32]
//! ```
//!
//! `--bench-cache` gives Inkling-2-Mini's cache (48 slots of 8 × 128 K/V,
//! 1024-row windows) with a tiny trunk, so the difference is the cache
//! traffic; the real model adds the same absolute saving to a slower step.
//! Also runs on the real 6-layer prefix (`just fetch-inkling2-prefix`). Both
//! models share one process: on the CPU the second (resident) run misses the
//! first's dequant cache (`RLX_DEQUANT_CACHE=0` to compare like with like).

use rlx_inkling::inkling2::{Inkling2Model, Inkling2Options};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| "/tmp/inkling2_bench".into());
    let get = |flag: &str, default: usize| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .map_or(default, |v| v.parse().expect(flag))
    };
    let device = match args.iter().position(|a| a == "--device") {
        Some(i) => rlx_cli::parse_device(args.get(i + 1).expect("--device needs a value"))?,
        None => rlx_runtime::Device::Cpu,
    };
    let (ctx, prompt, steps) = (get("--ctx", 4096), get("--prompt", 64), get("--steps", 32));
    let ids: Vec<u32> = (0..prompt as u32).map(|i| (i * 7 + 3) % 88).collect();
    let mut last = None;
    for resident in [false, true] {
        let mut m = Inkling2Model::open(
            &path,
            Inkling2Options {
                device,
                context: ctx,
                resident_kv: resident,
                ..Default::default()
            },
        )?;
        // compile both executables before timing
        m.feed(&ids)?;
        m.feed(&[1])?;
        m.reset();
        let t0 = Instant::now();
        let mut logits = m.feed(&ids)?;
        let prefill = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::new();
        for _ in 0..steps {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32);
            out.push(next);
            logits = m.feed(&[next])?;
        }
        let per = t1.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!(
            "{device:?} ctx {ctx}: resident {:5} | prefill {prompt} tok {:7.1} ms | decode {per:7.2} ms/token",
            m.kv_resident(),
            prefill.as_secs_f64() * 1e3,
        );
        if let Some(prev) = &last {
            assert_eq!(prev, &out, "resident and host decode disagree");
        }
        last = Some(out);
    }
    Ok(())
}
