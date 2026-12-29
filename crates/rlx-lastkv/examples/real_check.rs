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

//! Real-weight check against `scripts/torch_reference.py`.
//!
//! Replays the reference's prompt ids through [`LastKvRunner`], then greedy
//! decodes 16 tokens with the cache, and writes the same rows the reference
//! wrote (suffixed `_<tag>`) for `scripts/compare.py`.
//!
//! ```text
//! cargo run --release -p rlx-lastkv --features metal --example real_check -- \
//!     CHECKPOINT_DIR CHECK_DIR metal 256 step256
//! ```
//!
//! `STEP` = 1 feeds the prompt one token at a time (the decode graph only);
//! `STEP` > 1 compiles one graph of that step and decodes through it too.

use anyhow::{Context, Result};
use std::path::PathBuf;
use std::time::Instant;

use rlx_lastkv::{LastKvRunner, RunnerOptions};
use rlx_runtime::Device;

fn write_f32(path: PathBuf, rows: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).with_context(|| format!("writing {path:?}"))
}

fn argmax(v: &[f32]) -> u32 {
    rlx_runtime::search::argmax_u32(v)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        a.len() == 6,
        "usage: real_check CHECKPOINT_DIR CHECK_DIR DEVICE STEP TAG"
    );
    let (ckpt, dir) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]));
    let device: Device = a[3].parse().map_err(|e| anyhow::anyhow!("device: {e:?}"))?;
    let step: usize = a[4].parse()?;
    let tag = &a[5];

    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ids.json"))?)?;
    let ids: Vec<u32> = serde_json::from_value(meta["ids"].clone())?;
    let probe: Vec<usize> = serde_json::from_value(meta["probe"].clone())?;

    let t0 = Instant::now();
    let opts = RunnerOptions::new(device)
        .max_ctx(3072)
        .prefill_step(step)
        .single_graph(true);
    let mut run = LastKvRunner::open(&ckpt, opts)?;
    eprintln!(
        "[{tag}] open+compile {:.1}s, cache {} MiB",
        t0.elapsed().as_secs_f64(),
        run.state_bytes() >> 20
    );

    let t1 = Instant::now();
    let mut pos = 0usize;
    let mut rows = Vec::new();
    let mut top = Vec::with_capacity(ids.len());
    let mut last = Vec::new();
    run.feed_each(&ids, |row| {
        if probe.binary_search(&pos).is_ok() {
            rows.extend_from_slice(row);
        }
        top.push(argmax(row));
        if pos + 1 == ids.len() {
            last = row.to_vec();
        }
        pos += 1;
    })?;
    let prefill = t1.elapsed().as_secs_f64();
    eprintln!(
        "[{tag}] prefill {} tokens in {prefill:.1}s ({:.1} tok/s)",
        ids.len(),
        ids.len() as f64 / prefill
    );

    let t2 = Instant::now();
    let mut generated = Vec::new();
    let mut grows = Vec::new();
    let mut nxt = argmax(&last);
    for _ in 0..16 {
        generated.push(nxt);
        let row = run.decode_logits(nxt)?;
        nxt = argmax(&row);
        grows.extend_from_slice(&row);
    }
    eprintln!(
        "[{tag}] decode 16 tokens in {:.2}s, cache on the device: {}",
        t2.elapsed().as_secs_f64(),
        run.cache_on_device()
    );

    write_f32(dir.join(format!("rlx_rows_{tag}.f32")), &rows)?;
    write_f32(dir.join(format!("rlx_greedy_{tag}.f32")), &grows)?;
    std::fs::write(
        dir.join(format!("rlx_argmax_{tag}.json")),
        serde_json::to_string(&top)?,
    )?;
    std::fs::write(
        dir.join(format!("rlx_greedy_{tag}.json")),
        serde_json::to_string(&generated)?,
    )?;
    println!("[{tag}] greedy ids: {generated:?}");
    Ok(())
}
