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

//! Retrieval accuracy and speed, exact scan vs IVF-PQ index:
//!
//! ```text
//! rlx-nmfp index --weights W --db TRACKS/ -o db.nmfpdb
//! cargo run -p rlx-nmfp --release --example eval_retrieval -- \
//!     --weights W --db db.nmfpdb --queries QUERIES/ [--nprobe 40] [--device cpu] [--device-scan]
//! ```
//!
//! `--device-scan` runs the exact column's step 1 on `--device`
//! ([`rlx_nmfp::search::DeviceScan`]) rather than the host.
//!
//! `QUERIES/<stem>.wav` must come from the track whose file stem is `<stem>`,
//! with `<stem>.npy` its `[start, end]` sample boundary in that track
//! (`scripts/nmfp_make_queries.py` writes both). Each query is cut into
//! non-overlapping windows of 1, 2, 3, 5 and 10 s; a window is a *track hit*
//! when the best alignment is in the right track, a *segment hit* when it also
//! starts within one hop of the true position.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use rlx_nmfp::{Database, Device, Nmfp};

#[derive(Default, Clone, Copy)]
struct Tally {
    windows: usize,
    track: usize,
    segment: usize,
    time: Duration,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let weights = PathBuf::from(get("--weights").context("--weights DIR")?);
    let mut db = Database::load(Path::new(&get("--db").context("--db DB.nmfpdb")?))?;
    let queries = PathBuf::from(get("--queries").context("--queries DIR")?);
    let device: Device = get("--device")
        .unwrap_or_else(|| "cpu".into())
        .parse()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let top_k: usize = get("--top-k").map_or(Ok(10), |v| v.parse())?;
    if let Some(n) = get("--nprobe") {
        db.set_nprobe(n.parse()?);
    }
    ensure!(
        db.index().is_some(),
        "the database has no index (build it with `rlx-nmfp index`)"
    );
    ensure!(db.hop > 0, "the database does not record its hop");
    let hop = db.hop;

    let mut nmfp = Nmfp::load(&weights, device)?;
    let by_stem: HashMap<String, usize> = db
        .track_names()
        .enumerate()
        .map(|(i, n)| {
            (
                Path::new(n)
                    .file_stem()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                i,
            )
        })
        .collect();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&queries)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "wav"))
        .collect();
    files.sort();

    let lengths = [1usize, 2, 3, 5, 10];
    let mut exact = [Tally::default(); 5];
    let mut approx = [Tally::default(); 5];
    let indexed = db.clone();
    let mut plain = db;
    plain.clear_index();
    let mut scan = if args.iter().any(|a| a == "--device-scan") {
        Some(rlx_nmfp::search::DeviceScan::new(&plain, device, top_k)?)
    } else {
        None
    };
    let mut used = 0;
    for f in &files {
        let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
        let Some(&truth) = by_stem.get(&stem) else {
            continue;
        };
        used += 1;
        let (bound, _, _) = rlx_nmfp::cli::read_npy_i64(&f.with_extension("npy"))?;
        let (pcm, rate) = rlx_nmfp::audio::load_mono(f)?;
        let audio = rlx_nmfp::to_model_rate(&nmfp.config, pcm, rate);
        let fp = nmfp.fingerprint(&audio, hop)?;
        for (li, &secs) in lengths.iter().enumerate() {
            // A window of `secs` seconds holds 2·secs − 1 one-second segments.
            let rows =
                (secs * nmfp.config.sample_rate).saturating_sub(nmfp.config.segment_len) / hop + 1;
            let mut r0 = 0;
            while r0 + rows <= fp.rows() {
                let q = &fp.data[r0 * fp.dim..(r0 + rows) * fp.dim];
                // Where this window's first segment starts in the track.
                let true_row = (bound[0] as f64 + (r0 * hop) as f64) / hop as f64;
                for (exact_col, db, tally) in [
                    (true, &plain, &mut exact[li]),
                    (false, &indexed, &mut approx[li]),
                ] {
                    let t = Instant::now();
                    let hits = match (&mut scan, exact_col) {
                        (Some(s), true) => db.search_on(s, q, top_k)?,
                        _ => db.search(q, top_k)?,
                    };
                    tally.time += t.elapsed();
                    tally.windows += 1;
                    if let Some(best) = hits.first().filter(|m| m.track == truth) {
                        tally.track += 1;
                        if (best.start as f64 - true_row).abs() <= 1.0 {
                            tally.segment += 1;
                        }
                    }
                }
                r0 += rows;
            }
        }
    }
    ensure!(used > 0, "no query matched a database track by file stem");
    let ix = indexed.index().unwrap();
    println!(
        "{used} queries vs {} tracks ({} fingerprints); index: {} lists, m = {}, nprobe {}",
        indexed.track_names().count(),
        indexed.len(),
        ix.params.nlist,
        ix.params.m,
        ix.params.nprobe
    );
    println!(
        "| query | windows | exact: track / segment hit | IVF-PQ: track / segment hit | ms/search exact / IVF-PQ |"
    );
    println!("|---|---|---|---|---|");
    for (li, &secs) in lengths.iter().enumerate() {
        let (e, a) = (exact[li], approx[li]);
        let pct = |n: usize, d: usize| 100.0 * n as f64 / d.max(1) as f64;
        let ms = |t: &Tally| t.time.as_secs_f64() * 1e3 / t.windows.max(1) as f64;
        println!(
            "| {secs} s | {} | {:.1}% / {:.1}% | {:.1}% / {:.1}% | {:.2} / {:.2} |",
            e.windows,
            pct(e.track, e.windows),
            pct(e.segment, e.windows),
            pct(a.track, a.windows),
            pct(a.segment, a.windows),
            ms(&e),
            ms(&a)
        );
    }
    Ok(())
}
