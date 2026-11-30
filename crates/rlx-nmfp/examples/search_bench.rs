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

//! Search latency against a synthetic database (no model needed):
//!
//! `cargo run -p rlx-nmfp --release --example search_bench -- [TRACKS] [ROWS] [QUERY_ROWS] [ivf|DEVICE]`
//!
//! Defaults: 2000 tracks × 600 fingerprints (5 min each at the 0.5 s hop,
//! 1.2 M rows), a 10-row (5 s) query copied from one track plus noise.
//! `ivf` also trains the reference's IVF-PQ index (on the CPU) and times the
//! indexed search. The vectors are uniform random, which has no cluster
//! structure for the index to use — its pessimistic case. A device name
//! (`metal`, `cuda`, …; build with its feature) times the exact scan on that
//! device ([`rlx_nmfp::search::DeviceScan`]) instead.

use std::time::Instant;

use rlx_nmfp::Database;
use rlx_nmfp::index::IvfPqParams;

const DIM: usize = 128;

fn main() -> anyhow::Result<()> {
    let arg = |i: usize, d: usize| -> usize {
        std::env::args()
            .nth(i)
            .and_then(|a| a.parse().ok())
            .unwrap_or(d)
    };
    let (tracks, rows, q_rows) = (arg(1, 2000), arg(2, 600), arg(3, 10));
    anyhow::ensure!(q_rows <= rows, "query longer than a track");
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let unit = |v: &mut [f32]| {
        for r in v.chunks_mut(DIM) {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter_mut().for_each(|x| *x /= n);
        }
    };

    let (target, offset) = (tracks / 2, rows / 6);
    let mut db = Database::new(DIM);
    let mut query = Vec::new();
    for t in 0..tracks {
        let mut v: Vec<f32> = (0..rows * DIM).map(|_| rnd()).collect();
        unit(&mut v);
        if t == target {
            query = v[offset * DIM..(offset + q_rows) * DIM].to_vec();
        }
        db.add_track(format!("track{t}"), &v)?;
    }
    for x in query.iter_mut() {
        *x += 0.02 * rnd();
    }
    unit(&mut query);

    let report = |db: &Database,
                  label: &str,
                  hits: &[rlx_nmfp::Match],
                  elapsed: std::time::Duration|
     -> anyhow::Result<()> {
        let best = &hits[0];
        println!(
            "{label}: {} fingerprints, {q_rows}-row query: {elapsed:.2?}; best {} @ row {} \
             (score {:.3}, want track{target} @ {offset})",
            db.len(),
            db.track_name(best.track),
            best.start,
            best.score
        );
        Ok(())
    };
    let run = |db: &Database, label: &str| -> anyhow::Result<()> {
        db.search(&query, 10)?; // warm up the thread pool
        let t = Instant::now();
        let hits = db.search(&query, 10)?;
        report(db, label, &hits, t.elapsed())
    };
    run(&db, "exact")?;
    let mode = std::env::args().nth(4);
    if let Some(dev) = mode.as_deref().filter(|m| *m != "ivf") {
        let device: rlx_nmfp::Device = dev.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
        let t = Instant::now();
        let mut scan = rlx_nmfp::search::DeviceScan::new(&db, device, 10)?;
        println!("device scan: uploaded to {dev} in {:.2?}", t.elapsed());
        db.search_on(&mut scan, &query, 10)?; // first run builds kernels
        let t = Instant::now();
        let hits = db.search_on(&mut scan, &query, 10)?;
        report(&db, &format!("exact on {dev}"), &hits, t.elapsed())?;
    }
    if mode.as_deref() == Some("ivf") {
        let t = Instant::now();
        db.build_index(IvfPqParams::default(), rlx_nmfp::Device::Cpu)?;
        println!("IVF-PQ trained + filled in {:.2?}", t.elapsed());
        run(&db, "IVF-PQ")?;
    }
    Ok(())
}
