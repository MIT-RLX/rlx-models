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

//! Sequence search over fingerprints — NMFP's `retrieval.py`:
//!
//! 1. For each query fingerprint `i`, the `top_k` most similar database
//!    fingerprints `j`, independently.
//! 2. Music is continuous, so a hit at `j` for query row `i` proposes the
//!    alignment "query starts at database row `j − i`". Alignments that run
//!    off the start of the database or across a track boundary are dropped.
//! 3. Each distinct alignment is scored by the mean similarity of the whole
//!    query against the same-length database run, best first.
//!
//! Step 1 is an exact inner-product scan by default (on unit-norm
//! fingerprints the L2 and inner-product rankings coincide), `O(query ×
//! database × dim)`. With an index attached ([`Database::build_index`]) it is
//! the reference's approximate IVF-PQ search instead ([`crate::index`]);
//! step 3 always uses the exact fingerprints.

use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::index::{IvfPq, IvfPqParams};

/// A database of fingerprint sequences, one per track, concatenated.
#[derive(Debug, Clone, Default)]
pub struct Database {
    dim: usize,
    data: Vec<f32>,
    /// `(name, first row, rows)` per track, in insertion order.
    tracks: Vec<(String, usize, usize)>,
    /// Proposes step 1's rows when present.
    index: Option<IvfPq>,
    /// Samples between consecutive fingerprints (0: not recorded). Queries
    /// must use the same hop for their rows to line up.
    pub hop: usize,
}

/// One candidate alignment of a query against the database.
#[derive(Debug, Clone, PartialEq)]
pub struct Match {
    /// Index into [`Database::track_names`].
    pub track: usize,
    /// Fingerprint row in the track where the query starts (× the extraction
    /// hop gives the time offset).
    pub start: usize,
    /// Mean inner product over the aligned rows (1 = identical).
    pub score: f32,
}

impl Database {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            ..Self::default()
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.dim.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn track_names(&self) -> impl Iterator<Item = &str> {
        self.tracks.iter().map(|(n, _, _)| n.as_str())
    }

    /// Append a track's fingerprints (`rows × dim`, row-major).
    pub fn add_track(&mut self, name: impl Into<String>, fingerprints: &[f32]) -> Result<()> {
        ensure!(
            self.dim > 0 && fingerprints.len().is_multiple_of(self.dim),
            "{} values are not rows of {}",
            fingerprints.len(),
            self.dim
        );
        let rows = fingerprints.len() / self.dim;
        self.tracks.push((name.into(), self.len(), rows));
        self.data.extend_from_slice(fingerprints);
        // The index would not know the new rows.
        self.index = None;
        Ok(())
    }

    /// Train an IVF-PQ index on the current fingerprints and use it for
    /// step 1 from now on (until a track is added). Training's assignment
    /// runs on `device`.
    pub fn build_index(&mut self, params: IvfPqParams, device: rlx_runtime::Device) -> Result<()> {
        self.index = Some(IvfPq::build(&self.data, self.dim, params, device)?);
        Ok(())
    }

    pub fn index(&self) -> Option<&IvfPq> {
        self.index.as_ref()
    }

    /// Lists probed per query row (an index setting; no effect without one).
    pub fn set_nprobe(&mut self, nprobe: usize) {
        if let Some(ix) = &mut self.index {
            ix.params.nprobe = nprobe;
        }
    }

    /// Fingerprint rows of track `track`.
    pub fn track_rows(&self, track: usize) -> &[f32] {
        let (_, start, rows) = self.tracks[track];
        &self.data[start * self.dim..(start + rows) * self.dim]
    }

    /// Drop the index: step 1 scans exactly again.
    pub fn clear_index(&mut self) {
        self.index = None;
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    /// Track containing database row `i`.
    fn track_of(&self, i: usize) -> usize {
        self.tracks.partition_point(|&(_, start, _)| start <= i) - 1
    }

    /// Candidate alignments for `query` (`rows × dim`), best first. Step 1
    /// runs through the index when one is attached, else as an exact scan on
    /// the host.
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<Match>> {
        self.check_query(query)?;
        let proposed = match &self.index {
            Some(ix) => ix.search(query, top_k, ix.params.nprobe),
            None => self.top_k_per_row(query, top_k),
        };
        Ok(self.score(query, proposed))
    }

    /// [`Self::search`] with step 1 an exact scan on `scan`'s device (built
    /// from this database by [`DeviceScan::new`]); the index, if any, is not
    /// used.
    pub fn search_on(
        &self,
        scan: &mut DeviceScan,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<Match>> {
        self.check_query(query)?;
        let proposed = scan.top_k_per_row(self, query, top_k)?;
        Ok(self.score(query, proposed))
    }

    fn check_query(&self, query: &[f32]) -> Result<()> {
        ensure!(
            query.len().is_multiple_of(self.dim) && !query.is_empty(),
            "query: {} values are not rows of {}",
            query.len(),
            self.dim
        );
        Ok(())
    }

    /// Steps 2 and 3: proposed rows per query row → aligned starts inside one
    /// track → scored by the mean exact inner product, best first.
    fn score(&self, query: &[f32], proposed: Vec<Vec<usize>>) -> Vec<Match> {
        let q_rows = query.len() / self.dim;
        let n = self.len();
        let mut starts = Vec::new();
        for (i, hits) in proposed.into_iter().enumerate() {
            for j in hits {
                let Some(start) = j.checked_sub(i) else {
                    continue;
                };
                if start + q_rows > n {
                    continue;
                }
                let t = self.track_of(start);
                let (_, t0, rows) = self.tracks[t];
                if start + q_rows <= t0 + rows {
                    starts.push(start);
                }
            }
        }
        starts.sort_unstable();
        starts.dedup();
        let mut out: Vec<Match> = starts
            .into_iter()
            .map(|start| {
                let s: f32 = query
                    .chunks_exact(self.dim)
                    .enumerate()
                    .map(|(i, q)| dot(q, self.row(start + i)))
                    .sum();
                let t = self.track_of(start);
                Match {
                    track: t,
                    start: start - self.tracks[t].1,
                    score: s / q_rows as f32,
                }
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out
    }

    /// For each query row, the `k` database rows with the highest inner
    /// product (ties to the lower row). The database is scanned in parallel
    /// blocks, every query row against a block while it is in cache; the
    /// per-block winners are then merged, which selects the same rows as one
    /// pass over the whole database.
    fn top_k_per_row(&self, query: &[f32], k: usize) -> Vec<Vec<usize>> {
        use rayon::prelude::*;
        const BLOCK: usize = 4096;
        let q_rows = query.len() / self.dim;
        let per_block: Vec<Vec<Vec<(f32, usize)>>> = self
            .data
            .par_chunks(BLOCK * self.dim)
            .enumerate()
            .map(|(b, block)| {
                let base = b * BLOCK;
                let rows = block.len() / self.dim;
                let mut scores = vec![0f32; rows];
                query
                    .chunks_exact(self.dim)
                    .map(|q| {
                        for (j, s) in scores.iter_mut().enumerate() {
                            *s = dot(q, &block[j * self.dim..(j + 1) * self.dim]);
                        }
                        top_k_indices(&scores, k)
                            .into_iter()
                            .map(|j| (scores[j], base + j))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (0..q_rows)
            .map(|i| {
                let mut c: Vec<(f32, usize)> = per_block
                    .iter()
                    .flat_map(|b| b[i].iter().copied())
                    .collect();
                let k = k.min(c.len());
                if k == 0 {
                    return Vec::new();
                }
                c.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                c.truncate(k);
                c.into_iter().map(|(_, j)| j).collect()
            })
            .collect()
    }

    pub fn track_name(&self, track: usize) -> &str {
        &self.tracks[track].0
    }

    const MAGIC: &'static [u8; 8] = b"NMFPDB01";

    /// Fingerprints, track table and (if built) the index, in one file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let f =
            std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut w = std::io::BufWriter::new(f);
        w.write_all(Self::MAGIC)?;
        w.write_all(&(self.dim as u64).to_le_bytes())?;
        w.write_all(&(self.hop as u64).to_le_bytes())?;
        w.write_all(&(self.tracks.len() as u64).to_le_bytes())?;
        for (name, start, rows) in &self.tracks {
            w.write_all(&(name.len() as u64).to_le_bytes())?;
            w.write_all(name.as_bytes())?;
            w.write_all(&(*start as u64).to_le_bytes())?;
            w.write_all(&(*rows as u64).to_le_bytes())?;
        }
        let bytes: Vec<u8> = self.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.write_all(&bytes)?;
        match &self.index {
            Some(ix) => {
                w.write_all(&[1])?;
                ix.write(&mut w)?;
            }
            None => w.write_all(&[0])?,
        }
        w.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut r = std::io::BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(
            &magic == Self::MAGIC,
            "{}: not an NMFP database",
            path.display()
        );
        let u = |r: &mut std::io::BufReader<std::fs::File>| -> Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let dim = u(&mut r)?;
        let hop = u(&mut r)?;
        let n_tracks = u(&mut r)?;
        let mut tracks = Vec::with_capacity(n_tracks);
        let mut rows_total = 0;
        for _ in 0..n_tracks {
            let len = u(&mut r)?;
            let mut name = vec![0u8; len];
            r.read_exact(&mut name)?;
            let (start, rows) = (u(&mut r)?, u(&mut r)?);
            ensure!(
                start == rows_total,
                "{}: corrupt track table",
                path.display()
            );
            rows_total += rows;
            tracks.push((String::from_utf8(name)?, start, rows));
        }
        let mut raw = vec![0u8; rows_total * dim * 4];
        r.read_exact(&mut raw)
            .with_context(|| format!("{}: truncated", path.display()))?;
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let mut flag = [0u8; 1];
        r.read_exact(&mut flag)?;
        let index = match flag[0] {
            0 => None,
            _ => {
                let ix = IvfPq::read(&mut r)?;
                ensure!(
                    ix.dim == dim && ix.len() == rows_total,
                    "{}: index does not match the fingerprints",
                    path.display()
                );
                Some(ix)
            }
        };
        Ok(Self {
            dim,
            data,
            tracks,
            index,
            hop,
        })
    }
}

/// Step 1 as an exact scan on an RLX device: the database lives there as
/// the params of one graph per chunk of rows, `scores = q · chunkᵀ`, then
/// [`Op::TopK`](rlx_ir::op::Op::TopK) over groups of [`Self::GROUP`] rows, so
/// only `k` indices per query row and group come back. The host recomputes
/// those candidates' scores and keeps the best `k` — exact, since the best `k`
/// overall are among every group's best `k`. Grouping gives TopK thousands
/// of rows to spread over the device instead of a query's few: on an NVIDIA
/// GPU, 8.5 ms against 19.5 ms for one TopK over 1.2 M scores (CUDA).
///
/// Pays off on a GPU (5 s query, 1.2 M fingerprints: 8.5 ms on CUDA, 20 ms on
/// Metal, against 58–77 ms for the host scan); on the CPU the host scan is
/// faster.
pub struct DeviceScan {
    rows: usize,
    k: usize,
    q_block: usize,
    /// `(first row, rows per group, indices per group, graph)` per chunk.
    chunks: Vec<(usize, usize, usize, rlx_runtime::CompiledGraph)>,
}

impl DeviceScan {
    /// Rows per chunk graph. TopK's indices are f32-encoded, exact below 2^24.
    pub const CHUNK: usize = 1 << 20;
    /// Query rows per graph run; shorter queries are padded, longer ones run
    /// in blocks, so each chunk is compiled (and uploaded) once.
    pub const Q_BLOCK: usize = 16;
    /// Database rows per TopK row.
    pub const GROUP: usize = 4096;

    /// Upload `db`'s fingerprints to `device` for searches with `top_k`
    /// candidates per query row.
    pub fn new(db: &Database, device: rlx_runtime::Device, top_k: usize) -> Result<Self> {
        Self::with_sizes(db, device, top_k, Self::CHUNK, Self::GROUP)
    }

    fn with_sizes(
        db: &Database,
        device: rlx_runtime::Device,
        top_k: usize,
        chunk: usize,
        group_rows: usize,
    ) -> Result<Self> {
        use rlx_ir::{DType, Graph, GraphExt, Shape};
        ensure!(!db.is_empty() && top_k > 0, "empty database or top_k = 0");
        ensure!(
            chunk > 0 && chunk <= Self::CHUNK,
            "chunk {chunk} outside 1..=2^20"
        );
        let (d, n) = (db.dim, db.len());
        let mut chunks = Vec::new();
        for c0 in (0..n).step_by(chunk) {
            let real = chunk.min(n - c0);
            // Round the chunk up to whole groups; padding rows score −1e30.
            let group = group_rows.min(real);
            let c = real.div_ceil(group) * group;
            let k = top_k.min(group);
            let rows = Self::Q_BLOCK * (c / group);
            let mut g = Graph::new("nmfp_scan");
            let q = g.input("q", Shape::new(&[Self::Q_BLOCK, d], DType::F32));
            let w = g.param("db_t".to_string(), Shape::new(&[d, c], DType::F32));
            let pad = g.param("pad".to_string(), Shape::new(&[c], DType::F32));
            let scores = g.mm(q, w);
            let scores = g.add(scores, pad);
            let scores = g.reshape_(scores, vec![rows as i64, group as i64]);
            let top = g.add_node(
                rlx_ir::op::Op::TopK { k },
                vec![scores],
                Shape::new(&[rows, k], DType::F32),
            );
            g.set_outputs(vec![top]);
            let mut cg = crate::compile(device, g);
            let mut t = vec![0f32; d * c];
            for r in 0..real {
                for (j, v) in db.row(c0 + r).iter().enumerate() {
                    t[j * c + r] = *v;
                }
            }
            cg.set_param("db_t", &t);
            let pad: Vec<f32> = (0..c).map(|r| if r < real { 0.0 } else { -1e30 }).collect();
            cg.set_param("pad", &pad);
            chunks.push((c0, group, k, cg));
        }
        Ok(Self {
            rows: n,
            k: top_k,
            q_block: Self::Q_BLOCK,
            chunks,
        })
    }

    fn top_k_per_row(&mut self, db: &Database, query: &[f32], k: usize) -> Result<Vec<Vec<usize>>> {
        ensure!(
            db.len() == self.rows,
            "device scan holds {} rows, database has {}",
            self.rows,
            db.len()
        );
        ensure!(k <= self.k, "top_k {k} above the scan's {}", self.k);
        let d = db.dim;
        let q_rows = query.len() / d;
        let mut cand: Vec<Vec<usize>> = vec![Vec::new(); q_rows];
        let mut block = vec![0f32; self.q_block * d];
        for b0 in (0..q_rows).step_by(self.q_block) {
            let b = self.q_block.min(q_rows - b0);
            block.fill(0.0);
            block[..b * d].copy_from_slice(&query[b0 * d..(b0 + b) * d]);
            for &mut (c0, group, kc, ref mut g) in &mut self.chunks {
                let out = g.run(&[("q", &block)]).remove(0);
                // Row `i·G + gi` of `out` holds group gi's best `kc` for query
                // row i, as indices inside the group.
                let groups = out.len() / (self.q_block * kc);
                for i in 0..b {
                    for gi in 0..groups {
                        let r = (i * groups + gi) * kc;
                        cand[b0 + i].extend(
                            out[r..r + kc]
                                .iter()
                                .map(|&j| c0 + gi * group + j as usize)
                                .filter(|&row| row < self.rows),
                        );
                    }
                }
            }
        }
        Ok(cand
            .into_iter()
            .enumerate()
            .map(|(i, rows)| {
                let q = &query[i * d..(i + 1) * d];
                let mut s: Vec<(f32, usize)> =
                    rows.into_iter().map(|j| (dot(q, db.row(j)), j)).collect();
                s.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                s.dedup_by_key(|x| x.1);
                s.truncate(k);
                s.into_iter().map(|(_, j)| j).collect()
            })
            .collect())
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Indices of the `k` largest values, ties to the lower index.
fn top_k_indices(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    let k = k.min(v.len());
    if k == 0 {
        return Vec::new();
    }
    let cmp = |a: &usize, b: &usize| v[*b].total_cmp(&v[*a]).then(a.cmp(b));
    idx.select_nth_unstable_by(k - 1, cmp);
    idx.truncate(k);
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit vectors along axis `a` of 4.
    fn e(a: usize) -> [f32; 4] {
        let mut v = [0.0; 4];
        v[a] = 1.0;
        v
    }

    #[test]
    fn finds_offset_inside_second_track() {
        let mut db = Database::new(4);
        db.add_track("a", &[e(0), e(1), e(0)].concat()).unwrap();
        db.add_track("b", &[e(3), e(2), e(1), e(3), e(0)].concat())
            .unwrap();
        let hits = db.search(&[e(1), e(3)].concat(), 3).unwrap();
        assert_eq!(db.track_name(hits[0].track), "b");
        assert_eq!((hits[0].start, hits[0].score), (2, 1.0));
    }

    /// The blocked parallel scan selects what one pass over everything does.
    #[test]
    fn blocked_scan_matches_single_pass() {
        let dim = 8;
        let mut x = 7u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            // Coarse values, so equal scores (ties) occur.
            (x % 5) as f32 - 2.0
        };
        let mut db = Database::new(dim);
        for t in 0..7 {
            let rows = 1500 + 731 * t; // tracks straddle the 4096-row blocks
            let v: Vec<f32> = (0..rows * dim).map(|_| rnd()).collect();
            db.add_track(format!("t{t}"), &v).unwrap();
        }
        let query: Vec<f32> = (0..5 * dim).map(|_| rnd()).collect();
        for k in [1, 10, 300] {
            let got = db.top_k_per_row(&query, k);
            for (i, q) in query.chunks_exact(dim).enumerate() {
                let all: Vec<f32> = (0..db.len()).map(|j| dot(q, db.row(j))).collect();
                let mut want = top_k_indices(&all, k);
                let mut g = got[i].clone();
                want.sort_unstable();
                g.sort_unstable();
                assert_eq!(g, want, "row {i}, k {k}");
            }
        }
    }

    /// Random unit rows, `tracks` tracks of `rows` each.
    fn random_db(dim: usize, tracks: usize, rows: usize, seed: u32) -> Database {
        let mut x = seed;
        let mut db = Database::new(dim);
        for t in 0..tracks {
            let mut v: Vec<f32> = (0..rows * dim)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x % 1000) as f32 / 1000.0 - 0.5
                })
                .collect();
            for r in v.chunks_mut(dim) {
                let n = r.iter().map(|a| a * a).sum::<f32>().sqrt();
                r.iter_mut().for_each(|a| *a /= n);
            }
            db.add_track(format!("t{t}"), &v).unwrap();
        }
        db
    }

    #[test]
    fn index_finds_what_the_exact_scan_finds() {
        let dim = 32;
        let mut db = random_db(dim, 40, 150, 11);
        db.hop = 4000;
        // A run copied from track 23, rows 40..48: unambiguous for both.
        let (_, start, _) = db.tracks[23];
        let query = db.data[(start + 40) * dim..(start + 48) * dim].to_vec();
        let exact = db.search(&query, 10).unwrap();
        let params = IvfPqParams {
            nlist: 16,
            m: 8,
            nprobe: 4,
            iters: 10,
            ..IvfPqParams::default()
        };
        db.build_index(params, rlx_runtime::Device::Cpu).unwrap();
        let indexed = db.search(&query, 10).unwrap();
        assert_eq!((exact[0].track, exact[0].start), (23, 40));
        assert_eq!(indexed[0], exact[0], "best alignment: exact scores both");

        // Save + load keeps fingerprints, hop and index; adding a track drops it.
        let path = std::env::temp_dir().join(format!("rlx-nmfp-db-{}.nmfpdb", std::process::id()));
        db.save(&path).unwrap();
        let mut back = Database::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((back.dim, back.hop, back.len()), (dim, 4000, db.len()));
        assert_eq!(back.data, db.data);
        assert_eq!(back.index(), db.index());
        assert_eq!(back.search(&query, 10).unwrap(), indexed);
        back.add_track("new", &query).unwrap();
        assert!(back.index().is_none());
    }

    /// The device scan proposes the rows the host scan does (CPU graphs,
    /// several chunks, a query longer than one block).
    #[test]
    fn device_scan_matches_host_scan() {
        let dim = 16;
        let db = random_db(dim, 9, 500, 21);
        let start = db.tracks[4].1 + 77;
        let query = db.data[start * dim..(start + 20) * dim].to_vec(); // > Q_BLOCK rows
        let device: rlx_runtime::Device = rlx_ir::env::read("NMFP_DEVICE")
            .unwrap_or_else(|_| "cpu".into())
            .parse()
            .expect("NMFP_DEVICE");
        // 4500 rows in chunks of 1000 (four, plus a remainder of 500), groups
        // of 64: each chunk ends in a padded partial group.
        let mut scan = DeviceScan::with_sizes(&db, device, 10, 1000, 64).unwrap();
        let host = db.top_k_per_row(&query, 10);
        let dev = scan.top_k_per_row(&db, &query, 10).unwrap();
        for (i, (h, d)) in host.iter().zip(&dev).enumerate() {
            let (mut h, mut d) = (h.clone(), d.clone());
            h.sort_unstable();
            d.sort_unstable();
            assert_eq!(h, d, "query row {i}");
        }
        let a = db.search(&query, 10).unwrap();
        let b = db.search_on(&mut scan, &query, 10).unwrap();
        assert_eq!(a, b);
        assert_eq!((a[0].track, a[0].start), (4, 77));
    }

    #[test]
    fn alignments_never_cross_tracks() {
        let mut db = Database::new(4);
        db.add_track("a", &[e(2), e(1)].concat()).unwrap();
        db.add_track("b", &[e(3), e(0)].concat()).unwrap();
        // Rows 1..3 would match perfectly but straddle a and b.
        let hits = db.search(&[e(1), e(3)].concat(), 4).unwrap();
        assert!(hits.iter().all(|m| m.score < 1.0), "{hits:?}");
    }
}
