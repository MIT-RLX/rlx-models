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

//! An inverted-file, product-quantized index (FAISS `IndexIVFPQ`, L2, residual
//! encoding) — what the reference's `retrieval.py` searches to propose
//! candidates on a large database.
//!
//! - A coarse k-means splits the fingerprints into `nlist` lists.
//! - Each fingerprint's residual from its list centroid is split into `m`
//!   sub-vectors, each replaced by the nearest of 256 sub-centroids: one byte
//!   per sub-vector (64 bytes for the reference's `m = 64`, against 512 for
//!   the raw f32 vector).
//! - A query row probes its `nprobe` nearest lists and ranks their codes by
//!   asymmetric distance (exact query, quantized database) through per-list
//!   lookup tables.
//!
//! The index only *proposes* rows; [`crate::search::Database`] scores the
//! proposed alignments with the exact fingerprints, as the reference does.
//! The reference's settings are the defaults: 256 lists, `m = 64`, 8 bits,
//! `nprobe = 40`.
//!
//! Training's nearest-centroid assignment (the costly step, `N × nlist × dim`)
//! is an RLX graph — a matmul against the centroids — on the chosen device.

use std::io::{Read, Write};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_runtime::{CompiledGraph, Device};

/// Sub-centroids per sub-quantizer (8-bit codes).
pub const KSUB: usize = 256;

/// Index settings; [`Default`] is the reference's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvfPqParams {
    pub nlist: usize,
    /// Sub-quantizers; must divide the dimension.
    pub m: usize,
    /// Lists probed per query row.
    pub nprobe: usize,
    /// k-means iterations (FAISS: 25 for the coarse quantizer).
    pub iters: usize,
    /// Training points per centroid at most (FAISS `max_points_per_centroid`).
    pub max_points_per_centroid: usize,
    pub seed: u64,
}

impl Default for IvfPqParams {
    fn default() -> Self {
        Self {
            nlist: 256,
            m: 64,
            nprobe: 40,
            iters: 25,
            max_points_per_centroid: 256,
            seed: 1234,
        }
    }
}

/// The trained, populated index.
#[derive(Debug, Clone, PartialEq)]
pub struct IvfPq {
    pub dim: usize,
    pub params: IvfPqParams,
    /// `nlist × dim`.
    coarse: Vec<f32>,
    /// `m × KSUB × dsub`.
    pq: Vec<f32>,
    /// Database row ids per list.
    ids: Vec<Vec<u32>>,
    /// `m` code bytes per id, per list.
    codes: Vec<Vec<u8>>,
}

impl IvfPq {
    /// Train on `data` (`rows × dim`) and add every row (ids `0..rows`).
    pub fn build(data: &[f32], dim: usize, params: IvfPqParams, device: Device) -> Result<Self> {
        ensure!(
            dim > 0 && data.len().is_multiple_of(dim),
            "data is not rows of {dim}"
        );
        ensure!(
            params.m > 0 && dim.is_multiple_of(params.m),
            "m = {} must divide {dim}",
            params.m
        );
        let n = data.len() / dim;
        ensure!(n >= params.nlist, "{n} rows for {} lists", params.nlist);
        let mut rng = Rng(params.seed);

        // Coarse quantizer, on at most nlist · max_points_per_centroid rows.
        let sample = rng.sample(n, params.nlist * params.max_points_per_centroid);
        let train: Vec<f32> = sample
            .iter()
            .flat_map(|&i| row(data, dim, i).iter().copied())
            .collect();
        let mut assigner = Assigner::new(dim, params.nlist, device);
        let coarse = kmeans(&train, dim, params.nlist, params.iters, &mut rng, |x, c| {
            assigner.assign(x, c)
        })?;

        // Every row's list, then residuals.
        let lists = assigner.assign(data, &coarse)?;
        let residual = |i: usize| -> Vec<f32> {
            let c = row(&coarse, dim, lists[i] as usize);
            row(data, dim, i)
                .iter()
                .zip(c)
                .map(|(x, y)| x - y)
                .collect()
        };

        // Product quantizer on the sample's residuals, one k-means per subspace.
        let dsub = dim / params.m;
        let res_train: Vec<Vec<f32>> = rng
            .sample(n, KSUB * params.max_points_per_centroid)
            .into_iter()
            .map(residual)
            .collect();
        let pq_parts: Vec<Vec<f32>> = (0..params.m)
            .into_par_iter()
            .map(|j| {
                let sub: Vec<f32> = res_train
                    .iter()
                    .flat_map(|r| r[j * dsub..(j + 1) * dsub].iter().copied())
                    .collect();
                let mut rng = Rng(params.seed ^ (j as u64 + 1).wrapping_mul(0x9e37_79b9));
                kmeans(&sub, dsub, KSUB, params.iters, &mut rng, |x, c| {
                    Ok(assign_host(x, c, dsub))
                })
            })
            .collect::<Result<_>>()?;
        let pq: Vec<f32> = pq_parts.concat();

        let mut index = Self {
            dim,
            params,
            coarse: coarse.clone(),
            pq,
            ids: vec![Vec::new(); params.nlist],
            codes: vec![Vec::new(); params.nlist],
        };
        let encoded: Vec<Vec<u8>> = (0..n)
            .into_par_iter()
            .map(|i| index.encode(&residual(i)))
            .collect();
        for (i, code) in encoded.into_iter().enumerate() {
            let l = lists[i] as usize;
            index.ids[l].push(i as u32);
            index.codes[l].extend(code);
        }
        Ok(index)
    }

    fn dsub(&self) -> usize {
        self.dim / self.params.m
    }

    fn sub_centroid(&self, j: usize, k: usize) -> &[f32] {
        let d = self.dsub();
        &self.pq[(j * KSUB + k) * d..(j * KSUB + k + 1) * d]
    }

    fn encode(&self, residual: &[f32]) -> Vec<u8> {
        let d = self.dsub();
        (0..self.params.m)
            .map(|j| {
                let book = &self.pq[j * KSUB * d..(j + 1) * KSUB * d];
                nearest(&residual[j * d..(j + 1) * d], book, d) as u8
            })
            .collect()
    }

    /// Rows in the index.
    pub fn len(&self) -> usize {
        self.ids.iter().map(Vec::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// For each query row, the ids of its `k` nearest rows by quantized
    /// distance among the `nprobe` nearest lists (ties to the lower id).
    pub fn search(&self, query: &[f32], k: usize, nprobe: usize) -> Vec<Vec<usize>> {
        let (dim, m, d) = (self.dim, self.params.m, self.dsub());
        let nprobe = nprobe.clamp(1, self.params.nlist);
        query
            .par_chunks_exact(dim)
            .map(|q| {
                let mut lists: Vec<(f32, usize)> = (0..self.params.nlist)
                    .map(|l| (l2(q, row(&self.coarse, dim, l)), l))
                    .collect();
                lists.select_nth_unstable_by(nprobe - 1, |a, b| {
                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                });
                let mut best: Vec<(f32, u32)> = Vec::new();
                let mut table = vec![0f32; m * KSUB];
                for &(_, l) in &lists[..nprobe] {
                    let c = row(&self.coarse, dim, l);
                    let r: Vec<f32> = q.iter().zip(c).map(|(x, y)| x - y).collect();
                    for j in 0..m {
                        for s in 0..KSUB {
                            table[j * KSUB + s] =
                                l2(&r[j * d..(j + 1) * d], self.sub_centroid(j, s));
                        }
                    }
                    for (id, code) in self.ids[l].iter().zip(self.codes[l].chunks_exact(m)) {
                        let dist: f32 = code
                            .iter()
                            .enumerate()
                            .map(|(j, &s)| table[j * KSUB + s as usize])
                            .sum();
                        best.push((dist, *id));
                    }
                    if best.len() > 4 * k.max(64) {
                        keep_smallest(&mut best, k);
                    }
                }
                keep_smallest(&mut best, k);
                best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                best.into_iter().map(|(_, id)| id as usize).collect()
            })
            .collect()
    }

    const MAGIC: &'static [u8; 8] = b"NMFPIVF1";

    pub fn write(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(Self::MAGIC)?;
        let p = self.params;
        for v in [
            self.dim,
            p.nlist,
            p.m,
            p.nprobe,
            p.iters,
            p.max_points_per_centroid,
        ] {
            w.write_all(&(v as u64).to_le_bytes())?;
        }
        w.write_all(&p.seed.to_le_bytes())?;
        write_f32s(w, &self.coarse)?;
        write_f32s(w, &self.pq)?;
        for (ids, codes) in self.ids.iter().zip(&self.codes) {
            w.write_all(&(ids.len() as u64).to_le_bytes())?;
            for id in ids {
                w.write_all(&id.to_le_bytes())?;
            }
            w.write_all(codes)?;
        }
        Ok(())
    }

    pub fn read(r: &mut impl Read) -> Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(&magic == Self::MAGIC, "not an NMFP IVF-PQ index");
        let mut u = || -> Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let [dim, nlist, m, nprobe, iters, mppc] = [(); 6].map(|_| u().map(|v| v as usize));
        let (dim, nlist, m) = (dim?, nlist?, m?);
        let params = IvfPqParams {
            nlist,
            m,
            nprobe: nprobe?,
            iters: iters?,
            max_points_per_centroid: mppc?,
            seed: u()?,
        };
        ensure!(m > 0 && dim.is_multiple_of(m), "corrupt index header");
        let coarse = read_f32s(r, nlist * dim)?;
        let pq = read_f32s(r, m * KSUB * (dim / m))?;
        let mut ids = Vec::with_capacity(nlist);
        let mut codes = Vec::with_capacity(nlist);
        for _ in 0..nlist {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let len = u64::from_le_bytes(b) as usize;
            let mut raw = vec![0u8; len * 4];
            r.read_exact(&mut raw)?;
            ids.push(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect(),
            );
            let mut c = vec![0u8; len * m];
            r.read_exact(&mut c)?;
            codes.push(c);
        }
        Ok(Self {
            dim,
            params,
            coarse,
            pq,
            ids,
            codes,
        })
    }
}

fn row(data: &[f32], dim: usize, i: usize) -> &[f32] {
    &data[i * dim..(i + 1) * dim]
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn keep_smallest(v: &mut Vec<(f32, u32)>, k: usize) {
    if v.len() > k && k > 0 {
        v.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        v.truncate(k);
    }
}

fn write_f32s(w: &mut impl Write, v: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    w.write_all(&bytes)?;
    Ok(())
}

fn read_f32s(r: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw).context("truncated index")?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// xorshift64*, for reproducible sampling.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// `min(k, n)` distinct indices of `0..n` (partial Fisher–Yates), sorted.
    fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        if k >= n {
            return (0..n).collect();
        }
        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + (self.next() % (n - i) as u64) as usize;
            idx.swap(i, j);
        }
        let mut s = idx[..k].to_vec();
        s.sort_unstable();
        s
    }
}

/// Lloyd's k-means: random distinct points as the initial centroids, `iters`
/// rounds of assign + mean; an emptied cluster restarts at a random point.
fn kmeans(
    x: &[f32],
    dim: usize,
    k: usize,
    iters: usize,
    rng: &mut Rng,
    mut assign: impl FnMut(&[f32], &[f32]) -> Result<Vec<u32>>,
) -> Result<Vec<f32>> {
    let n = x.len() / dim;
    ensure!(n >= k, "{n} training points for {k} centroids");
    let mut c: Vec<f32> = rng
        .sample(n, k)
        .into_iter()
        .flat_map(|i| row(x, dim, i).iter().copied())
        .collect();
    for _ in 0..iters {
        let a = assign(x, &c)?;
        let mut sum = vec![0f64; k * dim];
        let mut count = vec![0usize; k];
        for (i, &l) in a.iter().enumerate() {
            let l = l as usize;
            count[l] += 1;
            for (s, v) in sum[l * dim..(l + 1) * dim].iter_mut().zip(row(x, dim, i)) {
                *s += *v as f64;
            }
        }
        for l in 0..k {
            if count[l] == 0 {
                let i = (rng.next() % n as u64) as usize;
                c[l * dim..(l + 1) * dim].copy_from_slice(row(x, dim, i));
            } else {
                for t in 0..dim {
                    c[l * dim + t] = (sum[l * dim + t] / count[l] as f64) as f32;
                }
            }
        }
    }
    Ok(c)
}

/// Index of the centroid in `c` (rows of `dim`) nearest to `p`; ties to the
/// lower index.
fn nearest(p: &[f32], c: &[f32], dim: usize) -> usize {
    let mut best = (f32::INFINITY, 0);
    for (j, cj) in c.chunks_exact(dim).enumerate() {
        let d = l2(p, cj);
        if d < best.0 {
            best = (d, j);
        }
    }
    best.1
}

/// Nearest centroid by brute force (small dimensions: the PQ subspaces).
fn assign_host(x: &[f32], c: &[f32], dim: usize) -> Vec<u32> {
    x.par_chunks_exact(dim)
        .map(|p| nearest(p, c, dim) as u32)
        .collect()
}

/// Nearest centroid as an RLX graph: `argmax_j (x · c_j − ‖c_j‖² / 2)`, which
/// is `argmin_j ‖x − c_j‖²`. One compiled graph per batch shape; the
/// centroids are its params, replaced each k-means round.
struct Assigner {
    dim: usize,
    k: usize,
    device: Device,
    batch: usize,
    graphs: std::collections::HashMap<usize, CompiledGraph>,
}

impl Assigner {
    fn new(dim: usize, k: usize, device: Device) -> Self {
        Self {
            dim,
            k,
            device,
            batch: 16384,
            graphs: Default::default(),
        }
    }

    fn graph(&mut self, b: usize) -> &mut CompiledGraph {
        let (dim, k, device) = (self.dim, self.k, self.device);
        self.graphs.entry(b).or_insert_with(|| {
            let mut g = Graph::new("nmfp_ivf_assign");
            let x = g.input("x", Shape::new(&[b, dim], DType::F32));
            let ct = g.param("centroids_t".to_string(), Shape::new(&[dim, k], DType::F32));
            let bias = g.param("bias".to_string(), Shape::new(&[k], DType::F32));
            let s = g.mm(x, ct);
            let s = g.add(s, bias);
            g.set_outputs(vec![s]);
            crate::compile(device, g)
        })
    }

    fn assign(&mut self, x: &[f32], c: &[f32]) -> Result<Vec<u32>> {
        let (dim, k) = (self.dim, self.k);
        let mut ct = vec![0f32; dim * k];
        for j in 0..k {
            for t in 0..dim {
                ct[t * k + j] = c[j * dim + t];
            }
        }
        let bias: Vec<f32> = c
            .chunks_exact(dim)
            .map(|r| -0.5 * r.iter().map(|v| v * v).sum::<f32>())
            .collect();
        let mut out = Vec::with_capacity(x.len() / dim);
        let full = self.batch * dim;
        let mut sizes: Vec<usize> = Vec::new();
        for chunk in x.chunks(full) {
            sizes.push(chunk.len() / dim);
        }
        for (chunk, b) in x.chunks(full).zip(sizes) {
            let g = self.graph(b);
            g.set_param("centroids_t", &ct);
            g.set_param("bias", &bias);
            let s = g.run(&[("x", chunk)]).remove(0);
            ensure!(s.len() == b * k, "assign graph returned {} scores", s.len());
            out.par_extend(s.par_chunks_exact(k).map(|r| {
                let mut best = 0;
                for j in 1..k {
                    if r[j] > r[best] {
                        best = j;
                    }
                }
                best as u32
            }));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` points around `centres` well-separated clusters, unit-normalized.
    fn clustered(n: usize, dim: usize, centres: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng(seed);
        let mut u = move || (r.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let cs: Vec<f32> = (0..centres * dim).map(|_| u()).collect();
        let mut x = Vec::with_capacity(n * dim);
        for i in 0..n {
            let c = &cs[(i % centres) * dim..(i % centres + 1) * dim];
            let mut v: Vec<f32> = c.iter().map(|a| a + 0.15 * u()).collect();
            let norm = v.iter().map(|a| a * a).sum::<f32>().sqrt();
            v.iter_mut().for_each(|a| *a /= norm);
            x.extend(v);
        }
        x
    }

    #[test]
    fn graph_assignment_matches_brute_force() {
        let (dim, k) = (16, 37);
        let x = clustered(5000, dim, 50, 1);
        let c = clustered(k, dim, k, 2);
        // `NMFP_DEVICE` picks the graph's device (default CPU).
        let device: Device = rlx_ir::env::read("NMFP_DEVICE")
            .unwrap_or_else(|_| "cpu".into())
            .parse()
            .expect("NMFP_DEVICE");
        let mut a = Assigner::new(dim, k, device);
        a.batch = 1024; // several graph runs plus a remainder
        let got = a.assign(&x, &c).unwrap();
        let want = assign_host(&x, &c, dim);
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        // The two spellings round differently, so a point equidistant to two
        // centroids may go either way; there are none at this spread.
        assert_eq!(
            differ,
            0,
            "{differ} of {} assignments differ",
            x.len() / dim
        );
    }

    #[test]
    fn finds_the_true_nearest_rows() {
        let dim = 32;
        let data = clustered(20_000, dim, 400, 3);
        let params = IvfPqParams {
            nlist: 64,
            m: 16,
            nprobe: 8,
            ..IvfPqParams::default()
        };
        let index = IvfPq::build(&data, dim, params, Device::Cpu).unwrap();
        assert_eq!(index.len(), 20_000);
        // Queries: database rows plus noise; their source row must be found.
        let mut r = Rng(9);
        let picks: Vec<usize> = (0..200).map(|_| (r.next() % 20_000) as usize).collect();
        let query: Vec<f32> = picks
            .iter()
            .flat_map(|&i| {
                row(&data, dim, i)
                    .iter()
                    .map(|v| v + 0.002)
                    .collect::<Vec<_>>()
            })
            .collect();
        let hits = index.search(&query, 10, params.nprobe);
        let found = picks
            .iter()
            .zip(&hits)
            .filter(|(p, h)| h.contains(p))
            .count();
        assert!(found >= 196, "recall@10 {found}/200");
        // Probing every list can only find more.
        let all = index.search(&query, 10, params.nlist);
        let found_all = picks
            .iter()
            .zip(&all)
            .filter(|(p, h)| h.contains(p))
            .count();
        assert!(found_all >= found);
    }

    #[test]
    fn write_read_round_trip() {
        let dim = 8;
        let data = clustered(3000, dim, 30, 5);
        let params = IvfPqParams {
            nlist: 16,
            m: 4,
            nprobe: 4,
            iters: 5,
            ..IvfPqParams::default()
        };
        let index = IvfPq::build(&data, dim, params, Device::Cpu).unwrap();
        let mut buf = Vec::new();
        index.write(&mut buf).unwrap();
        let back = IvfPq::read(&mut buf.as_slice()).unwrap();
        assert_eq!(back, index);
    }
}
