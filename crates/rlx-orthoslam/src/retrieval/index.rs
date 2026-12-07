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

//! Orthophoto index (`retrieval/index.py`): DINOv2 value-facet patch
//! descriptors of square map tiles, hard-assignment VLAD over a vocabulary
//! fitted to the map, PCA whitening, and an exact inner-product search.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rand::Rng;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rayon::prelude::*;
use rlx_runtime::{CompiledGraph, Device};
use serde_json::{Value, json};

use super::DopInitConfig;
use crate::flexglue::Rgb;
use crate::imgproc;
use crate::nn::{self, Weights};
use crate::npz::{self, Array};
use crate::vit::{self, DIM};

pub const PATCH: usize = 14;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// DINOv2 ViT-L/14 value vectors of one block (`ValueExtractor`).
pub struct ValueExtractor {
    graph: CompiledGraph,
    pub side: usize,
    pub batch: usize,
}

impl ValueExtractor {
    pub fn new(
        w: &Weights,
        side: usize,
        layer: usize,
        batch: usize,
        device: Device,
    ) -> Result<Self> {
        let (g, p) = vit::dinov2_value_graph(w, side, layer, batch)?;
        Ok(Self {
            graph: nn::compile(g, p, device),
            side,
            batch,
        })
    }

    pub fn load(path: &Path, cfg: &DopInitConfig, device: Device) -> Result<Self> {
        let w =
            Weights::load(path).with_context(|| format!("DINOv2 weights {}", path.display()))?;
        Self::new(&w, cfg.input_side, cfg.layer, cfg.batch_size, device)
    }

    pub fn patches(&self) -> usize {
        (self.side / PATCH).pow(2)
    }

    /// L2-normalized patch descriptors `[patches * DIM]` per image
    /// (`side x side` RGB).
    pub fn extract(&mut self, images: &[Rgb]) -> Vec<Vec<f32>> {
        let s = self.side;
        let per = self.patches() * DIM;
        let mut out = Vec::with_capacity(images.len());
        for chunk in images.chunks(self.batch) {
            let mut input = vec![0f32; self.batch * 3 * s * s];
            input
                .par_chunks_mut(3 * s * s)
                .zip(chunk.par_iter())
                .for_each(|(dst, img)| {
                    debug_assert_eq!((img.w, img.h), (s, s));
                    for c in 0..3 {
                        for i in 0..s * s {
                            dst[c * s * s + i] =
                                (img.data[i * 3 + c] as f32 / 255.0 - MEAN[c]) / STD[c];
                        }
                    }
                });
            let v = self.graph.run(&[("image", &input)]).remove(0);
            for b in 0..chunk.len() {
                out.push(v[b * per..(b + 1) * per].to_vec());
            }
        }
        out
    }
}

/// Patches whose centre lies inside the inscribed circle (`circle_mask`).
pub fn circle_mask(side: usize) -> Vec<bool> {
    let n = side / PATCH;
    let c: Vec<f64> = (0..n)
        .map(|i| (i as f64 + 0.5) * PATCH as f64 - side as f64 / 2.0)
        .collect();
    let r2 = (side as f64 / 2.0).powi(2);
    (0..n * n)
        .map(|i| c[i % n].powi(2) + c[i / n].powi(2) <= r2)
        .collect()
}

fn masked_rows<'a>(d: &'a [f32], mask: &'a [bool]) -> impl Iterator<Item = &'a [f32]> + 'a {
    d.chunks(DIM).zip(mask).filter(|(_, m)| **m).map(|(r, _)| r)
}

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Hard-assignment VLAD (`VLAD`): residual sums per centre,
/// intra-normalization, global L2.
pub fn vlad(d: &[f32], mask: &[bool], centers: &[f32]) -> Vec<f32> {
    let k = centers.len() / DIM;
    let mut v = vec![0f32; k * DIM];
    for row in masked_rows(d, mask) {
        let a = (0..k)
            .max_by(|&i, &j| {
                dot(row, &centers[i * DIM..(i + 1) * DIM])
                    .total_cmp(&dot(row, &centers[j * DIM..(j + 1) * DIM]))
                    .then(j.cmp(&i))
            })
            .unwrap();
        let c = &centers[a * DIM..(a + 1) * DIM];
        for (o, (x, ci)) in v[a * DIM..(a + 1) * DIM].iter_mut().zip(row.iter().zip(c)) {
            *o += x - ci;
        }
    }
    v.chunks_mut(DIM).for_each(normalize);
    normalize(&mut v);
    v
}

/// Spherical k-means (`faiss.Kmeans(spherical=True)`): centres initialized
/// from distinct random points, assignment by inner product, normalized
/// means; an empty cluster takes over half of the largest one.
pub fn spherical_kmeans(x: &[f32], k: usize, iters: usize, rng: &mut StdRng) -> Vec<f32> {
    let n = x.len() / DIM;
    assert!(n >= k, "k-means needs at least {k} points, got {n}");
    let mut c: Vec<f32> = sample(rng, n, k)
        .into_iter()
        .flat_map(|i| x[i * DIM..(i + 1) * DIM].to_vec())
        .collect();
    for _ in 0..iters {
        let assign: Vec<usize> = (0..n)
            .into_par_iter()
            .map(|i| {
                let p = &x[i * DIM..(i + 1) * DIM];
                (0..k)
                    .max_by(|&a, &b| {
                        dot(p, &c[a * DIM..(a + 1) * DIM])
                            .total_cmp(&dot(p, &c[b * DIM..(b + 1) * DIM]))
                    })
                    .unwrap()
            })
            .collect();
        let mut sums = vec![0f32; k * DIM];
        let mut counts = vec![0usize; k];
        for (i, &a) in assign.iter().enumerate() {
            counts[a] += 1;
            for (s, v) in sums[a * DIM..(a + 1) * DIM]
                .iter_mut()
                .zip(&x[i * DIM..(i + 1) * DIM])
            {
                *s += v;
            }
        }
        for j in 0..k {
            if counts[j] == 0 {
                // split the largest cluster with a small symmetric perturbation
                let big = (0..k).max_by_key(|&i| counts[i]).unwrap();
                let src: Vec<f32> = sums[big * DIM..(big + 1) * DIM].to_vec();
                for d in 0..DIM {
                    let e = 1.0 / 1024.0 * if rng.r#gen::<bool>() { 1.0 } else { -1.0 };
                    sums[j * DIM + d] = src[d] * (1.0 + e);
                    sums[big * DIM + d] = src[d] * (1.0 - e);
                }
                counts[j] = counts[big] / 2;
                counts[big] -= counts[j];
            }
        }
        sums.chunks_mut(DIM).for_each(normalize);
        c = sums;
    }
    c
}

/// PCA whitening in the sample Gram matrix (`fit_whitening`): `(mean, P)`
/// with `P` `[D, dim]` = `X^T U / w` of the leading eigenpairs.
pub fn fit_whitening(
    raw: &[Vec<f32>],
    dim: usize,
    max_fit: usize,
    rng: &mut StdRng,
) -> (Vec<f32>, Vec<f32>, usize) {
    let rows: Vec<&Vec<f32>> = if raw.len() > max_fit {
        sample(rng, raw.len(), max_fit)
            .into_iter()
            .map(|i| &raw[i])
            .collect()
    } else {
        raw.iter().collect()
    };
    let (n, d) = (rows.len(), rows[0].len());
    let mut mean = vec![0f64; d];
    for r in &rows {
        for (m, v) in mean.iter_mut().zip(r.iter()) {
            *m += *v as f64 / n as f64;
        }
    }
    let mean: Vec<f32> = mean.iter().map(|v| *v as f32).collect();
    let x: Vec<Vec<f32>> = rows
        .par_iter()
        .map(|r| r.iter().zip(&mean).map(|(v, m)| v - m).collect())
        .collect();
    let gram: Vec<f64> = (0..n * n)
        .into_par_iter()
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            if j < i {
                return f64::NAN;
            }
            x[i].iter()
                .zip(&x[j])
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum()
        })
        .collect();
    let g = nalgebra::DMatrix::from_fn(n, n, |i, j| {
        if j >= i {
            gram[i * n + j]
        } else {
            gram[j * n + i]
        }
    });
    let eig = g.symmetric_eigen();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    let dim = dim.min(d).min(n - 1);
    let mut p = vec![0f32; d * dim];
    p.par_chunks_mut(dim).enumerate().for_each(|(row, out)| {
        for (k, o) in out.iter_mut().enumerate() {
            let e = order[k];
            let w = eig.eigenvalues[e].max(1e-12);
            let s: f64 = (0..n)
                .map(|i| x[i][row] as f64 * eig.eigenvectors[(i, e)])
                .sum();
            *o = (s / w) as f32;
        }
    });
    (mean, p, dim)
}

/// `(x, y, side)` square tiles at every side, the last row and column flush
/// with the edge (`tile_grid`).
pub fn tile_grid(w: usize, h: usize, sides_px: &[f64], stride: f64) -> Vec<[usize; 3]> {
    let mut sides: Vec<usize> = sides_px
        .iter()
        .map(|s| (s.round() as usize).min(w).min(h))
        .collect();
    sides.sort();
    sides.dedup();
    let mut tiles = Vec::new();
    for s in sides {
        let step = ((s as f64 * stride) as usize).max(1);
        let axis = |n: usize| {
            let mut v: Vec<usize> = (0..=n - s).step_by(step).collect();
            v.push(n - s);
            v.sort();
            v.dedup();
            v
        };
        let (xs, ys) = (axis(w), axis(h));
        for &y in &ys {
            for &x in &xs {
                tiles.push([x, y, s]);
            }
        }
    }
    tiles
}

/// Tiles with at most `max_black` no-data pixels on a coarse grid (`drop_nodata`).
pub fn drop_nodata(dop: &Rgb, tiles: &[[usize; 3]], max_black: f64) -> Vec<[usize; 3]> {
    let (bw, bh) = (dop.w.div_ceil(8), dop.h.div_ceil(8));
    let mut integral = vec![0f64; (bw + 1) * (bh + 1)];
    for y in 0..bh {
        for x in 0..bw {
            let i = ((8 * y) * dop.w + 8 * x) * 3;
            let black = f64::from(u8::from(
                dop.data[i] as u32 + dop.data[i + 1] as u32 + dop.data[i + 2] as u32 == 0,
            ));
            integral[(y + 1) * (bw + 1) + x + 1] =
                black + integral[y * (bw + 1) + x + 1] + integral[(y + 1) * (bw + 1) + x]
                    - integral[y * (bw + 1) + x];
        }
    }
    let at = |x: usize, y: usize| integral[y * (bw + 1) + x];
    tiles
        .iter()
        .filter(|t| {
            let (x0, y0) = (t[0] / 8, t[1] / 8);
            let x1 = ((t[0] + t[2]) / 8).min(bw);
            let y1 = ((t[1] + t[2]) / 8).min(bh);
            let area = ((x1 - x0) * (y1 - y0)).max(1) as f64;
            (at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)) / area <= max_black
        })
        .copied()
        .collect()
}

/// One map tile resampled to the network input (`INTER_AREA`).
pub fn tile_image(dop: &Rgb, t: [usize; 3], side: usize) -> Rgb {
    let c = imgproc::crop(dop, t[0], t[1], t[0] + t[2], t[1] + t[2]);
    imgproc::resize_area(&c, side, side)
}

/// The searchable index of one orthophoto and configuration.
pub struct DopDatabase {
    /// `(x, y, side)` in orthophoto pixels.
    pub tiles: Vec<[usize; 3]>,
    /// Whitened, normalized tile descriptors `[n, dim]`.
    pub vectors: Vec<f32>,
    pub dim: usize,
    pub mean: Vec<f32>,
    /// Whitening `[D, dim]`.
    pub p: Vec<f32>,
    /// VLAD vocabulary `[k, 1024]`.
    pub centers: Vec<f32>,
    pub info: Value,
}

impl DopDatabase {
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        let d = self.mean.len();
        let mut y = vec![0f32; self.dim];
        for i in 0..d {
            let v = x[i] - self.mean[i];
            if v != 0.0 {
                for (o, pv) in y.iter_mut().zip(&self.p[i * self.dim..(i + 1) * self.dim]) {
                    *o += v * pv;
                }
            }
        }
        normalize(&mut y);
        y
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let f = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<f64>>();
        let mut a = BTreeMap::new();
        a.insert(
            "tiles".into(),
            Array {
                shape: vec![self.tiles.len(), 3],
                data: npz::Data::I64(self.tiles.iter().flatten().map(|v| *v as i64).collect()),
            },
        );
        a.insert(
            "vectors".into(),
            Array::f64(&[self.tiles.len(), self.dim], f(&self.vectors)),
        );
        a.insert("mean".into(), Array::f64(&[self.mean.len()], f(&self.mean)));
        a.insert(
            "P".into(),
            Array::f64(&[self.mean.len(), self.dim], f(&self.p)),
        );
        a.insert(
            "centers".into(),
            Array::f64(&[self.centers.len() / DIM, DIM], f(&self.centers)),
        );
        npz::write_npz(&dir.join("database.npz"), &a)?;
        std::fs::write(
            dir.join("info.json"),
            serde_json::to_string_pretty(&self.info)?,
        )?;
        Ok(())
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let a = npz::read_npz(&dir.join("database.npz"))?;
        let get = |k: &str| -> Result<&Array> {
            a.get(k).with_context(|| format!("database without {k}"))
        };
        let f = |k: &str| -> Result<Vec<f32>> {
            Ok(get(k)?.as_f64()?.iter().map(|v| *v as f32).collect())
        };
        let tiles: Vec<[usize; 3]> = get("tiles")?
            .as_f64()?
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|v| v as usize))
            .collect();
        let dim = get("vectors")?.shape[1];
        Ok(Self {
            tiles,
            vectors: f("vectors")?,
            dim,
            mean: f("mean")?,
            p: f("P")?,
            centers: f("centers")?,
            info: serde_json::from_str(&std::fs::read_to_string(dir.join("info.json"))?)?,
        })
    }
}

/// Builds the database of a map (`build_database`).
pub fn build_database(
    dop: &Rgb,
    gsd: f64,
    sides_m: &[f64],
    extractor: &mut ValueExtractor,
    cfg: &DopInitConfig,
    log: &mut dyn FnMut(&str),
) -> Result<DopDatabase> {
    let t0 = std::time::Instant::now();
    let sides_px: Vec<f64> = sides_m.iter().map(|s| s / gsd).collect();
    let grid = tile_grid(dop.w, dop.h, &sides_px, cfg.stride);
    let tiles = drop_nodata(dop, &grid, cfg.max_black);
    ensure!(tiles.len() >= 4, "only {} tiles with data", tiles.len());
    let mut sides: Vec<usize> = tiles.iter().map(|t| t[2]).collect();
    sides.dedup();
    log(&format!("{} tiles, sides {sides:?} px", tiles.len()));
    let side = cfg.input_side;
    let mut rng: StdRng = rand::SeedableRng::seed_from_u64(cfg.seed);
    let mask = circle_mask(side);
    // vocabulary from a sample of tiles
    let pick = sample(&mut rng, tiles.len(), cfg.vocab_tiles.min(tiles.len())).into_vec();
    let mut x = Vec::new();
    for chunk in pick.chunks(extractor.batch) {
        let imgs: Vec<Rgb> = chunk
            .iter()
            .map(|&i| tile_image(dop, tiles[i], side))
            .collect();
        for d in extractor.extract(&imgs) {
            let rows: Vec<&[f32]> = masked_rows(&d, &mask).collect();
            let n = cfg.vocab_desc_per_tile.min(rows.len());
            for i in sample(&mut rng, rows.len(), n) {
                x.extend_from_slice(rows[i]);
            }
        }
    }
    let centers = spherical_kmeans(&x, cfg.k, cfg.vocab_iters, &mut rng);
    let vocab_s = t0.elapsed().as_secs_f64();
    let mut raw = Vec::with_capacity(tiles.len());
    for (i, chunk) in tiles.chunks(extractor.batch).enumerate() {
        let imgs: Vec<Rgb> = chunk.iter().map(|&t| tile_image(dop, t, side)).collect();
        let descs = extractor.extract(&imgs);
        raw.extend(
            descs
                .par_iter()
                .map(|d| vlad(d, &mask, &centers))
                .collect::<Vec<_>>(),
        );
        if i % 50 == 0 {
            log(&format!(
                "  encoded {}/{}, {:.0} s",
                raw.len(),
                tiles.len(),
                t0.elapsed().as_secs_f64()
            ));
        }
    }
    let (mean, p, dim) = fit_whitening(&raw, cfg.pca_dim, 5000, &mut rng);
    let mut db = DopDatabase {
        tiles,
        vectors: Vec::new(),
        dim,
        mean,
        p,
        centers,
        info: Value::Null,
    };
    db.vectors = raw.par_iter().flat_map_iter(|r| db.project(r)).collect();
    db.info = json!({
        "n_tiles": db.tiles.len(),
        "pca_dim": dim,
        "raw_dim": raw[0].len(),
        "gsd": gsd,
        "sides_m": sides_m,
        "vocab_s": vocab_s,
        "build_s": t0.elapsed().as_secs_f64(),
    });
    Ok(db)
}

/// The frame's central square resampled to the input and rotated by each
/// query angle (`query_views`).
pub fn query_views(frame: &Rgb, cfg: &DopInitConfig) -> (Vec<Rgb>, Vec<f64>) {
    let m = frame.w.min(frame.h);
    let (x0, y0) = ((frame.w - m) / 2, (frame.h - m) / 2);
    let square = imgproc::crop(frame, x0, y0, x0 + m, y0 + m);
    let s = cfg.input_side;
    let square = imgproc::resize_area(&square, s, s);
    let c = (s as f64 - 1.0) / 2.0;
    let angles: Vec<f64> = (0..cfg.rotations)
        .map(|i| 360.0 * i as f64 / cfg.rotations as f64)
        .collect();
    let views = angles
        .iter()
        .map(|&a| imgproc::warp_affine(&square, &imgproc::rotation_matrix_2d((c, c), a, 1.0), s, s))
        .collect();
    (views, angles)
}

/// A ranked map place.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// `(x, y, side)` in orthophoto pixels.
    pub tile: [usize; 3],
    pub score: f32,
    /// Counter-clockwise rotation of the frame towards the map.
    pub rotation_deg: f64,
}

/// Rounds over the tile sizes, by score within a round (`per_size_order`).
pub fn per_size_order(ranked: Vec<Candidate>) -> Vec<Candidate> {
    let mut seen: HashMap<usize, usize> = HashMap::new();
    let mut keyed: Vec<(usize, usize, Candidate)> = ranked
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let r = seen.entry(c.tile[2]).or_insert(0);
            let round = *r;
            *r += 1;
            (round, i, c)
        })
        .collect();
    keyed.sort_by_key(|(round, i, _)| (*round, *i));
    keyed.into_iter().map(|(_, _, c)| c).collect()
}

/// Ranked candidates of a frame: the best score per tile over the query
/// rotations (`retrieve`).
pub fn retrieve(
    frame: &Rgb,
    db: &DopDatabase,
    extractor: &mut ValueExtractor,
    cfg: &DopInitConfig,
) -> Vec<Candidate> {
    let (views, angles) = query_views(frame, cfg);
    let mask = circle_mask(cfg.input_side);
    let q: Vec<Vec<f32>> = extractor
        .extract(&views)
        .par_iter()
        .map(|d| db.project(&vlad(d, &mask, &db.centers)))
        .collect();
    let mut best: Vec<(f32, f64)> = vec![(f32::NEG_INFINITY, 0.0); db.tiles.len()];
    for (r, qv) in q.iter().enumerate() {
        let scores: Vec<f32> = db.vectors.par_chunks(db.dim).map(|v| dot(qv, v)).collect();
        for (i, s) in scores.into_iter().enumerate() {
            if s > best[i].0 {
                best[i] = (s, angles[r]);
            }
        }
    }
    let mut ranked: Vec<Candidate> = db
        .tiles
        .iter()
        .zip(&best)
        .map(|(t, (s, a))| Candidate {
            tile: *t,
            score: *s,
            rotation_deg: *a,
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = per_size_order(ranked);
    out.truncate(cfg.retrieve_k);
    out
}

/// Random unit vectors for tests.
#[cfg(test)]
fn random_unit(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n)
        .flat_map(|_| {
            let mut v: Vec<f32> = (0..DIM).map(|_| rng.r#gen::<f32>() - 0.5).collect();
            normalize(&mut v);
            v
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn tile_grid_covers_the_edges() {
        let t = tile_grid(1000, 700, &[300.0, 450.0, 2000.0], 0.5);
        assert!(t.iter().any(|x| x[0] + x[2] == 1000 && x[1] + x[2] == 700));
        assert!(t.iter().all(|x| x[0] + x[2] <= 1000 && x[1] + x[2] <= 700));
        assert!(t.iter().any(|x| x[2] == 700));
    }

    #[test]
    fn vlad_is_unit_norm_and_kmeans_separates_clusters() {
        let mut rng = StdRng::seed_from_u64(0);
        let base = random_unit(&mut rng, 3);
        let mut x = Vec::new();
        for i in 0..90 {
            let mut v: Vec<f32> = base[(i % 3) * DIM..(i % 3 + 1) * DIM]
                .iter()
                .map(|b| b + 0.01 * (rng.r#gen::<f32>() - 0.5))
                .collect();
            normalize(&mut v);
            x.extend(v);
        }
        let c = spherical_kmeans(&x, 3, 10, &mut rng);
        for k in 0..3 {
            let b = &base[k * DIM..(k + 1) * DIM];
            let best = (0..3)
                .map(|j| dot(b, &c[j * DIM..(j + 1) * DIM]))
                .fold(0f32, f32::max);
            assert!(best > 0.99);
        }
        let mask = vec![true; 90];
        let v = vlad(&x, &mask, &c);
        assert!((v.iter().map(|a| a * a).sum::<f32>() - 1.0).abs() < 1e-4);
        assert_eq!(circle_mask(448).iter().filter(|m| **m).count(), 812);
    }

    #[test]
    fn per_size_order_alternates_sides() {
        let c = |s: usize, score: f32| Candidate {
            tile: [0, 0, s],
            score,
            rotation_deg: 0.0,
        };
        let out = per_size_order(vec![c(1, 0.9), c(1, 0.8), c(2, 0.7), c(1, 0.6), c(2, 0.5)]);
        let order: Vec<f32> = out.iter().map(|c| c.score).collect();
        assert_eq!(order, vec![0.9, 0.7, 0.8, 0.5, 0.6]);
    }
}
