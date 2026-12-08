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

//! colmap-rs descriptor matching on an RLX device: the similarity GEMM of
//! two descriptor sets and the per-row top-2 / per-column top-1 run as one
//! graph, and only indices come back. Plugged into colmap-rs through its
//! `SimilarityBackend` (feature `colmap-rs`).

use std::borrow::Cow;
use std::collections::HashMap;

use rayon::prelude::*;
use std::sync::{Arc, Mutex};

use colmap_rs::feature::matcher::{NearestNeighbors, SimilarityBackend};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::compiled::CompiledGraph;
use rlx_runtime::{Device, Session};

/// Descriptor counts are padded to multiples of this to bound the number of
/// compiled graphs.
const BUCKET: usize = 1024;

/// Nearest descriptors by cosine similarity on `device`.
pub struct RlxSimilarity {
    device: Device,
    graphs: Mutex<HashMap<(usize, usize, usize), Arc<Mutex<CompiledGraph>>>>,
    /// Metal with 128-d descriptors: the fused kernel of
    /// [`crate::baselines::metal_nn`] instead of GEMM + top-k + argmax.
    fused: bool,
}

impl RlxSimilarity {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            graphs: Mutex::new(HashMap::new()),
            fused: true,
        }
    }

    /// Whether the fused Metal kernel may be used (on by default).
    pub fn with_fused(mut self, fused: bool) -> Self {
        self.fused = fused;
        self
    }

    fn graph(&self, n: usize, m: usize, dim: usize) -> Arc<Mutex<CompiledGraph>> {
        self.graphs
            .lock()
            .unwrap()
            .entry((n, m, dim))
            .or_insert_with(|| {
                #[cfg(all(feature = "metal", target_vendor = "apple"))]
                if self.fused
                    && self.device == Device::Metal
                    && dim == crate::baselines::metal_nn::DIM
                {
                    use crate::baselines::metal_nn::{OP_COLS, OP_ROWS, register};
                    register();
                    let mut g = Graph::new("orthoslam_sift_match_fused");
                    let a = g.input("a", Shape::new(&[n, dim], DType::F32));
                    let b = g.input("b", Shape::new(&[m, dim], DType::F32));
                    let r = g.custom_op(OP_ROWS, vec![], vec![a, b]);
                    let c = g.custom_op(OP_COLS, vec![], vec![r, a, b]);
                    // only the 2 n row indices and m column indices come back
                    let rows = g.narrow_(r, 0, 0, 2 * n);
                    g.set_outputs(vec![rows, c]);
                    return Arc::new(Mutex::new(Session::new(self.device).compile(g)));
                }
                let mut g = Graph::new("orthoslam_sift_match");
                // one GEMM: row top-2, and the column-wise best match as an
                // argmax over its rows (no transpose of the n x m product)
                let a = g.input("a", Shape::new(&[n, dim], DType::F32));
                let b = g.input("b", Shape::new(&[m, dim], DType::F32));
                let bt = g.transpose_(b, vec![1, 0]);
                let s = g.mm(a, bt);
                let rows = g.add_node(Op::TopK { k: 2 }, vec![s], Shape::new(&[n, 2], DType::F32));
                let cols = g.add_node(
                    Op::ArgMax {
                        axis: 0,
                        keep_dim: false,
                    },
                    vec![s],
                    Shape::new(&[m], DType::F32),
                );
                g.set_outputs(vec![rows, cols]);
                Arc::new(Mutex::new(Session::new(self.device).compile(g)))
            })
            .clone()
    }
}

/// `rows x dim` row-major data padded to `padded` rows with a vector whose
/// similarity to any non-negative descriptor is negative; borrowed when no
/// padding is needed.
fn pad(x: &[f32], rows: usize, padded: usize, dim: usize) -> Cow<'_, [f32]> {
    if rows == padded {
        return Cow::Borrowed(&x[..rows * dim]);
    }
    let mut v = x[..rows * dim].to_vec();
    v.resize(padded * dim, -1.0 / (dim as f32).sqrt());
    Cow::Owned(v)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl SimilarityBackend for RlxSimilarity {
    fn nearest_neighbors(
        &self,
        a: &[f32],
        n: usize,
        b: &[f32],
        m: usize,
        dim: usize,
    ) -> NearestNeighbors {
        let (pn, pm) = (
            n.div_ceil(BUCKET).max(1) * BUCKET,
            m.div_ceil(BUCKET).max(1) * BUCKET,
        );
        let (ap, bp) = (pad(a, n, pn, dim), pad(b, m, pm, dim));
        let graph = self.graph(pn, pm, dim);
        let out = graph.lock().unwrap().run(&[("a", &ap), ("b", &bp)]);
        let row = |i: usize| &a[i * dim..(i + 1) * dim];
        let col = |j: usize| &b[j * dim..(j + 1) * dim];
        // similarities of the chosen pairs are recomputed exactly on the host
        let rows = (0..n)
            .into_par_iter()
            .map(|i| {
                let (j1, j2) = (out[0][2 * i] as usize, out[0][2 * i + 1] as usize);
                let s1 = if j1 < m {
                    dot(row(i), col(j1))
                } else {
                    f32::MIN
                };
                let s2 = if j2 < m {
                    dot(row(i), col(j2))
                } else {
                    f32::MIN
                };
                (j1.min(m.saturating_sub(1)) as u32, s1, s2)
            })
            .collect();
        let cols = (0..m)
            .map(|j| (out[1][j] as usize).min(n.saturating_sub(1)) as u32)
            .collect();
        NearestNeighbors { rows, cols }
    }
}
