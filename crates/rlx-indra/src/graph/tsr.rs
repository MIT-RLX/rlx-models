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

//! Table structure from word relations: the relation model (`tsr_rel.onnx`) and
//! the refiner of its word tags (`tsr_refine.onnx`). The separator model
//! (`tsr_split.onnx`) is [`super::det::build_split`].
//!
//! Everything that is a function of the word boxes and texts alone (Fourier
//! features, pairwise geometry, the word embedding rows) is computed on the
//! host ([`crate::table`]) and comes in as an input.

use super::order::encoder;
use super::{Builder, EPS, Weights};
use anyhow::Result;
use rlx_ir::hir::HirNodeId;
use rlx_ir::{Graph, HirGraphExt};
use std::collections::HashMap;

/// Relations per word pair: same cell, same row, same column.
pub const PLANES: usize = 3;
/// Pairwise geometry features.
pub const N_GEO: usize = 6;
/// Message-passing steps of the refiner (one set of weights, unrolled in the export).
const REFINE_STEPS: usize = 3;

/// Relation model for `n` words: `x [1, N, F]` (word features, then Fourier
/// features of the box), `wemb [1, N, D]`, `geo [N·N, 6]`, `key_bias [1, 1, 1, N]`
/// (0 for a word, [`super::order::PAD_BIAS`] for padding) → `pair [3, N, N]`
/// logits (symmetric) and `tag [N, 2]` logits (header, outside the table).
pub fn build_rel(w: &Weights, n: usize) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let [f, _] = *w.shape("m.inp.0.weight")? else {
        anyhow::bail!("m.inp.0.weight is not a matrix");
    };
    let d = w.shape("m.inp.2.weight")?[1];
    let mut b = Builder::new("indra_tsr_rel", w);
    let x = b.input("x", &[1, n, f]);
    let wemb = b.input("wemb", &[1, n, d]);
    let geo = b.input("geo", &[n * n, N_GEO]);
    let key_bias = b.input("key_bias", &[1, 1, 1, n]);
    let h = b.linear(x, "m.inp.0")?;
    let h = b.m().gelu(h);
    let h = b.linear(h, "m.inp.2")?;
    let h = b.m().add(h, wemb);
    let h = encoder(&mut b, h, "m.enc", key_bias, n, d)?;
    let h = b.layer_norm(h, "m.norm")?;

    let dp = w.shape("m.q.weight")?[1] / PLANES;
    let split = vec![n as i64, PLANES as i64, dp as i64];
    let q = b.linear(h, "m.q")?;
    let q = b.m().reshape_(q, split.clone());
    let q = b.m().transpose_(q, vec![1, 0, 2]); // [3, N, dp]
    let k = b.linear(h, "m.k")?;
    let k = b.m().reshape_(k, split);
    let k = b.m().transpose_(k, vec![1, 2, 0]); // [3, dp, N]
    let s = b.m().mm(q, k);
    let s = b.scale(s, 0.5 / (dp as f32).sqrt(), "tsr.pair_scale");
    let st = b.m().transpose_(s, vec![0, 2, 1]);
    let s = b.m().add(s, st);

    let g = b.linear(geo, "m.geo.0")?;
    let g = b.m().gelu(g);
    let g = b.linear(g, "m.geo.2")?; // [N·N, 3]
    let g = b.m().transpose_(g, vec![1, 0]);
    let g = b.m().reshape_(g, vec![PLANES as i64, n as i64, n as i64]);
    let s = b.m().add(s, g);
    let off = b.weight_as("off", &[PLANES, 1, 1])?;
    let off = b.expand_to(off, s);
    let pair = b.m().sub(s, off);

    let tag = b.linear(h, "m.tag")?;
    let tag = b.m().reshape_(tag, vec![n as i64, 2]);
    b.finish(vec![pair, tag])
}

/// Refiner for `n` words: `x [N, F]` (tags, tag probabilities, Fourier
/// features, word and text features), `rel [3·N, N]` (relation probabilities over
/// `1 + degree`, no self loops), `deg [N, 3]` (`ln(1 + degree)`) → the change of
/// the tag logits `[N, 2]`.
pub fn build_refine(w: &Weights, n: usize) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let [f, d] = *w.shape("m.inp.0.weight")? else {
        anyhow::bail!("m.inp.0.weight is not a matrix");
    };
    let mut b = Builder::new("indra_tsr_refine", w);
    let x = b.input("x", &[n, f]);
    let rel = b.input("rel", &[PLANES * n, n]);
    let deg = b.input("deg", &[n, PLANES]);
    // The step's weights are shared: one parameter node each.
    let (g, gb) = (b.weight("m.norm.weight")?, b.weight("m.norm.bias")?);
    let (w0, b0) = (b.weight("m.step.0.weight")?, b.weight("m.step.0.bias")?);
    let (w2, b2) = (b.weight("m.step.2.weight")?, b.weight("m.step.2.bias")?);
    let lin = |b: &mut Builder<'_>, x: HirNodeId, w: HirNodeId, bias: HirNodeId| {
        let y = b.m().mm(x, w);
        b.add_b(y, bias)
    };
    let h = b.linear(x, "m.inp.0")?;
    let h = b.m().gelu(h);
    let mut h = b.linear(h, "m.inp.2")?;
    for _ in 0..REFINE_STEPS {
        let z = b.m().ln(h, g, gb, EPS);
        let m = b.m().mm(rel, z); // [3·N, D]
        let m = b.m().reshape_(m, vec![PLANES as i64, n as i64, d as i64]);
        let m = b.m().transpose_(m, vec![1, 0, 2]);
        let m = b.m().reshape_(m, vec![n as i64, (PLANES * d) as i64]);
        let s = b.m().concat_(vec![z, m, deg], 1);
        let s = lin(&mut b, s, w0, b0);
        let s = b.m().gelu(s);
        let s = lin(&mut b, s, w2, b2);
        h = b.m().add(h, s);
    }
    let h = b.m().ln(h, g, gb, EPS);
    let out = b.linear(h, "m.tag")?;
    b.finish(vec![out])
}
