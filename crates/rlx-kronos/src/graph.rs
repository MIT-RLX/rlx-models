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

//! The networks as rlx graphs.
//!
//! ```text
//! encoder   candles → embed → blocks → quant_embed → signs = code bits
//! decoder   code bits → post_quant_embed → blocks → head → candles
//! model     fusion(emb_s1, emb_s2) + time tables → blocks → norm = hidden → s1 logits
//! second    hidden + attention(emb_s1[chosen s1], hidden of the window) → norm → s2 logits
//! block     x += attention(norm1 x);  x += w2(silu(w1 h) · w3 h), h = norm2 x
//! ```
//!
//! Every block is causal with rotary positions, so rows may be padded on the right and
//! keys and values may be cached. The second head's attention sees the whole window. The
//! published code rotates it by the position of its only query, which is 0: not at all.

use std::collections::HashMap;

use anyhow::Result;
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::{built_from_hir_with_profile, graph_from_built};
use rlx_flow::CompileProfile;
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, HirGraphExt, Shape};
use rlx_runtime::{CompiledGraph, Device, Session, with_param_sharing_scope};

use crate::config::{FEATURES, ModelConfig, TokenizerConfig};
use crate::weights::Weights;

/// Heads of the second head's attention, whatever the config says.
pub(crate) const SECOND_HEADS: usize = 4;

const EPS: f32 = 1e-5;

/// Column of the time features, table and its rows, in the order they are added.
pub(crate) const TIME_TABLES: [(usize, &str, usize); 5] = [
    (1, "hour", 24),
    (2, "weekday", 7),
    (3, "day", 32),
    (4, "month", 13),
    (0, "minute", 60),
];

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

/// cos and sin of the positions, `[positions, frequencies]` each.
pub(crate) fn rotary(positions: std::ops::Range<usize>, freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let angles = positions.flat_map(|p| freq.iter().map(move |f| f64::from(p as f32 * f)));
    angles.map(|a| (a.cos() as f32, a.sin() as f32)).unzip()
}

/// Names of the cached keys and values of layer `i`.
fn past_names(i: usize) -> [String; 2] {
    [format!("past_k_{i}"), format!("past_v_{i}")]
}

/// Input names of the caches of `layers` layers.
pub(crate) fn cache_names(layers: usize) -> Vec<String> {
    (0..layers).flat_map(past_names).collect()
}

/// What a query may read.
#[derive(Clone, Copy)]
enum Reach {
    /// Itself and what comes before.
    Causal,
    /// `capacity` cached rows and itself, where `mask` `[rows, capacity + 1]` is 1.
    Cached { mask: HirNodeId, capacity: usize },
}

struct Builder<'a> {
    hir: HirModule,
    weights: &'a Weights,
    nodes: HashMap<String, HirNodeId>,
    read: Vec<String>,
    constants: Vec<(String, Vec<f32>)>,
    /// Keys and values made here: k and v per attention.
    made: Vec<HirNodeId>,
}

impl<'a> Builder<'a> {
    fn new(name: &str, weights: &'a Weights) -> Self {
        Self {
            hir: HirModule::new(name),
            weights,
            nodes: HashMap::new(),
            read: vec![],
            constants: vec![],
            made: vec![],
        }
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn input(&mut self, name: &str, shape: &[usize]) -> HirNodeId {
        self.hir.input(name, f32s(shape))
    }

    fn weight(&mut self, name: &str) -> HirNodeId {
        if let Some(&id) = self.nodes.get(name) {
            return id;
        }
        let id = self.hir.param(name, f32s(&self.weights.shape(name)));
        self.nodes.insert(name.into(), id);
        self.read.push(name.into());
        id
    }

    /// Graphs of one checkpoint may share parameters by name: the name says the shape.
    fn constant(&mut self, name: String, data: Vec<f32>, shape: &[usize]) -> HirNodeId {
        if let Some(&id) = self.nodes.get(&name) {
            return id;
        }
        let id = self.hir.param(&name, f32s(shape));
        self.nodes.insert(name.clone(), id);
        self.constants.push((name, data));
        id
    }

    fn rotary_table(&mut self, positions: usize) -> (HirNodeId, HirNodeId) {
        let freq = &self.weights.frequencies;
        let (cos, sin) = rotary(0..positions, freq);
        let shape = [positions, freq.len()];
        let cos = self.constant(format!("@cos_{positions}"), cos, &shape);
        let sin = self.constant(format!("@sin_{positions}"), sin, &shape);
        (cos, sin)
    }

    fn linear(&mut self, x: HirNodeId, name: &str, bias: bool) -> HirNodeId {
        let w = self.weight(&format!("{name}.weight"));
        let y = self.g().mm(x, w);
        if !bias {
            return y;
        }
        let b = self.weight(&format!("{name}.bias"));
        self.g().add(y, b)
    }

    fn norm(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let name = format!("{name}.weight");
        let d = self.weights.shape(&name)[0];
        let gamma = self.weight(&name);
        let zeros = self.constant(format!("@zeros_{d}"), vec![0.0; d], &[d]);
        self.g().rms_norm(x, gamma, zeros, EPS)
    }

    /// Attention of `q` over `x`, `[rows, ·, d]` both, and what is cached.
    fn attention(
        &mut self,
        [q, x]: [HirNodeId; 2],
        name: &str,
        heads: usize,
        reach: Reach,
        rope: Option<(HirNodeId, HirNodeId)>,
    ) -> HirNodeId {
        let mut q = self.linear(q, &format!("{name}.q_proj"), true);
        let shape = self.g().shape(q).clone();
        let d = self.weights.shape(&format!("{name}.q_proj.bias"))[0];
        let rows = self.g().shape(x).dim(0).unwrap_static();
        let mut k = self.linear(x, &format!("{name}.k_proj"), true);
        let v = self.linear(x, &format!("{name}.v_proj"), true);
        if let Some((cos, sin)) = rope {
            q = self.g().rope(q, cos, sin, d / heads);
            k = self.g().rope(k, cos, sin, d / heads);
        }
        let layer = self.made.len() / 2;
        self.made.extend([k, v]);
        let (kind, inputs) = match reach {
            Reach::Causal => (MaskKind::Causal, vec![q, k, v]),
            Reach::Cached { mask, capacity } => {
                let [pk, pv] = past_names(layer).map(|n| self.input(&n, &[rows, capacity, d]));
                let mut g = self.g();
                let k = g.concat_(vec![pk, k], 1);
                let v = g.concat_(vec![pv, v], 1);
                (MaskKind::Custom, vec![q, k, v, mask])
            }
        };
        let op = attention_kind_op(heads, d / heads, None, kind, None, None);
        let y = self.g().add_node(op, inputs, shape);
        self.linear(y, &format!("{name}.out_proj"), true)
    }

    fn block(
        &mut self,
        x: HirNodeId,
        name: &str,
        heads: usize,
        reach: Reach,
        rope: (HirNodeId, HirNodeId),
    ) -> HirNodeId {
        let h = self.norm(x, &format!("{name}.norm1"));
        let h = self.attention(
            [h, h],
            &format!("{name}.self_attn"),
            heads,
            reach,
            Some(rope),
        );
        let x = self.g().add(x, h);
        let h = self.norm(x, &format!("{name}.norm2"));
        let gate = self.linear(h, &format!("{name}.ffn.w1"), false);
        let value = self.linear(h, &format!("{name}.ffn.w3"), false);
        let gate = self.g().silu(gate);
        let h = self.g().mul(gate, value);
        let h = self.linear(h, &format!("{name}.ffn.w2"), false);
        self.g().add(x, h)
    }

    /// Embeddings of `rows · steps` token pairs and their time features → `[rows, steps, d]`.
    fn embed(&mut self, c: &ModelConfig, rows: usize, steps: usize) -> HirNodeId {
        let (n, d) = (rows * steps, c.d_model);
        let shape = vec![rows as i64, steps as i64, d as i64];
        let mut pair = vec![];
        for level in ["s1", "s2"] {
            let ids = self.input(level, &[n]);
            let table = self.weight(&format!("embedding.emb_{level}.weight"));
            pair.push(self.g().gather_(table, ids, 0));
        }
        let x = self.g().concat_(pair, 1);
        let scale = self.constant("@scale".into(), vec![(d as f32).sqrt()], &[1]);
        let x = self.g().mul(x, scale);
        let mut x = self.linear(x, "embedding.fusion_proj", true);
        let mut time = None;
        for (_, name, _) in TIME_TABLES {
            let ids = self.input(name, &[n]);
            let table = self.weight(&c.time_table(name));
            let mut g = self.g();
            let y = g.gather_(table, ids, 0);
            time = Some(match time {
                None => y,
                Some(t) => g.add(t, y),
            });
        }
        if let Some(t) = time {
            x = self.g().add(x, t);
        }
        self.g().reshape_(x, shape)
    }

    fn compile(mut self, outputs: Vec<HirNodeId>, device: Device) -> Result<CompiledGraph> {
        self.hir.set_outputs(outputs);
        let profile = CompileProfile::encoder();
        let built = built_from_hir_with_profile(self.hir, HashMap::new(), profile)?;
        let options = compile_options_for_profile(built.profile(), device);
        let (graph, _) = graph_from_built(built)?;
        let mut g = with_param_sharing_scope(&self.weights.scope, || {
            Session::new(device).compile_with(graph, &options)
        });
        for name in &self.read {
            // already there when another graph of this checkpoint holds it
            if !g.param_already_set(name) {
                g.set_param(name, &self.weights.load(name)?);
            }
        }
        for (name, data) in &self.constants {
            g.set_param(name, data);
        }
        Ok(g)
    }
}

/// Rows and steps a graph is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Size {
    pub rows: usize,
    pub steps: usize,
}

/// `x [rows, steps, 6]` → `[rows, steps, bits]`, whose signs are the code.
pub(crate) fn encoder(
    c: &TokenizerConfig,
    w: &Weights,
    size: Size,
    device: Device,
) -> Result<CompiledGraph> {
    let mut b = Builder::new("kronos_encoder", w);
    let x = b.input("x", &[size.rows, size.steps, FEATURES]);
    let mut x = b.linear(x, "embed", true);
    let rope = b.rotary_table(size.steps);
    for i in 0..c.n_enc_layers - 1 {
        x = b.block(x, &format!("encoder.{i}"), c.n_heads, Reach::Causal, rope);
    }
    let y = b.linear(x, "quant_embed", true);
    b.compile(vec![y], device)
}

/// `x [rows, steps, bits]`, ±1/√bits → `[rows, steps, 6]`.
pub(crate) fn decoder(
    c: &TokenizerConfig,
    w: &Weights,
    size: Size,
    device: Device,
) -> Result<CompiledGraph> {
    let mut b = Builder::new("kronos_decoder", w);
    let x = b.input("x", &[size.rows, size.steps, c.code_bits()]);
    let mut x = b.linear(x, "post_quant_embed", true);
    let rope = b.rotary_table(size.steps);
    for i in 0..c.n_dec_layers - 1 {
        x = b.block(x, &format!("decoder.{i}"), c.n_heads, Reach::Causal, rope);
    }
    let y = b.linear(x, "head", true);
    b.compile(vec![y], device)
}

/// A whole window. Inputs: `s1`, `s2` and the time features, `[rows · steps]` each, and
/// `last [rows]`, the index among them of each row's last candle. Outputs: s1 logits and
/// hidden state of that candle, the second head's keys and values `[rows, steps, d]`, and
/// with `caches` those of every layer.
pub(crate) fn window(
    c: &ModelConfig,
    w: &Weights,
    size: Size,
    caches: bool,
    device: Device,
) -> Result<CompiledGraph> {
    let Size { rows, steps } = size;
    let mut b = Builder::new("kronos_window", w);
    let mut x = b.embed(c, rows, steps);
    let last = b.input("last", &[rows]);
    let rope = b.rotary_table(steps);
    for i in 0..c.n_layers {
        x = b.block(
            x,
            &format!("transformer.{i}"),
            c.n_heads,
            Reach::Causal,
            rope,
        );
    }
    let x = b.norm(x, "norm");
    let k = b.linear(x, "dep_layer.cross_attn.k_proj", true);
    let v = b.linear(x, "dep_layer.cross_attn.v_proj", true);
    let flat = vec![(rows * steps) as i64, c.d_model as i64];
    let x = b.g().reshape_(x, flat);
    let x = b.g().gather_(x, last, 0);
    let mut out = vec![b.linear(x, "head.proj_s1", true), x, k, v];
    if caches {
        out.append(&mut b.made);
    }
    b.compile(out, device)
}

/// One candle per row after `size.steps` cached ones. Inputs as [`window`], without
/// `last`, and `mask`, `cos`, `sin` and the caches. Outputs: s1 logits, hidden state, then
/// the new keys and values, `[rows, 1, d]` each.
pub(crate) fn step(
    c: &ModelConfig,
    w: &Weights,
    size: Size,
    device: Device,
) -> Result<CompiledGraph> {
    let Size { rows, steps } = size;
    let mut b = Builder::new("kronos_step", w);
    let mut x = b.embed(c, rows, 1);
    let mask = b.input("mask", &[rows, steps + 1]);
    let half = w.frequencies.len();
    let rope = (b.input("cos", &[1, half]), b.input("sin", &[1, half]));
    let capacity = steps;
    let reach = Reach::Cached { mask, capacity };
    for i in 0..c.n_layers {
        x = b.block(x, &format!("transformer.{i}"), c.n_heads, reach, rope);
    }
    let x = b.norm(x, "norm");
    let x = b.g().reshape_(x, vec![rows as i64, c.d_model as i64]);
    let mut out = vec![b.linear(x, "head.proj_s1", true), x];
    out.append(&mut b.made);
    b.compile(out, device)
}

/// The s2 logits of each row's last candle given its s1. Inputs: `s1 [rows]`, `hidden
/// [rows, 1, d]`, `mask` and the cache of the candles before. Outputs: logits, then the key
/// and value of this candle.
pub(crate) fn second(
    c: &ModelConfig,
    w: &Weights,
    size: Size,
    device: Device,
) -> Result<CompiledGraph> {
    let (rows, capacity, d) = (size.rows, size.steps, c.d_model);
    let mut b = Builder::new("kronos_second", w);
    let s1 = b.input("s1", &[rows]);
    let hidden = b.input("hidden", &[rows, 1, d]);
    let mask = b.input("mask", &[rows, capacity + 1]);
    let table = b.weight("embedding.emb_s1.weight");
    let q = b.g().gather_(table, s1, 0);
    let q = b.g().reshape_(q, vec![rows as i64, 1, d as i64]);
    let reach = Reach::Cached { mask, capacity };
    let y = b.attention(
        [q, hidden],
        "dep_layer.cross_attn",
        SECOND_HEADS,
        reach,
        None,
    );
    let y = b.g().add(hidden, y);
    let y = b.norm(y, "dep_layer.norm");
    let y = b.linear(y, "head.proj_s2", true);
    let mut out = vec![y];
    out.append(&mut b.made);
    b.compile(out, device)
}
