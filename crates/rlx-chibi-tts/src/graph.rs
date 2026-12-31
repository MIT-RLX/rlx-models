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
//! Building graphs under the checkpoint's names and keeping compiled ones by size.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, ensure};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::{built_from_hir_with_profile, graph_from_built};
use rlx_flow::CompileProfile;
use rlx_ir::hir::{HirModule, HirMut};
use rlx_ir::op::{MaskKind, Op};
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device, Session, with_param_sharing_scope};

use crate::weights::{Data, Tensor, Weights, transposed};

/// Sizes kept compiled. They share their weights; each has its own working memory.
const KEPT: usize = 6;

pub fn floats(shape: &[usize]) -> Shape {
    Shape::new(shape, DType::F32)
}

/// A graph being built.
pub struct Net<'w> {
    hir: HirModule,
    weights: &'w Weights,
    nodes: HashMap<String, HirNodeId>,
    /// Values to give the compiled graph; equal names mean equal values in every size.
    params: Vec<(String, Data)>,
}

impl Net<'_> {
    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn dims(&mut self, x: HirNodeId) -> Vec<usize> {
        let g = self.g();
        let dims = g.shape(x).dims().iter().map(|d| d.unwrap_static());
        dims.collect()
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> HirNodeId {
        self.hir.input(name, floats(shape))
    }

    /// A parameter called `name`, made from `data` the first time.
    pub fn param(
        &mut self,
        name: &str,
        shape: &[usize],
        data: impl FnOnce() -> Result<Data>,
    ) -> Result<HirNodeId> {
        if let Some(&id) = self.nodes.get(name) {
            return Ok(id);
        }
        let data = data()?;
        let shape = match &data {
            Data::F32(_) => floats(shape),
            Data::Packed(_, raw) => Shape::new(&[raw.len()], DType::U8),
        };
        let id = self.hir.param(name, shape);
        self.nodes.insert(name.into(), id);
        self.params.push((name.into(), data));
        Ok(id)
    }

    /// A tensor of the checkpoint in f32.
    pub fn weight(&mut self, name: &str) -> Result<HirNodeId> {
        let tensor = self.weights.get(name);
        self.param(name, &tensor.shape, || Ok(Data::F32(tensor.floats()?)))
    }

    pub fn number(&mut self, value: f32) -> Result<HirNodeId> {
        self.param(&format!("@{value}"), &[1], || Ok(Data::F32(vec![value])))
    }

    /// `x` times the transpose of a `[out, in]` matrix, which stays packed when it is.
    fn product(&mut self, x: HirNodeId, name: &str, w: &Tensor) -> Result<HirNodeId> {
        let (outputs, inputs) = (w.shape[0], w.shape[1]);
        match &w.data {
            Data::Packed(scheme, _) => {
                let mut shape = self.dims(x);
                if let Some(last) = shape.last_mut() {
                    *last = outputs;
                }
                let op = Op::DequantMatMul { scheme: *scheme };
                let w = self.param(name, &[], || Ok(w.data.clone()))?;
                Ok(self.g().add_node(op, vec![x, w], floats(&shape)))
            }
            Data::F32(values) => {
                let turned = || Ok(Data::F32(transposed(values, outputs, inputs)));
                let w = self.param(name, &[inputs, outputs], turned)?;
                Ok(self.g().mm(x, w))
            }
        }
    }

    pub fn matmul(&mut self, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let weights = self.weights;
        self.product(x, name, weights.get(name))
    }

    pub fn linear(&mut self, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let y = self.matmul(x, &format!("{name}.weight"))?;
        let b = self.weight(&format!("{name}.bias"))?;
        Ok(self.g().add(y, b))
    }

    /// The linear layer of outputs `from..to` of one whose tensors are `weight` and `bias`.
    pub fn part(
        &mut self,
        x: HirNodeId,
        [weight, bias]: [&str; 2],
        from: usize,
        to: usize,
    ) -> Result<HirNodeId> {
        let weights = self.weights;
        let (w, b) = (weights.get(weight), weights.get(bias).floats()?);
        let part = format!("[{from}..{to}]");
        let y = self.product(x, &format!("{weight}{part}"), &w.rows(from, to))?;
        let b = || Ok(Data::F32(b[from..to].to_vec()));
        let b = self.param(&format!("{bias}{part}"), &[to - from], b)?;
        Ok(self.g().add(y, b))
    }

    /// Layer norm over the last axis.
    pub fn norm(&mut self, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let w = self.weight(&format!("{name}.weight"))?;
        let b = self.weight(&format!("{name}.bias"))?;
        Ok(self.g().ln(x, w, b, 1e-5))
    }

    /// Attention of `[1, n, d]` queries over `m` keys, of which `mask` `[1, m]` is 1 for those
    /// that are there.
    pub fn attention(&mut self, qkv: [HirNodeId; 3], mask: HirNodeId, heads: usize) -> HirNodeId {
        let shape = self.dims(qkv[0]);
        let width = shape[2] / heads;
        let op = attention_kind_op(heads, width, None, MaskKind::Custom, None, None);
        let [q, k, v] = qkv;
        self.g().add_node(op, vec![q, k, v, mask], floats(&shape))
    }

    /// `x` `[1, n, d]` with `rows` rows of zeros on both sides.
    pub fn padded(&mut self, x: HirNodeId, rows: usize) -> Result<HirNodeId> {
        let d = self.dims(x)[2];
        let zeros = || Ok(Data::F32(vec![0.0; rows * d]));
        let zeros = self.param(&format!("@zeros{rows}x{d}"), &[1, rows, d], zeros)?;
        Ok(self.g().concat_(vec![zeros, x, zeros], 1))
    }

    fn compile(
        self,
        outputs: Vec<HirNodeId>,
        device: Device,
        scope: &str,
    ) -> Result<CompiledGraph> {
        let mut hir = self.hir;
        hir.set_outputs(outputs);
        let built = built_from_hir_with_profile(hir, HashMap::new(), CompileProfile::encoder())?;
        let options = compile_options_for_profile(built.profile(), device);
        let (graph, _) = graph_from_built(built)?;
        let mut graph =
            with_param_sharing_scope(scope, || Session::new(device).compile_with(graph, &options));
        for (name, data) in &self.params {
            // already there when another size holds it
            if graph.param_already_set(name) {
                continue;
            }
            match data {
                Data::F32(values) => graph.set_param(name, values),
                Data::Packed(_, raw) => graph.set_param_typed(name, raw, DType::U8),
            }
        }
        graph.finalize_params();
        Ok(graph)
    }
}

/// The size to compile for `n`: the next multiple of 8, or of a sixteenth of the next power of
/// two, at most `most`. Compiling another size takes less time than running much padding.
pub fn fitting(n: usize, most: usize) -> usize {
    let step = (n.next_power_of_two() / 16).max(8);
    n.next_multiple_of(step).min(most).max(n)
}

/// 1 for the first `n` of `size`.
pub fn mask(n: usize, size: usize) -> Vec<f32> {
    (0..size).map(|i| (i < n) as u8 as f32).collect()
}

/// Compiled graphs of one kind by size, least recently used first.
pub struct Graphs {
    device: Device,
    scope: String,
    graphs: Vec<([usize; 2], CompiledGraph)>,
}

impl Graphs {
    pub fn new(device: Device) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self {
            device,
            scope: format!("rlx-chibi-tts-{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            graphs: vec![],
        }
    }

    /// Run the graph of `size`, built and compiled on its first use.
    pub fn run(
        &mut self,
        size: [usize; 2],
        inputs: &[(&str, &[f32])],
        weights: &Weights,
        build: impl FnOnce(&mut Net<'_>) -> Result<Vec<HirNodeId>>,
    ) -> Result<Vec<Vec<f32>>> {
        let entry = match self.graphs.iter().position(|(s, _)| *s == size) {
            Some(i) => self.graphs.remove(i),
            None => {
                let mut net = Net {
                    hir: HirModule::new("chibi_tts"),
                    weights,
                    nodes: HashMap::new(),
                    params: vec![],
                };
                let outputs = build(&mut net)?;
                (size, net.compile(outputs, self.device, &self.scope)?)
            }
        };
        self.graphs.push(entry);
        if self.graphs.len() > KEPT {
            self.graphs.remove(0);
        }
        let last = self.graphs.len() - 1;
        let out = self.graphs[last].1.run(inputs);
        ensure!(
            out.iter().flatten().all(|v| v.is_finite()),
            "the network returned a value that is not finite"
        );
        Ok(out)
    }
}
