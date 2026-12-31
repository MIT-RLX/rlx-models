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
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device, Session, with_param_sharing_scope};

use crate::weights::Weights;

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
    /// Names of the checkpoint's tensors in use.
    used: Vec<String>,
    /// Tensors computed here.
    constants: Vec<(String, Vec<f32>)>,
}

impl Net<'_> {
    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> HirNodeId {
        self.hir.input(name, floats(shape))
    }

    pub fn weight(&mut self, name: &str) -> HirNodeId {
        if let Some(&id) = self.nodes.get(name) {
            return id;
        }
        let id = self.hir.param(name, floats(&self.weights.get(name).0));
        self.nodes.insert(name.into(), id);
        self.used.push(name.into());
        id
    }

    /// A tensor of this graph's own; equal names must mean equal values for equal sizes.
    pub fn constant(
        &mut self,
        name: &str,
        shape: &[usize],
        data: impl FnOnce() -> Vec<f32>,
    ) -> HirNodeId {
        if let Some(&id) = self.nodes.get(name) {
            return id;
        }
        let id = self.hir.param(name, floats(shape));
        self.nodes.insert(name.into(), id);
        self.constants.push((name.into(), data()));
        id
    }

    pub fn number(&mut self, value: f32) -> HirNodeId {
        self.constant(&format!("@{value}"), &[1], || vec![value])
    }

    pub fn linear(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let w = self.weight(&format!("{name}.weight"));
        let b = self.weight(&format!("{name}.bias"));
        let mut g = self.g();
        let y = g.mm(x, w);
        g.add(y, b)
    }

    /// Layer norm over the last axis with PyTorch's epsilon.
    pub fn norm(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let w = self.weight(&format!("{name}.weight"));
        let b = self.weight(&format!("{name}.bias"));
        self.g().ln(x, w, b, 1e-5)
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
        for name in &self.used {
            // already there when another size holds it
            if !graph.param_already_set(name) {
                graph.set_param(name, &self.weights.get(name).1);
            }
        }
        for (name, data) in &self.constants {
            if !graph.param_already_set(name) {
                graph.set_param(name, data);
            }
        }
        Ok(graph)
    }
}

/// Compiled graphs of one network by size, least recently used first.
pub struct Graphs {
    device: Device,
    scope: String,
    graphs: Vec<(usize, CompiledGraph)>,
}

impl Graphs {
    pub fn new(device: Device) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self {
            device,
            scope: format!("rlx-tiny-voca-{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            graphs: vec![],
        }
    }

    /// Run the graph of `size`, built and compiled on its first use.
    pub fn run(
        &mut self,
        size: usize,
        inputs: &[(&str, &[f32])],
        weights: &Weights,
        build: impl FnOnce(&mut Net<'_>) -> Vec<HirNodeId>,
    ) -> Result<Vec<Vec<f32>>> {
        let entry = match self.graphs.iter().position(|(s, _)| *s == size) {
            Some(i) => self.graphs.remove(i),
            None => {
                let mut net = Net {
                    hir: HirModule::new("tiny_voca"),
                    weights,
                    nodes: HashMap::new(),
                    used: vec![],
                    constants: vec![],
                };
                let outputs = build(&mut net);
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
