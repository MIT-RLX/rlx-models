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

//! What both models share around their graphs: checked weights, T5-style layers, and
//! compiled graphs kept per shape.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::{built_from_hir_with_profile, compile_built};
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_flow::CompileProfile;
use rlx_ir::hir::{HirModule, HirMut};
use rlx_ir::op::{MaskKind, Op};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};

use crate::config::CoreConfig;

const F: DType = DType::F32;

/// Compiled shapes kept per model. Each holds its own copy of the weights.
const MAX_GRAPHS: usize = 2;

/// Series per graph run; more are split, though never inside a group. Fits the nine
/// quantile paths of a group of five.
pub(crate) const MAX_ROWS: usize = 48;

/// Names and shapes of a checkpoint's tensors.
#[derive(Debug, Clone, Default)]
pub(crate) struct Manifest(pub Vec<(String, Vec<usize>)>);

impl Manifest {
    pub fn add(&mut self, name: impl Into<String>, shape: &[usize]) {
        self.0.push((name.into(), shape.to_vec()));
    }

    pub fn residual_block(&mut self, name: &str, input: usize, hidden: usize, output: usize) {
        for (layer, i, o) in [
            ("hidden_layer", input, hidden),
            ("output_layer", hidden, output),
            ("residual_layer", input, output),
        ] {
            self.add(format!("{name}.{layer}.weight"), &[o, i]);
            self.add(format!("{name}.{layer}.bias"), &[o]);
        }
    }

    pub fn attention(&mut self, name: &str, c: &CoreConfig) {
        for p in ["q", "k", "v"] {
            self.add(format!("{name}.{p}.weight"), &[c.inner_dim(), c.d_model]);
        }
        self.add(format!("{name}.o.weight"), &[c.d_model, c.inner_dim()]);
    }

    pub fn mlp(&mut self, name: &str, c: &CoreConfig) {
        self.add(format!("{name}.wi.weight"), &[c.d_ff, c.d_model]);
        self.add(format!("{name}.wo.weight"), &[c.d_model, c.d_ff]);
    }
}

/// Weights by checkpoint name, matrices of linear layers transposed to `[in, out]`.
pub(crate) struct Weights(HashMap<String, (Vec<f32>, Vec<usize>)>);

impl Weights {
    /// Take exactly the tensors of `manifest`: a missing, misshapen or unknown one is an
    /// error. `unused` are checked and dropped; `ignored` may be present in any shape.
    pub fn take(
        map: &mut WeightMap,
        manifest: &Manifest,
        unused: &[String],
        ignored: &[&str],
    ) -> Result<Self> {
        let mut out = HashMap::new();
        for (name, want) in &manifest.0 {
            // exact lookup: `take` also tries other families' spellings
            let got = map
                .get(name)
                .with_context(|| format!("the checkpoint has no tensor {name}"))?
                .1
                .to_vec();
            ensure!(&got == want, "{name}: expected {want:?}, got {got:?}");
            let table = name == "shared.weight" || name.contains("relative_attention_bias");
            let tensor = if want.len() == 2 && !table {
                map.take_transposed(name)?
            } else {
                map.take(name)?
            };
            if !unused.contains(name) {
                out.insert(name.clone(), tensor);
            }
        }
        let mut extra: Vec<&str> = map.keys().filter(|k| !ignored.contains(k)).collect();
        extra.sort_unstable();
        ensure!(
            extra.is_empty(),
            "{} tensors do not belong to this model, e.g. {:?}",
            extra.len(),
            &extra[..extra.len().min(4)]
        );
        Ok(Self(out))
    }

    /// Row-major values of `name`, which the manifest has checked.
    pub fn data(&self, name: &str) -> &[f32] {
        &self.0[name].0
    }
}

/// The weights of a model folder or of one safetensors file.
pub(crate) fn read_weights(path: &Path) -> Result<WeightMap> {
    WeightMap::from_resolved_safetensors_only(path, "rlx-chronos")
}

/// How attention scores are masked.
#[derive(Clone, Copy)]
pub(crate) enum Mask {
    /// `[batch, keys]`, 1 where the key may be read.
    Keys(HirNodeId),
    /// Added to the scores: `[batch, heads, queries, keys]`.
    Bias(HirNodeId),
}

/// Emits the layers of a graph under the checkpoint's names.
pub(crate) struct Builder<'a> {
    pub hir: HirModule,
    pub core: &'a CoreConfig,
    weights: &'a Weights,
    params: HashMap<String, Vec<f32>>,
    ids: HashMap<String, HirNodeId>,
}

impl<'a> Builder<'a> {
    pub fn new(name: &str, core: &'a CoreConfig, weights: &'a Weights) -> Self {
        Self {
            hir: HirModule::new(name),
            core,
            weights,
            params: HashMap::new(),
            ids: HashMap::new(),
        }
    }

    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> HirNodeId {
        self.hir.input(name, Shape::new(shape, F))
    }

    /// A tensor computed here rather than read from the checkpoint.
    pub fn constant(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> HirNodeId {
        if let Some(&id) = self.ids.get(name) {
            return id;
        }
        let id = self.hir.param(name, Shape::new(shape, F));
        self.params.insert(name.into(), data);
        self.ids.insert(name.into(), id);
        id
    }

    pub fn weight(&mut self, name: &str) -> HirNodeId {
        let (data, shape) = &self.weights.0[name];
        self.constant(name, data.clone(), shape)
    }

    fn linear(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let w = self.weight(&format!("{name}.weight"));
        self.g().mm(x, w)
    }

    fn linear_bias(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let y = self.linear(x, name);
        let b = self.weight(&format!("{name}.bias"));
        self.g().add(y, b)
    }

    /// T5 layer norm: RMS only, no mean and no bias.
    pub fn norm(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let d = self.core.d_model;
        let gamma = self.weight(&format!("{name}.weight"));
        let zero = self.constant("zero_beta", vec![0.0; d], &[d]);
        let eps = self.core.layer_norm_epsilon;
        self.g().rms_norm(x, gamma, zero, eps)
    }

    /// `output(relu(hidden(x))) + residual(x)`.
    pub fn residual_block(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let h = self.linear_bias(x, &format!("{name}.hidden_layer"));
        let h = self.g().relu(h);
        let y = self.linear_bias(h, &format!("{name}.output_layer"));
        let r = self.linear_bias(x, &format!("{name}.residual_layer"));
        self.g().add(y, r)
    }

    /// `x + wo(relu(wi(norm(x))))`.
    pub fn feed_forward(&mut self, x: HirNodeId, norm: &str, mlp: &str) -> HirNodeId {
        let h = self.norm(x, norm);
        let h = self.linear(h, &format!("{mlp}.wi"));
        let h = self.g().relu(h);
        let h = self.linear(h, &format!("{mlp}.wo"));
        self.g().add(x, h)
    }

    /// Attention without the `1/sqrt(d)` score scale, up to and including the output
    /// projection. `q` is `[batch, queries, d_model]`, `kv` `[batch, keys, d_model]`;
    /// `rope` holds the `[positions, d_kv / 2]` cos and sin tables.
    pub fn attention(
        &mut self,
        q: HirNodeId,
        kv: HirNodeId,
        name: &str,
        mask: Mask,
        rope: Option<(HirNodeId, HirNodeId)>,
    ) -> HirNodeId {
        let (heads, head_dim) = (self.core.num_heads, self.core.d_kv);
        let mut q = self.linear(q, &format!("{name}.q"));
        let mut k = self.linear(kv, &format!("{name}.k"));
        let v = self.linear(kv, &format!("{name}.v"));
        if let Some((cos, sin)) = rope {
            q = self.g().rope(q, cos, sin, head_dim);
            k = self.g().rope(k, cos, sin, head_dim);
        }
        let (mask_kind, mask) = match mask {
            Mask::Keys(m) => (MaskKind::Custom, m),
            Mask::Bias(m) => (MaskKind::Bias, m),
        };
        let mut g = self.g();
        let shape = g.shape(q).clone();
        let y = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim,
                v_head_dim: None,
                mask_kind,
                score_scale: Some(1.0),
                attn_logit_softcap: None,
            },
            vec![q, k, v, mask],
            shape,
        );
        self.linear(y, &format!("{name}.o"))
    }

    /// Attention over a single key: its softmax is 1 whatever the scores, which leaves
    /// `o(v(x))`.
    pub fn attention_to_self(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let v = self.linear(x, &format!("{name}.v"));
        self.linear(v, &format!("{name}.o"))
    }

    pub fn compile(mut self, output: HirNodeId, device: Device) -> Result<CompiledGraph> {
        self.hir.set_outputs(vec![output]);
        let profile = CompileProfile::encoder();
        compile_built(
            built_from_hir_with_profile(self.hir, self.params, profile)?,
            device,
        )
    }
}

/// Compiled graphs of one model by shape, least recently used first.
pub(crate) struct Graphs<K> {
    pub device: Device,
    graphs: Vec<(K, CompiledGraph)>,
}

impl<K: PartialEq + Copy> Graphs<K> {
    pub fn new(device: Device) -> Result<Self> {
        validate_standard_device("chronos", device)?;
        Ok(Self {
            device,
            graphs: vec![],
        })
    }

    /// Run the graph for `key`, compiled with `build` on first use.
    pub fn run(
        &mut self,
        key: K,
        inputs: &[(&str, &[f32])],
        build: impl FnOnce(Device) -> Result<CompiledGraph>,
    ) -> Result<Vec<f32>> {
        let entry = match self.graphs.iter().position(|(k, _)| *k == key) {
            Some(i) => self.graphs.remove(i),
            None => {
                self.graphs
                    .drain(..self.graphs.len().saturating_sub(MAX_GRAPHS - 1));
                (key, build(self.device)?)
            }
        };
        self.graphs.push(entry);
        let (_, graph) = self.graphs.last_mut().context("no graph")?;
        let out = graph.run(inputs).into_iter().next();
        let out = out.context("the graph returned nothing")?;
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "the network returned a non-finite value"
        );
        Ok(out)
    }
}
