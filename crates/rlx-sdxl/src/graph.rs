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

//! Building blocks shared by the networks.

use anyhow::{Result, bail, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, PadMode};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::weights::{Data, Weights};

const F32: DType = DType::F32;

enum Param {
    Values(Vec<f32>),
    /// A tensor in f32.
    Floats {
        name: String,
        shape: Vec<usize>,
    },
    /// A matrix or convolution in the type it is held in; a matrix is turned to
    /// `[inputs, outputs]`.
    Weight {
        name: String,
        shape: Vec<usize>,
        turn: bool,
    },
}

/// A graph under construction. Weights are read when it has been compiled, one at a time.
pub struct Builder<'a> {
    pub g: Graph,
    weights: &'a Weights,
    params: Vec<Param>,
    device: Device,
}

impl<'a> Builder<'a> {
    pub fn new(name: &str, weights: &'a Weights, device: Device) -> Self {
        Self {
            g: Graph::new(name),
            weights,
            params: Vec::new(),
            device,
        }
    }

    fn param(&mut self, param: Param, shape: Shape) -> NodeId {
        let id = self.g.param(format!("p{}", self.params.len()), shape);
        self.params.push(param);
        id
    }

    pub fn values(&mut self, data: Vec<f32>, shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        self.param(Param::Values(data), Shape::new(shape, F32))
    }

    pub fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<NodeId> {
        self.weights.check(name, shape)?;
        let param = Param::Floats {
            name: name.to_string(),
            shape: shape.to_vec(),
        };
        Ok(self.param(param, Shape::new(shape, F32)))
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.g.input(name.to_string(), Shape::new(shape, F32))
    }

    pub fn dims(&self, x: NodeId) -> Vec<usize> {
        let dims = self.g.shape(x).dims();
        dims.iter().map(|d| d.unwrap_static()).collect()
    }

    /// The sizes of an image `[1, C, H, W]`.
    pub fn chw(&self, x: NodeId) -> [usize; 3] {
        let d = self.dims(x);
        [d[1], d[2], d[3]]
    }

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let shape = shape.iter().map(|&d| d as i64).collect();
        self.g.reshape_(x, shape)
    }

    /// A copy, so that a graph output is not a view of another tensor.
    pub fn own(&mut self, x: NodeId) -> NodeId {
        let one = self.values(vec![1.0], &[1]);
        self.g.mul(x, one)
    }

    /// The linear layer `name`.
    pub fn linear(&mut self, x: NodeId, name: &str, outputs: usize, bias: bool) -> Result<NodeId> {
        let inputs = self.dims(x).last().copied().unwrap_or(0);
        let weight = format!("{name}.weight");
        let shape = vec![outputs, inputs];
        self.weights.check(&weight, &shape)?;
        let held = self.weights.held(&weight)?;
        let param = Param::Weight {
            name: weight,
            shape,
            turn: true,
        };
        let w = self.param(param, Shape::new(&[inputs, outputs], held));
        let y = self.g.mm(x, w);
        if !bias {
            return Ok(y);
        }
        let b = self.tensor(&format!("{name}.bias"), &[outputs])?;
        Ok(self.g.add(y, b))
    }

    /// The convolution `name` with a square kernel.
    pub fn conv(
        &mut self,
        x: NodeId,
        name: &str,
        outputs: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Result<NodeId> {
        let inputs = self.chw(x)[0];
        let weight = format!("{name}.weight");
        let shape = vec![outputs, inputs, kernel, kernel];
        self.weights.check(&weight, &shape)?;
        // Convolutions take f32. The cast makes one weight that large at a time.
        let held = self.weights.held(&weight)?;
        let node_shape = Shape::new(&shape, held);
        let param = Param::Weight {
            name: weight,
            shape,
            turn: false,
        };
        let mut w = self.param(param, node_shape);
        if held != F32 {
            w = self.g.cast(w, F32);
        }
        let y = self
            .g
            .conv2d(x, w, [kernel; 2], [stride; 2], [padding; 2], [1, 1], 1);
        let b = self.tensor(&format!("{name}.bias"), &[outputs])?;
        let b = self.reshape(b, &[1, outputs, 1, 1]);
        Ok(self.g.add(y, b))
    }

    pub fn group_norm(&mut self, x: NodeId, name: &str, groups: usize, eps: f32) -> Result<NodeId> {
        let c = self.chw(x)[0];
        let w = self.tensor(&format!("{name}.weight"), &[c])?;
        let b = self.tensor(&format!("{name}.bias"), &[c])?;
        Ok(self.g.group_norm(x, w, b, groups, eps))
    }

    pub fn layer_norm(&mut self, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let d = self.dims(x).last().copied().unwrap_or(0);
        let w = self.tensor(&format!("{name}.weight"), &[d])?;
        let b = self.tensor(&format!("{name}.bias"), &[d])?;
        Ok(self.g.ln(x, w, b, eps))
    }

    /// Attention of `[1, T, D]` queries over `[1, S, D]` keys and values.
    pub fn attention(&mut self, [q, k, v]: [NodeId; 3], heads: usize, mask: MaskKind) -> NodeId {
        let out = Shape::new(&self.dims(q), F32);
        let dim = self.dims(q)[2] / heads;
        self.g.attention_kind(q, k, v, heads, dim, mask, out)
    }

    /// An image `[1, C, H, W]` as `[1, H · W, C]`.
    pub fn tokens(&mut self, x: NodeId) -> NodeId {
        let [c, h, w] = self.chw(x);
        let x = self.reshape(x, &[1, c, h * w]);
        self.g.transpose_(x, vec![0, 2, 1])
    }

    /// The reverse of [`Self::tokens`].
    pub fn image(&mut self, x: NodeId, [c, h, w]: [usize; 3]) -> NodeId {
        let x = self.g.transpose_(x, vec![0, 2, 1]);
        self.reshape(x, &[1, c, h, w])
    }

    /// Twice the size, of which `[h, w]` is kept.
    pub fn double(&mut self, x: NodeId, [h, w]: [usize; 2]) -> NodeId {
        let [c, h0, w0] = self.chw(x);
        let wide = Shape::new(&[1, c, 2 * h0, 2 * w0], F32);
        let mut x = self.g.add_node(Op::ResizeNearest2x, vec![x], wide);
        if h < 2 * h0 {
            x = self.g.narrow_(x, 2, 0, h);
        }
        if w < 2 * w0 {
            x = self.g.narrow_(x, 3, 0, w);
        }
        x
    }

    /// One row and one column of zeros, below and to the right.
    pub fn pad_end(&mut self, x: NodeId) -> NodeId {
        let pads = vec![[0, 0], [0, 0], [0, 1], [0, 1]];
        self.g.pad_(x, pads, PadMode::Constant(0.0))
    }

    /// The modules with a weight and their outputs.
    pub fn modules(&self) -> Vec<(String, usize)> {
        let one = |p: &Param| match p {
            Param::Weight { name, shape, .. } => {
                Some((name.strip_suffix(".weight")?.to_string(), shape[0]))
            }
            _ => None,
        };
        self.params.iter().filter_map(one).collect()
    }

    /// Compile and load the weights.
    pub fn compile(mut self, outputs: Vec<NodeId>) -> Result<Network> {
        ensure!(
            rlx_runtime::is_available(self.device),
            "device {:?} is not available in this build",
            self.device
        );
        let sizes = outputs.iter().map(|&o| self.dims(o).iter().product());
        let sizes = sizes.collect();
        self.g.set_outputs(outputs);
        let mut graph = Session::new(self.device).compile(self.g);
        for (i, param) in self.params.into_iter().enumerate() {
            let id = format!("p{i}");
            let data = match param {
                Param::Values(v) => Data::F32(v),
                Param::Floats { name, shape } => Data::F32(self.weights.floats(&name, &shape)?),
                Param::Weight { name, shape, turn } => self.weights.weight(&name, &shape, turn)?,
            };
            match data {
                Data::F32(v) => graph.set_param(&id, &v),
                Data::Half(dtype, bytes) => graph.set_param_typed(&id, &bytes, dtype),
            }
        }
        graph.finalize_params();
        Ok(Network { graph, sizes })
    }
}

/// A compiled graph with its weights.
pub struct Network {
    graph: CompiledGraph,
    sizes: Vec<usize>,
}

impl Network {
    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let out = self.graph.run(inputs);
        let got: Vec<usize> = out.iter().map(Vec::len).collect();
        if got != self.sizes {
            bail!(
                "the graph returned {got:?} values, expected {:?}",
                self.sizes
            );
        }
        Ok(out)
    }
}
