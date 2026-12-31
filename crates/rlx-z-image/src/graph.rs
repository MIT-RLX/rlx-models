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

//! Graph building blocks shared by the text encoder and the transformer.

use anyhow::{Result, bail};
use rlx_core::flow_bridge::{compile_options_for_packed_gguf_prefill, packed_gguf_compile_guard};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, RopeStyle};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::checkpoint::{Checkpoint, hadamard};

const F32: DType = DType::F32;

enum Param {
    Values(Vec<f32>),
    /// A `[rows, cols]` matrix still on disk.
    Matrix {
        name: String,
        rows: usize,
        cols: usize,
        packed: bool,
    },
}

/// Which positions a query sees.
pub enum Mask {
    All,
    Causal,
    /// `[1, S]`, 1 for the keys that are seen.
    Keys(NodeId),
}

/// Queries, keys, values and their rotary tables.
pub struct Heads {
    pub count: usize,
    pub dim: usize,
    pub cos: NodeId,
    pub sin: NodeId,
    pub style: RopeStyle,
}

/// A graph under construction and its parameters. Matrices are read when the graph has been
/// compiled, one at a time, so the weights are in memory once.
pub struct Builder<'a> {
    pub g: Graph,
    ck: &'a Checkpoint,
    params: Vec<Param>,
}

impl<'a> Builder<'a> {
    pub fn new(name: &str, ck: &'a Checkpoint) -> Self {
        Self {
            g: Graph::new(name),
            ck,
            params: Vec::new(),
        }
    }

    fn add_param(&mut self, param: Param, shape: Shape) -> NodeId {
        let id = self.g.param(format!("p{}", self.params.len()), shape);
        self.params.push(param);
        id
    }

    pub fn values(&mut self, data: Vec<f32>, shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        self.add_param(Param::Values(data), Shape::new(shape, F32))
    }

    /// A tensor of the checkpoint in f32.
    pub fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<NodeId> {
        let data = self.ck.floats(name, shape)?;
        Ok(self.values(data, shape))
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.g.input(name.to_string(), Shape::new(shape, F32))
    }

    pub fn dims(&self, x: NodeId) -> Vec<usize> {
        let shape = self.g.shape(x);
        shape.dims().iter().map(|d| d.unwrap_static()).collect()
    }

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let shape = shape.iter().map(|&d| d as i64).collect();
        self.g.reshape_(x, shape)
    }

    pub fn expand(&mut self, x: NodeId, target: &[usize]) -> NodeId {
        let target_shape = target.iter().map(|&d| d as i64).collect();
        let op = Op::Expand { target_shape };
        self.g.add_node(op, vec![x], Shape::new(target, F32))
    }

    pub fn scalar(&mut self, v: f32) -> NodeId {
        self.values(vec![v], &[1])
    }

    /// A copy, so that a graph output is not a view of another tensor.
    pub fn own(&mut self, x: NodeId) -> NodeId {
        let one = self.scalar(1.0);
        self.g.mul(x, one)
    }

    /// The linear layer `{layer}.weight` with `rows` outputs, and `{layer}.bias` if it has one.
    pub fn linear(&mut self, x: NodeId, layer: &str, rows: usize, bias: bool) -> Result<NodeId> {
        let name = format!("{layer}.weight");
        let mut out = self.dims(x);
        let cols = out.pop().unwrap_or(0);
        out.push(rows);
        let layout = self.ck.layout(&name, rows, cols)?;
        let x = match layout.rotate {
            Some(size) => self.rotate(x, size),
            None => x,
        };
        let param = Param::Matrix {
            name,
            rows,
            cols,
            packed: layout.packed.is_some(),
        };
        let mut y = match layout.packed {
            Some((scheme, bytes)) => {
                let w = self.add_param(param, Shape::new(&[bytes], DType::U8));
                self.g
                    .dequant_matmul_packed(x, w, scheme, Shape::new(&out, F32))
            }
            None => {
                let w = self.add_param(param, Shape::new(&[cols, rows], F32));
                self.g.mm(x, w)
            }
        };
        if let Some(s) = layout.scale {
            let n = s.len();
            let s = self.values(s, &[n]);
            y = self.g.mul(y, s);
        }
        if bias {
            let b = self.tensor(&format!("{layer}.bias"), &[rows])?;
            y = self.g.add(y, b);
        }
        Ok(y)
    }

    /// Multiply every run of `size` values of the last axis by the Hadamard matrix.
    fn rotate(&mut self, x: NodeId, size: usize) -> NodeId {
        let dims = self.dims(x);
        let runs = dims.iter().product::<usize>() / size;
        let h = self.values(hadamard(size), &[size, size]);
        let x = self.reshape(x, &[runs, size]);
        let x = self.g.mm(x, h);
        self.reshape(x, &dims)
    }

    /// RMSNorm over the last axis with the scale `name`.
    pub fn rms_norm(&mut self, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let d = *self.dims(x).last().unwrap_or(&1);
        let w = self.tensor(name, &[d])?;
        let zero = self.values(vec![0.0; d], &[d]);
        Ok(self.g.rms_norm(x, w, zero, eps))
    }

    /// Queries or keys `[1, T, n · dim]` with the norm `scale` and rotary positions.
    pub fn positioned(
        &mut self,
        x: NodeId,
        scale: &str,
        eps: f32,
        heads: &Heads,
    ) -> Result<NodeId> {
        let d = heads.dim;
        let flat = self.dims(x);
        let x = self.reshape(x, &[flat[0], flat[1], flat[2] / d, d]);
        let x = self.rms_norm(x, scale, eps)?;
        // Rank 3: of rank 4 the ops cannot tell [1, T, H, D] from [1, H, T, D] when T is H.
        let x = self.reshape(x, &flat);
        Ok(self.g.rope_styled(x, heads.cos, heads.sin, d, heads.style))
    }

    /// Attention over `[1, T, heads · dim]` queries and `[1, T, kv · dim]` keys and values, with
    /// a norm (`[q, k]` scales) and rotary positions on queries and keys.
    pub fn attention(
        &mut self,
        [q, k, v]: [NodeId; 3],
        norms: [&str; 2],
        eps: f32,
        heads: &Heads,
        mask: &Mask,
    ) -> Result<NodeId> {
        let (n, d) = (heads.count, heads.dim);
        let q = self.positioned(q, norms[0], eps, heads)?;
        let k = self.positioned(k, norms[1], eps, heads)?;
        let k = self.repeat(k, n, d);
        let v = self.repeat(v, n, d);
        let out = Shape::new(&self.dims(q), F32);
        Ok(match mask {
            Mask::All => self.g.attention_kind(q, k, v, n, d, MaskKind::None, out),
            Mask::Causal => self.g.attention_kind(q, k, v, n, d, MaskKind::Causal, out),
            Mask::Keys(m) => self.g.attention(q, k, v, *m, n, d, out),
        })
    }

    /// Repeat each key or value head until there are `heads`.
    fn repeat(&mut self, x: NodeId, heads: usize, dim: usize) -> NodeId {
        let d = self.dims(x);
        let kv = d[2] / dim;
        if kv == heads {
            return x;
        }
        let x = self.reshape(x, &[d[0], d[1], kv, 1, dim]);
        let x = self.expand(x, &[d[0], d[1], kv, heads / kv, dim]);
        self.reshape(x, &[d[0], d[1], heads * dim])
    }

    /// Compile for `device` and load the parameters.
    pub fn compile(mut self, device: Device, outputs: Vec<NodeId>) -> Result<CompiledGraph> {
        if !rlx_runtime::is_available(device) {
            bail!("device {device:?} is not available in this build");
        }
        self.g.set_outputs(outputs);
        let options = compile_options_for_packed_gguf_prefill(device);
        let graph = self.g;
        let mut compiled = packed_gguf_compile_guard(device, || {
            Session::new(device).compile_with(graph, &options)
        });
        for (i, param) in self.params.into_iter().enumerate() {
            let id = format!("p{i}");
            match param {
                Param::Values(v) => compiled.set_param(&id, &v),
                Param::Matrix {
                    name,
                    rows,
                    cols,
                    packed: true,
                } => {
                    let bytes = self.ck.packed(&name, rows, cols)?;
                    compiled.set_param_typed(&id, &bytes, DType::U8);
                }
                Param::Matrix {
                    name, rows, cols, ..
                } => {
                    let w = self.ck.dense(&name, rows, cols)?;
                    compiled.set_param(&id, &transpose(&w, rows, cols));
                }
            }
        }
        compiled.finalize_params();
        Ok(compiled)
    }
}

/// `[rows, cols]` to `[cols, rows]`, in tiles that stay in cache.
fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut out = vec![0f32; rows * cols];
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..(r0 + TILE).min(rows) {
                for c in c0..(c0 + TILE).min(cols) {
                    out[c * rows + r] = data[r * cols + c];
                }
            }
        }
    }
    out
}

/// The first output of a run.
pub fn run(graph: &mut CompiledGraph, inputs: &[(&str, &[f32])], len: usize) -> Result<Vec<f32>> {
    match graph.run(inputs).into_iter().next() {
        Some(out) if out.len() == len => Ok(out),
        Some(out) => bail!("the graph returned {} values, expected {len}", out.len()),
        None => bail!("the graph returned nothing"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::SafeTensors;
    use safetensors::tensor::{Dtype, TensorView};
    use std::collections::HashMap;

    /// One layer in each of ComfyUI's formats, against what comfy-kitchen makes of it.
    #[test]
    fn comfyui_formats() {
        let bytes = include_bytes!("../tests/fixtures/quant.safetensors");
        let fixture = SafeTensors::deserialize(bytes).unwrap();
        let (_, meta) = SafeTensors::read_metadata(bytes).unwrap();
        let layers = &meta.metadata().as_ref().unwrap()["layers"];
        let layers: HashMap<String, serde_json::Value> = serde_json::from_str(layers).unwrap();
        let stated = layers.iter().filter(|(_, f)| !f.is_null());
        let floats = |name: &str| -> Vec<f32> {
            let t = fixture.tensor(name).unwrap();
            let (words, _) = t.data().as_chunks::<4>();
            words.iter().map(|&b| f32::from_le_bytes(b)).collect()
        };
        let x = floats("x");
        let dir = std::env::temp_dir().join(format!("rlx-z-image-quant-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // The formats are stated in the header, or in a tensor next to each layer.
        let header = serde_json::json!({"layers": stated.clone().collect::<HashMap<_, _>>()});
        let header = ("_quantization_metadata".to_string(), header.to_string());
        let notes: Vec<_> = stated
            .map(|(l, f)| (format!("{l}.comfy_quant"), f.to_string()))
            .collect();
        for in_header in [true, false] {
            let mut tensors = fixture.tensors();
            if !in_header {
                tensors.extend(notes.iter().map(|(name, text)| {
                    let v = TensorView::new(Dtype::U8, vec![text.len()], text.as_bytes());
                    (name.clone(), v.unwrap())
                }));
            }
            let file = dir.join(format!("{in_header}.safetensors"));
            let header = in_header.then(|| HashMap::from([header.clone()]));
            safetensors::serialize_to_file(tensors, header, &file).unwrap();
            let ck = Checkpoint::open(&file, &[], str::to_string).unwrap();
            for name in layers.keys() {
                let mut b = Builder::new("layer", &ck);
                let input = b.input("x", &[1, 3, 256]);
                let y = b.linear(input, name, 160, false).unwrap();
                let y = b.own(y);
                let mut graph = b.compile(Device::Cpu, vec![y]).unwrap();
                let got = run(&mut graph, &[("x", &x)], 3 * 160).unwrap();
                let weight = format!("{name}.weight");
                let w = ck.dense(&weight, 160, 256).unwrap();
                let some = ck.rows(&weight, 160, 256, &[159, 0, 130]).unwrap();
                let same = [159, 0, 130].map(|r| &w[r * 256..][..256]).concat();
                assert_eq!(some, same, "{name}");
                let dense = x.chunks(256).flat_map(|x| {
                    let dot = |w: &[f32]| x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                    w.chunks(256).map(dot).collect::<Vec<_>>()
                });
                let want = floats(&format!("y.{name}"));
                let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (values, how) in [(got, "packed"), (dense.collect(), "dense")] {
                    for (a, b) in values.iter().zip(&want) {
                        assert!((a - b).abs() <= 1e-5 * max, "{name}, {how}: {a} {b}");
                    }
                }
            }
        }

        // A format this crate does not know is an error that names it.
        let v = TensorView::new(Dtype::U8, vec![24], br#"{"format": "mxfp8_e4m3"}"#).unwrap();
        let file = dir.join("other.safetensors");
        safetensors::serialize_to_file([("a.comfy_quant", v)], None, &file).unwrap();
        let e = Checkpoint::open(&file, &[], str::to_string).err().unwrap();
        assert!(format!("{e:#}").contains("mxfp8_e4m3"), "{e:#}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
