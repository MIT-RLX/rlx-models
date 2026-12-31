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

//! Building and running rlx graphs. Shapes are fixed; all tensors are f32, time first.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, anyhow, ensure};
use rlx_ir::hir::{HirGraphExt, HirModule, HirMut, HirNodeId as Id};
use rlx_ir::op::{Activation, BinaryOp, Op};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::weights::Tensors;

/// Values in a GGUF Q8_0 block.
const BLOCK: usize = 32;

/// Values of a parameter.
#[derive(Clone)]
pub(crate) enum Values {
    F32(Arc<Vec<f32>>),
    Q8(Arc<Vec<u8>>),
    /// Dropped: graphs of the same model share them (see [`Target`]).
    Bound,
}

impl Values {
    fn new(v: Vec<f32>) -> Values {
        Values::F32(Arc::new(v))
    }
}

/// A named parameter of fixed shape.
#[derive(Clone)]
pub(crate) struct Table {
    pub name: String,
    pub dims: Vec<usize>,
    pub v: Values,
}

impl Table {
    pub fn new(name: impl Into<String>, dims: &[usize], v: Vec<f32>) -> Table {
        assert_eq!(dims.iter().product::<usize>(), v.len());
        Table {
            name: name.into(),
            dims: dims.to_vec(),
            v: Values::new(v),
        }
    }

    pub fn load(t: &mut Tensors, name: &str, dims: &[usize]) -> Result<Table> {
        Ok(Table::new(name, dims, t.take(name, dims)?))
    }

    fn release(&mut self, held: &Held) {
        if match held {
            Held::These(names) => names.contains(&self.name),
            Held::All => true,
        } {
            self.v = Values::Bound;
        }
    }
}

/// A linear layer from `k` values to `n`.
pub(crate) struct Lin {
    pub n: usize,
    pub k: usize,
    w: Table,
    b: Option<Table>,
    q8: bool,
}

impl Lin {
    /// Layer `name`: `name_weight` (n × k, a trailing 1 allowed) and `name_bias`.
    pub fn load(t: &mut Tensors, name: &str, n: usize, k: usize) -> Result<Lin> {
        let v = t.take_len(&format!("{name}_weight"), &[n, k])?;
        let b = t.take(&format!("{name}_bias"), &[n])?;
        Ok(Lin::new(t.pack, name, n, k, &v, Some(b)))
    }

    /// From `n` rows of `k` values; with `pack` they are rounded to int8, 32 to a scale.
    pub fn new(pack: bool, name: &str, n: usize, k: usize, v: &[f32], b: Option<Vec<f32>>) -> Lin {
        assert_eq!(v.len(), n * k);
        let q8 = pack && k % BLOCK == 0;
        let w = if q8 {
            Table {
                name: format!("{name}.q8"),
                dims: vec![n * k / BLOCK * (BLOCK + 2)],
                v: Values::Q8(Arc::new(to_q8(v))),
            }
        } else {
            let mut w = vec![0.0; n * k];
            for (i, row) in v.chunks_exact(k).enumerate() {
                for (j, x) in row.iter().enumerate() {
                    w[j * n + i] = *x;
                }
            }
            Table::new(format!("{name}.w"), &[k, n], w)
        };
        Lin {
            n,
            k,
            w,
            b: b.map(|b| Table::new(format!("{name}.b"), &[1, n], b)),
            q8,
        }
    }

    fn release(&mut self, held: &Held) {
        self.w.release(held);
        if let Some(b) = &mut self.b {
            b.release(held);
        }
    }
}

/// Rows whose length is a multiple of 32 as GGUF Q8_0: per 32 values an f16 scale and int8 codes.
fn to_q8(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() / BLOCK * (BLOCK + 2));
    for b in v.as_chunks::<BLOCK>().0 {
        let max = b.iter().fold(0f32, |m, x| m.max(x.abs()));
        let bits = f32_to_f16(max / 127.0);
        let s = f16_to_f32(bits);
        out.extend(bits.to_le_bytes());
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        // rounds as `round` does, which many targets have no instruction for
        out.extend(b.map(|x| (x * inv + 0.5f32.copysign(x)) as i8 as u8));
    }
    out
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The nearest f16 of a value in `0..65504`.
fn f32_to_f16(x: f32) -> u16 {
    if x < 2f32.powi(-14) {
        return (x * 2f32.powi(24)).round_ties_even() as u16;
    }
    let bits = x.min(65504.0).to_bits();
    let (h, rest) = ((bits >> 13) - (112 << 10), bits & 0x1fff);
    (h + u32::from(rest > 0x1000 || (rest == 0x1000 && h & 1 == 1))) as u16
}

/// Where graphs go: the device, and the name under which their equal parameters are one.
pub(crate) struct Target {
    pub device: Device,
    scope: String,
}

impl Target {
    pub fn new(device: Device) -> Target {
        static MODELS: AtomicUsize = AtomicUsize::new(0);
        let scope = format!("kirinki-{}", MODELS.fetch_add(1, Ordering::Relaxed));
        Target { device, scope }
    }
}

/// A compiled graph.
pub(crate) struct Net {
    graph: CompiledGraph,
    inputs: Vec<(String, usize)>,
    /// Parameters that an earlier graph had bound already.
    pub shared: Held,
}

/// Parameters whose values are no longer needed.
pub(crate) enum Held {
    These(BTreeSet<String>),
    All,
}

impl Net {
    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Result<Vec<Vec<f32>>> {
        for (name, len) in &self.inputs {
            let got = inputs.iter().find(|i| i.0 == name).map(|i| i.1.len());
            ensure!(got == Some(*len), "input {name}: {got:?} values, not {len}");
        }
        Ok(self.graph.run(inputs))
    }
}

pub(crate) struct Build {
    hir: HirModule,
    inputs: Vec<(String, usize)>,
    params: BTreeMap<String, (Id, Values)>,
}

impl Build {
    pub fn new(name: &str) -> Build {
        Build {
            hir: HirModule::new(name),
            inputs: vec![],
            params: BTreeMap::new(),
        }
    }

    pub fn finish(mut self, outputs: Vec<Id>, to: &Target) -> Result<Net> {
        self.hir.set_outputs(outputs);
        let mut graph = rlx_runtime::with_param_sharing_scope(&to.scope, || {
            Session::new(to.device).compile_hir(self.hir)
        })
        .map_err(|e| anyhow!("compile: {e}"))?;
        let mut shared = BTreeSet::new();
        for (name, (_, v)) in self.params {
            let name = &name;
            if graph.param_already_set(name) {
                shared.insert(name.clone());
                continue;
            }
            match v {
                Values::F32(v) => graph.set_param(name, &v),
                Values::Q8(v) => graph.set_param_typed(name, &v, DType::U8),
                Values::Bound => return Err(anyhow!("parameter {name} is no longer there")),
            }
        }
        graph.finalize_params();
        Ok(Net {
            graph,
            inputs: self.inputs,
            shared: Held::These(shared),
        })
    }

    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn dims(&mut self, x: Id) -> Vec<usize> {
        let g = self.g();
        let s = g.shape(x);
        (0..s.rank()).map(|i| s.dim(i).unwrap_static()).collect()
    }

    pub fn input(&mut self, name: &str, dims: &[usize]) -> Id {
        self.inputs.push((name.into(), dims.iter().product()));
        self.hir.input(name, Shape::new(dims, DType::F32))
    }

    pub fn table(&mut self, t: &Table) -> Id {
        if let Some((id, _)) = self.params.get(&t.name) {
            return *id;
        }
        let ty = if t.name.ends_with(".q8") {
            DType::U8
        } else {
            DType::F32
        };
        let id = self.hir.param(&t.name, Shape::new(&t.dims, ty));
        self.params.insert(t.name.clone(), (id, t.v.clone()));
        id
    }

    fn scalar(&mut self, op: BinaryOp, x: Id, v: f32) -> Id {
        let data = v.to_le_bytes().to_vec();
        let c = Shape::new(&[1], DType::F32);
        let c = self.g().add_node(Op::Constant { data }, vec![], c);
        let s = self.g().shape(x).clone();
        self.g().add_node(Op::Binary(op), vec![x, c], s)
    }
    pub fn times(&mut self, x: Id, v: f32) -> Id {
        self.scalar(BinaryOp::Mul, x, v)
    }
    pub fn sigmoid(&mut self, x: Id) -> Id {
        let s = self.g().shape(x).clone();
        self.g().activation(Activation::Sigmoid, x, s)
    }
    pub fn shape(&mut self, x: Id, dims: &[usize]) -> Id {
        let d = dims.iter().map(|&d| d as i64).collect();
        self.g().reshape_(x, d)
    }
    pub fn swap(&mut self, x: Id, perm: &[usize]) -> Id {
        self.g().transpose_(x, perm.to_vec())
    }
    pub fn part(&mut self, x: Id, axis: usize, at: usize, len: usize) -> Id {
        self.g().narrow_(x, axis, at, len)
    }

    /// Rows of `k` values through a linear layer.
    pub fn lin(&mut self, x: Id, l: &Lin) -> Id {
        let w = self.table(&l.w);
        let y = if l.q8 {
            let rows = self.dims(x)[0];
            let s = Shape::new(&[rows, l.n], DType::F32);
            let scheme = QuantScheme::GgufQ8_0;
            self.g()
                .add_node(Op::DequantMatMul { scheme }, vec![x, w], s)
        } else {
            self.g().mm(x, w)
        };
        match &l.b {
            Some(b) => {
                let b = self.table(b);
                self.g().add(y, b)
            }
            None => y,
        }
    }

    /// Layer norm of each row.
    pub fn norm(&mut self, x: Id, [w, b]: &[Table; 2], eps: f32) -> Id {
        let (w, b) = (self.table(w), self.table(b));
        self.g().ln(x, w, b, eps)
    }

    /// An image convolution; the kernel is `[out, in / groups, height, width]`, square strides.
    pub fn conv(&mut self, x: Id, [w, b]: &[Table; 2], stride: usize, pad: [usize; 2]) -> Id {
        let d = self.dims(x);
        let [cout, cin, kh, kw] = w.dims[..] else {
            unreachable!("a kernel has four axes")
        };
        let out = |i: usize, k: usize| (d[2 + i] + 2 * pad[i] - k) / stride + 1;
        let s = Shape::new(&[d[0], cout, out(0, kh), out(1, kw)], DType::F32);
        let (w, b) = (self.table(w), self.table(b));
        let groups = d[1] / cin;
        let y = self
            .g()
            .conv2d(x, w, [kh, kw], [stride, stride], pad, groups, s);
        self.g().add(y, b)
    }

    /// rows × (heads · d) to heads × rows × d.
    pub fn heads(&mut self, x: Id, h: usize) -> Id {
        let [t, d] = self.dims(x)[..] else {
            unreachable!("two axes")
        };
        let x = self.shape(x, &[t, h, d / h]);
        self.swap(x, &[1, 0, 2])
    }

    /// Softmax of the scores (heads × t × keys) times values (heads × keys × d), as rows.
    pub fn attend(&mut self, scores: Id, v: Id) -> Id {
        let w = self.g().sm(scores, -1);
        let o = self.g().mm(w, v);
        let [h, t, d] = self.dims(o)[..] else {
            unreachable!("three axes")
        };
        let o = self.swap(o, &[1, 0, 2]);
        self.shape(o, &[t, h * d])
    }
}

/// Layer norm's weight and bias.
pub(crate) fn norm(t: &mut Tensors, name: &str, d: usize) -> Result<[Table; 2]> {
    Ok([
        Table::load(t, &format!("{name}_weight"), &[d])?,
        Table::load(t, &format!("{name}_bias"), &[d])?,
    ])
}

/// Drops the values in `held`.
pub(crate) fn release<'a>(
    held: &Held,
    lins: impl IntoIterator<Item = &'a mut Lin>,
    tables: impl IntoIterator<Item = &'a mut Table>,
) {
    lins.into_iter().for_each(|l| l.release(held));
    tables.into_iter().for_each(|t| t.release(held));
}
