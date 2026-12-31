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

//! The networks as rlx graphs: the looped encoder, the transducer's prediction and joint
//! networks, and one step of the language model.
//!
//! Graphs have fixed shapes. The encoder is compiled for a number of 80 ms frames and runs
//! shorter audio too: masks take the frames past the end out of attention and convolutions.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_ir::hir::{HirGraphExt, HirModule, HirMut, HirNodeId as Id};
use rlx_ir::op::{Activation, BinaryOp, Op};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::config::Config;
use crate::container::{Codes, Weights};
use crate::ints;

/// Score of an attention key that is not there.
pub(crate) const GONE: f32 = -1e9;

type Floats = Arc<Vec<f32>>;

#[derive(Clone)]
enum Param {
    F32(Floats),
    U8(Arc<Vec<u8>>),
}

/// A compiled graph.
pub(crate) struct Net(CompiledGraph);

impl Net {
    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.0.run(inputs)
    }
}

/// Where graphs go: the device, and the name their weights are shared under.
#[derive(Clone)]
pub(crate) struct Target {
    pub device: Device,
    pub scope: String,
}

// -------------------------------------------------------------------------------- weights

/// A linear layer: `n` outputs of `k` inputs.
pub(crate) struct Lin {
    name: String,
    pub n: usize,
    pub k: usize,
    w: Weight,
    b: Option<Floats>,
    /// Multiplies the output.
    by: f32,
}

enum Weight {
    /// k × n.
    F32(Floats),
    /// Rows of GGUF blocks, `pad` inputs wide.
    Blocks {
        scheme: QuantScheme,
        pad: usize,
        bytes: Arc<Vec<u8>>,
    },
    /// For this crate's own product of integers.
    Ints {
        bytes: Arc<Vec<u8>>,
        scales: Floats,
        attrs: Vec<u8>,
    },
}

/// Packs codes into GGUF blocks that hold them and their scales exactly: 2 bits for ternary
/// weights (blocks of 64), 4 bits for the others (blocks of 32). None where a block would need
/// more than one scale.
fn pack(c: &Codes, n: usize, k: usize) -> Option<Weight> {
    let (scheme, block) = match c.max {
        1 => (QuantScheme::GgufQ2_0G64, 64),
        _ => (QuantScheme::GgufQ4_0, 32),
    };
    if c.group > 0 && !(k.is_multiple_of(block) && c.group.is_multiple_of(block)) {
        return None;
    }
    let pad = k.next_multiple_of(block);
    let mut bytes = Vec::with_capacity(n * pad / block * (2 + block / 2));
    for (r, row) in c.q.chunks(k).enumerate() {
        for (b, q) in row.chunks(block).enumerate() {
            let scale = match c.group {
                0 => c.scales[r],
                g => c.scales[(r * k + b * block) / g],
            };
            bytes.extend(scale.to_le_bytes());
            let q = |i: usize| q.get(i).copied().unwrap_or(0);
            if c.max == 1 {
                bytes.extend(
                    (0..16)
                        .map(|i| (0..4).fold(0, |v, j| v | ((q(4 * i + j) + 1) as u8) << (2 * j))),
                );
            } else {
                bytes.extend((0..16).map(|i| (q(i) + 8) as u8 | ((q(i + 16) + 8) as u8) << 4));
            }
        }
    }
    Some(Weight::Blocks {
        scheme,
        pad,
        bytes: Arc::new(bytes),
    })
}

impl Lin {
    /// Layer `name`; its weights stay packed if they can.
    fn load(w: &mut Weights, name: &str, [n, k]: [usize; 2], bias: bool) -> Result<Lin> {
        let c = w.codes(&format!("{name}.weight"), &[n, k])?;
        let mut l = Lin::new(name, &c, [n, k], w.ints);
        if bias {
            l.b = Some(w.floats(&format!("{name}.bias"), &[n])?);
        }
        Ok(l)
    }

    fn new(name: &str, c: &Codes, [n, k]: [usize; 2], ints: bool) -> Lin {
        let w = match ints {
            true => ints::pack(c, n, k).map(|p| Weight::Ints {
                bytes: Arc::new(p.bytes),
                scales: Arc::new(p.scales),
                attrs: p.attrs,
            }),
            false => pack(c, n, k),
        };
        let w = w.unwrap_or_else(|| Weight::F32(turned(&c.floats(), k)));
        Lin {
            name: name.to_string(),
            n,
            k,
            w,
            b: None,
            by: 1.0,
        }
    }

    /// The layer with its output halved, in its scales if they are floats.
    fn halved(mut self) -> Lin {
        match &mut self.w {
            Weight::Ints { scales, .. } => {
                *scales = Arc::new(scales.iter().map(|s| 0.5 * s).collect());
            }
            _ => self.by = 0.5,
        }
        self
    }

    /// The same for small layers, which rlx runs faster as floats.
    fn wide(w: &mut Weights, name: &str, [n, k]: [usize; 2]) -> Result<Lin> {
        if w.ints && w.quantized(&format!("{name}.weight")) {
            return Lin::load(w, name, [n, k], true);
        }
        let v = w.floats(&format!("{name}.weight"), &[n, k])?;
        Ok(Lin {
            name: name.to_string(),
            n,
            k,
            w: Weight::F32(turned(&v, k)),
            b: Some(w.floats(&format!("{name}.bias"), &[n])?),
            by: 1.0,
        })
    }
}

/// Rows of `k` to columns.
fn turned(v: &[f32], k: usize) -> Floats {
    let n = v.len() / k;
    let mut t = vec![0.0; v.len()];
    for (r, row) in v.chunks(k).enumerate() {
        for (c, x) in row.iter().enumerate() {
            t[c * n + r] = *x;
        }
    }
    Arc::new(t)
}

// ---------------------------------------------------------------------------------- graphs

/// A graph under construction. All tensors are f32 with the time (or batch) first.
struct Build {
    hir: HirModule,
    inputs: BTreeMap<String, Id>,
    params: BTreeMap<String, (Id, Param)>,
}

impl Build {
    fn new(name: &str) -> Build {
        Build {
            hir: HirModule::new(name),
            inputs: BTreeMap::new(),
            params: BTreeMap::new(),
        }
    }

    fn finish(mut self, outputs: Vec<Id>, to: &Target) -> Result<Net> {
        self.hir.set_outputs(outputs);
        let mut g = rlx_runtime::with_param_sharing_scope(&to.scope, || {
            Session::new(to.device).compile_hir(self.hir)
        })
        .map_err(|e| anyhow!("compile: {e}"))?;
        for (name, (_, p)) in &self.params {
            if g.param_already_set(name) {
                continue;
            }
            match p {
                Param::F32(v) => g.set_param(name, v),
                Param::U8(v) => g.set_param_typed(name, v, DType::U8),
            }
        }
        g.finalize_params();
        Ok(Net(g))
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn dims(&mut self, x: Id) -> Vec<usize> {
        let g = self.g();
        let s = g.shape(x);
        (0..s.rank()).map(|i| s.dim(i).unwrap_static()).collect()
    }

    /// The input `name`; asked for again, the same one.
    fn input(&mut self, name: &str, dims: &[usize]) -> Id {
        if let Some(&id) = self.inputs.get(name) {
            return id;
        }
        let id = self.hir.input(name, Shape::new(dims, DType::F32));
        self.inputs.insert(name.to_string(), id);
        id
    }

    fn param(&mut self, name: &str, dims: &[usize], v: &Floats) -> Id {
        if let Some((id, _)) = self.params.get(name) {
            return *id;
        }
        debug_assert_eq!(dims.iter().product::<usize>(), v.len(), "{name}");
        let id = self.hir.param(name, Shape::new(dims, DType::F32));
        self.params
            .insert(name.to_string(), (id, Param::F32(v.clone())));
        id
    }

    fn bytes(&mut self, name: &str, v: &Arc<Vec<u8>>) -> Id {
        if let Some((id, _)) = self.params.get(name) {
            return *id;
        }
        let id = self.hir.param(name, Shape::new(&[v.len()], DType::U8));
        let p = Param::U8(v.clone());
        self.params.insert(name.into(), (id, p));
        id
    }

    /// A table the graph's shape decides; `name` says which.
    fn table(&mut self, name: &str, dims: &[usize], v: impl FnOnce() -> Vec<f32>) -> Id {
        if let Some((id, _)) = self.params.get(name) {
            return *id;
        }
        self.param(name, dims, &Arc::new(v()))
    }

    fn scalar(&mut self, op: BinaryOp, x: Id, v: f32) -> Id {
        let data = v.to_le_bytes().to_vec();
        let c = Shape::new(&[1], DType::F32);
        let c = self.g().add_node(Op::Constant { data }, vec![], c);
        let s = self.g().shape(x).clone();
        self.g().add_node(Op::Binary(op), vec![x, c], s)
    }
    fn times(&mut self, x: Id, v: f32) -> Id {
        self.scalar(BinaryOp::Mul, x, v)
    }
    fn sigmoid(&mut self, x: Id) -> Id {
        let s = self.g().shape(x).clone();
        self.g().activation(Activation::Sigmoid, x, s)
    }
    fn shape(&mut self, x: Id, dims: &[usize]) -> Id {
        let d = dims.iter().map(|&d| d as i64).collect();
        self.g().reshape_(x, d)
    }
    fn swap(&mut self, x: Id, perm: &[usize]) -> Id {
        self.g().transpose_(x, perm.to_vec())
    }
    fn part(&mut self, x: Id, axis: usize, at: usize, len: usize) -> Id {
        self.g().narrow_(x, axis, at, len)
    }
    /// The two halves of the last axis.
    fn halves(&mut self, x: Id) -> (Id, Id) {
        let d = self.dims(x);
        let (axis, n) = (d.len() - 1, d[d.len() - 1] / 2);
        (self.part(x, axis, 0, n), self.part(x, axis, n, n))
    }
    fn zeros(&mut self, dims: &[usize]) -> Id {
        let name = format!("zeros{dims:?}");
        self.table(&name, dims, || vec![0.0; dims.iter().product()])
    }

    /// `x` (rows × k) through a linear layer.
    fn lin(&mut self, mut x: Id, l: &Lin) -> Id {
        let rows = self.dims(x)[0];
        let mut y = match &l.w {
            Weight::F32(v) => {
                let w = self.param(&l.name, &[l.k, l.n], v);
                self.g().mm(x, w)
            }
            Weight::Blocks { scheme, pad, bytes } => {
                if *pad > l.k {
                    let z = self.zeros(&[rows, pad - l.k]);
                    x = self.g().concat_(vec![x, z], 1);
                }
                let w = self.bytes(&l.name, bytes);
                let s = Shape::new(&[rows, l.n], DType::F32);
                let op = Op::DequantMatMul { scheme: *scheme };
                self.g().add_node(op, vec![x, w], s)
            }
            Weight::Ints {
                bytes,
                scales,
                attrs,
            } => {
                let w = self.bytes(&l.name, bytes);
                let s = self.param(&format!("{}.scales", l.name), &[scales.len()], scales);
                let op = Op::Custom {
                    name: ints::NAME.into(),
                    num_inputs: 3,
                    attrs: attrs.clone(),
                };
                let shape = Shape::new(&[rows, l.n], DType::F32);
                self.g().add_node(op, vec![x, w, s], shape)
            }
        };
        if l.by != 1.0 {
            y = self.times(y, l.by);
        }
        if let Some(b) = &l.b {
            let b = self.param(&format!("{}.bias", l.name), &[1, l.n], b);
            y = self.g().add(y, b);
        }
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        x: Id,
        name: &str,
        [cout, cin]: [usize; 2],
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: [usize; 2],
        w: &Floats,
        b: Option<&Floats>,
    ) -> Id {
        let d = self.dims(x);
        let out = |i: usize| (d[2 + i] + 2 * pad[i] - kernel[i]) / stride[i] + 1;
        let s = Shape::new(&[d[0], cout, out(0), out(1)], DType::F32);
        let wid = self.param(name, &[cout, cin, kernel[0], kernel[1]], w);
        let y = self.g().conv2d(x, wid, kernel, stride, pad, d[1] / cin, s);
        match b {
            Some(b) => {
                let b = self.param(&format!("{name}.bias"), &[1, cout, 1, 1], b);
                self.g().add(y, b)
            }
            None => y,
        }
    }

    /// Divides by the root mean square of the last axis.
    fn unit(&mut self, x: Id) -> Id {
        let axis = self.dims(x).len() - 1;
        let s = self.g().mul(x, x);
        let s = self.g().mean(s, vec![axis], true);
        let s = self.scalar(BinaryOp::Add, s, 1e-6);
        let s = self.g().sqrt(s);
        self.g().div(x, s)
    }

    /// RMSNorm over the last axis.
    fn norm(&mut self, x: Id, name: &str, w: &Floats) -> Id {
        let x = self.unit(x);
        let mut d = vec![1; self.dims(x).len() - 1];
        d.push(w.len());
        let w = self.param(name, &d, w);
        self.g().mul(x, w)
    }

    /// rows × (heads · d) to heads × rows × d.
    fn heads(&mut self, x: Id, h: usize) -> Id {
        let [t, d] = self.dims(x)[..] else {
            unreachable!("two axes")
        };
        let x = self.shape(x, &[t, h, d / h]);
        self.swap(x, &[1, 0, 2])
    }

    /// Turns the pairs (a, b) by angles.
    fn turn(&mut self, a: Id, b: Id, cos: Id, sin: Id) -> (Id, Id) {
        let (ac, bs) = (self.g().mul(a, cos), self.g().mul(b, sin));
        let (as_, bc) = (self.g().mul(a, sin), self.g().mul(b, cos));
        (self.g().sub(ac, bs), self.g().add(as_, bc))
    }
}

/// Angles of rotary positions: `d / 2` for each of `at`, as cosines and sines.
pub(crate) fn rotary(d: usize, theta: f64, at: impl Iterator<Item = usize>) -> [Vec<f32>; 2] {
    let mut out = [vec![], vec![]];
    for t in at {
        for i in 0..d / 2 {
            let f = 1.0 / theta.powf(2.0 * i as f64 / d as f64) as f32;
            let a = t as f32 * f;
            out[0].push(a.cos());
            out[1].push(a.sin());
        }
    }
    out
}

// --------------------------------------------------------------------------------- encoder

struct Ff {
    norm: Floats,
    up: Lin,
    down: Lin,
}

struct Block {
    name: String,
    ff1: Option<Ff>,
    ff2: Ff,
    n2: Floats,
    qkv: Lin,
    q_norm: Floats,
    k_norm: Floats,
    gate: Option<Lin>,
    out: Lin,
    n3: Floats,
    pw1: Lin,
    dw: [Floats; 2],
    dw_norm: Floats,
    pw2: Lin,
    post: Option<Floats>,
}

impl Block {
    fn load(w: &mut Weights, p: String, c: &Config) -> Result<Block> {
        let d = c.dim;
        let mut norm = |n: &str, d: usize| w.floats(&format!("{p}.{n}.weight"), &[d]);
        let (n2, n3, n4) = (norm("n2", d)?, norm("n3", d)?, norm("n4", d)?);
        let (q_norm, k_norm) = (
            norm("attn.q_norm", c.head())?,
            norm("attn.k_norm", c.head())?,
        );
        // what attention scores are divided by
        let by = 1.0 / (c.head() as f32).sqrt();
        let q_norm = Arc::new(q_norm.iter().map(|w| w * by).collect());
        let dw_norm = norm("conv.norm", d)?;
        let n1 = c.macaron.then(|| norm("n1", d)).transpose()?;
        let post = c.post_norm.then(|| norm("n5", d)).transpose()?;
        let dw = [
            w.floats(&format!("{p}.conv.dw.weight"), &[d, 1, c.kernel])?,
            w.floats(&format!("{p}.conv.dw.bias"), &[d])?,
        ];
        let gate = match c.gated {
            true => Some(Lin::wide(w, &format!("{p}.attn.gate"), [c.heads, d])?),
            false => None,
        };
        let mut lin = |n: &str, dims| Lin::load(w, &format!("{p}.{n}"), dims, false);
        let mut ff = |n: &str, norm| -> Result<Ff> {
            let down = lin(&format!("{n}.w3"), [d, c.hidden])?;
            Ok(Ff {
                norm,
                up: lin(&format!("{n}.w12"), [2 * c.hidden, d])?,
                // two of them add half each
                down: if c.macaron { down.halved() } else { down },
            })
        };
        Ok(Block {
            ff1: n1.map(|n| ff("ff1", n)).transpose()?,
            ff2: ff("ff2", n4)?,
            qkv: lin("attn.qkv", [3 * d, d])?,
            out: lin("attn.out", [d, d])?,
            pw1: lin("conv.pw1", [2 * d, d])?,
            pw2: lin("conv.pw2", [d, d])?,
            name: p,
            n2,
            q_norm,
            k_norm,
            gate,
            n3,
            dw,
            dw_norm,
            post,
        })
    }

    /// Weights of the norms before each layer.
    fn norms(&self) -> Vec<&Floats> {
        let first = self.ff1.iter().map(|f| &f.norm);
        first.chain([&self.n2, &self.n3, &self.ff2.norm]).collect()
    }

    /// `film`: a name, and for the input of each layer a norm's weight in place of the block's
    /// own, and a shift.
    fn build(&self, b: &mut Build, mut x: Id, c: &Config, film: Option<(&str, &Film)>) -> Id {
        let p = &self.name;
        let mut sub = 0;
        let mut enter = |b: &mut Build, x: Id, n: &str, w: &Floats| {
            let y = match film {
                Some((name, f)) => {
                    let y = b.norm(x, &format!("{name}.{sub}"), &f[sub][0]);
                    let s = b.param(&format!("{name}.{sub}.shift"), &[1, c.dim], &f[sub][1]);
                    b.g().add(y, s)
                }
                None => b.norm(x, &format!("{p}.{n}"), w),
            };
            sub += 1;
            y
        };
        if let Some(f) = &self.ff1 {
            let y = enter(b, x, "n1", &f.norm);
            let y = Self::ff(b, y, f);
            x = b.g().add(x, y);
        }
        let y = enter(b, x, "n2", &self.n2);
        let y = self.attend(b, y, c);
        x = b.g().add(x, y);
        let y = enter(b, x, "n3", &self.n3);
        let y = self.convolve(b, y, c);
        x = b.g().add(x, y);
        let y = enter(b, x, "n4", &self.ff2.norm);
        let y = Self::ff(b, y, &self.ff2);
        x = b.g().add(x, y);
        match &self.post {
            Some(w) => b.norm(x, &format!("{p}.n5"), w),
            None => x,
        }
    }

    fn ff(b: &mut Build, x: Id, f: &Ff) -> Id {
        let x = b.lin(x, &f.up);
        let (gate, y) = b.halves(x);
        let gate = b.g().silu(gate);
        let y = b.g().mul(gate, y);
        b.lin(y, &f.down)
    }

    fn attend(&self, b: &mut Build, x: Id, c: &Config) -> Id {
        let [t, d] = b.dims(x)[..] else {
            unreachable!("two axes")
        };
        let (h, dk) = (c.heads, c.head());
        let qkv = b.lin(x, &self.qkv);
        let [cos, sin] = ["cos", "sin"].map(|n| {
            b.table(&format!("{n}{t}"), &[1, t, dk / 2], || {
                let [cos, sin] = rotary(dk, c.theta, 0..t);
                if n == "cos" { cos } else { sin }
            })
        });
        let rotated = |b: &mut Build, i: usize, n: &str, w: &Floats| {
            let y = b.part(qkv, 1, i * d, d);
            let y = b.heads(y, h);
            let y = b.norm(y, &format!("{}.{n}", self.name), w);
            let (y, z) = b.halves(y);
            let (y, z) = b.turn(y, z, cos, sin);
            b.g().concat_(vec![y, z], 2)
        };
        let q = rotated(b, 0, "q_norm", &self.q_norm);
        let k = rotated(b, 1, "k_norm", &self.k_norm);
        let v = b.part(qkv, 1, 2 * d, d);
        let v = b.heads(v, h);
        let k = b.swap(k, &[0, 2, 1]);
        let s = b.g().mm(q, k);
        let gone = b.input("gone", &[1, 1, t]);
        let s = b.g().add(s, gone);
        let s = b.g().sm(s, -1);
        let mut o = b.g().mm(s, v);
        if let Some(l) = &self.gate {
            let g = b.lin(x, l);
            let g = b.sigmoid(g);
            let g = b.swap(g, &[1, 0]);
            let g = b.shape(g, &[h, t, 1]);
            o = b.g().mul(o, g);
        }
        let o = b.swap(o, &[1, 0, 2]);
        let o = b.shape(o, &[t, d]);
        b.lin(o, &self.out)
    }

    fn convolve(&self, b: &mut Build, x: Id, c: &Config) -> Id {
        let [t, d] = b.dims(x)[..] else {
            unreachable!("two axes")
        };
        let x = b.lin(x, &self.pw1);
        let (x, gate) = b.halves(x);
        let gate = b.sigmoid(gate);
        let x = b.g().mul(x, gate);
        let on = b.input("on", &[t, 1]);
        let x = b.g().mul(x, on);
        let x = b.swap(x, &[1, 0]);
        let x = b.shape(x, &[1, d, 1, t]);
        let k = c.kernel;
        let left = if c.conv_causal { k - 1 } else { (k - 1) / 2 };
        let pad = left.max(k - 1 - left);
        // An empty row above and below: the CPU backend would turn a single row into a column
        // and go through that one element at a time, some 30 times slower.
        let name = format!("{}.dw", self.name);
        let (one, w) = ([1, 1], &self.dw[0]);
        let x = b.conv(x, &name, [d, 1], [1, k], one, [1, pad], w, None);
        let x = b.part(x, 2, 1, 1);
        let x = b.part(x, 3, pad - left, t);
        let x = b.shape(x, &[d, t]);
        let x = b.swap(x, &[1, 0]);
        let bias = b.param(&format!("{name}.bias"), &[1, d], &self.dw[1]);
        let x = b.g().add(x, bias);
        let x = b.norm(x, &format!("{}.dw_norm", self.name), &self.dw_norm);
        let x = b.g().silu(x);
        b.lin(x, &self.pw2)
    }
}

/// A norm's weight and a shift for each layer of a block.
type Film = Vec<[Floats; 2]>;

struct Conv {
    name: String,
    w: Floats,
    b: Floats,
}

pub(crate) struct Encoder {
    convs: Vec<Conv>,
    stem_out: Lin,
    prelude: Vec<Block>,
    core: Vec<Block>,
    coda: Vec<Block>,
    loop_emb: Vec<Floats>,
    /// By loop and block.
    film: Vec<Vec<Film>>,
    fb_scale: Option<Floats>,
    state_norm: Option<Floats>,
    head_norm: Floats,
    /// The CTC head, and its weights again as the embeddings of its tokens.
    head: Lin,
    embed: Option<Floats>,
    enc_proj: Lin,
}

/// What an encoder graph gives, in this order; the last two are for tests.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Outputs {
    /// Joint features and CTC scores.
    Scores,
    /// These, then the stem, the prelude, the state after each loop and the encoder's output.
    #[cfg_attr(not(test), allow(dead_code))]
    Everything,
}

impl Encoder {
    pub fn load(w: &mut Weights, c: &Config) -> Result<Encoder> {
        let (d, s) = (c.dim, c.stem);
        let mut convs = vec![];
        let mut conv = |n: String, dims: &[usize]| -> Result<()> {
            convs.push(Conv {
                w: w.floats(&format!("{n}.weight"), dims)?,
                b: w.floats(&format!("{n}.bias"), &[s])?,
                name: n,
            });
            Ok(())
        };
        conv("stem.conv1".into(), &[s, 1, 3, 3])?;
        for i in 2..=c.halvings {
            conv(format!("stem.dw{i}"), &[s, 1, 3, 3])?;
            conv(format!("stem.pw{i}"), &[s, s, 1, 1])?;
        }
        let mut blocks = |n: &str, count: usize| -> Result<Vec<Block>> {
            (0..count)
                .map(|i| Block::load(w, format!("{n}.{i}"), c))
                .collect()
        };
        let prelude = blocks("prelude", c.prelude)?;
        let core = blocks("core", c.core)?;
        let coda = blocks("coda", c.coda)?;
        let rows = |v: Floats| -> Vec<Floats> {
            let rows = v.chunks(d);
            rows.map(|r| Arc::new(r.to_vec())).collect()
        };
        let loop_emb = rows(w.floats("loop_emb", &[c.loops_max, d])?);
        let mut film = vec![];
        if c.film {
            let subs = if c.macaron { 4 } else { 3 };
            let v = rows(w.floats("core_film", &[c.loops_max, c.core, subs, 2, d])?);
            for l in v.chunks(c.core * subs * 2) {
                let blocks = core.iter().zip(l.chunks(subs * 2)).map(|(block, l)| {
                    let layers = block.norms().into_iter().zip(l.chunks(2));
                    let layers = layers.map(|(w, f)| {
                        let w = w.iter().zip(&*f[0]).map(|(w, f)| w * (1.0 + f));
                        [Arc::new(w.collect()), f[1].clone()]
                    });
                    layers.collect()
                });
                film.push(blocks.collect());
            }
        }
        let v = c.vocab + 1;
        let codes = w.codes("head.weight", &[v, d])?;
        let mut head = Lin::new("head", &codes, [v, d], w.ints);
        head.b = Some(w.floats("head.bias", &[v])?);
        Ok(Encoder {
            convs,
            stem_out: Lin::load(w, "stem.out", [d, s * c.bins()], true)?,
            prelude,
            core,
            coda,
            loop_emb,
            film,
            fb_scale: c.feedback.then(|| w.floats("fb_scale", &[d])).transpose()?,
            state_norm: c
                .state_norm
                .then(|| w.floats("state_norm.weight", &[d]))
                .transpose()?,
            head_norm: w.floats("head_norm.weight", &[d])?,
            head,
            embed: c.feedback.then(|| Arc::new(codes.floats())),
            enc_proj: Lin::wide(w, "rnnt.enc_proj", [c.joint, d])?,
        })
    }

    /// `t` frames in `loops` turns of the loop. Inputs: `mel` with `t << halvings` rows; `on`,
    /// 1 for a frame of the sound and 0 past its end; `gone`, 0 and [`GONE`] for the same.
    pub fn build(
        &self,
        c: &Config,
        t: usize,
        loops: usize,
        what: Outputs,
        to: &Target,
    ) -> Result<Net> {
        let b = &mut Build::new("miskal_encoder");
        let mut trace = vec![];
        let e = self.stem(b, c, t);
        trace.push(e);
        let mut x = e;
        for l in &self.prelude {
            x = l.build(b, x, c, None);
        }
        trace.push(x);
        let (e, mut h) = (x, x);
        for i in 0..loops {
            let li = i.min(c.loops_max - 1);
            let emb = b.param(&format!("loop_emb.{li}"), &[1, c.dim], &self.loop_emb[li]);
            if i == 0 && c.clean_loop0 {
                h = b.g().add(e, emb);
            } else {
                let fb = match (&self.fb_scale, &self.embed) {
                    (Some(s), Some(w)) if i > 0 => {
                        let y = b.norm(h, "head_norm", &self.head_norm);
                        let y = b.lin(y, &self.head);
                        let y = b.g().sm(y, -1);
                        let w = b.param("head.embed", &[c.vocab + 1, c.dim], w);
                        let y = b.g().mm(y, w);
                        Some(b.norm(y, "fb_scale", s))
                    }
                    _ => None,
                };
                if let Some(w) = &self.state_norm {
                    h = b.norm(h, "state_norm", w);
                }
                h = b.g().add(h, e);
                h = b.g().add(h, emb);
                if let Some(fb) = fb {
                    h = b.g().add(h, fb);
                }
            }
            for (j, l) in self.core.iter().enumerate() {
                let name = format!("film.{li}.{j}");
                let film = self.film.get(li).map(|f| (name.as_str(), &f[j]));
                h = l.build(b, h, c, film);
            }
            trace.push(h);
        }
        for l in &self.coda {
            h = l.build(b, h, c, None);
        }
        let h = b.norm(h, "head_norm", &self.head_norm);
        trace.push(h);
        let mut out = vec![b.lin(h, &self.enc_proj), b.lin(h, &self.head)];
        if what == Outputs::Everything {
            out.extend(trace);
        }
        std::mem::replace(b, Build::new("")).finish(out, to)
    }

    fn stem(&self, b: &mut Build, c: &Config, t: usize) -> Id {
        let rows = t << c.halvings;
        let x = b.input("mel", &[rows, c.mels]);
        let mut x = b.shape(x, &[1, 1, rows, c.mels]);
        for v in &self.convs {
            let [_, cin, _, bins] = b.dims(x)[..] else {
                unreachable!("an image")
            };
            if v.name.starts_with("stem.pw") {
                let dims = [c.stem, c.stem];
                x = b.conv(x, &v.name, dims, [1, 1], [1, 1], [0, 0], &v.w, Some(&v.b));
            } else {
                // both rows of padding come before the first one
                let z = b.zeros(&[1, cin, 2, bins]);
                x = b.g().concat_(vec![z, x], 2);
                let dims = [c.stem, 1];
                x = b.conv(x, &v.name, dims, [3, 3], [2, 2], [0, 1], &v.w, Some(&v.b));
                if v.name.starts_with("stem.dw") {
                    continue;
                }
            }
            x = b.g().relu(x);
        }
        let x = b.swap(x, &[0, 2, 1, 3]);
        let x = b.shape(x, &[t, c.stem * c.bins()]);
        b.lin(x, &self.stem_out)
    }
}

// ------------------------------------------------------------------------------ transducer

/// Channels of a group of the prediction network's convolution.
const PER_GROUP: usize = 4;

/// The prediction network, which sees the last two tokens, and the joint network.
pub(crate) struct Transducer {
    embed: Floats,
    conv: [Floats; 2],
    pred_proj: Lin,
    out: Lin,
}

impl Transducer {
    pub fn load(w: &mut Weights, c: &Config) -> Result<Transducer> {
        let (v, e) = (c.vocab + 1, c.pred);
        Ok(Transducer {
            embed: w.floats("rnnt.emb.weight", &[v, e])?,
            conv: [
                w.floats("rnnt.conv.weight", &[e, PER_GROUP, 2])?,
                w.floats("rnnt.conv.bias", &[e])?,
            ],
            pred_proj: Lin::wide(w, "rnnt.pred_proj", [c.joint, e])?,
            out: Lin::wide(w, "rnnt.out", [v, c.joint])?,
        })
    }

    /// Input: `ids`, the last two tokens of `n` hypotheses; output: n × joint.
    pub fn pred(&self, c: &Config, n: usize, to: &Target) -> Result<Net> {
        let mut b = Build::new("miskal_prediction");
        let e = c.pred;
        let table = b.param("rnnt.emb", &[c.vocab + 1, e], &self.embed);
        let ids = b.input("ids", &[2 * n]);
        let x = b.g().gather_(table, ids, 0);
        // hypotheses side by side as rows of an image: the kernel is one row high
        let x = b.shape(x, &[n, 2, e]);
        let x = b.swap(x, &[2, 0, 1]);
        let x = b.shape(x, &[1, e, n, 2]);
        let dims = [e, PER_GROUP];
        let [w, bias] = &self.conv;
        let x = b.conv(x, "rnnt.conv", dims, [1, 2], [1, 1], [0, 0], w, Some(bias));
        let x = b.g().relu(x);
        let x = b.shape(x, &[e, n]);
        let x = b.swap(x, &[1, 0]);
        let y = b.lin(x, &self.pred_proj);
        b.finish(vec![y], to)
    }

    /// Inputs: `enc` and `pred`, `n` rows each; output: a score for every token and the blank.
    pub fn joint(&self, c: &Config, n: usize, to: &Target) -> Result<Net> {
        let mut b = Build::new("miskal_joint");
        let (x, y) = (
            b.input("enc", &[n, c.joint]),
            b.input("pred", &[n, c.joint]),
        );
        let x = b.g().add(x, y);
        let x = b.g().tanh(x);
        let y = b.lin(x, &self.out);
        b.finish(vec![y], to)
    }
}

// -------------------------------------------------------------------------- language model

struct LmBlock {
    /// Query, key, value, output, then gate, up, down.
    lins: [Lin; 7],
    /// Before attention, before its output layer, before and inside the feed-forward layer.
    norms: [Floats; 4],
}

pub(crate) struct Lm {
    vocab: usize,
    dim: usize,
    heads: usize,
    /// Heads of keys and values, each shared by several of queries.
    kv_heads: usize,
    theta: f64,
    /// Positions it was trained on.
    pub window: usize,
    embed: Floats,
    head: Lin,
    blocks: Vec<LmBlock>,
    norm: Floats,
    /// Prefix of its weights' names: a transducer can have one built in and one beside it.
    name: &'static str,
}

impl Lm {
    pub fn load(mut w: Weights, vocab: usize, name: &'static str) -> Result<Lm> {
        let h = w.config.clone();
        let int = |key: &str, hi: u64| -> Result<usize> {
            let v = h[key].as_u64().filter(|v| (1..=hi).contains(v));
            Ok(v.with_context(|| format!("config: {key} is {}", h[key]))? as usize)
        };
        let (d, heads, kv_heads) = (
            int("d_model", 4096)?,
            int("n_heads", 64)?,
            int("n_kv_heads", 64)?,
        );
        let v = int("vocab_size", 1 << 16)?;
        ensure!(
            v == vocab,
            "a vocabulary of {v}, the recogniser has {vocab}"
        );
        ensure!(
            d.is_multiple_of(2 * heads) && heads.is_multiple_of(kv_heads),
            "config: d_model {d}, {heads} heads, {kv_heads} of keys"
        );
        let theta = match &h["rope_base"] {
            serde_json::Value::Null => 10000.0,
            v => v.as_f64().unwrap_or(0.0),
        };
        ensure!(theta > 0.0, "config: rope_base is {}", h["rope_base"]);
        let window = int("max_seq_len", 4096)?;
        ensure!(window > 1, "config: max_seq_len is 1");
        let (ff, kd) = (int("d_ff", 1 << 14)?, d / heads * kv_heads);
        let blocks = (0..int("n_layers", 64)?)
            .map(|i| {
                let b = format!("blocks.{i}");
                let mut lin = |n: &str, dims| -> Result<Lin> {
                    let mut l = Lin::load(&mut w, &format!("{b}.{n}_proj"), dims, false)?;
                    l.name = format!("{name}.{}", l.name);
                    Ok(l)
                };
                let lins = [
                    lin("q", [d, d])?,
                    lin("k", [kd, d])?,
                    lin("v", [kd, d])?,
                    lin("o", [d, d])?,
                    lin("gate", [ff, d])?,
                    lin("up", [ff, d])?,
                    lin("down", [d, ff])?,
                ];
                let mut norm = |n: &str, d| w.floats(&format!("{b}.{n}.weight"), &[d]);
                let norms = [
                    norm("norm1", d)?,
                    norm("sub_attn_norm", d)?,
                    norm("norm2", d)?,
                    norm("sub_ffn_norm", ff)?,
                ];
                Ok(LmBlock { lins, norms })
            })
            .collect::<Result<_>>()?;
        let c = w.codes("tok_emb.weight", &[v + 1, d])?;
        let lm = Lm {
            vocab: v,
            dim: d,
            heads,
            kv_heads,
            theta,
            window,
            embed: Arc::new(c.floats()),
            head: Lin::new(&format!("{name}.head"), &c, [v + 1, d], w.ints),
            blocks,
            norm: w.floats("final_norm.weight", &[d])?,
            name,
        };
        w.finish()?;
        Ok(lm)
    }

    fn head(&self) -> usize {
        self.dim / self.heads
    }

    /// Rows of keys and values: (layers · 2 · heads, width).
    pub fn lanes(&self) -> (usize, usize) {
        (2 * self.blocks.len() * self.kv_heads, self.head())
    }

    pub fn angles(&self, at: impl Iterator<Item = usize>) -> [Vec<f32>; 2] {
        rotary(self.head(), self.theta, at)
    }

    /// One token for each of `n` hypotheses after up to `past` earlier ones. Inputs: `ids`;
    /// `cos` and `sin` of their positions; `past`, lanes × n × past × width; `gone`,
    /// n × (past + 1), [`GONE`] where there is no key. Outputs: scores of the next token, n
    /// rows; the token's keys and values, lanes × n × width.
    pub fn build(&self, n: usize, past: usize, to: &Target) -> Result<Net> {
        let b = &mut Build::new("miskal_language_model");
        let (d, nk, dh) = (self.dim, self.kv_heads, self.head());
        let rep = self.heads / nk;
        let name = format!("{}.embed", self.name);
        let table = b.param(&name, &[self.vocab + 1, d], &self.embed);
        let ids = b.input("ids", &[n]);
        let mut x = b.g().gather_(table, ids, 0);
        x = b.shape(x, &[n, d]);
        let cos = b.input("cos", &[n, 1, dh / 2]);
        let sin = b.input("sin", &[n, 1, dh / 2]);
        let (lanes, _) = self.lanes();
        let old = b.input("past", &[lanes, n, past, dh]);
        let gone = b.input("gone", &[1, n, 1, past + 1]);
        let mut new = vec![];
        for (i, l) in self.blocks.iter().enumerate() {
            let name = |k: usize| format!("{}.{i}.norm{k}", self.name);
            let y = b.norm(x, &name(0), &l.norms[0]);
            let [q, k, v] = [0, 1, 2].map(|j| {
                let z = b.lin(y, &l.lins[j]);
                if j == 2 {
                    return z;
                }
                // pairs of neighbours turn together
                let h = if j == 0 { self.heads } else { nk };
                let z = b.shape(z, &[n * h, dh / 2, 2]);
                let z = b.swap(z, &[2, 0, 1]);
                let (re, im) = (b.part(z, 0, 0, 1), b.part(z, 0, 1, 1));
                let (re, im) = (b.shape(re, &[n, h, dh / 2]), b.shape(im, &[n, h, dh / 2]));
                let (re, im) = b.turn(re, im, cos, sin);
                // the halves need not go back in order: keys and queries agree
                b.g().concat_(vec![re, im], 2)
            });
            // lanes are key heads, then value heads
            let mut keys = |b: &mut Build, z: Id, lane: usize| {
                let z = b.shape(z, &[n, nk, dh]);
                let z = b.swap(z, &[1, 0, 2]);
                let z = b.shape(z, &[nk, n, 1, dh]);
                new.push(z);
                let o = b.part(old, 0, lane, nk);
                let z = b.g().concat_(vec![o, z], 2);
                b.shape(z, &[nk * n, past + 1, dh])
            };
            let k = keys(b, k, 2 * i * nk);
            let v = keys(b, v, (2 * i + 1) * nk);
            let q = b.shape(q, &[n, nk, rep * dh]);
            let q = b.swap(q, &[1, 0, 2]);
            let q = b.shape(q, &[nk * n, rep, dh]);
            let q = b.times(q, 1.0 / (dh as f32).sqrt());
            let k = b.swap(k, &[0, 2, 1]);
            let s = b.g().mm(q, k);
            let s = b.shape(s, &[nk, n, rep, past + 1]);
            let s = b.g().add(s, gone);
            let s = b.g().sm(s, -1);
            let s = b.shape(s, &[nk * n, rep, past + 1]);
            let y = b.g().mm(s, v);
            let y = b.shape(y, &[nk, n, rep * dh]);
            let y = b.swap(y, &[1, 0, 2]);
            let y = b.shape(y, &[n, d]);
            let y = b.norm(y, &name(1), &l.norms[1]);
            let y = b.lin(y, &l.lins[3]);
            x = b.g().add(x, y);
            let y = b.norm(x, &name(2), &l.norms[2]);
            let gate = b.lin(y, &l.lins[4]);
            let gate = b.g().relu(gate);
            let gate = b.g().mul(gate, gate);
            let y = b.lin(y, &l.lins[5]);
            let y = b.g().mul(gate, y);
            let y = b.norm(y, &name(3), &l.norms[3]);
            let y = b.lin(y, &l.lins[6]);
            x = b.g().add(x, y);
        }
        let x = b.norm(x, &format!("{}.norm", self.name), &self.norm);
        let y = b.lin(x, &self.head);
        let new = b.g().concat_(new, 0);
        let new = b.shape(new, &[lanes, n, dh]);
        std::mem::replace(b, Build::new("")).finish(vec![y, new], to)
    }
}
