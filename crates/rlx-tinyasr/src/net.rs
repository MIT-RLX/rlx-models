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

//! The networks as rlx graphs: both encoders, the decoder (prediction network), the joiner,
//! the end-of-turn head and Silero VAD.
//!
//! Graphs have fixed shapes. An encoder graph is compiled for a number of 20 ms frames and
//! runs shorter audio too: masks take the frames past the end out of everything that looks
//! ahead, and frames that only look back do not notice what comes after them.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use rlx_ir::hir::{HirGraphExt, HirModule, HirMut, HirNodeId as Id};
use rlx_ir::op::{Activation, BinaryOp, Op};
use rlx_ir::{DType, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::fbank::BINS;
use crate::onnx;
use crate::pack::{Lin, Pack, Weight};

/// Score of an attention key that is not there.
const GONE: f32 = -1000.0;
/// Frequency bins after the front end's convolutions, and their channels.
const FW: usize = 19;
const C3: usize = 128;
/// Rows of context the ConvNeXt layer sees on each side.
const CTX: usize = 3;
/// Frequencies of the Zapformer's position basis.
const FREQS: usize = 64;

type Floats = Arc<Vec<f32>>;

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
    fn plus(&mut self, x: Id, v: f32) -> Id {
        self.scalar(BinaryOp::Add, x, v)
    }
    fn act(&mut self, a: Activation, x: Id) -> Id {
        let s = self.g().shape(x).clone();
        self.g().activation(a, x, s)
    }
    fn sigmoid(&mut self, x: Id) -> Id {
        self.act(Activation::Sigmoid, x)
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
    fn zeros(&mut self, dims: &[usize]) -> Id {
        let name = format!("zeros{dims:?}");
        self.table(&name, dims, || vec![0.0; dims.iter().product()])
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

    /// `x` (rows × k) through a linear layer.
    fn lin(&mut self, mut x: Id, l: &Lin) -> Id {
        let rows = self.dims(x)[0];
        let mut y = match &l.w {
            Weight::F32(v) => {
                let w = self.param(&l.name, &[l.k, l.n], v);
                self.g().mm(x, w)
            }
            Weight::Blocks {
                scheme,
                pad,
                bytes,
                scale,
            } => {
                if *pad > l.k {
                    let z = self.zeros(&[rows, pad - l.k]);
                    x = self.g().concat_(vec![x, z], 1);
                }
                let w = self.bytes(&l.name, bytes);
                let s = Shape::new(&[rows, l.n], DType::F32);
                let op = Op::DequantMatMul { scheme: *scheme };
                let y = self.g().add_node(op, vec![x, w], s);
                match scale {
                    Some(v) => {
                        let s = self.param(&format!("{}.scale", l.name), &[1, l.n], v);
                        self.g().mul(y, s)
                    }
                    None => y,
                }
            }
        };
        if let Some(b) = &l.b {
            let b = self.param(&format!("{}.bias", l.name), &[1, l.n], b);
            y = self.g().add(y, b);
        }
        y
    }

    #[allow(clippy::too_many_arguments)]
    /// A convolution along time, each channel of `x` (1 × channels × rows × time) with its
    /// own kernel.
    fn depthwise(
        &mut self,
        x: Id,
        name: &str,
        k: usize,
        pad: usize,
        w: &Floats,
        b: Option<&Floats>,
    ) -> Id {
        let [_, d, rows, _] = self.dims(x)[..] else {
            unreachable!("an image")
        };
        // An empty row above and below: the CPU backend would turn a single row into a column
        // and go through that one element at a time, some 30 times slower.
        let y = self.conv(x, name, [d, 1], [1, k], [1, 1], [1, pad], w, None);
        let y = self.part(y, 2, 1, rows);
        match b {
            Some(b) => {
                let b = self.param(&format!("{name}.bias"), &[1, d, 1, 1], b);
                self.g().add(y, b)
            }
            None => y,
        }
    }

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

    /// Swoosh and Swash: `softplus(a x − b) / a − 0.08 x − c`.
    fn swoosh(&mut self, x: Id, a: f32, b: f32, c: f32) -> Id {
        let ax = if a == 1.0 { x } else { self.times(x, a) };
        let y = self.plus(ax, -b);
        let y = self.act(Activation::Softplus, y);
        let y = if a == 1.0 { y } else { self.times(y, 1.0 / a) };
        let l = self.times(x, 0.08);
        let y = self.g().sub(y, l);
        self.plus(y, -c)
    }
    fn swoosh_l(&mut self, x: Id) -> Id {
        self.swoosh(x, 1.0, 4.0, 0.035)
    }
    fn swoosh_r(&mut self, x: Id) -> Id {
        self.swoosh(x, 1.0, 1.0, 0.313_261_7)
    }
    fn swash(&mut self, x: Id) -> Id {
        self.swoosh(x, 4.0, 1.0, 0.078_315_42)
    }

    /// Mean of the squares of each row, rows × 1.
    fn power(&mut self, x: Id) -> Id {
        let s = self.g().mul(x, x);
        self.g().mean(s, vec![1], true)
    }

    /// `orig + (x − orig) · scale`, a scale per channel.
    fn bypass(&mut self, orig: Id, x: Id, name: &str, scale: &Floats) -> Id {
        let s = self.param(name, &[1, scale.len()], scale);
        let d = self.g().sub(x, orig);
        let d = self.g().mul(d, s);
        self.g().add(orig, d)
    }

    /// heads × t × lags to heads × t × keys: query `i` and key `j` read lag `t − 1 − i + j`.
    fn by_lag(&mut self, x: Id, keys: usize) -> Id {
        let [h, t, n] = self.dims(x)[..] else {
            unreachable!("three axes")
        };
        // one step less a row moves each row back by one lag
        let x = self.shape(x, &[h, t * n]);
        let x = self.part(x, 1, t - 1, t * (n - 1));
        let x = self.shape(x, &[h, t, n - 1]);
        self.part(x, 2, 0, keys)
    }

    /// rows × (heads · d) to heads × rows × d.
    fn heads(&mut self, x: Id, h: usize) -> Id {
        let [t, d] = self.dims(x)[..] else {
            unreachable!("two axes")
        };
        let x = self.shape(x, &[t, h, d / h]);
        self.swap(x, &[1, 0, 2])
    }

    /// Attention weights (heads × t × keys) times values (keys × heads · d): t × heads · d.
    fn attend(&mut self, w: Id, v: Id, h: usize) -> Id {
        let v = self.heads(v, h);
        let o = self.g().mm(w, v);
        let [_, t, d] = self.dims(o)[..] else {
            unreachable!("three axes")
        };
        let o = self.swap(o, &[1, 0, 2]);
        self.shape(o, &[t, h * d])
    }

    /// Row `i` becomes the mean of rows `0..=i`, times a weight per channel.
    fn causal_mean(&mut self, x: Id, name: &str, w: &Floats) -> Id {
        let t = self.dims(x)[0];
        let c = self.cumsum(x);
        let n = self.table(&format!("inverse{t}"), &[t, 1], || {
            (0..t).map(|i| 1.0 / (i + 1) as f32).collect()
        });
        let m = self.g().mul(c, n);
        let w = self.param(name, &[1, w.len()], w);
        self.g().mul(m, w)
    }

    /// Sums down the rows. The CPU backend sums along the last axis only.
    fn cumsum(&mut self, x: Id) -> Id {
        let x = self.swap(x, &[1, 0]);
        let s = self.g().shape(x).clone();
        let op = Op::Cumsum {
            axis: 1,
            exclusive: false,
        };
        let x = self.g().add_node(op, vec![x], s);
        self.swap(x, &[1, 0])
    }
}

// ------------------------------------------------------------------------------ front end

/// Three convolutions, a ConvNeXt layer and a projection: a row for every 20 ms.
struct Embed {
    /// (name, channels in and out, weight, bias), first to last.
    convs: Vec<(String, [usize; 2], Floats, Floats)>,
    /// Its kernels transposed: time is the last axis there, the longer rows are faster.
    dw: (Floats, Floats),
    pw1: Lin,
    pw2: Lin,
    out: Lin,
    /// Zipformer: BiasNorm; Zapformer: a factor.
    norm: Option<BiasNorm>,
    zap: bool,
}

/// How an encoder graph gets its context.
enum Context {
    /// The whole sound at once; frames past its end are masked.
    Whole,
    /// Chunk by chunk, with `left` frames kept from before.
    Chunks { left: usize },
}

impl Embed {
    fn load(p: &mut Pack, d0: usize, zap: bool) -> Result<Embed> {
        let e = "encoder_embed";
        let layers = if zap {
            [(0, 16, 1), (3, 64, 16), (5, C3, 64)]
        } else {
            [(0, 8, 1), (4, 32, 8), (7, C3, 32)]
        };
        let mut convs = Vec::new();
        for (i, cout, cin) in layers {
            let name = format!("{e}.conv.{i}.weight");
            let w = p.vec(&name, &[cout, cin, 3, 3])?;
            let b = p.vec(&format!("{e}.conv.{i}.bias"), &[cout])?;
            convs.push((name, [cout, cin], Arc::new(w), Arc::new(b)));
        }
        let dw = format!("{e}.convnext.depthwise_conv");
        let mut w = p.vec(&format!("{dw}.weight"), &[C3, 1, 7, 7])?;
        for k in w.as_chunks_mut::<49>().0 {
            for i in 0..7 {
                for j in 0..i {
                    k.swap(i * 7 + j, j * 7 + i);
                }
            }
        }
        let b = p.vec(&format!("{dw}.bias"), &[C3])?;
        let pw1 = p.lin(&format!("{e}.convnext.pointwise_conv1"), true, None, C3)?;
        Ok(Embed {
            convs,
            dw: (Arc::new(w), Arc::new(b)),
            pw2: p.lin(
                &format!("{e}.convnext.pointwise_conv2"),
                true,
                Some(C3),
                pw1.n,
            )?,
            pw1,
            out: p.lin(&format!("{e}.out"), true, Some(d0), C3 * FW)?,
            norm: if zap {
                None
            } else {
                Some(BiasNorm::load(p, &format!("{e}.out_norm"), d0)?)
            },
            zap,
        })
    }

    /// Features (2 t + 7 rows, or 2 t + 13 in chunks) to t rows, and the state to keep.
    fn build(&self, b: &mut Build, t: usize, cx: &Context) -> (Id, Vec<Id>) {
        let rows = match cx {
            Context::Whole => 2 * t + 7,
            Context::Chunks { .. } => 2 * t + 13,
        };
        let x = b.input("feats", &[rows, BINS]);
        let mut x = b.shape(x, &[1, 1, rows, BINS]);
        let strides = [[1, 1], [2, 2], [1, 2]];
        for ((name, ch, w, bias), stride) in self.convs.iter().zip(strides) {
            let pad = [0, usize::from(ch[1] == 1)];
            x = b.conv(x, name, *ch, [3, 3], stride, pad, w, Some(bias));
            x = if self.zap { b.swash(x) } else { b.swoosh_r(x) };
        }
        let mut state = vec![];
        let (skip, pad) = match cx {
            Context::Whole => {
                // nothing but zeros after the last frame
                let on = b.input("row1", &[t, 1]);
                let on = b.shape(on, &[1, 1, t, 1]);
                x = b.g().mul(x, on);
                (x, CTX)
            }
            Context::Chunks { .. } => {
                let old = b.input("embed", &[1, C3, CTX, FW]);
                x = b.g().concat_(vec![old, x], 2);
                state.push(b.part(x, 2, t, CTX));
                (b.part(x, 2, CTX, t), 0)
            }
        };
        let name = "encoder_embed.convnext.depthwise_conv.weight";
        let (w, bias) = &self.dw;
        let x = b.swap(x, &[0, 1, 3, 2]);
        let y = b.conv(x, name, [C3, 1], [7, 7], [1, 1], [CTX, pad], w, Some(bias));
        let y = b.swap(y, &[0, 3, 2, 1]);
        let y = b.shape(y, &[t * FW, C3]);
        let y = b.lin(y, &self.pw1);
        let y = if self.zap { b.swash(y) } else { b.swoosh_l(y) };
        let y = b.lin(y, &self.pw2);
        let y = b.shape(y, &[t, FW, C3]);
        let y = b.swap(y, &[0, 2, 1]);
        let skip = b.shape(skip, &[C3, t, FW]);
        let skip = b.swap(skip, &[1, 0, 2]);
        let y = b.g().add(y, skip);
        let y = b.shape(y, &[t, C3 * FW]);
        let y = b.lin(y, &self.out);
        let y = match &self.norm {
            Some(n) => n.build(b, y),
            None => b.times(y, 0.15),
        };
        (y, state)
    }
}

/// `x · scale / rms(x − bias)`, by row.
struct BiasNorm {
    name: String,
    bias: Floats,
    scale: f32,
}

impl BiasNorm {
    fn load(p: &mut Pack, name: &str, d: usize) -> Result<BiasNorm> {
        Ok(BiasNorm {
            bias: Arc::new(p.vec(&format!("{name}.bias"), &[d])?),
            scale: p.scalar(&format!("{name}.log_scale"))?.exp(),
            name: name.to_string(),
        })
    }
    fn build(&self, b: &mut Build, x: Id) -> Id {
        let c = b.param(
            &format!("{}.bias", self.name),
            &[1, self.bias.len()],
            &self.bias,
        );
        let y = b.g().sub(x, c);
        let y = b.power(y);
        let y = b.g().sqrt(y);
        let x = b.times(x, self.scale);
        b.g().div(x, y)
    }
}

/// What both encoders share: sizes, and what a run needs besides the features.
pub(crate) struct Encoder {
    embed: Embed,
    body: Body,
    /// Width of the first stack (and of the language vectors), and of the output.
    pub d0: usize,
    pub dim: usize,
    /// 20 ms frames per output frame.
    pub out_ds: usize,
    /// Streaming: 20 ms frames of a chunk and of the context before it.
    pub chunk: usize,
    pub left: usize,
}

enum Body {
    Zip(Zipformer),
    Zap(Zapformer),
}

/// Inputs of a run by name.
pub(crate) type Inputs = Vec<(String, Vec<f32>)>;

impl Encoder {
    pub fn load(p: &mut Pack) -> Result<Encoder> {
        let zap = p.text.get("arch").is_some_and(|a| a == "zapformer")
            || p.cfg.get("arch").is_some_and(|&a| a == 1);
        ensure!(
            zap || p.text.get("arch").is_none_or(|a| a == "zipformer")
                && p.cfg.get("arch").is_none_or(|&a| a == 0),
            "unknown encoder {:?}",
            p.text.get("arch")
        );
        let d0 = p.c("encoder_dim.0", 4, 4096)?;
        let (body, dim, out_ds) = if zap {
            let z = Zapformer::load(p, d0)?;
            let out_ds = z.out_ds;
            (Body::Zap(z), d0 * out_ds, out_ds)
        } else {
            let z = Zipformer::load(p)?;
            let (dim, out_ds) = (z.stacks.iter().map(|s| s.dim).max(), z.down.len());
            (Body::Zip(z), dim.unwrap_or(d0), out_ds)
        };
        let e = Encoder {
            embed: Embed::load(p, d0, zap)?,
            body,
            d0,
            dim,
            out_ds,
            chunk: p.c("chunk", 1, 512)?,
            left: p.c("left_context", 0, 1024)?,
        };
        let step = e.step();
        ensure!(
            e.chunk.is_multiple_of(step) && e.left.is_multiple_of(step) && e.left >= step,
            "chunks of {} after {} frames do not divide by {step}",
            e.chunk,
            e.left
        );
        Ok(e)
    }

    /// Whether a live stream keeps states; else it encodes a sliding window again.
    pub fn cached(&self) -> bool {
        matches!(self.body, Body::Zip(_))
    }

    /// Every graph's frame count is a multiple of this.
    pub fn step(&self) -> usize {
        let most = match &self.body {
            Body::Zip(z) => z.stacks.iter().map(|s| s.ds).max().unwrap_or(1),
            Body::Zap(z) => z.stacks.iter().map(|s| s.ds).max().unwrap_or(1),
        };
        most.max(self.out_ds)
    }

    /// 20 ms frames of `feats` 10 ms feature frames.
    pub fn frames(feats: usize) -> usize {
        (feats - 7) / 2
    }

    /// The graph for up to `t` frames; outputs: the encoder's, and those projected for the
    /// joiner.
    pub fn whole(&self, t: usize, proj: &Lin, to: &Target) -> Result<Net> {
        let mut b = Build::new("tinyasr_encoder");
        let (x, _) = self.embed.build(&mut b, t, &Context::Whole);
        let lang = b.input("lang", &[1, self.d0]);
        let x = b.g().add(x, lang);
        let (y, _) = match &self.body {
            Body::Zip(z) => z.build(&mut b, x, t, &Context::Whole),
            Body::Zap(z) => (z.build(&mut b, x, t), vec![]),
        };
        let p = b.lin(y, proj);
        b.finish(vec![y, p], to)
    }

    /// Inputs of a `whole(t)` run on `n` feature frames. `chunked`: each frame sees its
    /// chunk and the `left` frames before (Zapformer only).
    pub fn inputs(&self, t: usize, feats: &[f32], lang: &[f32], chunked: bool) -> Inputs {
        let tc = Encoder::frames(feats.len() / BINS);
        let mut f = feats.to_vec();
        f.resize((2 * t + 7) * BINS, 0.0);
        let row = |n: usize, on: usize| (0..n).map(|i| f32::from(u8::from(i < on))).collect();
        let last = |n: usize, on: usize| (0..n).map(|i| i.min(on - 1) as f32).collect();
        let mut v: Inputs = vec![
            ("feats".into(), f),
            ("lang".into(), lang.to_vec()),
            ("row1".into(), row(t, tc)),
            ("last".into(), last(t, tc)),
        ];
        let gone = |on: bool| if on { 0.0 } else { GONE };
        match &self.body {
            Body::Zip(z) => {
                let mut seen = std::collections::BTreeSet::new();
                for s in &z.stacks {
                    let (n, on) = (t / s.ds, tc.div_ceil(s.ds));
                    if seen.insert((s.ds, 0)) {
                        v.push((
                            format!("key{}", s.ds),
                            (0..n).map(|i| gone(i < on)).collect(),
                        ));
                        if s.ds > 1 {
                            v.push((format!("row{}", s.ds), row(n, on)));
                        }
                    }
                    if seen.insert((s.ds, s.kernel)) {
                        // the row of the right edge's table; `kernel`: none
                        let k = s.kernel;
                        let at = |i: usize| {
                            let j = k + i;
                            if j >= on && i < on { j - on } else { k }
                        };
                        let edge = (0..n).map(|i| at(i) as f32).collect();
                        v.push((format!("edge{}x{k}", s.ds), edge));
                    }
                }
            }
            Body::Zap(z) => {
                let on = tc.div_ceil(self.step()) * self.step();
                let mut seen = std::collections::BTreeSet::new();
                for s in &z.stacks {
                    if !seen.insert(s.ds) {
                        continue;
                    }
                    let (n, on) = (t / s.ds, on / s.ds);
                    let c = if chunked { self.chunk / s.ds } else { 0 };
                    let before = (self.left / self.chunk) * c;
                    let mut m = Vec::with_capacity(n * n);
                    for i in 0..n {
                        let (lo, hi) = match i.checked_div(c) {
                            Some(q) => ((q * c).saturating_sub(before), (q * c + c).min(on)),
                            None => (0, on),
                        };
                        // rows past the end are not read; they get a key to stay finite
                        let hi = hi.max(lo + 1);
                        m.extend((0..n).map(|j| gone(lo <= j && j < hi)));
                    }
                    v.push((format!("key{}", s.ds), m));
                }
            }
        }
        v
    }

    /// The live graph of a Zipformer: one chunk. Inputs `feats`, `lang`, `key<ds>` and the
    /// states; outputs the encoder's, the projected ones and the new states.
    pub fn live(&self, proj: &Lin, to: &Target) -> Result<Net> {
        let Body::Zip(z) = &self.body else {
            return Err(anyhow!("a Zapformer keeps no states"));
        };
        let mut b = Build::new("tinyasr_live");
        let cx = Context::Chunks { left: self.left };
        let (x, mut state) = self.embed.build(&mut b, self.chunk, &cx);
        let lang = b.input("lang", &[1, self.d0]);
        let x = b.g().add(x, lang);
        let (y, more) = z.build(&mut b, x, self.chunk, &cx);
        state.extend(more);
        let p = b.lin(y, proj);
        let mut out = vec![y, p];
        out.extend(state);
        b.finish(out, to)
    }

    /// The live graph's states at the start, in the order of its outputs.
    pub fn states(&self) -> Inputs {
        let mut v = vec![("embed".to_string(), vec![0.0; CTX * C3 * FW])];
        if let Body::Zip(z) = &self.body {
            for (s, st) in z.stacks.iter().enumerate() {
                for (l, layer) in st.layers.iter().enumerate() {
                    for (name, rows, d) in layer.states(self.left / st.ds, st.kernel / 2) {
                        v.push((format!("{name}{s}.{l}"), vec![0.0; rows * d]));
                    }
                }
            }
        }
        v
    }

    /// The live graph's attention masks after `done` frames.
    pub fn live_keys(&self, done: usize) -> Inputs {
        let Body::Zip(z) = &self.body else {
            return vec![];
        };
        let ds: std::collections::BTreeSet<usize> = z.stacks.iter().map(|s| s.ds).collect();
        ds.into_iter()
            .map(|ds| {
                let left = self.left / ds;
                let there = |j: usize| j >= left || j * ds + done >= self.left;
                let m = (0..left + self.chunk / ds).map(|j| if there(j) { 0.0 } else { GONE });
                (format!("key{ds}"), m.collect())
            })
            .collect()
    }
}

// ------------------------------------------------------------------------------ Zipformer2

/// The streaming Zipformer2 of icefall (`causal`), stacks at different frame rates.
struct Zipformer {
    stacks: Vec<ZipStack>,
    /// Weights of the frames an output frame sums.
    down: Floats,
    pos_dim: usize,
}

struct ZipStack {
    dim: usize,
    ds: usize,
    kernel: usize,
    layers: Vec<ZipLayer>,
    down: Floats,
    combine: Option<Floats>,
}

struct Ff {
    inp: Lin,
    out: Lin,
}

impl Ff {
    fn load(p: &mut Pack, name: &str, d: usize) -> Result<Ff> {
        let inp = p.lin(&format!("{name}.in_proj"), true, None, d)?;
        let out = p.lin(&format!("{name}.out_proj"), true, Some(d), inp.n)?;
        Ok(Ff { inp, out })
    }
    fn build(&self, b: &mut Build, x: Id, f: fn(&mut Build, Id) -> Id) -> Id {
        let h = b.lin(x, &self.inp);
        let h = f(b, h);
        b.lin(h, &self.out)
    }
}

struct ZipLayer {
    name: String,
    dim: usize,
    heads: usize,
    qd: usize,
    pd: usize,
    qkp: Lin,
    pos: Lin,
    ff: [Ff; 3],
    nonlin: Ff,
    attn: [Ff; 2],
    conv: [ZipConv; 2],
    norm: BiasNorm,
    bypass: Floats,
    bypass_mid: Floats,
}

struct ZipConv {
    name: String,
    io: Ff,
    causal: (Floats, Floats),
    chunk: (Floats, Floats),
    /// 2 × dim × kernel: what the frames at the left and the right end are scaled by.
    edge: Vec<f32>,
}

/// softmax
fn weights(v: &[f32]) -> Floats {
    let m = v.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = v.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    Arc::new(e.iter().map(|v| v / s).collect())
}

impl Zipformer {
    fn load(p: &mut Pack) -> Result<Zipformer> {
        let pos_dim = p.c("pos_dim", 2, 1024)?;
        let mut stacks = Vec::new();
        for s in 0..p.c("n_stacks", 1, 16)? {
            let c = |k: &str, lo, hi| p.c(&format!("{k}.{s}"), lo, hi);
            let d = c("encoder_dim", 4, 4096)?;
            let ds = c("downsampling_factor", 1, 64)?;
            let heads = c("num_heads", 1, 64)?;
            let qd = c("query_head_dim", 1, 1024)?;
            let pd = c("pos_head_dim", 1, 1024)?;
            let kernel = c("cnn_module_kernel", 1, 255)?;
            let n = c("num_encoder_layers", 1, 64)?;
            ensure!(
                kernel % 2 == 1 && kernel > 1,
                "stack {s}: a convolution over {kernel} frames"
            );
            ensure!(ds.is_power_of_two(), "stack {s}: downsampling by {ds}");
            let base = format!("encoder.encoders.{s}");
            let inner = if ds == 1 { "" } else { ".encoder" };
            let mut layers = Vec::new();
            for l in 0..n {
                let q = format!("{base}{inner}.layers.{l}");
                let w = format!("{q}.self_attn_weights");
                let conv = |p: &mut Pack, i: usize| -> Result<ZipConv> {
                    let name = format!("{q}.conv_module{i}");
                    let c = format!("{name}.depthwise_conv");
                    let mut one = |part: &str, k: usize| -> Result<(Floats, Floats)> {
                        Ok((
                            Arc::new(p.vec(&format!("{c}.{part}.weight"), &[d, 1, k])?),
                            Arc::new(p.vec(&format!("{c}.{part}.bias"), &[d])?),
                        ))
                    };
                    let causal = one("causal_conv", kernel / 2 + 1)?;
                    let chunk = one("chunkwise_conv", kernel)?;
                    let edge = p.vec(&format!("{c}.chunkwise_conv_scale"), &[2, d, kernel])?;
                    let inp = p.lin(&format!("{name}.in_proj"), true, Some(2 * d), d)?;
                    let out = p.lin(&format!("{name}.out_proj"), true, Some(d), d)?;
                    Ok(ZipConv {
                        name,
                        io: Ff { inp, out },
                        causal,
                        chunk,
                        edge,
                    })
                };
                let conv = [conv(p, 1)?, conv(p, 2)?];
                let hid = 3 * d / 4;
                let nl = format!("{q}.nonlin_attention");
                let nonlin = Ff {
                    inp: p.lin(&format!("{nl}.in_proj"), true, Some(3 * hid), d)?,
                    out: p.lin(&format!("{nl}.out_proj"), true, Some(d), hid)?,
                };
                let attn = [
                    Ff::load(p, &format!("{q}.self_attn1"), d)?,
                    Ff::load(p, &format!("{q}.self_attn2"), d)?,
                ];
                ensure!(
                    attn.iter().all(|a| a.inp.n % heads == 0),
                    "{q}: values do not divide among {heads} heads"
                );
                // icefall keeps a scale it does not use beside the bypass module
                let old = format!("{q}.bypass_scale");
                if p.has(&old) {
                    p.vec(&old, &[d])?;
                }
                layers.push(ZipLayer {
                    dim: d,
                    heads,
                    qd,
                    pd,
                    qkp: p.lin(
                        &format!("{w}.in_proj"),
                        true,
                        Some(heads * (2 * qd + pd)),
                        d,
                    )?,
                    pos: p.lin(&format!("{w}.linear_pos"), false, Some(heads * pd), pos_dim)?,
                    ff: [
                        Ff::load(p, &format!("{q}.feed_forward1"), d)?,
                        Ff::load(p, &format!("{q}.feed_forward2"), d)?,
                        Ff::load(p, &format!("{q}.feed_forward3"), d)?,
                    ],
                    nonlin,
                    attn,
                    conv,
                    norm: BiasNorm::load(p, &format!("{q}.norm"), d)?,
                    bypass: Arc::new(p.vec(&format!("{q}.bypass.bypass_scale"), &[d])?),
                    bypass_mid: Arc::new(p.vec(&format!("{q}.bypass_mid.bypass_scale"), &[d])?),
                    name: q,
                });
            }
            let combine = format!("{base}.out_combiner.bypass_scale");
            stacks.push(ZipStack {
                dim: d,
                ds,
                kernel,
                layers,
                down: if ds > 1 {
                    weights(&p.vec(&format!("{base}.downsample.bias"), &[ds])?)
                } else {
                    Arc::new(vec![1.0])
                },
                combine: if ds > 1 {
                    Some(Arc::new(p.vec(&combine, &[d])?))
                } else {
                    None
                },
            });
        }
        let down = p.take("encoder.downsample_output.bias")?;
        ensure!(
            down.dims.len() == 1 && down.dims[0].is_power_of_two(),
            "output downsampling {:?}",
            down.dims
        );
        Ok(Zipformer {
            stacks,
            down: weights(&down.f32()),
            pos_dim,
        })
    }

    fn build(&self, b: &mut Build, mut x: Id, t: usize, cx: &Context) -> (Id, Vec<Id>) {
        let (mut outs, mut state): (Vec<(Id, usize)>, Vec<Id>) = (vec![], vec![]);
        for (s, st) in self.stacks.iter().enumerate() {
            let d = b.dims(x)[1];
            if d > st.dim {
                x = b.part(x, 1, 0, st.dim);
            } else if d < st.dim {
                let z = b.zeros(&[t, st.dim - d]);
                x = b.g().concat_(vec![x, z], 1);
            }
            let y = if st.ds == 1 {
                self.stack(b, x, s, cx, &mut state)
            } else {
                let y = down(b, x, &format!("down{s}"), &st.down, cx);
                let y = self.stack(b, y, s, cx, &mut state);
                let (n, d) = (t / st.ds, st.dim as i64);
                let y = b.shape(y, &[n, 1, st.dim]);
                let y = b.g().expand_(y, vec![n as i64, st.ds as i64, d]);
                let y = b.shape(y, &[t, st.dim]);
                match &st.combine {
                    Some(c) => b.bypass(x, y, &format!("combine{s}"), c),
                    None => y,
                }
            };
            outs.push((y, st.dim));
            x = y;
        }
        // the last stack, then the channels only an earlier, wider one has
        let mut parts = vec![x];
        let mut have = outs.last().map_or(0, |o| o.1);
        for &(y, d) in outs.iter().rev().skip(1) {
            if d > have {
                parts.push(b.part(y, 1, have, d - have));
                have = d;
            }
        }
        if parts.len() > 1 {
            x = b.g().concat_(parts, 1);
        }
        (down(b, x, "down_output", &self.down, cx), state)
    }

    fn stack(&self, b: &mut Build, mut x: Id, s: usize, cx: &Context, state: &mut Vec<Id>) -> Id {
        let st = &self.stacks[s];
        let t = b.dims(x)[0];
        let left = match cx {
            Context::Whole => 0,
            Context::Chunks { left } => left / st.ds,
        };
        let name = format!("key{}", st.ds);
        let keys = b.input(&name, &[1, 1, left + t]);
        let (n, dim) = (left + 2 * t - 1, self.pos_dim);
        let pe = b.table(&format!("pe{left}.{t}"), &[n, dim], || {
            let mut v = vec![0.0; n * dim];
            for (i, row) in v.chunks_exact_mut(dim).enumerate() {
                rel_pos(i as f32 - (left + t - 1) as f32, row);
            }
            v
        });
        for (l, layer) in st.layers.iter().enumerate() {
            let at = format!("{s}.{l}");
            x = layer.build(b, x, keys, pe, st, cx, &at, state);
        }
        x
    }
}

/// CompactRelPositionalEncoding of relative position `v`.
fn rel_pos(v: f32, out: &mut [f32]) {
    let dim = out.len();
    let cl = (dim as f32).sqrt();
    let xc = cl * v.signum() * ((v.abs() + cl).ln() - cl.ln());
    let a = (xc / (dim as f32 / (2.0 * std::f32::consts::PI))).atan();
    for f in 0..dim / 2 {
        let (s, c) = (a * (f + 1) as f32).sin_cos();
        out[2 * f] = c;
        out[2 * f + 1] = s;
    }
    out[dim - 1] = 1.0;
}

/// Every `w.len()` rows summed with weights `w`, the last row repeated past the end.
fn down(b: &mut Build, mut x: Id, name: &str, w: &Floats, cx: &Context) -> Id {
    let [t, d] = b.dims(x)[..] else {
        unreachable!("two axes")
    };
    if matches!(cx, Context::Whole) {
        let last = b.input("last", &[t]);
        x = b.g().gather_(x, last, 0);
    }
    let ds = w.len();
    let x = b.shape(x, &[t / ds, ds, d]);
    let w = b.param(name, &[1, ds, 1], w);
    let x = b.g().mul(x, w);
    b.g().sum(x, vec![1], false)
}

impl ZipLayer {
    /// (name, rows, width) of the states, in the order `build` pushes them.
    fn states(&self, left: usize, half: usize) -> [(&'static str, usize, usize); 6] {
        [
            ("keys", left, self.heads * self.qd),
            ("nonlin", left, self.nonlin.out.k),
            ("val1.", left, self.attn[0].inp.n),
            ("conv1.", half, self.dim),
            ("val2.", left, self.attn[1].inp.n),
            ("conv2.", half, self.dim),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        b: &mut Build,
        x: Id,
        mask: Id,
        pe: Id,
        st: &ZipStack,
        cx: &Context,
        at: &str,
        state: &mut Vec<Id>,
    ) -> Id {
        let t = b.dims(x)[0];
        let (h, qw) = (self.heads, self.heads * self.qd);
        // rows kept from before in front of `x`; the last ones stay for the next chunk
        let mut keep = |b: &mut Build, i: usize, x: Id| -> Id {
            let Context::Chunks { left } = cx else {
                return x;
            };
            let (name, rows, d) = self.states(left / st.ds, st.kernel / 2)[i];
            let old = b.input(&format!("{name}{at}"), &[rows, d]);
            let all = b.g().concat_(vec![old, x], 0);
            let n = b.dims(all)[0];
            let new = b.part(all, 0, n - rows, rows);
            state.push(new);
            all
        };

        // attention weights, shared by the three modules that read them
        let y = b.lin(x, &self.qkp);
        let q = b.part(y, 1, 0, qw);
        let q = b.heads(q, h);
        let k = b.part(y, 1, qw, qw);
        let k = keep(b, 0, k);
        let tk = b.dims(k)[0];
        let k = b.heads(k, h);
        let k = b.swap(k, &[0, 2, 1]);
        let p = b.part(y, 1, 2 * qw, h * self.pd);
        let p = b.heads(p, h);
        let r = b.lin(pe, &self.pos);
        let r = b.heads(r, h);
        let r = b.swap(r, &[0, 2, 1]);
        let r = b.g().mm(p, r);
        let r = b.by_lag(r, tk);
        let s = b.g().mm(q, k);
        let s = b.g().add(s, r);
        let s = b.g().add(s, mask);
        let w = b.g().sm(s, -1);

        let orig = x;
        let f = self.ff[0].build(b, x, Build::swoosh_l);
        let mut x = b.g().add(x, f);

        let hid = self.nonlin.out.k;
        let z = b.lin(x, &self.nonlin.inp);
        let s = b.part(z, 1, 0, hid);
        let s = b.g().tanh(s);
        let v = b.part(z, 1, hid, hid);
        let v = b.g().mul(v, s);
        let v = keep(b, 1, v);
        let w0 = b.part(w, 0, 0, 1);
        let v = b.attend(w0, v, 1);
        let g = b.part(z, 1, 2 * hid, hid);
        let v = b.g().mul(v, g);
        let v = b.lin(v, &self.nonlin.out);
        x = b.g().add(x, v);

        for i in 0..2 {
            let v = b.lin(x, &self.attn[i].inp);
            let v = keep(b, 2 + 2 * i, v);
            let v = b.attend(w, v, h);
            let v = b.lin(v, &self.attn[i].out);
            x = b.g().add(x, v);

            let c = &self.conv[i];
            let z = b.lin(x, &c.io.inp);
            let g = b.part(z, 1, self.dim, self.dim);
            let g = b.sigmoid(g);
            let z = b.part(z, 1, 0, self.dim);
            let mut z = b.g().mul(z, g);
            if matches!(cx, Context::Whole) {
                let on = b.input(&format!("row{}", st.ds), &[t, 1]);
                z = b.g().mul(z, on);
            }
            let before = keep(b, 3 + 2 * i, z);
            let y = c.build(b, z, before, st, cx);
            let y = b.swoosh_r(y);
            let y = b.lin(y, &c.io.out);
            x = b.g().add(x, y);

            let f = self.ff[1 + i].build(b, x, Build::swoosh_l);
            x = b.g().add(x, f);
            if i == 0 {
                let name = format!("{}.bypass_mid", self.name);
                x = b.bypass(orig, x, &name, &self.bypass_mid);
            }
        }
        let x = self.norm.build(b, x);
        b.bypass(orig, x, &format!("{}.bypass", self.name), &self.bypass)
    }
}

impl ZipConv {
    /// A causal depthwise convolution over `before` (`z` and what is kept from before it) plus
    /// one centred on each frame that sees `z` alone and is scaled at its ends.
    fn build(&self, b: &mut Build, z: Id, before: Id, st: &ZipStack, cx: &Context) -> Id {
        let (d, k, half) = (st.dim, st.kernel, st.kernel / 2);
        let t = b.dims(z)[0];
        let image = |b: &mut Build, x: Id| {
            let n = b.dims(x)[0];
            let x = b.swap(x, &[1, 0]);
            b.shape(x, &[1, d, 1, n])
        };
        let past = if half > 0 && matches!(cx, Context::Whole) {
            let pad = b.zeros(&[half, d]);
            b.g().concat_(vec![pad, before], 0)
        } else {
            before
        };
        let past = image(b, past);
        let now = image(b, z);
        let name = format!("{}.causal", self.name);
        let (w, bias) = &self.causal;
        let a = b.depthwise(past, &name, half + 1, 0, w, Some(bias));
        let name = format!("{}.chunkwise", self.name);
        let (w, bias) = &self.chunk;
        let c = b.depthwise(now, &name, k, half, w, Some(bias));

        // 1 + left[i] + right[k − t + i]
        let (left, right) = self.edge.split_at(d * k);
        let whole = matches!(cx, Context::Whole);
        let end = |r: usize, i: usize| {
            if !whole && k + i >= t {
                right[r * k + k + i - t]
            } else {
                0.0
            }
        };
        let e = b.table(&format!("{}.edge{t}", self.name), &[d, t], || {
            let at = |r: usize, i: usize| {
                let l = if i < k { left[r * k + i] } else { 0.0 };
                1.0 + l + end(r, i)
            };
            (0..d)
                .flat_map(|r| (0..t).map(move |i| (r, i)))
                .map(|(r, i)| at(r, i))
                .collect()
        });
        let e = if whole {
            let idx = b.input(&format!("edge{}x{k}", st.ds), &[t]);
            let r = b.table(&format!("{}.right", self.name), &[d, k + 1], || {
                right
                    .chunks_exact(k)
                    .flat_map(|r| r.iter().copied().chain([0.0]))
                    .collect()
            });
            let r = b.g().gather_(r, idx, 1);
            b.g().add(e, r)
        } else {
            e
        };
        let a = b.shape(a, &[d, t]);
        let c = b.shape(c, &[d, t]);
        let c = b.g().mul(c, e);
        let y = b.g().add(a, c);
        b.swap(y, &[1, 0])
    }
}

// ------------------------------------------------------------------------------ Zapformer

/// The causal Zapformer: stacks that read and add to one stream of frames.
struct Zapformer {
    stacks: Vec<ZapStack>,
    norm: RmsNorm,
    out_ds: usize,
}

struct ZapStack {
    name: String,
    ds: usize,
    dim: usize,
    full: usize,
    /// `dim × full`; multiplied from both sides.
    proj: Floats,
    input_scale: f32,
    residual: Vec<f32>,
    layers: Vec<ZapLayer>,
}

struct ZapLayer {
    name: String,
    ff1: Ff,
    heads: usize,
    qd: usize,
    pd: usize,
    in_norm: RmsNorm,
    qkp: Lin,
    rel: Floats,
    vg: Lin,
    mean: Floats,
    out: Lin,
    conv: Option<ZapConv>,
    scale: f32,
    offset: f32,
    ballast: f32,
    ballast_sum: f32,
}

struct ZapConv {
    io: Ff,
    kernel: usize,
    w: Floats,
    mean: Floats,
    ff2: Ff,
}

/// `x · scale / sqrt(mean(x²) + eps²)`, by row.
struct RmsNorm {
    scale: f32,
    eps2: f32,
}

impl RmsNorm {
    fn load(p: &mut Pack, name: &str) -> Result<RmsNorm> {
        let eps = p.scalar(&format!("{name}.eps"))?;
        Ok(RmsNorm {
            scale: p.scalar(&format!("{name}.scale"))?,
            eps2: (eps * eps).max(1e-12),
        })
    }
    fn build(&self, b: &mut Build, x: Id) -> Id {
        let y = b.power(x);
        let y = b.plus(y, self.eps2);
        let y = b.g().sqrt(y);
        let x = b.times(x, self.scale);
        b.g().div(x, y)
    }
}

fn silu(b: &mut Build, x: Id) -> Id {
    b.g().silu(x)
}

impl Zapformer {
    fn load(p: &mut Pack, d0: usize) -> Result<Zapformer> {
        let out_ds = match p.cfg.contains_key("output_downsampling_factor") {
            true => p.c("output_downsampling_factor", 1, 16)?,
            false => 2,
        };
        let mut stacks = Vec::new();
        for s in 0..p.c("n_stacks", 1, 16)? {
            let c = |k: &str, lo, hi| p.c(&format!("{k}.{s}"), lo, hi);
            let dim = c("encoder_dim", 4, 4096)?;
            let ds = c("downsampling_factor", 1, 64)?;
            let heads = c("num_heads", 1, 64)?;
            let qd = c("query_head_dim", 1, 1024)?;
            let vd = c("value_head_dim", 1, 1024)?;
            let pd = c("pos_head_dim", 1, 1024)?;
            let kernel = c("cnn_module_kernel", 0, 255)?;
            let n = c("num_encoder_layers", 1, 64)?;
            ensure!(ds.is_power_of_two(), "stack {s}: downsampling by {ds}");
            let base = format!("encoder.encoders.{s}");
            let full = d0 * ds;
            let mut layers = Vec::new();
            for l in 0..n {
                let q = format!("{base}.layers.{l}");
                let (a, norm) = (format!("{q}.self_attn"), format!("{q}.norm"));
                let conv = if kernel > 0 {
                    let c = format!("{q}.conv_module");
                    let w = p.vec(&format!("{c}.depthwise_conv.weight"), &[dim, 1, kernel])?;
                    Some(ZapConv {
                        io: Ff {
                            inp: p.lin(&format!("{c}.in_proj"), true, Some(2 * dim), dim)?,
                            out: p.lin(&format!("{c}.out_proj"), true, Some(dim), dim)?,
                        },
                        kernel,
                        w: Arc::new(w),
                        mean: Arc::new(p.vec(&format!("{c}.weighted_mean.weights"), &[dim])?),
                        ff2: Ff::load(p, &format!("{q}.feed_forward2"), dim)?,
                    })
                } else {
                    None
                };
                let rel = p.vec(&format!("{a}.rel_pos.weight"), &[heads, pd, 2 * FREQS])?;
                let mean = p.vec(&format!("{a}.weighted_mean.weights"), &[heads * vd])?;
                let frames = 100.0 * p.scalar(&format!("{norm}.ballast_frames"))?.abs();
                let rms = p.scalar(&format!("{norm}.ballast_rms"))?;
                layers.push(ZapLayer {
                    ff1: Ff::load(p, &format!("{q}.feed_forward1"), dim)?,
                    heads,
                    qd,
                    pd,
                    in_norm: RmsNorm::load(p, &format!("{a}.in_norm"))?,
                    qkp: p.lin(
                        &format!("{a}.qkp_in_proj"),
                        true,
                        Some(heads * (2 * qd + pd)),
                        dim,
                    )?,
                    rel: Arc::new(rel),
                    vg: p.lin(&format!("{a}.vg_in_proj"), true, Some(3 * heads * vd), dim)?,
                    mean: Arc::new(mean),
                    out: p.lin(&format!("{a}.out_proj"), true, Some(dim), heads * vd)?,
                    conv,
                    scale: p.scalar(&format!("{norm}.scale"))?,
                    offset: p.scalar(&format!("{norm}.offset"))?,
                    ballast: frames,
                    ballast_sum: frames * rms * rms,
                    name: q,
                });
            }
            stacks.push(ZapStack {
                ds,
                dim,
                full,
                proj: Arc::new(p.vec(&format!("{base}.proj.weight"), &[dim, full])?),
                input_scale: p.scalar(&format!("{base}.input_scale"))?,
                residual: p.vec(&format!("{base}.residual_scales"), &[n + 1])?,
                layers,
                name: base,
            });
        }
        Ok(Zapformer {
            stacks,
            norm: RmsNorm::load(p, "encoder.out_norm")?,
            out_ds,
        })
    }

    fn build(&self, b: &mut Build, x: Id, t: usize) -> Id {
        let d0 = b.dims(x)[1];
        // whole groups of frames for every stack: the last frame repeated
        let last = b.input("last", &[t]);
        let mut x = b.g().gather_(x, last, 0);
        for st in &self.stacks {
            let n = t / st.ds;
            let w = b.param(&format!("{}.proj", st.name), &[st.dim, st.full], &st.proj);
            let wt = b.swap(w, &[1, 0]);
            let y = b.shape(x, &[n, st.full]);
            let y = b.g().mm(y, wt);
            let mut sum = b.times(y, st.residual[0]);
            let mut y = b.times(y, st.input_scale);
            let keys = b.input(&format!("key{}", st.ds), &[1, n, n]);
            for (layer, &r) in st.layers.iter().zip(&st.residual[1..]) {
                y = layer.build(b, y, keys);
                let part = b.times(y, r);
                sum = b.g().add(sum, part);
            }
            let y = b.g().mm(sum, w);
            let y = b.shape(y, &[t, d0]);
            x = b.g().add(x, y);
        }
        let x = b.shape(x, &[t / self.out_ds, d0 * self.out_ds]);
        self.norm.build(b, x)
    }
}

impl ZapLayer {
    fn build(&self, b: &mut Build, orig: Id, keys: Id) -> Id {
        let [t, dim] = b.dims(orig)[..] else {
            unreachable!("two axes")
        };
        let f = self.ff1.build(b, orig, silu);
        let mut x = b.g().add(orig, f);
        let a = self.attention(b, orig, x, keys, t);
        x = b.g().add(x, a);
        if let Some(c) = &self.conv {
            let y = c.build(b, x, &self.name);
            x = b.g().add(x, y);
            let f = c.ff2.build(b, x, silu);
            x = b.g().add(x, f);
        }
        let d = b.g().sub(x, orig);
        let d = b.times(d, 0.25);
        let x = b.g().add(orig, d);

        // scaled by the power of the frames so far, as if `ballast` frames came before them
        let run = b.power(x);
        let run = b.cumsum(run);
        let run = b.plus(run, self.ballast_sum);
        let run = b.scalar(BinaryOp::Max, run, 1e-12);
        let name = format!("{}.length{t}", self.name);
        let len = b.table(&name, &[t, 1], || {
            (0..t).map(|i| self.ballast + (i + 1) as f32).collect()
        });
        let m = b.g().div(len, run);
        let m = b.g().sqrt(m);
        let m = b.times(m, self.scale);
        let m = b.plus(m, self.offset);
        let x = b.g().mul(x, m);
        let s = Shape::new(&[t, dim], DType::F32);
        let op = Op::Clamp {
            min: -5.0,
            max: 5.0,
        };
        b.g().add_node(op, vec![x], s)
    }

    fn attention(&self, b: &mut Build, orig: Id, x: Id, keys: Id, t: usize) -> Id {
        let (h, qw) = (self.heads, self.heads * self.qd);
        let y = self.in_norm.build(b, orig);
        let y = b.lin(y, &self.qkp);
        let q = b.part(y, 1, 0, qw);
        let q = b.times(q, 1.0 / (self.qd as f32).sqrt());
        let q = b.heads(q, h);
        let k = b.part(y, 1, qw, qw);
        let k = b.heads(k, h);
        let k = b.swap(k, &[0, 2, 1]);
        let p = b.part(y, 1, 2 * qw, h * self.pd);
        let p = b.heads(p, h);
        let basis = b.table(&format!("basis{t}"), &[1, 2 * FREQS, 2 * t - 1], || {
            basis(t)
        });
        let dims = [h, self.pd, 2 * FREQS];
        let r = b.param(&format!("{}.rel_pos", self.name), &dims, &self.rel);
        let r = b.shape(r, &[h * self.pd, 2 * FREQS]);
        let basis = b.shape(basis, &[2 * FREQS, 2 * t - 1]);
        let r = b.g().mm(r, basis);
        let r = b.shape(r, &[h, self.pd, 2 * t - 1]);
        let r = b.g().mm(p, r);
        let r = b.by_lag(r, t);
        let s = b.g().mm(q, k);
        let s = b.g().add(s, r);
        let s = b.g().add(s, keys);
        let w = b.g().sm(s, -1);

        let y = b.lin(x, &self.vg);
        let vw = self.out.k;
        let v = b.part(y, 1, 0, vw);
        let g = b.part(y, 1, vw, vw);
        let g = b.sigmoid(g);
        let v = b.g().mul(v, g);
        let m = b.causal_mean(v, &format!("{}.mean", self.name), &self.mean);
        let o = b.attend(w, v, h);
        let o = b.g().add(o, m);
        let g = b.part(y, 1, 2 * vw, vw);
        let g = b.sigmoid(g);
        let o = b.g().mul(o, g);
        b.lin(o, &self.out)
    }
}

impl ZapConv {
    fn build(&self, b: &mut Build, x: Id, name: &str) -> Id {
        let [t, d] = b.dims(x)[..] else {
            unreachable!("two axes")
        };
        let y = b.times(x, 3.0);
        let y = b.lin(y, &self.io.inp);
        let g = b.part(y, 1, d, d);
        let g = b.sigmoid(g);
        let v = b.part(y, 1, 0, d);
        let m = b.causal_mean(v, &format!("{name}.conv.mean"), &self.mean);
        let pad = b.zeros(&[self.kernel - 1, d]);
        let c = b.g().concat_(vec![pad, v], 0);
        let c = b.swap(c, &[1, 0]);
        let c = b.shape(c, &[1, d, 1, t + self.kernel - 1]);
        let c = b.depthwise(c, &format!("{name}.conv"), self.kernel, 0, &self.w, None);
        let c = b.shape(c, &[d, t]);
        let c = b.swap(c, &[1, 0]);
        let y = b.g().add(c, m);
        let y = b.g().mul(y, g);
        let y = silu(b, y);
        b.lin(y, &self.io.out)
    }
}

/// The position basis: cosines and sines of `FREQS` frequencies averaged over triangles of
/// neighbouring ones, for lags `−(t − 1)..t`; 2 `FREQS` × lags.
fn basis(t: usize) -> Vec<f32> {
    let low = 0.001f64;
    let (lo, hi) = (low.ln(), (1.0 + low).ln());
    let f: Vec<f64> = (0..FREQS)
        .map(|k| match k {
            0 => 0.0,
            k => {
                let a = lo + (hi - lo) * k as f64 / (FREQS - 1) as f64;
                std::f64::consts::PI * (a.exp() - low)
            }
        })
        .collect();
    let n = 2 * t - 1;
    let mut out = vec![0.0; 2 * FREQS * n];
    for k in 0..FREQS {
        let below = if k == 0 { f[1] - f[0] } else { f[k] - f[k - 1] };
        let above = if k + 1 == FREQS {
            f[k] - f[k - 1]
        } else {
            f[k + 1] - f[k]
        };
        let area = 0.5 * (below + above);
        out[k * n + t - 1] = 1.0;
        for d in 1..t {
            let x = d as f64;
            let (at, a, z) = (f[k] * x, (f[k] - above) * x, (f[k] + below) * x);
            let mix = |f: fn(f64) -> f64| {
                let up = (f(at) - f(a)) / (above * x * x);
                let down = (f(at) - f(z)) / (below * x * x);
                ((up + down) / area) as f32
            };
            let (re, im) = (mix(f64::cos), mix(f64::sin));
            out[k * n + t - 1 + d] = re;
            out[k * n + t - 1 - d] = re;
            out[(FREQS + k) * n + t - 1 + d] = im;
            out[(FREQS + k) * n + t - 1 - d] = -im;
        }
    }
    out
}

// ------------------------------------------------------------------------------ decoder

/// The prediction network: a convolution over the last tokens, in some models with a second
/// gated one or an LSTM over all of them.
pub(crate) struct Decoder {
    pub dim: usize,
    /// Tokens it reads.
    pub context: usize,
    /// Width of the LSTM's states, 0 without.
    pub hidden: usize,
    conv: Floats,
    second: Option<Second>,
    lstm: Option<Lstm>,
    proj: Lin,
}

struct Second {
    k: usize,
    w: Floats,
    b: Floats,
    io: Ff,
    gate: f32,
}

struct Lstm {
    ih: Lin,
    hh: Lin,
    proj: Lin,
    gate: f32,
}

impl Decoder {
    pub fn load(p: &mut Pack, dim: usize) -> Result<Decoder> {
        ensure!(dim > 0 && dim.is_multiple_of(4), "a decoder {dim} wide");
        let context = p.c("context", 1, 16)?;
        let k2 = match p.cfg.contains_key("dec_conv2_k") {
            true => p.c("dec_conv2_k", 0, 16)?,
            false => 0,
        };
        let k1 = if k2 > 1 {
            context + 1 - k2.min(context)
        } else {
            context
        };
        ensure!(k2 <= context, "dec_conv2_k {k2} over {context} tokens");
        let second = if k2 > 1 {
            let n = "decoder.conv2";
            Some(Second {
                k: k2,
                w: Arc::new(p.vec(&format!("{n}_dw.weight"), &[dim, 1, k2])?),
                b: Arc::new(p.vec(&format!("{n}_dw.bias"), &[dim])?),
                io: Ff {
                    inp: p.lin(&format!("{n}_in"), true, Some(dim), dim)?,
                    out: p.lin(&format!("{n}_out"), false, Some(dim), dim / 2)?,
                },
                gate: p.scalar(&format!("{n}_gate.g"))?,
            })
        } else {
            None
        };
        let lstm = if p.has("decoder.lstm.weight_ih_l0") {
            let mut ih = p.matrix("decoder.lstm.weight_ih_l0", None, dim)?;
            let (n, h) = (ih.n, ih.n / 4);
            ensure!(n % 4 == 0, "an LSTM of {n} gates");
            let b = p.vec("decoder.lstm.bias_ih_l0", &[n])?;
            let c = p.vec("decoder.lstm.bias_hh_l0", &[n])?;
            ih.b = Some(Arc::new(b.iter().zip(&c).map(|(a, b)| a + b).collect()));
            Some(Lstm {
                ih,
                hh: p.matrix("decoder.lstm.weight_hh_l0", Some(n), h)?,
                proj: p.matrix("decoder.lstm_proj.weight", Some(dim), h)?,
                gate: p.scalar("decoder.lstm_gate_m.g")?,
            })
        } else {
            None
        };
        Ok(Decoder {
            dim,
            context,
            hidden: lstm.as_ref().map_or(0, |l| l.hh.k),
            conv: Arc::new(p.vec("decoder.conv.weight", &[dim, 4, k1])?),
            second,
            lstm,
            proj: p.lin("joiner.decoder_proj", true, None, dim)?,
        })
    }

    pub fn width(&self) -> usize {
        self.proj.n
    }

    /// One step for `n` hypotheses. Inputs: `emb` n × context × dim, `lang` 1 × dim, with an
    /// LSTM `h` and `c`. Outputs: projected for the joiner, before that and without the
    /// language, then the LSTM's new states.
    pub fn build(&self, n: usize, to: &Target) -> Result<Net> {
        let (d, c) = (self.dim, self.context);
        let mut b = Build::new("tinyasr_decoder");
        let emb = b.input("emb", &[n, c, d]);
        let x = b.swap(emb, &[2, 0, 1]);
        // hypotheses side by side as rows of an image: the kernel is one row high
        let x = b.shape(x, &[1, d, n, c]);
        let k1 = self.conv.len() / (4 * d);
        let one = [1, 1];
        let x = b.conv(x, "conv", [d, 4], [1, k1], one, [0, 0], &self.conv, None);
        let x = b.g().relu(x);
        let last = c - k1;
        let y = b.part(x, 3, last, 1);
        let rows = |b: &mut Build, x: Id| {
            let x = b.shape(x, &[d, n]);
            b.swap(x, &[1, 0])
        };
        let mut y = rows(&mut b, y);
        if let Some(s) = &self.second {
            let z = b.depthwise(x, "conv2", s.k, 0, &s.w, Some(&s.b));
            let z = rows(&mut b, z);
            let z = b.lin(z, &s.io.inp);
            let g = b.part(z, 1, d / 2, d / 2);
            let g = silu(&mut b, g);
            let z = b.part(z, 1, 0, d / 2);
            let z = b.g().mul(z, g);
            let z = b.lin(z, &s.io.out);
            let z = b.times(z, s.gate);
            y = b.g().add(y, z);
        }
        let mut state = vec![];
        if let Some(l) = &self.lstm {
            let h = self.hidden;
            let x = b.part(emb, 1, c - 1, 1);
            let x = b.shape(x, &[n, d]);
            let (ho, co) = (b.input("h", &[n, h]), b.input("c", &[n, h]));
            let g = b.lin(x, &l.ih);
            let r = b.lin(ho, &l.hh);
            let g = b.g().add(g, r);
            let (hn, cn) = gates(&mut b, g, co, h);
            let z = b.lin(hn, &l.proj);
            let z = b.times(z, l.gate);
            y = b.g().add(y, z);
            state = vec![hn, cn];
        }
        let lang = b.input("lang", &[1, d]);
        let z = b.g().add(y, lang);
        let z = b.lin(z, &self.proj);
        let mut out = vec![z, y];
        out.extend(state);
        b.finish(out, to)
    }
}

/// An LSTM's new states from its gates (input, forget, cell, output).
fn gates(b: &mut Build, g: Id, c: Id, h: usize) -> (Id, Id) {
    let i = b.part(g, 1, 0, h);
    let i = b.sigmoid(i);
    let f = b.part(g, 1, h, h);
    let f = b.sigmoid(f);
    let z = b.part(g, 1, 2 * h, h);
    let z = b.g().tanh(z);
    let o = b.part(g, 1, 3 * h, h);
    let o = b.sigmoid(o);
    let c = b.g().mul(c, f);
    let z = b.g().mul(z, i);
    let c = b.g().add(c, z);
    let y = b.g().tanh(c);
    (b.g().mul(y, o), c)
}

/// The joiner for `n` hypotheses on one frame. Inputs: `enc` 1 × width, `dec` n × width;
/// outputs: scores of `out`'s tokens and, in a TDT model, of the durations.
pub(crate) fn joiner(n: usize, out: &Lin, dur: Option<&Lin>, to: &Target) -> Result<Net> {
    let mut b = Build::new("tinyasr_joiner");
    let dec = b.input("dec", &[n, out.k]);
    let enc = b.input("enc", &[1, out.k]);
    let x = b.g().add(dec, enc);
    let x = b.g().tanh(x);
    let mut outs = vec![b.lin(x, out)];
    if let Some(d) = dur {
        outs.push(b.lin(x, d));
    }
    b.finish(outs, to)
}

// ------------------------------------------------------------------------------ end of turn

/// Whether the speaker has finished, from the last encoder frames and the decoder's output
/// after the last word.
pub(crate) struct Head {
    e: Lin,
    pos: Floats,
    att: Lin,
    d: Lin,
    out0: Lin,
    out2: Lin,
}

/// Encoder frames the head reads.
pub(crate) const HEAD_FRAMES: usize = 50;

impl Head {
    pub fn load(p: &mut Pack, enc: usize, dec: usize) -> Result<Option<Head>> {
        if !p.has("eou_head.e.0.weight") {
            return Ok(None);
        }
        let e = p.lin("eou_head.e.0", true, None, enc)?;
        let d = p.lin("eou_head.d.0", true, None, dec)?;
        let out0 = p.lin("eou_head.out.0", true, None, 2 * e.n + d.n)?;
        Ok(Some(Head {
            pos: Arc::new(p.vec("eou_head.pos", &[HEAD_FRAMES, e.n])?),
            att: p.lin("eou_head.att", true, Some(1), e.n)?,
            out2: p.lin("eou_head.out.2", true, Some(1), out0.n)?,
            e,
            d,
            out0,
        }))
    }

    /// Inputs: `enc` the last frames (at the end, zeros before them), `mask` what frames that
    /// are not there score, `dec` 1 × width. Output: a probability.
    pub fn build(&self, to: &Target) -> Result<Net> {
        let (n, h) = (HEAD_FRAMES, self.e.n);
        let mut b = Build::new("tinyasr_end_of_turn");
        let x = b.input("enc", &[n, self.e.k]);
        let x = b.lin(x, &self.e);
        let x = b.g().gelu(x);
        let p = b.param("pos", &[n, h], &self.pos);
        let x = b.g().add(x, p);
        let s = b.lin(x, &self.att);
        let mask = b.input("mask", &[n, 1]);
        let s = b.g().add(s, mask);
        let s = b.swap(s, &[1, 0]);
        let s = b.g().sm(s, -1);
        let pooled = b.g().mm(s, x);
        let last = b.part(x, 0, n - 1, 1);
        let d = b.input("dec", &[1, self.d.k]);
        let d = b.lin(d, &self.d);
        let d = b.g().gelu(d);
        let y = b.g().concat_(vec![pooled, last, d], 1);
        let y = b.lin(y, &self.out0);
        let y = b.g().gelu(y);
        let y = b.lin(y, &self.out2);
        let y = b.sigmoid(y);
        b.finish(vec![y], to)
    }
}

// ------------------------------------------------------------------------------ Silero VAD

/// Samples Silero VAD hears at a time, and those it hears again from before them.
pub(crate) const VAD_CHUNK: usize = 512;
pub(crate) const VAD_CONTEXT: usize = 64;
/// Its LSTM's width.
pub(crate) const VAD_HIDDEN: usize = 128;

/// The 16 kHz half of `silero_vad.onnx` (v5 or v6). Inputs: `x` context and chunk, `h`, `c`;
/// outputs: P(speech), `h`, `c`.
pub(crate) fn silero(file: &[u8], to: &Target) -> Result<Net> {
    let onnx = onnx::Graph::parse(file).map_err(|e| anyhow!(e))?;
    let prefix = ["16k/", "If_0_then_branch__Inline_0__"]
        .into_iter()
        .find(|p| {
            onnx.tensors
                .contains_key(&format!("{p}stft.forward_basis_buffer"))
        })
        .ok_or_else(|| anyhow!("not Silero VAD v5 or v6"))?;
    let w = |name: &str, n: usize| -> Result<Floats> {
        let t = onnx.tensor(&format!("{prefix}{name}"));
        let v = t.map_err(|e| anyhow!("{e}: {name}"))?.f32s();
        ensure!(v.len() == n, "{name} has {} values, expected {n}", v.len());
        Ok(Arc::new(v))
    };
    let mut b = Build::new("silero_vad");
    let n = VAD_CONTEXT + VAD_CHUNK;
    let x = b.input("x", &[1, n]);
    // the end mirrored
    let idx = b.table("mirror", &[n + 64], || {
        (0..n + 64).map(|i| i.min(2 * n - 2 - i) as f32).collect()
    });
    let x = b.g().gather_(x, idx, 1);
    let x = b.shape(x, &[1, 1, 1, n + 64]);
    let s = w("stft.forward_basis_buffer", 258 * 256)?;
    let x = b.conv(x, "stft", [258, 1], [1, 256], [1, 128], [0, 0], &s, None);
    let x = b.g().mul(x, x);
    let (re, im) = (b.part(x, 1, 0, 129), b.part(x, 1, 129, 129));
    let x = b.g().add(re, im);
    let mut x = b.g().sqrt(x);
    let layers = [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)];
    for (i, (cin, cout, stride)) in layers.into_iter().enumerate() {
        let name = format!("encoder.{i}.reparam_conv");
        let k = w(&format!("{name}.weight"), cout * cin * 3)?;
        let bias = w(&format!("{name}.bias"), cout)?;
        x = b.conv(
            x,
            &name,
            [cout, cin],
            [1, 3],
            [1, stride],
            [0, 1],
            &k,
            Some(&bias),
        );
        x = b.g().relu(x);
    }
    let h = VAD_HIDDEN;
    let x = b.shape(x, &[1, h]);
    let lin = |name: &str, n: usize, bias: Option<Floats>| -> Result<Lin> {
        let v = w(name, n * h)?;
        let mut t = vec![0.0; n * h];
        for r in 0..n {
            for c in 0..h {
                t[c * n + r] = v[r * h + c];
            }
        }
        Ok(Lin {
            name: name.to_string(),
            n,
            k: h,
            w: Weight::F32(Arc::new(t)),
            b: bias,
        })
    };
    let bias = w("decoder.rnn.bias_ih", 4 * h)?;
    let more = w("decoder.rnn.bias_hh", 4 * h)?;
    let bias = bias.iter().zip(&*more).map(|(a, b)| a + b).collect();
    let ih = lin("decoder.rnn.weight_ih", 4 * h, Some(Arc::new(bias)))?;
    let hh = lin("decoder.rnn.weight_hh", 4 * h, None)?;
    let end = w("decoder.decoder.2.bias", 1)?;
    let out = lin("decoder.decoder.2.weight", 1, Some(end))?;
    let (ho, co) = (b.input("h", &[1, h]), b.input("c", &[1, h]));
    let g = b.lin(x, &ih);
    let r = b.lin(ho, &hh);
    let g = b.g().add(g, r);
    let (hn, cn) = gates(&mut b, g, co, h);
    let y = b.g().relu(hn);
    let y = b.lin(y, &out);
    let y = b.sigmoid(y);
    b.finish(vec![y, hn, cn], to)
}
