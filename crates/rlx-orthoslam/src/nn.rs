// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Shared network plumbing of the three matchers: PyTorch checkpoints read
//! natively with `rlx-torch-ckpt`, a HIR builder with named parameters and the
//! layers they have in common (convolutions, linear layers, norms, attention).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::attach_built_params;
use rlx_flow::CompileProfile;
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, HirGraphExt, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

pub fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

/// A checkpoint as name -> (row-major f32 data, shape); every on-disk dtype
/// (f32, bf16, f16, i64) is converted to f32.
pub struct Weights {
    tensors: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl Weights {
    /// A `torch.save` state dict.
    pub fn load(path: &Path) -> Result<Self> {
        let model = rlx_torch_ckpt::PtModel::open(path)
            .with_context(|| format!("opening checkpoint {}", path.display()))?;
        let mut tensors = HashMap::new();
        for name in model.names() {
            let t = model.tensor(&name)?;
            tensors.insert(name, (t.data, t.shape));
        }
        Ok(Self { tensors })
    }

    pub fn from_tensors(tensors: HashMap<String, (Vec<f32>, Vec<usize>)>) -> Self {
        Self { tensors }
    }

    /// Renames every key containing `from` (checkpoint layout variants).
    pub fn rename_infix(&mut self, from: &str, to: &str) {
        let keys: Vec<String> = self
            .tensors
            .keys()
            .filter(|k| k.contains(from))
            .cloned()
            .collect();
        for k in keys {
            let v = self.tensors.remove(&k).unwrap();
            self.tensors.insert(k.replace(from, to), v);
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn get(&self, key: &str) -> Result<&(Vec<f32>, Vec<usize>)> {
        self.tensors
            .get(key)
            .ok_or_else(|| anyhow!("missing checkpoint tensor {key}"))
    }

    pub fn insert(&mut self, key: &str, data: Vec<f32>, shape: Vec<usize>) {
        self.tensors.insert(key.to_string(), (data, shape));
    }

    pub fn scalar(&self, key: &str) -> Result<f32> {
        Ok(self.get(key)?.0[0])
    }

    /// `[out, in]` matrix as rows.
    pub fn matrix(&self, key: &str) -> Result<(&[f32], usize, usize)> {
        let (d, s) = self.get(key)?;
        Ok((d, s[0], s[1..].iter().product()))
    }
}

/// Compiles a graph for inference and binds its parameters.
pub fn compile(graph: Graph, params: HashMap<String, Vec<f32>>, device: Device) -> CompiledGraph {
    let opts = compile_options_for_profile(&CompileProfile::encoder(), device);
    let mut g = Session::new(device).compile_with(graph, &opts);
    attach_built_params(&mut g, params, &[]);
    g
}

/// Row-major `[out, in]` interpolation matrix of PyTorch's bilinear resize
/// (no antialiasing), `align_corners` either way.
pub fn interp_matrix_ac(input: usize, output: usize, align_corners: bool) -> Vec<f32> {
    let mut m = vec![0f32; output * input];
    for o in 0..output {
        let src = if align_corners {
            if output > 1 {
                o as f64 * (input - 1) as f64 / (output - 1) as f64
            } else {
                0.0
            }
        } else {
            ((o as f64 + 0.5) * input as f64 / output as f64 - 0.5).max(0.0)
        };
        let i0 = (src.floor() as usize).min(input - 1);
        let i1 = (i0 + 1).min(input - 1);
        let l1 = (src - i0 as f64) as f32;
        m[o * input + i0] += 1.0 - l1;
        m[o * input + i1] += l1;
    }
    m
}

/// [`interp_matrix_ac`] with `align_corners=False`.
pub fn interp_matrix(input: usize, output: usize) -> Vec<f32> {
    interp_matrix_ac(input, output, false)
}

pub fn transpose(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; m.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = m[r * cols + c];
        }
    }
    t
}

/// HIR builder with named parameters.
pub(crate) struct Builder<'w> {
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    /// One node per parameter name: weights shared by both images (and by
    /// repeated layers) must not create duplicate, unbound parameters.
    nodes: HashMap<String, HirNodeId>,
    pub w: &'w Weights,
    consts: usize,
}

impl<'w> Builder<'w> {
    pub fn new(name: &str, w: &'w Weights) -> Self {
        Self {
            hir: HirModule::new(name),
            params: HashMap::new(),
            nodes: HashMap::new(),
            w,
            consts: 0,
        }
    }

    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn input(&mut self, name: &str, dims: &[usize]) -> HirNodeId {
        self.g().input(name, f32s(dims))
    }

    pub fn param(&mut self, name: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        debug_assert_eq!(data.len(), dims.iter().product::<usize>());
        if let Some(&id) = self.nodes.get(name) {
            return id;
        }
        let id = self.g().param(name, f32s(dims));
        self.params.insert(name.to_string(), data);
        self.nodes.insert(name.to_string(), id);
        id
    }

    pub fn constant(&mut self, tag: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        self.consts += 1;
        let name = format!("const.{tag}.{}", self.consts);
        self.param(&name, data, dims)
    }

    pub fn scalar(&mut self, tag: &str, v: f32) -> HirNodeId {
        self.constant(tag, vec![v], &[1])
    }

    /// Checkpoint tensor `key` with the expected shape.
    pub fn weight(&mut self, key: &str, dims: &[usize]) -> Result<HirNodeId> {
        let (data, shape) = self.w.get(key)?;
        ensure!(
            shape.iter().product::<usize>() == dims.iter().product::<usize>(),
            "{key}: {shape:?} vs {dims:?}"
        );
        Ok(self.param(key, data.clone(), dims))
    }

    /// Transposed linear weight `W^T` (`[in, out]`) of a `[out, in]` checkpoint tensor.
    pub fn weight_t(&mut self, key: &str) -> Result<(HirNodeId, usize, usize)> {
        let (data, shape) = self.w.get(key)?;
        let (out, inp) = (shape[0], shape[1..].iter().product::<usize>());
        Ok((
            self.param(&format!("{key}.T"), transpose(data, out, inp), &[inp, out]),
            inp,
            out,
        ))
    }

    pub fn finish(self) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
        rlx_core::flow_util::graph_from_hir(self.hir, self.params)
    }

    // -------------------------------------------------------- NCHW layers

    /// `Conv2d(prefix)` with optional bias on `[1, c, h, w]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &mut self,
        x: HirNodeId,
        prefix: &str,
        (c, h, w): (usize, usize, usize),
        out_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
        bias: bool,
    ) -> Result<(HirNodeId, (usize, usize, usize))> {
        let wid = self.weight(&format!("{prefix}.weight"), &[out_c, c / groups, k, k])?;
        let b = if bias {
            Some(self.weight(&format!("{prefix}.bias"), &[out_c])?)
        } else {
            None
        };
        Ok(self.conv_with(x, wid, b, (c, h, w), out_c, k, stride, pad, groups))
    }

    /// Convolution with given weight and bias nodes.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_with(
        &mut self,
        x: HirNodeId,
        wid: HirNodeId,
        bias: Option<HirNodeId>,
        (_c, h, w): (usize, usize, usize),
        out_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
    ) -> (HirNodeId, (usize, usize, usize)) {
        let (oh, ow) = (
            (h + 2 * pad - k) / stride + 1,
            (w + 2 * pad - k) / stride + 1,
        );
        let mut y = self.g().conv2d(
            x,
            wid,
            [k, k],
            [stride, stride],
            [pad, pad],
            groups,
            f32s(&[1, out_c, oh, ow]),
        );
        if let Some(b) = bias {
            let b4 = self.g().reshape_(b, vec![1, out_c as i64, 1, 1]);
            y = self.g().add(y, b4);
        }
        (y, (out_c, oh, ow))
    }

    /// `Conv2d(prefix)` followed by an eval-mode `BatchNorm2d(bn)`, folded
    /// into the convolution's weight and bias.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_bn(
        &mut self,
        x: HirNodeId,
        prefix: &str,
        bn: &str,
        s: (usize, usize, usize),
        out_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
        eps: f32,
    ) -> Result<(HirNodeId, (usize, usize, usize))> {
        let (w, _) = self.w.get(&format!("{prefix}.weight"))?;
        let b = self
            .w
            .get(&format!("{prefix}.bias"))
            .ok()
            .map(|t| t.0.clone());
        let (scale, shift) = self.bn_affine(bn, out_c, eps)?;
        let per = w.len() / out_c;
        let mut wf = w.clone();
        let mut bf = vec![0f32; out_c];
        for o in 0..out_c {
            for v in &mut wf[o * per..(o + 1) * per] {
                *v *= scale[o];
            }
            bf[o] = b.as_ref().map_or(0.0, |b| b[o]) * scale[o] + shift[o];
        }
        let wid = self.param(
            &format!("{prefix}.weight.bn"),
            wf,
            &[out_c, s.0 / groups, k, k],
        );
        let bid = self.param(&format!("{prefix}.bias.bn"), bf, &[out_c]);
        Ok(self.conv_with(x, wid, Some(bid), s, out_c, k, stride, pad, groups))
    }

    /// Eval-mode batch norm as `x * scale + shift`.
    pub fn bn_affine(&self, bn: &str, c: usize, eps: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = &self.w.get(&format!("{bn}.weight"))?.0;
        let b = &self.w.get(&format!("{bn}.bias"))?.0;
        let m = &self.w.get(&format!("{bn}.running_mean"))?.0;
        let v = &self.w.get(&format!("{bn}.running_var"))?.0;
        let scale: Vec<f32> = (0..c).map(|i| g[i] / (v[i] + eps).sqrt()).collect();
        let shift: Vec<f32> = (0..c).map(|i| b[i] - m[i] * scale[i]).collect();
        Ok((scale, shift))
    }

    /// Channel LayerNorm of NCHW.
    pub fn ln2d(&mut self, x: HirNodeId, prefix: &str, c: usize, eps: f32) -> Result<HirNodeId> {
        let g = self.weight(&format!("{prefix}.weight"), &[c])?;
        let b = self.weight(&format!("{prefix}.bias"), &[c])?;
        Ok(self.g().layer_norm2d(x, g, b, eps))
    }

    /// Bilinear resize (no antialiasing) of `[1, c, h, w]` to `(oh, ow)` as
    /// two interpolation matmuls.
    pub fn resize(
        &mut self,
        x: HirNodeId,
        (c, h, w): (usize, usize, usize),
        (oh, ow): (usize, usize),
        align_corners: bool,
    ) -> HirNodeId {
        let uw = interp_matrix_ac(w, ow, align_corners);
        let uh = interp_matrix_ac(h, oh, align_corners);
        let uw = self.constant("upw", transpose(&uw, ow, w), &[w, ow]);
        let uh = self.constant("uph", transpose(&uh, oh, h), &[h, oh]);
        let mut g = self.g();
        let x = g.reshape_(x, vec![(c * h) as i64, w as i64]);
        let x = g.mm(x, uw);
        let x = g.reshape_(x, vec![c as i64, h as i64, ow as i64]);
        let x = g.transpose_(x, vec![0, 2, 1]);
        let x = g.reshape_(x, vec![(c * ow) as i64, h as i64]);
        let x = g.mm(x, uh);
        let x = g.reshape_(x, vec![c as i64, ow as i64, oh as i64]);
        let x = g.transpose_(x, vec![0, 2, 1]);
        g.reshape_(x, vec![1, c as i64, oh as i64, ow as i64])
    }

    /// [`Builder::resize`] with `align_corners=False`.
    pub fn upsample(
        &mut self,
        x: HirNodeId,
        s: (usize, usize, usize),
        o: (usize, usize),
    ) -> HirNodeId {
        self.resize(x, s, o, false)
    }

    /// Tokens `[h * w, c]` -> NCHW `[1, c, h, w]`.
    pub fn tokens_to_nchw(&mut self, x: HirNodeId, (c, h, w): (usize, usize, usize)) -> HirNodeId {
        let mut g = self.g();
        let x = g.transpose_(x, vec![1, 0]);
        g.reshape_(x, vec![1, c as i64, h as i64, w as i64])
    }

    /// NCHW `[1, c, h, w]` -> tokens `[h * w, c]`.
    pub fn nchw_to_tokens(&mut self, x: HirNodeId, (c, h, w): (usize, usize, usize)) -> HirNodeId {
        let mut g = self.g();
        let x = g.reshape_(x, vec![c as i64, (h * w) as i64]);
        g.transpose_(x, vec![1, 0])
    }

    // -------------------------------------------------------- token layers

    /// `Linear(prefix)` on `[n, in]`.
    pub fn linear(&mut self, x: HirNodeId, prefix: &str, bias: bool) -> Result<(HirNodeId, usize)> {
        let (wt, _, out) = self.weight_t(&format!("{prefix}.weight"))?;
        let mut y = self.g().mm(x, wt);
        if bias {
            let b = self.weight(&format!("{prefix}.bias"), &[out])?;
            y = self.g().add(y, b);
        }
        Ok((y, out))
    }

    pub fn ln(&mut self, x: HirNodeId, prefix: &str, c: usize, eps: f32) -> Result<HirNodeId> {
        let g = self.weight(&format!("{prefix}.weight"), &[c])?;
        let b = self.weight(&format!("{prefix}.bias"), &[c])?;
        Ok(self.g().ln(x, g, b, eps))
    }

    /// Unmasked multi-head attention of `q [n, H*D]`, `k`, `v [m, H*D]`
    /// (head-major channels) -> `[n, H*D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        n: usize,
        m: usize,
        heads: usize,
        head_dim: usize,
    ) -> HirNodeId {
        let mut g = self.g();
        let q = g.reshape_(q, vec![1, n as i64, heads as i64, head_dim as i64]);
        let k = g.reshape_(k, vec![1, m as i64, heads as i64, head_dim as i64]);
        let v = g.reshape_(v, vec![1, m as i64, heads as i64, head_dim as i64]);
        let o = g.attention_kind(
            q,
            k,
            v,
            heads,
            head_dim,
            MaskKind::None,
            f32s(&[1, n, heads, head_dim]),
        );
        g.reshape_(o, vec![n as i64, (heads * head_dim) as i64])
    }

    /// `x` rounded to the nearest `bfloat16` (8 significant bits), kept in
    /// f32: Veltkamp's split `c = (2^16 + 1) x`, `hi = c - (c - x)` (a
    /// `Cast` round trip is folded away by the compiler).
    pub fn round_bf16(&mut self, x: HirNodeId) -> HirNodeId {
        let k = self.scalar("veltkamp", 65537.0);
        let mut g = self.g();
        let c = g.mul(x, k);
        let d = g.sub(c, x);
        g.sub(c, d)
    }

    /// [`Builder::rope_half`] in `bfloat16` arithmetic (RoMa v2 `apply_rope`
    /// with a `bf16` table: q and k are cast to the table's dtype, every
    /// product and the sum are rounded).
    pub fn rope_half_bf16(
        &mut self,
        t: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        n: usize,
        heads: usize,
        head_dim: usize,
    ) -> HirNodeId {
        let half = head_dim / 2;
        let t = self.round_bf16(t);
        let t = self
            .g()
            .reshape_(t, vec![n as i64, heads as i64, head_dim as i64]);
        let (x1, x2) = {
            let mut g = self.g();
            (g.narrow_(t, 2, 0, half), g.narrow_(t, 2, half, half))
        };
        let nx2 = self.g().neg(x2);
        let rot = self.g().concat_(vec![nx2, x1], 2);
        let a = self.g().mul(t, cos);
        let a = self.round_bf16(a);
        let b = self.g().mul(rot, sin);
        let b = self.round_bf16(b);
        let y = self.g().add(a, b);
        let y = self.round_bf16(y);
        self.g()
            .reshape_(y, vec![n as i64, (heads * head_dim) as i64])
    }

    /// Half-split rotary encoding `t cos + rotate_half(t) sin` (DINOv3 /
    /// RoMa v2 `rope_apply`) on `[n, H, D]` with tables `[n, 1, D]`.
    pub fn rope_half(
        &mut self,
        t: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        n: usize,
        heads: usize,
        head_dim: usize,
    ) -> HirNodeId {
        let half = head_dim / 2;
        let mut g = self.g();
        let t = g.reshape_(t, vec![n as i64, heads as i64, head_dim as i64]);
        let x1 = g.narrow_(t, 2, 0, half);
        let x2 = g.narrow_(t, 2, half, half);
        let nx2 = g.neg(x2);
        let rot = g.concat_(vec![nx2, x1], 2);
        let a = g.mul(t, cos);
        let b = g.mul(rot, sin);
        let y = g.add(a, b);
        g.reshape_(y, vec![n as i64, (heads * head_dim) as i64])
    }
}

/// Checks that a checkpoint holds `key` with a helpful error.
pub fn require(w: &Weights, key: &str, what: &str) -> Result<()> {
    w.get(key)
        .map(|_| ())
        .with_context(|| format!("{what} checkpoint without {key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_rows_sum_to_one() {
        for ac in [false, true] {
            for (i, o) in [(20, 80), (1280, 640), (7, 3), (5, 1)] {
                let m = interp_matrix_ac(i, o, ac);
                for r in 0..o {
                    let s: f32 = m[r * i..(r + 1) * i].iter().sum();
                    assert!((s - 1.0).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
mod bf16 {
    use super::*;

    #[test]
    fn bf16_round_trip_rounds() {
        let w = Weights::from_tensors(HashMap::new());
        let mut b = Builder::new("probe", &w);
        let x = b.input("x", &[4]);
        let y = b.round_bf16(x);
        b.g().set_outputs(vec![y]);
        let (g, p) = b.finish().unwrap();
        let mut c = compile(g, p, Device::Cpu);
        let v = [1.0f32 + 3.0 / 256.0, 1.001, -2.5, 100.3];
        let out = c.run(&[("x", &v)]).remove(0);
        for (a, b) in v.iter().zip(&out) {
            assert_eq!(crate::vit::round_bf16(*a), *b, "{a}");
        }
    }
}
