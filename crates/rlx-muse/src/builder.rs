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

//! Graph construction shared by the text trunk and the two encoders: named
//! weights bound once, linears kept packed where the backend reads them.

use crate::source::MuseSource;
use anyhow::{Result, anyhow, bail};
use rlx_core::weight_loader::{dequant_matmul_supported, ggml_type_to_quant_scheme};
use rlx_gguf::GgmlType;
use rlx_ir::quant::QuantScheme;
use rlx_runtime::{CompiledGraph, Device};
use rlx_tensor::{DType, Graph, GraphScope, Shape, Tensor, rlx_expr};
use std::collections::HashMap;

/// Which stored types stay packed in the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packing {
    /// BF16 weights as 2-byte blobs. Metal has a GEMV for them; the CPU reads
    /// them slower than f32, and MLX does not lower them.
    pub bf16: bool,
    /// BF16 expert banks (`DequantGroupedMatMul`): CPU and Metal.
    pub bf16_banks: bool,
    /// Q4_1, which only some backends dequantize.
    pub q4_1: bool,
    /// Attention as one op that reads each K / V head from all its query heads
    /// and stores no scores: 16 MB per prompt token at 32K otherwise. CUDA.
    pub shared_kv_attention: bool,
}

impl Packing {
    pub fn for_device(d: Device) -> Self {
        let cpu_or_metal = matches!(d, Device::Cpu | Device::Metal);
        Self {
            bf16: d == Device::Metal,
            bf16_banks: cpu_or_metal,
            q4_1: cpu_or_metal || d == Device::Mlx,
            shared_kv_attention: d == Device::Cuda,
        }
    }

    fn linear(self, t: GgmlType) -> Option<QuantScheme> {
        match t {
            GgmlType::BF16 => self.bf16.then_some(QuantScheme::GgufBF16),
            GgmlType::Q4_1 => self.q4_1.then_some(QuantScheme::GgufQ4_1),
            _ => ggml_type_to_quant_scheme(t).filter(|&s| dequant_matmul_supported(s)),
        }
    }

    /// Bytes [`Gb::lin`] and the norms bind for a stored tensor.
    pub fn bound_bytes(self, info: &crate::source::Info) -> Result<usize> {
        match self.linear(info.dtype) {
            Some(_) if info.shape.len() == 2 => info.bytes(),
            _ => Ok(info.shape.iter().product::<usize>() * 4),
        }
    }

    pub fn bank(self, t: GgmlType) -> Option<QuantScheme> {
        match t {
            GgmlType::BF16 => self.bf16_banks.then_some(QuantScheme::GgufBF16),
            _ => ggml_type_to_quant_scheme(t),
        }
    }
}

/// An expert bank as a graph value.
#[derive(Clone)]
pub enum Bank {
    /// `[E, in, out]` f32.
    Dense(Tensor),
    Packed {
        wq: Tensor,
        scheme: QuantScheme,
        out: usize,
        /// Per-expert factor, `[E]`.
        factor: Option<Tensor>,
    },
}

impl Bank {
    /// `W[e_r] · x_r` for every row `r`.
    pub fn issue(&self, x: &Tensor, eidx: &Tensor) -> Tensor {
        match self {
            Bank::Dense(w) => x.grouped_matmul(w, eidx),
            Bank::Packed {
                wq,
                scheme,
                out,
                factor,
            } => {
                let y = x.dequant_grouped_matmul(wq, eidx, *scheme, *out);
                match factor {
                    None => y,
                    Some(f) => {
                        let col = [dims(&y)[0] as i64, 1];
                        rlx_expr!(y * f.gather(eidx, 0).reshape(~col))
                    }
                }
            }
        }
    }
}

pub fn dims(t: &Tensor) -> Vec<usize> {
    t.shape().dims().iter().map(|d| d.unwrap_static()).collect()
}

pub fn f32s(d: &[usize]) -> Shape {
    Shape::new(d, DType::F32)
}

#[derive(Clone)]
enum Linear {
    Dense(Tensor),
    Packed(Tensor, QuantScheme, usize, Option<f32>),
}

/// A finished graph with the weights it binds.
pub struct Built {
    pub graph: Graph,
    pub params: HashMap<String, Vec<f32>>,
    /// Packed blobs: param name → canonical key, read at upload.
    pub packed: Vec<(String, String)>,
}

pub struct Gb<'a> {
    pub s: GraphScope,
    src: &'a MuseSource,
    packing: Packing,
    params: HashMap<String, Vec<f32>>,
    packed: Vec<(String, String)>,
    values: HashMap<String, Tensor>,
    inputs: HashMap<String, Tensor>,
    linears: HashMap<String, Linear>,
    /// Sibling projections fused into one weight, with their widths.
    fused: HashMap<String, (Tensor, Vec<usize>)>,
}

impl<'a> Gb<'a> {
    pub fn new(name: &str, src: &'a MuseSource, packing: Packing) -> Self {
        Self {
            s: GraphScope::new(name),
            src,
            packing,
            params: HashMap::new(),
            packed: Vec::new(),
            values: HashMap::new(),
            inputs: HashMap::new(),
            linears: HashMap::new(),
            fused: HashMap::new(),
        }
    }

    pub fn finish(mut self, outputs: &[&Tensor]) -> Built {
        self.s
            .set_outputs(outputs.iter().map(|t| t.id()).collect::<Vec<_>>());
        Built {
            graph: self.s.finish(),
            params: self.params,
            packed: self.packed,
        }
    }

    pub fn declare(&mut self, name: &str, shape: &[usize]) -> Tensor {
        let t = self.s.input(name, f32s(shape));
        self.inputs.insert(name.to_string(), t.clone());
        t
    }

    pub fn input(&self, name: &str) -> Result<Tensor> {
        self.inputs
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("muse: input `{name}` not declared"))
    }

    /// Rank-0 constant.
    pub fn c(&mut self, v: f32) -> Tensor {
        let key = format!("#c{}", v.to_bits());
        if let Some(t) = self.values.get(&key) {
            return t.clone();
        }
        let t = self.s.scalar(v as f64);
        self.values.insert(key, t.clone());
        t
    }

    /// An f32 param of `data`, bound once under `name`.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    pub fn synth(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> Tensor {
        if let Some(t) = self.values.get(name) {
            return t.clone();
        }
        let t = self.s.param(name, f32s(shape));
        self.params.insert(name.to_string(), data);
        self.values.insert(name.to_string(), t.clone());
        t
    }

    /// Canonical weight `key` as stored.
    pub fn w(&mut self, key: &str) -> Result<Tensor> {
        if let Some(t) = self.values.get(key) {
            return Ok(t.clone());
        }
        let (data, shape) = self.src.tensor(key)?;
        Ok(self.synth(key, data, &shape))
    }

    /// `x · Wᵀ` for the `[out, in]` weight `key`.
    pub fn lin(&mut self, key: &str, x: &Tensor) -> Result<Tensor> {
        let l = match self.linears.get(key) {
            Some(l) => l.clone(),
            None => {
                let l = self.load_linear(key)?;
                self.linears.insert(key.to_string(), l.clone());
                l
            }
        };
        Ok(match l {
            Linear::Dense(w) => rlx_expr!(x @ w),
            Linear::Packed(wq, scheme, out, factor) => {
                let y = x.dequant_matmul(&wq, scheme, out);
                match factor {
                    None => y,
                    Some(f) => {
                        let f = self.c(f);
                        rlx_expr!(y * f)
                    }
                }
            }
        })
    }

    fn load_linear(&mut self, key: &str) -> Result<Linear> {
        let info = self.src.info(key)?;
        let [out, inp] = info.shape[..] else {
            bail!("muse: `{key}` is {:?}, expected a matrix", info.shape);
        };
        if let Some(scheme) = self.packing.linear(info.dtype) {
            let name = format!("{key}#q");
            let wq = self.s.param(&name, Shape::new(&[info.bytes()?], DType::U8));
            self.packed.push((name, key.to_string()));
            let factor = self.src.factor(key)?.map(|f| f[0]);
            return Ok(Linear::Packed(wq, scheme, out, factor));
        }
        let (data, _) = self.src.tensor(key)?;
        Ok(Linear::Dense(self.synth(
            &format!("{key}#t"),
            transpose(&data, out, inp),
            &[inp, out],
        )))
    }

    /// `x · Wᵀ` for several weights reading one `x`. Dense ones are bound as a
    /// single `[in, Σ out]` weight: the compiler's sibling fusion would build
    /// that matrix inside every executable, a copy the weight-sharing scope
    /// cannot share.
    pub fn lin_many(&mut self, keys: &[String], x: &Tensor) -> Result<Vec<Tensor>> {
        let mut dense = Vec::new();
        for k in keys {
            if self.packing.linear(self.src.info(k)?.dtype).is_none() {
                dense.push(k.clone());
            }
        }
        if dense.len() < 2 {
            return keys.iter().map(|k| self.lin(k, x)).collect();
        }
        let name = format!("{}#cat", dense.join("+"));
        if !self.fused.contains_key(&name) {
            let parts = dense
                .iter()
                .map(|k| self.src.tensor(k))
                .collect::<Result<Vec<_>>>()?;
            let inp = parts[0].1[1];
            if parts.iter().any(|(_, s)| s.len() != 2 || s[1] != inp) {
                bail!("muse: {dense:?} read inputs of different widths");
            }
            let widths: Vec<usize> = parts.iter().map(|(_, s)| s[0]).collect();
            let rows: Vec<f32> = parts.into_iter().flat_map(|(d, _)| d).collect();
            let total = widths.iter().sum();
            let t = self.synth(&name, transpose(&rows, total, inp), &[inp, total]);
            self.fused.insert(name.clone(), (t, widths));
        }
        let (w, widths) = self.fused[&name].clone();
        let y = rlx_expr!(x @ w);
        let axis = dims(&y).len() - 1;
        let mut parts = HashMap::new();
        let mut at = 0;
        for (k, &n) in dense.iter().zip(&widths) {
            parts.insert(k.clone(), y.narrow(axis, at, n));
            at += n;
        }
        keys.iter()
            .map(|k| match parts.remove(k) {
                Some(t) => Ok(t),
                None => self.lin(k, x),
            })
            .collect()
    }

    /// Expert bank `key`, `[E, out, in]`.
    pub fn bank(&mut self, key: &str) -> Result<Bank> {
        let info = self.src.info(key)?;
        let [e, out, inp] = info.shape[..] else {
            bail!("muse: bank `{key}` is {:?}", info.shape);
        };
        if let Some(scheme) = self.packing.bank(info.dtype) {
            let name = format!("{key}#q");
            let wq = self.s.param(&name, Shape::new(&[info.bytes()?], DType::U8));
            self.packed.push((name, key.to_string()));
            let factor = self
                .src
                .factor(key)?
                .map(|f| self.synth(&format!("{key}#f"), f, &[e]));
            return Ok(Bank::Packed {
                wq,
                scheme,
                out,
                factor,
            });
        }
        let (data, _) = self.src.tensor(key)?;
        let per = out * inp;
        let t: Vec<f32> = data
            .chunks(per)
            .flat_map(|x| transpose(x, out, inp))
            .collect();
        Ok(Bank::Dense(self.synth(
            &format!("{key}#t"),
            t,
            &[e, inp, out],
        )))
    }

    /// A bank of `slots` experts whose bytes the host writes before every run:
    /// packed, or (`F32`) dense `[slots, in, out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn slot_bank(
        &mut self,
        name: &str,
        dtype: GgmlType,
        slots: usize,
        bytes: usize,
        (out, inp): (usize, usize),
        factor: Tensor,
    ) -> Result<Bank> {
        if dtype == GgmlType::F32 {
            let sh = Shape::new(&[slots, inp, out], DType::F32);
            return Ok(Bank::Dense(self.s.param(name, sh)));
        }
        let scheme = self.packing.bank(dtype).ok_or_else(|| {
            anyhow!("muse: {dtype:?} experts cannot be paged on this backend (no packed kernel)")
        })?;
        Ok(Bank::Packed {
            wq: self.s.param(name, Shape::new(&[slots * bytes], DType::U8)),
            scheme,
            out,
            factor: Some(factor),
        })
    }

    /// RMS norm over the last axis with gain `g` (`None` = 1).
    pub fn rms(&mut self, x: &Tensor, g: Option<&Tensor>, eps: f32) -> Tensor {
        let w = *dims(x).last().unwrap();
        let zero = self.synth(&format!("#zeros{w}"), vec![0.0; w], &[w]);
        let g = match g {
            Some(g) => g.clone(),
            None => self.synth(&format!("#ones{w}"), vec![1.0; w], &[w]),
        };
        rlx_expr!(x.rms_norm(g, zero, ~eps))
    }

    pub fn rms_w(&mut self, key: &str, x: &Tensor, eps: f32) -> Result<Tensor> {
        let g = self.w(key)?;
        Ok(self.rms(x, Some(&g), eps))
    }
}

pub fn transpose(d: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut o = vec![0f32; r * c];
    // Blocked: the vocabulary-sized matrices do not fit any cache.
    const B: usize = 64;
    for i0 in (0..r).step_by(B) {
        for j0 in (0..c).step_by(B) {
            for i in i0..(i0 + B).min(r) {
                for j in j0..(j0 + B).min(c) {
                    o[j * r + i] = d[i * c + j];
                }
            }
        }
    }
    o
}

/// Interleaved-pair rotary embedding: `(a, b) → (a·cos − b·sin, b·cos + a·sin)`
/// over the last axis of `[t, heads, head_dim]`, `cos` / `sin` `[t, 1, head_dim]`
/// with every angle written twice.
pub fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
    let d: Vec<i64> = dims(x).iter().map(|&v| v as i64).collect();
    let pairs = [d[0], d[1], d[2] / 2, 2];
    let p = x.reshape(pairs);
    let (a, b) = (p.narrow(3, 0, 1), p.narrow(3, 1, 1));
    let rot = rlx_tensor::cat(&[&(-&b), &a], 3).reshape([d[0], d[1], d[2]]);
    rlx_expr!(x * cos + rot * sin)
}

/// What a graph is for: picks the compile profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Decoder,
    Encoder,
}

/// The weight-sharing scope of `src`'s graphs. Encoders and decoder have their
/// own, so that dropping one leaves the other's weights alone.
fn scope(src: &MuseSource, profile: Profile) -> String {
    let kind = match profile {
        Profile::Decoder => "muse",
        Profile::Encoder => "muse-enc",
    };
    format!("{kind}:{}", src.path().display())
}

/// Free the device weights `src`'s graphs shared, once those are dropped.
pub fn release(src: &MuseSource, profile: Profile) {
    rlx_runtime::release_param_sharing_scope(&scope(src, profile));
}

/// Keep at most `bytes` of `src`'s shared weights on the device and the rest in
/// host memory; `None` lifts the limit. False where the backend cannot.
pub fn limit_device_weights(
    src: &MuseSource,
    profile: Profile,
    device: Device,
    bytes: Option<usize>,
) -> bool {
    // Without shared weights there is nothing to split.
    let off = rlx_ir::env::var_result(CudaSharing::VAR).is_ok_and(|v| v == "0");
    let label = scope(src, profile);
    (bytes.is_none() || !off) && rlx_runtime::set_param_sharing_device_limit(device, &label, bytes)
}

/// Turns CUDA weight sharing on for one compile, unless the user chose.
/// Without it every graph holds its own copy: 14 GB each for the 30B.
struct CudaSharing(bool);

impl CudaSharing {
    const VAR: &str = "RLX_CUDA_SHARED_PARAMS";

    fn on(device: Device) -> Self {
        let set = device == Device::Cuda && rlx_ir::env::var_result(Self::VAR).is_err();
        if set {
            rlx_ir::env::set(Self::VAR, "1");
        }
        Self(set)
    }
}

impl Drop for CudaSharing {
    fn drop(&mut self) {
        if self.0 {
            rlx_ir::env::remove(Self::VAR);
        }
    }
}

/// Compile with the tier-1 profile inside the checkpoint's weight-sharing
/// scope, then upload the packed blobs the scope does not hold yet.
pub fn compile(
    built: Built,
    src: &MuseSource,
    device: Device,
    profile: Profile,
) -> Result<CompiledGraph> {
    let Built {
        graph,
        params,
        packed,
    } = built;
    rlx_runtime::with_param_sharing_scope(&scope(src, profile), || {
        // Inside the scope: compiles under one are serialized.
        let _sharing = CudaSharing::on(device);
        use rlx_core::flow_util as fu;
        let mut c = match profile {
            Profile::Decoder => {
                fu::compile_graph_llama32_prefill_with_params(device, graph, params)?
            }
            Profile::Encoder => fu::compile_graph_encoder_with_params(device, graph, params)?,
        };
        for (name, key) in packed {
            if !c.param_already_set(&name) {
                c.set_param_typed(&name, &src.bytes(&key)?, DType::U8);
            }
        }
        Ok(c)
    })
}
