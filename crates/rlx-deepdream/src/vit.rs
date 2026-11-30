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

//! Vision transformers as DeepDream backbones: one pre-LayerNorm ViT graph,
//! from pixels, for the Hugging Face checkpoints of
//!
//! - **DINOv2** (`Dinov2Model`, ± `Dinov2WithRegistersModel`): learned
//!   position embeddings, LayerScale, registers inserted after the CLS token
//!   once positions are added.
//! - **DINOv3 ViT** (`DINOv3ViTModel`): no position embeddings — 2-D RoPE on
//!   the patch tokens (centres in `[-1, 1]`, `2π·coord·θ^(-4j/d)`, y then x
//!   frequencies, rotate-half), CLS + registers ahead of the patches,
//!   LayerScale, plain or gated (`act(gate)·up`) MLP.
//! - **SigLIP / SigLIP 2** fixed-resolution towers (`SiglipVisionModel`): no
//!   CLS token, tanh-GELU.
//! - **CLIP vision** (`CLIPVisionModel`): class embedding, bias-free patch
//!   conv, `pre_layrnorm`, quick-GELU.
//! - **ViT** (`ViTModel`, DINO v1).
//!
//! Each is the same block, `x += ls1·attn(ln1(x)); x += ls2·mlp(ln2(x))`, so
//! the families differ only in tensor names, embeddings and activation —
//! a small name table carries the differences. The existing `rlx-dinov2` / `rlx-dinov3` /
//! `rlx-siglip2` graphs start from host-embedded tokens; here the
//! normalization and patch embedding are in the graph, which is what lets
//! the gradient reach the image, and every block's output is a tap.
//!
//! Learned position embeddings are resized on the host per shape with
//! PyTorch's bicubic (`align_corners=False`, `A = −0.75`, edge-clamped taps),
//! as `interpolate_pos_encoding` does; the RoPE tables likewise.
//!
//! Layers are `block0 … block{depth-1}`, the residual stream after each block.
//! An objective reads the patch tokens (not CLS / registers); `blockN:c` is
//! hidden channel `c`.

use crate::backbone::{Backbone, Built, INPUT, Objective, deepest_layer, objective_loss};
use crate::source::Tensors;
use anyhow::{Context, Result, bail, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId, Shape};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashMap;

const F32: DType = DType::F32;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const HALF: [f32; 3] = [0.5, 0.5, 0.5];
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Which checkpoint layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Dinov2,
    Dinov3,
    Siglip,
    Clip,
    Vit,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Dinov2 => "dinov2",
            Family::Dinov3 => "dinov3",
            Family::Siglip => "siglip",
            Family::Clip => "clip",
            Family::Vit => "vit",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    Gelu,
    GeluTanh,
    QuickGelu,
    Silu,
}

impl Act {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "gelu" => Act::Gelu,
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Act::GeluTanh,
            "quick_gelu" => Act::QuickGelu,
            "silu" | "swish" => Act::Silu,
            other => bail!("unsupported activation {other:?}"),
        })
    }
}

/// One block's tensors.
#[derive(Clone, Copy)]
enum Part {
    Ln1,
    Q,
    K,
    V,
    O,
    Ls1,
    Ln2,
    Fc1,
    Gate,
    Fc2,
    Ls2,
}

/// Tensor names of one family (with the checkpoint's prefix, e.g. `vit.`).
struct Keys {
    family: Family,
    prefix: String,
}

impl Keys {
    fn k(&self, s: &str) -> String {
        format!("{}{s}", self.prefix)
    }

    fn patch(&self) -> String {
        self.k(match self.family {
            Family::Dinov2 | Family::Vit => "embeddings.patch_embeddings.projection",
            Family::Dinov3 => "embeddings.patch_embeddings",
            Family::Siglip | Family::Clip => "embeddings.patch_embedding",
        })
    }

    fn cls(&self) -> Option<String> {
        match self.family {
            Family::Siglip => None,
            Family::Clip => Some(self.k("embeddings.class_embedding")),
            _ => Some(self.k("embeddings.cls_token")),
        }
    }

    fn registers(&self) -> String {
        self.k("embeddings.register_tokens")
    }

    fn pos(&self) -> Option<String> {
        match self.family {
            Family::Dinov3 => None,
            Family::Siglip | Family::Clip => Some(self.k("embeddings.position_embedding.weight")),
            _ => Some(self.k("embeddings.position_embeddings")),
        }
    }

    fn layer(&self, i: usize) -> String {
        match self.family {
            Family::Dinov2 | Family::Vit => self.k(&format!("encoder.layer.{i}.")),
            Family::Dinov3 => self.k(&format!("layer.{i}.")),
            Family::Siglip | Family::Clip => self.k(&format!("encoder.layers.{i}.")),
        }
    }

    /// Base name of `part` in block `i` (append `.weight` / `.bias`, except
    /// for LayerScale, which is the full name).
    fn part(&self, i: usize, part: Part) -> String {
        use Family::*;
        let s = match (self.family, part) {
            (Dinov2, Part::Ln1) | (Dinov3, Part::Ln1) => "norm1",
            (Dinov2, Part::Ln2) | (Dinov3, Part::Ln2) => "norm2",
            (Vit, Part::Ln1) => "layernorm_before",
            (Vit, Part::Ln2) => "layernorm_after",
            (Siglip | Clip, Part::Ln1) => "layer_norm1",
            (Siglip | Clip, Part::Ln2) => "layer_norm2",
            (Dinov2 | Vit, Part::Q) => "attention.attention.query",
            (Dinov2 | Vit, Part::K) => "attention.attention.key",
            (Dinov2 | Vit, Part::V) => "attention.attention.value",
            (Dinov2 | Vit, Part::O) => "attention.output.dense",
            (Dinov3, Part::Q) => "attention.q_proj",
            (Dinov3, Part::K) => "attention.k_proj",
            (Dinov3, Part::V) => "attention.v_proj",
            (Dinov3, Part::O) => "attention.o_proj",
            (Siglip | Clip, Part::Q) => "self_attn.q_proj",
            (Siglip | Clip, Part::K) => "self_attn.k_proj",
            (Siglip | Clip, Part::V) => "self_attn.v_proj",
            (Siglip | Clip, Part::O) => "self_attn.out_proj",
            (Dinov2 | Dinov3, Part::Ls1) => "layer_scale1.lambda1",
            (Dinov2 | Dinov3, Part::Ls2) => "layer_scale2.lambda1",
            (_, Part::Ls1 | Part::Ls2) => "",
            (Dinov3, Part::Fc1) => "mlp.up_proj",
            (Dinov3, Part::Gate) => "mlp.gate_proj",
            (Dinov3, Part::Fc2) => "mlp.down_proj",
            (Vit, Part::Fc1) => "intermediate.dense",
            (Vit, Part::Fc2) => "output.dense",
            (_, Part::Fc1) => "mlp.fc1",
            (_, Part::Fc2) => "mlp.fc2",
            (_, Part::Gate) => "",
        };
        if s.is_empty() {
            String::new()
        } else {
            format!("{}{s}", self.layer(i))
        }
    }
}

/// Learned position embeddings on their training grid.
#[derive(Clone)]
struct PosEmbed {
    /// `Dinov2WithRegistersModel` resizes with `antialias=True` (PIL-style
    /// bicubic); every other family with plain bicubic.
    antialias: bool,
    /// The CLS row (`[dim]`), when the table has one.
    cls: Option<Vec<f32>>,
    grid: usize,
    /// `[grid · grid, dim]`, row-major over (y, x).
    patches: Vec<f32>,
}

/// A vision transformer, its weights in graph layout (linears `[in, out]`,
/// q/k/v fused).
#[derive(Clone)]
pub struct Vit {
    family: Family,
    dim: usize,
    heads: usize,
    depth: usize,
    patch: usize,
    mlp: usize,
    eps: f32,
    act: Act,
    gated: bool,
    layer_scale: bool,
    cls: bool,
    registers: usize,
    pre_norm: bool,
    pos: Option<PosEmbed>,
    rope_theta: f64,
    mean: [f32; 3],
    std: [f32; 3],
    w: HashMap<String, Vec<f32>>,
}

/// `[out, in]` → `[in, out]`.
fn transpose(w: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for o in 0..out {
        for i in 0..inp {
            t[i * out + o] = w[o * inp + i];
        }
    }
    t
}

fn json_f32x3(v: Option<&Value>) -> Option<[f32; 3]> {
    let a = v?.as_array()?;
    (a.len() == 3).then(|| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
}

impl Vit {
    /// The family of a checkpoint, if it is one of ours, and its prefix.
    pub fn detect(t: &dyn Tensors) -> Option<Family> {
        Self::detect_keys(t).map(|k| k.family)
    }

    fn detect_keys(t: &dyn Tensors) -> Option<Keys> {
        for prefix in ["", "vit.", "dinov2.", "model.", "vision_model."] {
            let has = |s: &str| t.has(&format!("{prefix}{s}"));
            let family = if has("vision_model.embeddings.class_embedding")
                || (prefix == "vision_model." && has("embeddings.class_embedding"))
            {
                Family::Clip
            } else if has("vision_model.embeddings.patch_embedding.weight")
                || (prefix == "vision_model." && has("embeddings.patch_embedding.weight"))
            {
                Family::Siglip
            } else if has("embeddings.patch_embeddings.weight") && has("layer.0.norm1.weight") {
                Family::Dinov3
            } else if has("embeddings.patch_embeddings.projection.weight") {
                if has("encoder.layer.0.layer_scale1.lambda1") {
                    Family::Dinov2
                } else {
                    Family::Vit
                }
            } else {
                continue;
            };
            let prefix = match family {
                Family::Siglip | Family::Clip if prefix != "vision_model." => {
                    format!("{prefix}vision_model.")
                }
                _ => prefix.to_string(),
            };
            return Some(Keys { family, prefix });
        }
        None
    }

    /// Load from a tensor source; `config` / `preprocessor` are the
    /// checkpoint's `config.json` / `preprocessor_config.json` (for CLIP and
    /// SigLIP the full model's config works: `vision_config` is used).
    /// Without a config, heads = width / 64 and the family's defaults apply.
    pub fn load(
        t: &mut dyn Tensors,
        family: Family,
        config: Option<&str>,
        preprocessor: Option<&str>,
    ) -> Result<Self> {
        let keys = Self::detect_keys(t)
            .filter(|k| k.family == family)
            .context("tensor names do not match the family")?;
        let cfg: Value = match config {
            Some(c) => serde_json::from_str(c).context("config.json is not JSON")?,
            None => Value::Null,
        };
        let cfg = cfg.get("vision_config").cloned().unwrap_or(cfg);
        let num = |k: &str| cfg.get(k).and_then(Value::as_f64);

        let pw = keys.patch();
        let pshape = t
            .shape(&format!("{pw}.weight"))
            .with_context(|| format!("missing {pw}.weight"))?;
        ensure!(
            pshape.len() == 4 && pshape[1] == 3 && pshape[2] == pshape[3],
            "{pw}.weight: expected [dim, 3, p, p], got {pshape:?}"
        );
        let (dim, patch) = (pshape[0], pshape[2]);
        let depth = (0..)
            .take_while(|&i| t.has(&format!("{}.weight", keys.part(i, Part::Q))))
            .count();
        ensure!(depth > 0, "no transformer blocks found");
        let heads = num("num_attention_heads")
            .map_or(dim / 64, |h| h as usize)
            .max(1);
        ensure!(
            dim % heads == 0,
            "width {dim} not divisible by {heads} heads"
        );
        let fc1 = format!("{}.weight", keys.part(0, Part::Fc1));
        let mlp = t.shape(&fc1).with_context(|| format!("missing {fc1}"))?[0];
        let gated =
            family == Family::Dinov3 && t.has(&format!("{}.weight", keys.part(0, Part::Gate)));
        let default_eps = match family {
            Family::Dinov2 | Family::Siglip => 1e-6,
            Family::Vit => 1e-12,
            _ => 1e-5,
        };
        let default_act = match family {
            Family::Siglip => "gelu_pytorch_tanh",
            Family::Clip => "quick_gelu",
            _ => "gelu",
        };
        let act = Act::parse(
            cfg.get("hidden_act")
                .and_then(Value::as_str)
                .unwrap_or(default_act),
        )?;
        let pre: Value = match preprocessor {
            Some(p) => serde_json::from_str(p).context("preprocessor_config.json is not JSON")?,
            None => Value::Null,
        };
        let (dmean, dstd) = match family {
            Family::Dinov2 | Family::Dinov3 => (IMAGENET_MEAN, IMAGENET_STD),
            Family::Clip => (CLIP_MEAN, CLIP_STD),
            Family::Siglip | Family::Vit => (HALF, HALF),
        };

        let mut net = Vit {
            family,
            dim,
            heads,
            depth,
            patch,
            mlp,
            eps: num("layer_norm_eps").unwrap_or(default_eps) as f32,
            act,
            gated,
            layer_scale: matches!(family, Family::Dinov2 | Family::Dinov3),
            cls: keys.cls().is_some(),
            registers: 0,
            pre_norm: family == Family::Clip,
            pos: None,
            rope_theta: num("rope_theta").unwrap_or(100.0),
            mean: json_f32x3(pre.get("image_mean")).unwrap_or(dmean),
            std: json_f32x3(pre.get("image_std")).unwrap_or(dstd),
            w: HashMap::new(),
        };

        // Embeddings.
        let (pw_v, _) = t.get(&format!("{pw}.weight"))?;
        net.w.insert("patch.w".into(), pw_v);
        let pb = format!("{pw}.bias");
        let pb_v = if t.has(&pb) {
            t.get(&pb)?.0
        } else {
            vec![0.0; dim]
        };
        net.w.insert("patch.b".into(), pb_v);
        if let Some(c) = keys.cls() {
            let (v, _) = t.get(&c)?;
            ensure!(v.len() == dim, "{c}: {} values for width {dim}", v.len());
            net.w.insert("cls".into(), v);
        }
        if t.has(&keys.registers()) {
            let (v, s) = t.get(&keys.registers())?;
            net.registers = s[s.len() - 2];
            net.w.insert("reg".into(), v);
        }
        if let Some(p) = keys.pos() {
            let (v, s) = t.get(&p)?;
            let rows = s[s.len() - 2];
            let has_cls = net.cls;
            let n = rows - usize::from(has_cls);
            let grid = (n as f64).sqrt().round() as usize;
            ensure!(grid * grid == n, "{p}: {n} positions is not a square grid");
            net.pos = Some(PosEmbed {
                antialias: family == Family::Dinov2 && net.registers > 0,
                cls: has_cls.then(|| v[..dim].to_vec()),
                grid,
                patches: v[usize::from(has_cls) * dim..].to_vec(),
            });
        }
        if net.pre_norm {
            for (leaf, n) in [("weight", "pre_ln.w"), ("bias", "pre_ln.b")] {
                let name = keys.k(&format!("pre_layrnorm.{leaf}"));
                net.w.insert(n.into(), t.get(&name)?.0);
            }
        }

        // Blocks.
        for i in 0..depth {
            let mut get = |part: Part, leaf: &str| -> Result<Option<Vec<f32>>> {
                let base = keys.part(i, part);
                let name = if leaf.is_empty() {
                    base
                } else {
                    format!("{base}.{leaf}")
                };
                if name.is_empty() || !t.has(&name) {
                    return Ok(None);
                }
                Ok(Some(t.get(&name)?.0))
            };
            let need = |v: Option<Vec<f32>>, what: &str| {
                v.with_context(|| format!("block {i}: missing {what}"))
            };
            for (part, n) in [(Part::Ln1, "ln1"), (Part::Ln2, "ln2")] {
                net.w
                    .insert(format!("L{i}.{n}.w"), need(get(part, "weight")?, n)?);
                net.w
                    .insert(format!("L{i}.{n}.b"), need(get(part, "bias")?, n)?);
            }
            // q, k, v → one [dim, 3·dim] matmul (k may have no bias: DINOv3).
            let mut qkv = vec![0.0; dim * 3 * dim];
            let mut qkv_b = vec![0.0; 3 * dim];
            for (j, part) in [Part::Q, Part::K, Part::V].into_iter().enumerate() {
                let wt = transpose(&need(get(part, "weight")?, "q/k/v")?, dim, dim);
                for r in 0..dim {
                    qkv[r * 3 * dim + j * dim..][..dim].copy_from_slice(&wt[r * dim..][..dim]);
                }
                if let Some(b) = get(part, "bias")? {
                    qkv_b[j * dim..][..dim].copy_from_slice(&b);
                }
            }
            net.w.insert(format!("L{i}.qkv.w"), qkv);
            net.w.insert(format!("L{i}.qkv.b"), qkv_b);
            let o = need(get(Part::O, "weight")?, "attention output")?;
            net.w.insert(format!("L{i}.o.w"), transpose(&o, dim, dim));
            net.w.insert(
                format!("L{i}.o.b"),
                get(Part::O, "bias")?.unwrap_or_else(|| vec![0.0; dim]),
            );
            if net.layer_scale {
                net.w.insert(
                    format!("L{i}.ls1"),
                    need(get(Part::Ls1, "")?, "layer_scale1")?,
                );
                net.w.insert(
                    format!("L{i}.ls2"),
                    need(get(Part::Ls2, "")?, "layer_scale2")?,
                );
            }
            let mut lin = |part: Part, n: &str, out: usize, inp: usize| -> Result<()> {
                let w = need(get(part, "weight")?, n)?;
                net.w.insert(format!("L{i}.{n}.w"), transpose(&w, out, inp));
                net.w.insert(
                    format!("L{i}.{n}.b"),
                    get(part, "bias")?.unwrap_or_else(|| vec![0.0; out]),
                );
                Ok(())
            };
            lin(Part::Fc1, "fc1", mlp, dim)?;
            if gated {
                lin(Part::Gate, "gate", mlp, dim)?;
            }
            lin(Part::Fc2, "fc2", dim, mlp)?;
        }
        Ok(net)
    }

    /// Tokens ahead of the patches (CLS + registers).
    fn prefix(&self) -> usize {
        usize::from(self.cls) + self.registers
    }

    /// The learned table resized to `gh × gw` patches, CLS row first if any.
    fn positions(&self, gh: usize, gw: usize) -> Option<Vec<f32>> {
        let p = self.pos.as_ref()?;
        let d = self.dim;
        let mut out = p.cls.clone().unwrap_or_default();
        let resized = if p.antialias {
            bicubic_aa_resize(&p.patches, p.grid, p.grid, gh, gw, d)
        } else {
            bicubic_resize(&p.patches, p.grid, p.grid, gh, gw, d)
        };
        out.extend_from_slice(&resized);
        Some(out)
    }

    /// DINOv3 RoPE tables, `[prefix + gh·gw, head_dim / 2]` each; prefix rows
    /// are the identity rotation (HF rotates only the patch tokens).
    fn rope_tables(&self, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
        let hd = self.dim / self.heads;
        let (half, quarter) = (hd / 2, hd / 4);
        let seq = self.prefix() + gh * gw;
        let mut cos = vec![1.0f32; seq * half];
        let mut sin = vec![0.0f32; seq * half];
        let inv: Vec<f32> = (0..quarter)
            .map(|j| 1.0 / (self.rope_theta as f32).powf(4.0 * j as f32 / hd as f32))
            .collect();
        for r in 0..gh {
            for c in 0..gw {
                let y = ((r as f32 + 0.5) / gh as f32) * 2.0 - 1.0;
                let x = ((c as f32 + 0.5) / gw as f32) * 2.0 - 1.0;
                let row = (self.prefix() + r * gw + c) * half;
                for j in 0..quarter {
                    let ay = 2.0 * std::f32::consts::PI * y * inv[j];
                    let ax = 2.0 * std::f32::consts::PI * x * inv[j];
                    cos[row + j] = ay.cos();
                    sin[row + j] = ay.sin();
                    cos[row + quarter + j] = ax.cos();
                    sin[row + quarter + j] = ax.sin();
                }
            }
        }
        (cos, sin)
    }

    fn act(&self, g: &mut Graph, x: NodeId) -> NodeId {
        match self.act {
            Act::Gelu => g.gelu(x),
            Act::GeluTanh => g.gelu_approx(x),
            Act::Silu => g.silu(x),
            Act::QuickGelu => {
                let k = g.constant(1.702, F32);
                let kx = g.mul(x, k);
                let s = g.sigmoid(kx);
                g.mul(x, s)
            }
        }
    }
}

/// PyTorch `interpolate(mode="bicubic", align_corners=False)` of a
/// `[h, w, d]` grid to `[oh, ow, d]` (channels last, separable).
fn bicubic_resize(src: &[f32], h: usize, w: usize, oh: usize, ow: usize, d: usize) -> Vec<f32> {
    if (h, w) == (oh, ow) {
        return src.to_vec();
    }
    const A: f32 = -0.75;
    let cc1 = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let cc2 = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let taps = |n_in: usize, n_out: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = n_in as f32 / n_out as f32;
        (0..n_out)
            .map(|o| {
                let real = scale * (o as f32 + 0.5) - 0.5;
                let i0 = real.floor();
                let t = real - i0;
                let idx =
                    [-1i64, 0, 1, 2].map(|k| (i0 as i64 + k).clamp(0, n_in as i64 - 1) as usize);
                let wts = [cc2(t + 1.0), cc1(t), cc1(1.0 - t), cc2(2.0 - t)];
                (idx, wts)
            })
            .collect()
    };
    let (ty, tx) = (taps(h, oh), taps(w, ow));
    // Along x first: [h, ow, d].
    let mut mid = vec![0.0f32; h * ow * d];
    for y in 0..h {
        for (x, (idx, wts)) in tx.iter().enumerate() {
            let dst = &mut mid[(y * ow + x) * d..][..d];
            for k in 0..4 {
                let s = &src[(y * w + idx[k]) * d..][..d];
                for c in 0..d {
                    dst[c] += wts[k] * s[c];
                }
            }
        }
    }
    let mut out = vec![0.0f32; oh * ow * d];
    for (y, (idx, wts)) in ty.iter().enumerate() {
        for x in 0..ow {
            let dst = &mut out[(y * ow + x) * d..][..d];
            for k in 0..4 {
                let s = &mid[(idx[k] * ow + x) * d..][..d];
                for c in 0..d {
                    dst[c] += wts[k] * s[c];
                }
            }
        }
    }
    out
}

/// PyTorch `interpolate(mode="bicubic", antialias=True)` (PIL's resampling:
/// `a = −0.5`, support widened by the downscale factor, weights normalized,
/// taps truncated at the border instead of repeated), `[h, w, d]` →
/// `[oh, ow, d]`.
fn bicubic_aa_resize(src: &[f32], h: usize, w: usize, oh: usize, ow: usize, d: usize) -> Vec<f32> {
    if (h, w) == (oh, ow) {
        return src.to_vec();
    }
    fn filter(x: f32) -> f32 {
        const A: f32 = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * A
        } else {
            0.0
        }
    }
    let taps = |n_in: usize, n_out: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = n_in as f32 / n_out as f32;
        let support = 2.0 * scale.max(1.0);
        let inv = 1.0 / scale.max(1.0);
        (0..n_out)
            .map(|i| {
                let center = scale * (i as f32 + 0.5);
                let lo = ((center - support + 0.5) as i64).max(0) as usize;
                let hi = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
                let mut wts: Vec<f32> = (lo..hi)
                    .map(|j| filter((j as f32 - center + 0.5) * inv))
                    .collect();
                let total: f32 = wts.iter().sum();
                if total != 0.0 {
                    wts.iter_mut().for_each(|w| *w /= total);
                }
                (lo, wts)
            })
            .collect()
    };
    let (ty, tx) = (taps(h, oh), taps(w, ow));
    let mut mid = vec![0.0f32; h * ow * d];
    for y in 0..h {
        for (x, (lo, wts)) in tx.iter().enumerate() {
            let dst = &mut mid[(y * ow + x) * d..][..d];
            for (k, wt) in wts.iter().enumerate() {
                let s = &src[(y * w + lo + k) * d..][..d];
                for c in 0..d {
                    dst[c] += wt * s[c];
                }
            }
        }
    }
    let mut out = vec![0.0f32; oh * ow * d];
    for (y, (lo, wts)) in ty.iter().enumerate() {
        for x in 0..ow {
            let dst = &mut out[(y * ow + x) * d..][..d];
            for (k, wt) in wts.iter().enumerate() {
                let s = &mid[((lo + k) * ow + x) * d..][..d];
                for c in 0..d {
                    dst[c] += wt * s[c];
                }
            }
        }
    }
    out
}

impl Backbone for Vit {
    fn family(&self) -> &'static str {
        self.family.name()
    }

    fn layers(&self) -> Vec<String> {
        (0..self.depth).map(|i| format!("block{i}")).collect()
    }

    fn channels(&self, layer: &str) -> Result<usize> {
        ensure!(
            self.layers().iter().any(|l| l == layer),
            "unknown layer {layer:?}"
        );
        Ok(self.dim)
    }

    fn default_objective(&self) -> String {
        format!("block{}", (2 * self.depth / 3).min(self.depth - 1))
    }

    fn multiple(&self) -> usize {
        self.patch
    }

    fn build(&self, h: usize, w: usize, objectives: &[Objective]) -> Result<Built<'_>> {
        let p = self.patch;
        ensure!(
            h.is_multiple_of(p) && w.is_multiple_of(p) && h >= p && w >= p,
            "image {h}x{w} is not a positive multiple of the {p}-pixel patch"
        );
        let deepest = deepest_layer(self, objectives)?;
        let (gh, gw) = (h / p, w / p);
        let (d, n, pre) = (self.dim, gh * gw, self.prefix());
        let seq = pre + n;
        let hd = d / self.heads;

        let mut b = Gb {
            g: Graph::new(format!("{}_dream", self.family.name())),
            params: Vec::new(),
            net: self,
        };

        // Pixels → normalized → patch embedding [1, n, d].
        let x = b.g.input(INPUT, Shape::new(&[1, 3, h, w], F32));
        let mean = b.owned("pix.mean", &[1, 3, 1, 1], self.mean.to_vec());
        let istd = b.owned(
            "pix.istd",
            &[1, 3, 1, 1],
            self.std.iter().map(|s| 1.0 / s).collect(),
        );
        let x = b.g.sub(x, mean);
        let x = b.g.mul(x, istd);
        let pw = b.weight("patch.w", &[d, 3, p, p]);
        let pb = b.weight("patch.b", &[1, d, 1, 1]);
        let e = b.g.conv2d(x, pw, [p, p], [p, p], [0, 0], [1, 1], 1);
        let e = b.g.add(e, pb);
        let e = b.g.reshape_(e, vec![1, d as i64, n as i64]);
        let e = b.g.transpose_(e, vec![0, 2, 1]);

        // Prefix tokens and positions, in each family's order.
        let cls = self.cls.then(|| b.weight("cls", &[1, 1, d]));
        let reg = (self.registers > 0).then(|| b.weight("reg", &[1, self.registers, d]));
        let pos = self.positions(gh, gw).map(|v| {
            let rows = v.len() / d;
            b.owned("pos", &[1, rows, d], v)
        });
        let mut t = match self.family {
            Family::Dinov3 => {
                let mut parts: Vec<NodeId> = cls.into_iter().chain(reg).collect();
                parts.push(e);
                b.g.concat_(parts, 1)
            }
            Family::Siglip => b.g.add(e, pos.context("siglip has positions")?),
            Family::Dinov2 | Family::Vit | Family::Clip => {
                let t = b.g.concat_(vec![cls.context("no CLS token")?, e], 1);
                let t = b.g.add(t, pos.context("no position embeddings")?);
                match reg {
                    // Registers go in after the positions are added.
                    Some(r) => {
                        let head = b.g.narrow_(t, 1, 0, 1);
                        let tail = b.g.narrow_(t, 1, 1, n);
                        b.g.concat_(vec![head, r, tail], 1)
                    }
                    None => t,
                }
            }
        };
        if self.pre_norm {
            t = b.ln(t, "pre_ln");
        }
        let rope = if self.family == Family::Dinov3 {
            let (c, s) = self.rope_tables(gh, gw);
            Some((
                b.owned("rope.cos", &[seq, hd / 2], c),
                b.owned("rope.sin", &[seq, hd / 2], s),
            ))
        } else {
            None
        };
        // All-ones key mask (no padding), as rlx-vit-elastic does.
        let mask = b.g.full(&[1, seq], 1.0, F32);

        let mut taps = Vec::with_capacity(deepest + 1);
        for i in 0..=deepest {
            let l = |s: &str| format!("L{i}.{s}");
            // Attention.
            let xn = b.ln(t, &l("ln1"));
            let qkv = b.linear(xn, &l("qkv"), d, 3 * d);
            let mut q = b.g.narrow_(qkv, 2, 0, d);
            let mut k = b.g.narrow_(qkv, 2, d, d);
            let v = b.g.narrow_(qkv, 2, 2 * d, d);
            if let Some((c, s)) = rope {
                q = b.g.rope(q, c, s, hd);
                k = b.g.rope(k, c, s, hd);
            }
            let att = b.g.attention_(q, k, v, mask, self.heads, hd);
            let mut o = b.linear(att, &l("o"), d, d);
            if self.layer_scale {
                let ls = b.weight(&l("ls1"), &[d]);
                o = b.g.mul(o, ls);
            }
            t = b.g.add(t, o);
            // MLP.
            let xn = b.ln(t, &l("ln2"));
            let up = b.linear(xn, &l("fc1"), d, self.mlp);
            let hidden = if self.gated {
                let gate = b.linear(xn, &l("gate"), d, self.mlp);
                let ga = self.act(&mut b.g, gate);
                b.g.mul(ga, up)
            } else {
                self.act(&mut b.g, up)
            };
            let mut y = b.linear(hidden, &l("fc2"), self.mlp, d);
            if self.layer_scale {
                let ls = b.weight(&l("ls2"), &[d]);
                y = b.g.mul(y, ls);
            }
            t = b.g.add(t, y);
            taps.push(t);
        }

        let layers = self.layers();
        let loss = objective_loss(&mut b.g, objectives, 2, |g, o| {
            let i = layers.iter().position(|l| *l == o.layer).expect("checked");
            g.narrow_(taps[i], 1, pre, n)
        });
        b.g.set_outputs(vec![loss]);
        Ok(Built {
            graph: b.g,
            params: b.params,
        })
    }
}

/// Graph under construction plus the params it declares.
struct Gb<'a> {
    g: Graph,
    params: Vec<(String, Cow<'a, [f32]>)>,
    net: &'a Vit,
}

impl<'a> Gb<'a> {
    fn declare(&mut self, name: &str, shape: &[usize], v: Cow<'a, [f32]>) -> NodeId {
        let node = self.g.param(name, Shape::new(shape, F32));
        self.params.push((name.to_string(), v));
        node
    }

    /// A weight of the network (borrowed).
    fn weight(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let v = Cow::Borrowed(self.net.w[name].as_slice());
        self.declare(name, shape, v)
    }

    /// A per-shape table (owned).
    fn owned(&mut self, name: &str, shape: &[usize], v: Vec<f32>) -> NodeId {
        self.declare(name, shape, Cow::Owned(v))
    }

    fn linear(&mut self, x: NodeId, n: &str, inp: usize, out: usize) -> NodeId {
        let w = self.weight(&format!("{n}.w"), &[inp, out]);
        let b = self.weight(&format!("{n}.b"), &[out]);
        let y = self.g.mm(x, w);
        self.g.add(y, b)
    }

    fn ln(&mut self, x: NodeId, n: &str) -> NodeId {
        let d = self.net.dim;
        let a = self.weight(&format!("{n}.w"), &[d]);
        let b = self.weight(&format!("{n}.b"), &[d]);
        self.g.ln(x, a, b, self.net.eps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bicubic_identity_and_constant() {
        let src: Vec<f32> = (0..4 * 4 * 2).map(|i| i as f32).collect();
        assert_eq!(bicubic_resize(&src, 4, 4, 4, 4, 2), src);
        let c = vec![0.7f32; 5 * 5 * 3];
        let r = bicubic_resize(&c, 5, 5, 7, 3, 3);
        assert!(r.iter().all(|v| (v - 0.7).abs() < 1e-6));
    }
}
