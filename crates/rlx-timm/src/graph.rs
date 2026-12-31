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

//! One graph per architecture, from `pixels` `[B, 3, H, W]` to the outputs
//! `features` `[B, D]`, then `logits` `[B, classes]` (with a classifier), then
//! `pooled` `[B, P]` (a `ViTModel`).
//!
//! Batch norm runs in inference form, folded into the convolution before it:
//! `w' = w g / sqrt(var + eps)`, `b' = b - mean g / sqrt(var + eps)`.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_core::weight_map::{WeightMap, transpose_2d};
use rlx_flow::{BuiltModel, CompileProfile};
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::{Activation, MaskKind, Op, PadMode, ReduceOp};
use rlx_ir::shape::{attention_shape, conv2d_spatial_output};
use rlx_ir::{DType, HirGraphExt, Shape};

use crate::config::{
    Arch, Block, ClassifierConfig, EfficientNetConfig, Layout, ResNetConfig, VitConfig,
};

/// Tensors a checkpoint may hold that the graph does not read, with the reason.
pub fn unused_reason(name: &str) -> Option<&'static str> {
    if name.ends_with(".num_batches_tracked") {
        Some("batch norm's training step counter")
    } else if name.starts_with("vit.pooler.dense.") {
        Some("a ViTForImageClassification reads the class token, not the pooler")
    } else if matches!(name, "vit.embeddings.mask_token" | "embeddings.mask_token") {
        Some("only masked-image pretraining uses it")
    } else {
        None
    }
}

/// Build the graph for `batch` images, consuming `weights`. A tensor that is
/// missing, misshapen or unknown is an error.
pub fn build(cfg: &ClassifierConfig, weights: &mut WeightMap, batch: usize) -> Result<BuiltModel> {
    cfg.validate()?;
    let mut net = Net::new(Source::Map(weights));
    net.model(cfg, batch)?;
    let Net { hir, params, src } = net;
    if let Source::Map(w) = src {
        let mut extra: Vec<&str> = w.keys().filter(|k| unused_reason(k).is_none()).collect();
        extra.sort_unstable();
        ensure!(
            extra.is_empty(),
            "{} tensors do not belong to this model, e.g. {:?}",
            extra.len(),
            &extra[..extra.len().min(4)]
        );
    }
    built_from_hir_with_profile(hir, params, CompileProfile::encoder())
}

/// Every tensor [`build`] reads, with its shape, sorted by name.
pub fn tensors(cfg: &ClassifierConfig) -> Result<Vec<(String, Vec<usize>)>> {
    cfg.validate()?;
    let mut net = Net::new(Source::Names(vec![]));
    net.model(cfg, 1)?;
    let Source::Names(mut names) = net.src else {
        unreachable!("the source was given above")
    };
    names.sort();
    Ok(names)
}

enum Source<'a> {
    Map(&'a mut WeightMap),
    /// Records what is asked for and hands out empty tensors.
    Names(Vec<(String, Vec<usize>)>),
}

impl Source<'_> {
    fn take(&mut self, key: &str, want: &[usize]) -> Result<Vec<f32>> {
        match self {
            Source::Map(w) => {
                let (data, got) = w.take(key)?;
                ensure!(got == want, "{key}: expected shape {want:?}, got {got:?}");
                Ok(data)
            }
            Source::Names(n) => {
                n.push((key.to_string(), want.to_vec()));
                Ok(vec![])
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Conv {
    out: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    /// TensorFlow 'same' instead of PyTorch's (k - 1) / 2 on every side.
    same: bool,
}

impl Conv {
    fn new(out: usize, kernel: usize, stride: usize) -> Self {
        Self {
            out,
            kernel,
            stride,
            groups: 1,
            same: false,
        }
    }
}

struct Net<'a> {
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    src: Source<'a>,
}

impl<'a> Net<'a> {
    fn new(src: Source<'a>) -> Self {
        Self {
            hir: HirModule::new("rlx_timm"),
            params: HashMap::new(),
            src,
        }
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn param(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> HirNodeId {
        self.params.insert(name.to_string(), data);
        self.g().param(name, Shape::new(shape, DType::F32))
    }

    fn load(&mut self, key: &str, shape: &[usize]) -> Result<HirNodeId> {
        let data = self.src.take(key, shape)?;
        Ok(self.param(key, data, shape))
    }

    fn dims(&mut self, x: HirNodeId) -> Vec<usize> {
        let g = self.g();
        g.shape(x)
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect()
    }

    fn model(&mut self, cfg: &ClassifierConfig, batch: usize) -> Result<()> {
        let [h, w] = cfg.input;
        let x = self
            .g()
            .input("pixels", Shape::new(&[batch, 3, h, w], DType::F32));
        let mut pooled = None;
        let (features, head) = match &cfg.arch {
            Arch::Vit(v) => {
                let y = self.vit(v, x, cfg.num_classes > 0)?;
                if let Some(p) = v.pooler {
                    let p = self.linear(y, "pooler.dense", v.width, p, true)?;
                    let shape = self.g().shape(p).clone();
                    pooled = Some(self.g().activation(Activation::Tanh, p, shape));
                }
                (
                    y,
                    if v.layout == Layout::Timm {
                        "head"
                    } else {
                        "classifier"
                    },
                )
            }
            Arch::ResNet(r) => {
                let y = self.resnet(r, x, cfg.num_classes > 0)?;
                (
                    y,
                    if r.layout == Layout::Timm {
                        "fc"
                    } else {
                        "classifier.1"
                    },
                )
            }
            Arch::EfficientNet(e) => (self.efficientnet(e, x)?, "classifier"),
        };
        let mut outputs = vec![features];
        if cfg.num_classes > 0 {
            let y = self.linear(features, head, cfg.feature_dim(), cfg.num_classes, true)?;
            outputs.push(y);
        }
        outputs.extend(pooled);
        self.g().set_outputs(outputs);
        Ok(())
    }

    /// `x W^T + b` with PyTorch's `[out, in]` weight.
    fn linear(
        &mut self,
        x: HirNodeId,
        key: &str,
        i: usize,
        o: usize,
        bias: bool,
    ) -> Result<HirNodeId> {
        let w = self.src.take(&format!("{key}.weight"), &[o, i])?;
        let b = match bias {
            true => Some(self.src.take(&format!("{key}.bias"), &[o])?),
            false => None,
        };
        Ok(self.linear_from(x, key, w, b, i, o))
    }

    fn linear_from(
        &mut self,
        x: HirNodeId,
        key: &str,
        w: Vec<f32>,
        b: Option<Vec<f32>>,
        i: usize,
        o: usize,
    ) -> HirNodeId {
        let w = if w.is_empty() {
            w
        } else {
            transpose_2d(&w, o, i)
        };
        let w = self.param(&format!("{key}.weight"), w, &[i, o]);
        let y = self.g().mm(x, w);
        match b {
            Some(b) => {
                let b = self.param(&format!("{key}.bias"), b, &[o]);
                self.g().add(y, b)
            }
            None => y,
        }
    }

    fn layer_norm(&mut self, x: HirNodeId, key: &str, d: usize, eps: f32) -> Result<HirNodeId> {
        let g = self.load(&format!("{key}.weight"), &[d])?;
        let b = self.load(&format!("{key}.bias"), &[d])?;
        Ok(self.g().ln(x, g, b, eps))
    }

    /// Convolution with a bias, or with the batch norm `bn` folded in.
    fn conv(
        &mut self,
        x: HirNodeId,
        key: &str,
        bn: Option<(&str, f64)>,
        c: Conv,
    ) -> Result<HirNodeId> {
        let d = self.dims(x);
        let k = c.kernel;
        let shape = [c.out, d[1] / c.groups, k, k];
        let mut w = self.src.take(&format!("{key}.weight"), &shape)?;
        let bias = match bn {
            None => self.src.take(&format!("{key}.bias"), &[c.out])?,
            Some((bn, eps)) => {
                let mut take = |n: &str| self.src.take(&format!("{bn}.{n}"), &[c.out]);
                let (g, b) = (take("weight")?, take("bias")?);
                let (mean, var) = (take("running_mean")?, take("running_var")?);
                let scale: Vec<f64> = g
                    .iter()
                    .zip(&var)
                    .map(|(&g, &v)| f64::from(g) / (f64::from(v) + eps).sqrt())
                    .collect();
                let per = shape[1..].iter().product();
                for (filter, s) in w.chunks_exact_mut(per).zip(&scale) {
                    for v in filter {
                        *v = (f64::from(*v) * s) as f32;
                    }
                }
                b.iter()
                    .zip(mean.iter().zip(&scale))
                    .map(|(&b, (&m, s))| (f64::from(b) - f64::from(m) * s) as f32)
                    .collect()
            }
        };
        let (mut x, mut pad, mut hw) = (x, [(k - 1) / 2; 2], [d[2], d[3]]);
        if c.same {
            let pads = hw.map(|n| {
                let total = ((n.div_ceil(c.stride) - 1) * c.stride + k).saturating_sub(n);
                [total / 2, total - total / 2]
            });
            pad = [pads[0][0], pads[1][0]];
            // the convolution pads both sides alike, so an uneven pad is its own node
            if pads.iter().any(|p| p[0] != p[1]) {
                let pads4 = vec![[0, 0], [0, 0], pads[0], pads[1]];
                x = self.g().pad_(x, pads4, PadMode::Constant(0.0));
                hw = [0, 1].map(|i| hw[i] + pads[i][0] + pads[i][1]);
                pad = [0, 0];
            }
        }
        let out = [0, 1].map(|i| conv2d_spatial_output(hw[i], k, c.stride, pad[i], 1));
        let out = Shape::new(&[d[0], c.out, out[0], out[1]], DType::F32);
        let w = self.param(&format!("{key}.weight"), w, &shape);
        let b = self.param(&format!("{key}.bias"), bias, &[1, c.out, 1, 1]);
        let mut g = self.g();
        let y = g.conv2d(x, w, [k, k], [c.stride; 2], pad, c.groups, out);
        Ok(g.add(y, b))
    }

    /// Class token of a pre-norm ViT after the final layer norm.
    fn vit(&mut self, v: &VitConfig, x: HirNodeId, head: bool) -> Result<HirNodeId> {
        let timm = v.layout == Layout::Timm;
        let d = v.width;
        let batch = self.dims(x)[0];
        let [gh, gw] = [0, 1].map(|i| v.image[i] / v.patch[i]);
        let n = gh * gw;
        let pre = if head && !timm { "vit." } else { "" };
        let (patch, cls, pos) = if timm {
            (
                "patch_embed.proj".to_string(),
                "cls_token".to_string(),
                "pos_embed".to_string(),
            )
        } else {
            (
                format!("{pre}embeddings.patch_embeddings.projection"),
                format!("{pre}embeddings.cls_token"),
                format!("{pre}embeddings.position_embeddings"),
            )
        };
        let w = self.load(&format!("{patch}.weight"), &[d, 3, v.patch[0], v.patch[1]])?;
        let b = self.load(&format!("{patch}.bias"), &[d])?;
        let cls = self.load(&cls, &[1, 1, d])?;
        let pos = self.load(&pos, &[1, n + 1, d])?;
        let mut h = {
            let mut g = self.g();
            let out = Shape::new(&[batch, d, gh, gw], DType::F32);
            let y = g.conv2d(x, w, v.patch, v.patch, [0, 0], 1, out);
            let y = g.reshape_(y, vec![batch as i64, d as i64, n as i64]);
            let y = g.transpose_(y, vec![0, 2, 1]);
            let y = g.add(y, b);
            let cls = g.concat_(vec![cls; batch], 0);
            let y = g.concat_(vec![cls, y], 1);
            g.add(y, pos)
        };
        for i in 0..v.depth {
            let key = if timm {
                format!("blocks.{i}")
            } else {
                format!("{pre}encoder.layer.{i}")
            };
            let [norm1, proj, norm2, fc1, fc2] = if timm {
                ["norm1", "attn.proj", "norm2", "mlp.fc1", "mlp.fc2"]
            } else {
                [
                    "layernorm_before",
                    "attention.output.dense",
                    "layernorm_after",
                    "intermediate.dense",
                    "output.dense",
                ]
            }
            .map(|s| format!("{key}.{s}"));
            let y = self.layer_norm(h, &norm1, d, v.eps)?;
            let [q, k, val] = if timm {
                self.split_qkv(y, &format!("{key}.attn.qkv"), v)?
            } else {
                let mut one = |name: &str| {
                    let key = format!("{key}.attention.attention.{name}");
                    self.linear(y, &key, d, d, v.qkv_bias)
                };
                [one("query")?, one("key")?, one("value")?]
            };
            let y = {
                let mut g = self.g();
                let shape = attention_shape(g.shape(q));
                g.attention_kind(q, k, val, v.heads, d / v.heads, MaskKind::None, shape)
            };
            let y = self.linear(y, &proj, d, d, true)?;
            h = self.g().add(h, y);
            let y = self.layer_norm(h, &norm2, d, v.eps)?;
            let y = self.linear(y, &fc1, d, v.mlp, true)?;
            let y = self.g().gelu(y);
            let y = self.linear(y, &fc2, v.mlp, d, true)?;
            h = self.g().add(h, y);
        }
        let cls = {
            let mut g = self.g();
            let y = g.narrow_(h, 1, 0, 1);
            g.reshape_(y, vec![batch as i64, d as i64])
        };
        let norm = if timm {
            "norm".to_string()
        } else {
            format!("{pre}layernorm")
        };
        self.layer_norm(cls, &norm, d, v.eps)
    }

    /// timm stores the three projections as one `[3 d, d]` matrix.
    fn split_qkv(&mut self, x: HirNodeId, key: &str, v: &VitConfig) -> Result<[HirNodeId; 3]> {
        let d = v.width;
        let w = self.src.take(&format!("{key}.weight"), &[3 * d, d])?;
        let b = match v.qkv_bias {
            true => Some(self.src.take(&format!("{key}.bias"), &[3 * d])?),
            false => None,
        };
        let part = |t: &[f32], i: usize| t.chunks(d * d.max(1)).nth(i).map(<[f32]>::to_vec);
        Ok([0, 1, 2].map(|i| {
            let w = part(&w, i).unwrap_or_default();
            let b = b
                .as_ref()
                .map(|b| b.chunks(d).nth(i).map(<[f32]>::to_vec).unwrap_or_default());
            self.linear_from(x, &format!("{key}.{i}"), w, b, d, d)
        }))
    }

    fn global_mean(&mut self, x: HirNodeId) -> HirNodeId {
        self.g().mean(x, vec![2, 3], false)
    }

    fn resnet(&mut self, r: &ResNetConfig, x: HirNodeId, head: bool) -> Result<HirNodeId> {
        const EPS: f64 = 1e-5;
        let timm = r.layout == Layout::Timm;
        let pre = if head { "resnet." } else { "" };
        let (conv, bn) = if timm {
            ("conv1".to_string(), "bn1".to_string())
        } else {
            let k = format!("{pre}embedder.embedder");
            (format!("{k}.convolution"), format!("{k}.normalization"))
        };
        let x = self.conv(x, &conv, Some((&bn, EPS)), Conv::new(r.stem, 7, 2))?;
        let mut x = {
            let d = self.dims(x);
            let mut g = self.g();
            let x = g.relu(x);
            let hw = [d[2], d[3]].map(|n| conv2d_spatial_output(n, 3, 2, 1, 1));
            g.add_node(
                Op::Pool {
                    kind: ReduceOp::Max,
                    kernel_size: vec![3, 3],
                    stride: vec![2, 2],
                    padding: vec![1, 1],
                },
                vec![x],
                Shape::new(&[d[0], d[1], hw[0], hw[1]], DType::F32),
            )
        };
        let mut width = r.stem;
        for (s, &(out, depth)) in r.stages.iter().enumerate() {
            for b in 0..depth {
                let stride = match (b, s) {
                    (0, 0) => r.first_stage_stride,
                    (0, _) => 2,
                    _ => 1,
                };
                let key = if timm {
                    format!("layer{}.{b}", s + 1)
                } else {
                    format!("{pre}encoder.stages.{s}.layers.{b}")
                };
                let convs = if r.bottleneck {
                    let mid = out / 4;
                    let (s1, s3) = if r.stride_in_1x1 {
                        (stride, 1)
                    } else {
                        (1, stride)
                    };
                    vec![
                        Conv::new(mid, 1, s1),
                        Conv::new(mid, 3, s3),
                        Conv::new(out, 1, 1),
                    ]
                } else {
                    vec![Conv::new(out, 3, stride), Conv::new(out, 3, 1)]
                };
                let last = convs.len() - 1;
                let mut y = x;
                for (i, c) in convs.into_iter().enumerate() {
                    let (conv, bn) = if timm {
                        (format!("{key}.conv{}", i + 1), format!("{key}.bn{}", i + 1))
                    } else {
                        let k = format!("{key}.layer.{i}");
                        (format!("{k}.convolution"), format!("{k}.normalization"))
                    };
                    y = self.conv(y, &conv, Some((&bn, EPS)), c)?;
                    if i < last {
                        y = self.g().relu(y);
                    }
                }
                if stride != 1 || width != out {
                    let (conv, bn) = if timm {
                        (format!("{key}.downsample.0"), format!("{key}.downsample.1"))
                    } else {
                        let k = format!("{key}.shortcut");
                        (format!("{k}.convolution"), format!("{k}.normalization"))
                    };
                    x = self.conv(x, &conv, Some((&bn, EPS)), Conv::new(out, 1, stride))?;
                }
                let mut g = self.g();
                let y = g.add(y, x);
                x = g.relu(y);
                width = out;
            }
        }
        Ok(self.global_mean(x))
    }

    fn efficientnet(&mut self, e: &EfficientNetConfig, x: HirNodeId) -> Result<HirNodeId> {
        let conv = |out, kernel, stride| Conv {
            same: e.same_padding,
            ..Conv::new(out, kernel, stride)
        };
        let eps = e.bn_eps;
        let y = self.conv(x, "conv_stem", Some(("bn1", eps)), conv(e.stem, 3, 2))?;
        let mut x = self.g().silu(y);
        let mut width = e.stem;
        for (s, st) in e.stages.iter().enumerate() {
            for r in 0..st.repeats {
                let stride = if r == 0 { st.stride } else { 1 };
                let key = format!("blocks.{s}.{r}");
                let [bn1, bn2, bn3] = [1, 2, 3].map(|i| format!("{key}.bn{i}"));
                let mid = width * st.expand;
                let y = match st.block {
                    Block::Conv => {
                        let c = conv(st.channels, 3, stride);
                        let y = self.conv(x, &format!("{key}.conv"), Some((&bn1, eps)), c)?;
                        self.g().silu(y)
                    }
                    Block::FusedMbConv => {
                        let c = conv(mid, 3, stride);
                        let y = self.conv(x, &format!("{key}.conv_exp"), Some((&bn1, eps)), c)?;
                        let y = self.g().silu(y);
                        let c = conv(st.channels, 1, 1);
                        self.conv(y, &format!("{key}.conv_pwl"), Some((&bn2, eps)), c)?
                    }
                    Block::MbConv => {
                        let c = conv(mid, 1, 1);
                        let y = self.conv(x, &format!("{key}.conv_pw"), Some((&bn1, eps)), c)?;
                        let y = self.g().silu(y);
                        let c = Conv {
                            groups: mid,
                            ..conv(mid, 3, stride)
                        };
                        let y = self.conv(y, &format!("{key}.conv_dw"), Some((&bn2, eps)), c)?;
                        let y = self.g().silu(y);
                        // squeezed to a quarter of the block's input, not of `mid`
                        let y = self.squeeze_excite(y, &format!("{key}.se"), mid, width / 4)?;
                        let c = conv(st.channels, 1, 1);
                        self.conv(y, &format!("{key}.conv_pwl"), Some((&bn3, eps)), c)?
                    }
                };
                x = if stride == 1 && width == st.channels {
                    self.g().add(y, x)
                } else {
                    y
                };
                width = st.channels;
            }
        }
        let y = self.conv(x, "conv_head", Some(("bn2", eps)), conv(e.head, 1, 1))?;
        let y = self.g().silu(y);
        Ok(self.global_mean(y))
    }

    fn squeeze_excite(
        &mut self,
        x: HirNodeId,
        key: &str,
        c: usize,
        mid: usize,
    ) -> Result<HirNodeId> {
        let s = self.g().mean(x, vec![2, 3], true);
        let s = self
            .conv(s, &format!("{key}.conv_reduce"), None, Conv::new(mid, 1, 1))
            .with_context(|| format!("{key}: {c} to {mid} channels"))?;
        let s = self.g().silu(s);
        let s = self.conv(s, &format!("{key}.conv_expand"), None, Conv::new(c, 1, 1))?;
        let mut g = self.g();
        let shape = g.shape(s).clone();
        let s = g.activation(Activation::Sigmoid, s, shape);
        Ok(g.mul(x, s))
    }
}
