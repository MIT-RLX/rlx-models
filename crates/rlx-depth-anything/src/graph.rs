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

//! The network as one graph per input size: `pixels` `[B, 3, H, W]` to `depth`
//! `[B, 1, H', W']`, where `H'` and `W'` are `H` and `W` cut to whole patches.
//!
//! The layers come from [`rlx_depth_pro2::nn`]; this module adds the DINOv2 blocks and
//! Depth Anything's own fusion, which resizes bilinearly with aligned corners.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use rlx_depth_pro2::nn::Builder;
use rlx_depth_pro2::weights::Weights;
use rlx_ir::hir::HirNodeId;
use rlx_ir::op::Activation;
use rlx_ir::{Graph, HirGraphExt};

use crate::config::{Backbone, DepthAnythingConfig, DepthKind, Reassemble};
use crate::resize::bicubic;

const POSITIONS: &str = "backbone.embeddings.position_embeddings";

/// Every tensor the graph reads, with its shape.
pub fn tensors(cfg: &DepthAnythingConfig) -> Vec<(String, Vec<usize>)> {
    let b = &cfg.backbone;
    let (d, p) = (b.width, b.patch);
    let mut out: Vec<(String, Vec<usize>)> = vec![
        ("backbone.embeddings.cls_token".into(), vec![1, 1, d]),
        (POSITIONS.into(), vec![1, b.grid * b.grid + 1, d]),
    ];
    let mut layer = |name: String, weight: Vec<usize>, bias: Option<usize>| {
        out.push((format!("{name}.weight"), weight));
        out.extend(bias.map(|n| (format!("{name}.bias"), vec![n])));
    };
    layer(
        "backbone.embeddings.patch_embeddings.projection".into(),
        vec![d, 3, p, p],
        Some(d),
    );
    let layers = b.taps.last().copied().unwrap_or(0);
    for i in 0..layers {
        let k = format!("backbone.encoder.layer.{i}");
        for name in ["norm1", "norm2"] {
            layer(format!("{k}.{name}"), vec![d], Some(d));
        }
        for name in ["query", "key", "value"] {
            let bias = b.qkv_bias.then_some(d);
            layer(format!("{k}.attention.attention.{name}"), vec![d, d], bias);
        }
        layer(format!("{k}.attention.output.dense"), vec![d, d], Some(d));
        let (up, down, wide) = if b.swiglu {
            ("weights_in", "weights_out", 2 * b.mlp)
        } else {
            ("fc1", "fc2", b.mlp)
        };
        layer(format!("{k}.mlp.{up}"), vec![wide, d], Some(wide));
        layer(format!("{k}.mlp.{down}"), vec![d, b.mlp], Some(d));
    }
    if b.tap_norm {
        layer("backbone.layernorm".into(), vec![d], Some(d));
    }
    let f = cfg.fusion;
    for block in 0..=cfg.head_in {
        let level = cfg.neck.len() - 1 - block;
        let (c, how) = cfg.neck[level];
        let k = format!("neck.reassemble_stage.layers.{level}");
        layer(format!("{k}.projection"), vec![c, d, 1, 1], Some(c));
        match how {
            Reassemble::Up(n) => layer(format!("{k}.resize"), vec![c, c, n, n], Some(c)),
            Reassemble::Same => {}
            Reassemble::Down(_) => layer(format!("{k}.resize"), vec![c, c, 3, 3], Some(c)),
        }
        layer(format!("neck.convs.{level}"), vec![f, c, 3, 3], None);
        let k = format!("neck.fusion_stage.layers.{block}");
        layer(format!("{k}.projection"), vec![f, f, 1, 1], Some(f));
        for unit in usize::from(block == 0)..2 {
            for conv in 1..3 {
                layer(
                    format!("{k}.residual_layer{}.convolution{conv}", unit + 1),
                    vec![f, f, 3, 3],
                    Some(f),
                );
            }
        }
    }
    layer("head.conv1".into(), vec![f / 2, f, 3, 3], Some(f / 2));
    layer(
        "head.conv2".into(),
        vec![cfg.head, f / 2, 3, 3],
        Some(cfg.head),
    );
    layer("head.conv3".into(), vec![1, cfg.head, 1, 1], Some(1));
    for i in 0..layers {
        for s in 1..3 {
            let k = format!("backbone.encoder.layer.{i}.layer_scale{s}.lambda1");
            out.push((k, vec![d]));
        }
    }
    out.sort();
    out
}

/// Why the graph leaves a tensor of the checkpoint alone, or `None` if it should not
/// be there.
pub fn unused_reason(cfg: &DepthAnythingConfig, name: &str) -> Option<&'static str> {
    let index = |prefix: &str| -> Option<usize> {
        name.strip_prefix(prefix)?.split('.').next()?.parse().ok()
    };
    let b = &cfg.backbone;
    let last = cfg.neck.len() - 1;
    let level = index("neck.reassemble_stage.layers.").or(index("neck.convs."));
    if name == "backbone.embeddings.mask_token" {
        Some("only masked-image pretraining uses it")
    } else if name.starts_with("neck.fusion_stage.layers.0.residual_layer1.") {
        Some("the first fusion block has no second input to refine")
    } else if name.starts_with("backbone.layernorm.") && !b.tap_norm {
        Some("apply_layernorm is false")
    } else if index("backbone.encoder.layer.")
        .is_some_and(|i| i < b.depth && b.taps.last().is_some_and(|&t| i >= t))
    {
        Some("it comes after the last block the neck reads")
    } else if index("neck.fusion_stage.layers.").is_some_and(|i| i <= last && i > cfg.head_in)
        || level.is_some_and(|i| i <= last && last - i > cfg.head_in)
    {
        Some("it comes after the fusion block the head reads")
    } else {
        None
    }
}

/// Checks a whole checkpoint: a missing, misshapen or unknown tensor is an error.
pub fn check(cfg: &DepthAnythingConfig, weights: &Weights) -> Result<()> {
    let want = tensors(cfg);
    for (name, shape) in &want {
        let got = weights.shape(name)?;
        ensure!(
            got == shape,
            "{name}: expected shape {shape:?}, got {got:?}"
        );
    }
    let extra: Vec<&str> = weights
        .names()
        .into_iter()
        .filter(|n| want.binary_search_by(|w| w.0.as_str().cmp(n)).is_err())
        .filter(|n| unused_reason(cfg, n).is_none())
        .collect();
    ensure!(
        extra.is_empty(),
        "{} tensors do not belong to this model, e.g. {:?}",
        extra.len(),
        &extra[..extra.len().min(4)]
    );
    Ok(())
}

/// A graph for one input size.
pub struct Built {
    pub graph: Graph,
    pub params: HashMap<String, Vec<f32>>,
    /// Checkpoint tensors it read, sorted.
    pub read: Vec<String>,
    /// Height and width of the depth map.
    pub output: [usize; 2],
}

/// Build the graph for `batch` inputs of `height` x `width`.
pub fn build(
    cfg: &DepthAnythingConfig,
    weights: &Weights,
    batch: usize,
    [height, width]: [usize; 2],
) -> Result<Built> {
    let v = &cfg.backbone;
    let (gh, gw) = (height / v.patch, width / v.patch);
    ensure!(
        batch > 0 && gh > 0 && gw > 0,
        "{batch} inputs of {width}x{height} hold no {0}x{0} patch",
        v.patch
    );
    let mut b = Builder::new("rlx_depth_anything", weights);
    let pixels = b.input("pixels", &[batch, 3, height, width]);
    let taps = encode(&mut b, v, weights, pixels, [gh, gw])?;

    // coarsest level first: add the refined level, refine, resize to the next level
    let last = cfg.neck.len() - 1;
    let mut fused = None;
    for block in 0..=cfg.head_in {
        let level = last - block;
        let (_, how) = cfg.neck[level];
        let k = format!("neck.reassemble_stage.layers.{level}");
        let x = {
            let mut g = b.g();
            let x = g.narrow_(taps[level], 1, 1, gh * gw);
            let x = g.transpose_(x, vec![0, 2, 1]);
            g.reshape_(x, [batch, v.width, gh, gw].map(|n| n as i64).to_vec())
        };
        let x = b.conv(x, &format!("{k}.projection"), 1, 0, true)?;
        let x = match how {
            Reassemble::Up(_) => b.conv_transpose(x, &format!("{k}.resize"), true)?,
            Reassemble::Same => x,
            Reassemble::Down(s) => b.conv(x, &format!("{k}.resize"), s, 1, true)?,
        };
        let x = b.conv(x, &format!("neck.convs.{level}"), 1, 1, false)?;

        let k = format!("neck.fusion_stage.layers.{block}");
        let x = match fused {
            None => x,
            Some(y) => {
                let x = residual(&mut b, x, &format!("{k}.residual_layer1"))?;
                b.g().add(y, x)
            }
        };
        let x = residual(&mut b, x, &format!("{k}.residual_layer2"))?;
        let [_, _, h, w] = b.nchw(x);
        let (h, w) = match level.checked_sub(1) {
            Some(next) => {
                let how = cfg.neck[next].1;
                (how.side(gh), how.side(gw))
            }
            None => (2 * h, 2 * w),
        };
        let x = upsample(&mut b, x, [h, w]);
        fused = Some(b.conv(x, &format!("{k}.projection"), 1, 0, true)?);
    }
    let x = fused.expect("at least one fusion block");

    let output = [gh * v.patch, gw * v.patch];
    let x = b.conv(x, "head.conv1", 1, 1, true)?;
    let x = upsample(&mut b, x, output);
    let x = b.conv(x, "head.conv2", 1, 1, true)?;
    let x = b.g().relu(x);
    let mut x = b.conv(x, "head.conv3", 1, 0, true)?;
    x = match cfg.kind {
        DepthKind::Relative => b.g().relu(x),
        DepthKind::Metric => {
            let mut g = b.g();
            let shape = g.shape(x).clone();
            g.activation(Activation::Sigmoid, x, shape)
        }
    };
    if cfg.max_depth != 1.0 {
        let m = b.constant("max_depth", vec![cfg.max_depth], &[1]);
        x = b.g().mul(x, m);
    }
    let (graph, params, read) = b.finish(vec![x])?;
    let mut read: Vec<String> = read.into_iter().chain([POSITIONS.to_string()]).collect();
    read.sort();
    Ok(Built {
        graph,
        params,
        read,
        output,
    })
}

/// The hidden states `[B, 1 + N, D]` at `v.taps`.
fn encode(
    b: &mut Builder<'_>,
    v: &Backbone,
    weights: &Weights,
    pixels: HirNodeId,
    [gh, gw]: [usize; 2],
) -> Result<Vec<HirNodeId>> {
    let (d, n) = (v.width, gh * gw);
    let k = "backbone.embeddings";
    let x = b.conv(
        pixels,
        &format!("{k}.patch_embeddings.projection"),
        v.patch,
        0,
        true,
    )?;
    let cls = b.weight(&format!("{k}.cls_token"), &[1, 1, d])?;
    let table = positions(v, &weights.get(POSITIONS)?.0, [gh, gw]);
    let table = b.constant(&format!("{POSITIONS}.{gh}x{gw}"), table, &[1, n + 1, d]);
    let batch = b.nchw(x)[0] as i64;
    let mut x = {
        let mut g = b.g();
        let x = g.reshape_(x, vec![batch, d as i64, n as i64]);
        let x = g.transpose_(x, vec![0, 2, 1]);
        let cls = g.expand_(cls, vec![batch, 1, d as i64]);
        let x = g.concat_(vec![cls, x], 1);
        g.add(x, table)
    };
    let mut taps = Vec::with_capacity(v.taps.len());
    for i in 0..=v.depth {
        if v.taps.contains(&i) {
            taps.push(if v.tap_norm {
                b.layer_norm(x, "backbone.layernorm", v.eps)?
            } else {
                x
            });
        }
        if taps.len() == v.taps.len() {
            break;
        }
        x = block(b, v, x, &format!("backbone.encoder.layer.{i}"))?;
    }
    Ok(taps)
}

/// The position table `[1 + grid², D]` for a `gh` x `gw` grid. The class token keeps its
/// own row; the patch rows are resized bicubically with half-pixel centres and the
/// scale `grid / size`, without DINOv2's 0.1 offset.
pub fn positions(v: &Backbone, table: &[f32], [gh, gw]: [usize; 2]) -> Vec<f32> {
    // a table without data is a shape-only build
    if table.is_empty() || (gh == v.grid && gw == v.grid) {
        return table.to_vec();
    }
    let (cls, patches) = table.split_at(v.width);
    let mut out = cls.to_vec();
    out.extend(bicubic(patches, [v.grid, v.grid], [gh, gw], v.width));
    out
}

fn block(b: &mut Builder<'_>, v: &Backbone, x: HirNodeId, k: &str) -> Result<HirNodeId> {
    let y = b.layer_norm(x, &format!("{k}.norm1"), v.eps)?;
    let mut project =
        |name: &str| b.linear(y, &format!("{k}.attention.attention.{name}"), v.qkv_bias);
    let (q, key, val) = (project("query")?, project("key")?, project("value")?);
    let y = b.sdpa(q, key, val, v.heads, v.width / v.heads);
    let y = b.linear(y, &format!("{k}.attention.output.dense"), true)?;
    let x = scaled_add(b, x, y, &format!("{k}.layer_scale1.lambda1"), v.width)?;

    let y = b.layer_norm(x, &format!("{k}.norm2"), v.eps)?;
    let y = if v.swiglu {
        let up = format!("{k}.mlp.weights_in");
        let gate = b.linear_part(y, &up, 0, 2, true)?;
        let value = b.linear_part(y, &up, 1, 2, true)?;
        let y = {
            let mut g = b.g();
            let gate = g.silu(gate);
            g.mul(gate, value)
        };
        b.linear(y, &format!("{k}.mlp.weights_out"), true)?
    } else {
        let y = b.linear(y, &format!("{k}.mlp.fc1"), true)?;
        let y = b.g().gelu(y);
        b.linear(y, &format!("{k}.mlp.fc2"), true)?
    };
    scaled_add(b, x, y, &format!("{k}.layer_scale2.lambda1"), v.width)
}

fn scaled_add(
    b: &mut Builder<'_>,
    x: HirNodeId,
    y: HirNodeId,
    scale: &str,
    width: usize,
) -> Result<HirNodeId> {
    let s = b.weight(scale, &[width])?;
    let mut g = b.g();
    let y = g.mul(y, s);
    Ok(g.add(x, y))
}

/// `interpolate(mode="bilinear", align_corners=True)` of `[N, C, h, w]`: a product with
/// a constant matrix per axis. `HirMut::resize_bilinear2d` computes the same in `f64`;
/// PyTorch's coordinates are `f32`, which shows at the depth edges of a real photo.
fn upsample(b: &mut Builder<'_>, x: HirNodeId, to: [usize; 2]) -> HirNodeId {
    let [n, c, h, w] = b.nchw(x);
    let mut x = x;
    // the last axis is resized, then swapped with the other one
    for (from, to, other) in [(w, to[1], h), (h, to[0], to[1])] {
        let m = b.constant(
            &format!("bilinear.{from}.{to}"),
            bilinear(from, to),
            &[from, to],
        );
        let mut g = b.g();
        let y = g.reshape_(x, vec![(n * c * other) as i64, from as i64]);
        let y = g.mm(y, m);
        let y = g.reshape_(y, [n, c, other, to].map(|n| n as i64).to_vec());
        x = g.transpose_(y, vec![0, 1, 3, 2]);
    }
    x
}

/// `[from, to]` matrix of the linear resize with aligned corners.
fn bilinear(from: usize, to: usize) -> Vec<f32> {
    let scale = if to > 1 {
        (from - 1) as f32 / (to - 1) as f32
    } else {
        0.0
    };
    let mut m = vec![0f32; from * to];
    for j in 0..to {
        let at = scale * j as f32;
        let i = (at.floor() as usize).min(from - 1);
        let t = at - i as f32;
        m[i * to + j] += 1.0 - t;
        m[(i + 1).min(from - 1) * to + j] += t;
    }
    m
}

fn residual(b: &mut Builder<'_>, x: HirNodeId, k: &str) -> Result<HirNodeId> {
    let mut y = x;
    for i in 1..3 {
        y = b.g().relu(y);
        y = b.conv(y, &format!("{k}.convolution{i}"), 1, 1, true)?;
    }
    Ok(b.g().add(y, x))
}
