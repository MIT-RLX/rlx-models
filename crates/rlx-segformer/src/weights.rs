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

//! Command line.
//! Reading a checkpoint, checking it tensor by tensor, and folding the decode head.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rlx_core::weight_map::{WeightMap, transpose_2d};
use rlx_torch_ckpt::PtModel;

use crate::config::{BATCH_NORM_EPS, Head, SegformerConfig, read_json};

/// Not read: batch norm's training step counter.
pub const UNUSED: &str = "decode_head.batch_norm.num_batches_tracked";

/// The graph's parameters by name. They do not depend on the image size.
pub type Params = HashMap<String, Vec<f32>>;

/// Every tensor the network reads, with its shape.
pub fn tensors(cfg: &SegformerConfig) -> Vec<(String, Vec<usize>)> {
    let mut out = vec![];
    let mut two = |k: String, w: Vec<usize>| {
        out.push((format!("{k}.bias"), vec![w[0]]));
        out.push((format!("{k}.weight"), w));
    };
    let enc = "segformer.encoder";
    let mut before = 3;
    for (s, st) in cfg.stages.iter().enumerate() {
        let d = st.width;
        let k = format!("{enc}.patch_embeddings.{s}");
        two(format!("{k}.proj"), vec![d, before, st.patch, st.patch]);
        two(format!("{k}.layer_norm"), vec![d]);
        for b in 0..st.depth {
            let k = format!("{enc}.block.{s}.{b}");
            for q in ["query", "key", "value"] {
                two(format!("{k}.attention.self.{q}"), vec![d, d]);
            }
            if st.reduction > 1 {
                let r = st.reduction;
                two(format!("{k}.attention.self.sr"), vec![d, d, r, r]);
                two(format!("{k}.attention.self.layer_norm"), vec![d]);
            }
            two(format!("{k}.attention.output.dense"), vec![d, d]);
            two(format!("{k}.layer_norm_1"), vec![d]);
            two(format!("{k}.layer_norm_2"), vec![d]);
            two(format!("{k}.mlp.dense1"), vec![st.mlp, d]);
            two(format!("{k}.mlp.dwconv.dwconv"), vec![st.mlp, 1, 3, 3]);
            two(format!("{k}.mlp.dense2"), vec![d, st.mlp]);
        }
        two(format!("{enc}.layer_norm.{s}"), vec![d]);
        before = d;
    }
    match cfg.head {
        Head::Classification => two("classifier".into(), vec![cfg.num_classes, before]),
        Head::Segmentation { width: d } => {
            for (s, st) in cfg.stages.iter().enumerate() {
                two(format!("decode_head.linear_c.{s}.proj"), vec![d, st.width]);
            }
            two("decode_head.batch_norm".into(), vec![d]);
            two(
                "decode_head.classifier".into(),
                vec![cfg.num_classes, d, 1, 1],
            );
            for n in ["running_mean", "running_var"] {
                out.push((format!("decode_head.batch_norm.{n}"), vec![d]));
            }
            let fuse = vec![d, d * cfg.stages.len(), 1, 1];
            out.push(("decode_head.linear_fuse.weight".into(), fuse));
        }
    }
    out
}

/// A missing, misshapen or unknown tensor is an error.
pub fn check(cfg: &SegformerConfig, w: &WeightMap) -> Result<()> {
    let want = tensors(cfg);
    let mut bad = vec![];
    for (k, shape) in &want {
        match w.get(k) {
            None => bad.push(format!("{k} is missing")),
            Some((_, got)) if got != shape => {
                bad.push(format!("{k} has shape {got:?}, not {shape:?}"));
            }
            Some(_) => {}
        }
    }
    let known: BTreeSet<&str> = want.iter().map(|(k, _)| k.as_str()).collect();
    let extra: BTreeSet<&str> = w
        .keys()
        .filter(|k| *k != UNUSED && !known.contains(k))
        .collect();
    bad.extend(extra.iter().map(|k| format!("{k} is unknown")));
    ensure!(
        bad.is_empty(),
        "the checkpoint does not match its config ({} tensors): {}{}",
        bad.len(),
        bad[..bad.len().min(4)].join("; "),
        if bad.len() > 4 { "; ..." } else { "" }
    );
    Ok(())
}

/// Check the checkpoint and turn it into the graph's parameters. Linear weights become
/// `[in, out]`; the decode head up to its ReLU becomes one linear map per stage, see
/// [`fold_head`].
pub fn prepare(cfg: &SegformerConfig, w: &mut WeightMap) -> Result<Params> {
    check(cfg, w)?;
    let mut p = Params::new();
    if let Head::Segmentation { width } = cfg.head {
        fold_head(cfg, width, w, &mut p)?;
    }
    for (k, shape) in tensors(cfg) {
        if !w.has(&k) {
            continue;
        }
        let (data, _) = w.take(&k)?;
        // the head's 1x1 convolution is a linear map as well
        let data = match shape[..] {
            [o, i] | [o, i, 1, 1] if !k.contains(".sr.") && !k.contains(".proj.") => {
                transpose_2d(&data, o, i)
            }
            _ => data,
        };
        p.insert(k, data);
    }
    Ok(p)
}

/// `relu(bn(fuse(concat(up(proj_i(x_i))))))` is `relu(sum_i up(x_i M_i) + b)`, because the
/// upsampling weights of a pixel sum to one and act on each channel alone. With the batch
/// norm's scale `s = g / sqrt(var + eps)`, `M_i = (s F_i W_i)^T` and
/// `b = b_bn - mean s + s sum_i F_i b_i`. This keeps the widest convolution of the model
/// off the finest grid.
fn fold_head(cfg: &SegformerConfig, d: usize, w: &mut WeightMap, p: &mut Params) -> Result<()> {
    let n = cfg.stages.len();
    let mut take = |k: &str| -> Result<Vec<f32>> { Ok(w.take(&format!("decode_head.{k}"))?.0) };
    let fuse = take("linear_fuse.weight")?;
    let [g, var, mean, b] =
        ["weight", "running_var", "running_mean", "bias"].map(|k| take(&format!("batch_norm.{k}")));
    let (g, var, mean, b) = (g?, var?, mean?, b?);
    let scale: Vec<f64> = g
        .iter()
        .zip(&var)
        .map(|(&g, &v)| f64::from(g) / (f64::from(v) + BATCH_NORM_EPS).sqrt())
        .collect();
    let mut bias: Vec<f64> = (0..d)
        .map(|o| f64::from(b[o]) - f64::from(mean[o]) * scale[o])
        .collect();
    for (s, st) in cfg.stages.iter().enumerate() {
        let c = st.width;
        let proj = take(&format!("linear_c.{s}.proj.weight"))?;
        let proj_b = take(&format!("linear_c.{s}.proj.bias"))?;
        // the last stage comes first in the concatenation
        let at = (n - 1 - s) * d;
        let mut m = vec![0f32; c * d];
        let mut row = vec![0f64; c];
        for o in 0..d {
            row.fill(0.0);
            let f = &fuse[o * n * d + at..][..d];
            for (&f, (w, &b)) in f.iter().zip(proj.chunks_exact(c).zip(&proj_b)) {
                let f = f64::from(f) * scale[o];
                bias[o] += f * f64::from(b);
                for (r, &w) in row.iter_mut().zip(w) {
                    *r += f * f64::from(w);
                }
            }
            for (i, r) in row.iter().enumerate() {
                m[i * d + o] = *r as f32;
            }
        }
        p.insert(format!("decode_head.fused.{s}.weight"), m);
    }
    let bias = bias.into_iter().map(|b| b as f32).collect();
    p.insert("decode_head.fused.bias".into(), bias);
    Ok(())
}

/// A folder's weights: `model.safetensors`, its sharded form, or `pytorch_model.bin`, in
/// this order.
pub fn load(dir: &Path) -> Result<WeightMap> {
    let safe = dir.join("model.safetensors");
    let index = dir.join("model.safetensors.index.json");
    let bin = dir.join("pytorch_model.bin");
    if safe.is_file() {
        return safetensors(&safe);
    }
    let mut all = HashMap::new();
    if index.is_file() {
        let v = read_json(&index)?;
        let map = v["weight_map"].as_object().context("no weight_map")?;
        let files: BTreeSet<&str> = map.values().filter_map(|f| f.as_str()).collect();
        for f in files {
            let f = PathBuf::from(f);
            all.extend(safetensors(&dir.join(f.file_name().context("shard name")?))?.take_all());
        }
    } else {
        ensure!(
            bin.is_file(),
            "neither model.safetensors nor pytorch_model.bin in {}",
            dir.display()
        );
        // reads the state dict without running any pickle code
        let pt = PtModel::open(&bin).with_context(|| format!("reading {}", bin.display()))?;
        for name in pt.names() {
            if name != UNUSED {
                let t = pt.tensor(&name)?;
                all.insert(name, (t.data, t.shape));
            }
        }
    }
    Ok(WeightMap::from_tensors(all))
}

fn safetensors(file: &Path) -> Result<WeightMap> {
    WeightMap::from_file(file.to_str().context("non-UTF-8 weights path")?)
        .with_context(|| format!("reading {}", file.display()))
}
