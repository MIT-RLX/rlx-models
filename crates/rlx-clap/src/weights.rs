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

//! Reading a checkpoint and checking it against the config, tensor by tensor.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_core::weight_map::WeightMap;
use rlx_torch_ckpt::PtModel;

use crate::config::{AudioConfig, ClapConfig, TextConfig};

pub(crate) const AUDIO: &str = "audio_model.audio_encoder";

/// Tensors a checkpoint may hold that are not read, with the reason.
pub fn unused_reason(name: &str) -> Option<&'static str> {
    match name {
        "text_model.embeddings.position_ids" => Some("row numbers of the position table"),
        "text_model.embeddings.token_type_ids" => Some("zeros"),
        "audio_model.audio_encoder.batch_norm.num_batches_tracked" => TRAINING,
        _ if name.ends_with(".attention.self.relative_position_index") => {
            Some("follows from the window size")
        }
        _ if name.contains(".fusion_model.") && name.ends_with(".num_batches_tracked") => TRAINING,
        _ => None,
    }
}

const TRAINING: Option<&str> = Some("batch norm's training step counter");

type Shapes = Vec<(String, Vec<usize>)>;

/// Weight `w`, and bias `[b]` unless 0.
fn put(t: &mut Shapes, key: &str, w: &[usize], b: usize) {
    t.push((format!("{key}.weight"), w.to_vec()));
    if b > 0 {
        t.push((format!("{key}.bias"), vec![b]));
    }
}

fn batch_norm(t: &mut Shapes, key: &str, d: usize) {
    put(t, key, &[d], d);
    t.push((format!("{key}.running_mean"), vec![d]));
    t.push((format!("{key}.running_var"), vec![d]));
}

fn projection(t: &mut Shapes, key: &str, i: usize, o: usize) {
    put(t, &format!("{key}.linear1"), &[o, i], o);
    put(t, &format!("{key}.linear2"), &[o, o], o);
}

pub(crate) fn text_tensors(c: &TextConfig, projection_dim: usize) -> Shapes {
    let b = &c.bert;
    let (d, mlp) = (b.hidden_size, b.intermediate_size);
    let mut t = vec![];
    for (name, rows) in [
        ("word", b.vocab_size),
        ("position", b.max_position_embeddings),
        ("token_type", b.type_vocab_size),
    ] {
        let key = format!("text_model.embeddings.{name}_embeddings");
        put(&mut t, &key, &[rows, d], 0);
    }
    put(&mut t, "text_model.embeddings.LayerNorm", &[d], d);
    for i in 0..b.num_hidden_layers {
        let k = format!("text_model.encoder.layer.{i}");
        for p in ["self.query", "self.key", "self.value", "output.dense"] {
            put(&mut t, &format!("{k}.attention.{p}"), &[d, d], d);
        }
        put(&mut t, &format!("{k}.attention.output.LayerNorm"), &[d], d);
        put(&mut t, &format!("{k}.intermediate.dense"), &[mlp, d], mlp);
        put(&mut t, &format!("{k}.output.dense"), &[d, mlp], d);
        put(&mut t, &format!("{k}.output.LayerNorm"), &[d], d);
    }
    put(&mut t, "text_model.pooler.dense", &[d, d], d);
    projection(&mut t, "text_projection", d, projection_dim);
    t
}

pub(crate) fn audio_tensors(c: &AudioConfig, projection_dim: usize) -> Shapes {
    let (d, p) = (c.width(0), c.patch_size);
    let mut t = vec![];
    batch_norm(&mut t, &format!("{AUDIO}.batch_norm"), c.num_mel_bins);
    let k = format!("{AUDIO}.patch_embed");
    put(&mut t, &format!("{k}.proj"), &[d, 1, p, p], d);
    if c.patch_layer_norm {
        put(&mut t, &format!("{k}.norm"), &[d], d);
    }
    if c.enable_fusion {
        let mid = d / c.aff_block_r;
        put(&mut t, &format!("{k}.mel_conv2d"), &[d, 1, p, 3 * p], d);
        // global_att starts with a pooling layer
        for (branch, first) in [("local_att", 0), ("global_att", 1)] {
            let key = |i: usize| format!("{k}.fusion_model.{branch}.{}", first + i);
            put(&mut t, &key(0), &[mid, d, 1, 1], mid);
            batch_norm(&mut t, &key(1), mid);
            put(&mut t, &key(3), &[d, mid, 1, 1], d);
            batch_norm(&mut t, &key(4), d);
        }
    }
    let stages = c.depths.len();
    let table = (2 * c.window_size - 1).pow(2);
    for (s, &depth) in c.depths.iter().enumerate() {
        let (d, heads) = (c.width(s), c.num_attention_heads[s]);
        let mlp = c.mlp(d);
        for i in 0..depth {
            let k = format!("{AUDIO}.layers.{s}.blocks.{i}");
            put(&mut t, &format!("{k}.layernorm_before"), &[d], d);
            put(&mut t, &format!("{k}.layernorm_after"), &[d], d);
            let bias = format!("{k}.attention.self.relative_position_bias_table");
            t.push((bias, vec![table, heads]));
            for q in ["query", "key", "value"] {
                let b = if c.qkv_bias { d } else { 0 };
                put(&mut t, &format!("{k}.attention.self.{q}"), &[d, d], b);
            }
            put(&mut t, &format!("{k}.attention.output.dense"), &[d, d], d);
            put(&mut t, &format!("{k}.intermediate.dense"), &[mlp, d], mlp);
            put(&mut t, &format!("{k}.output.dense"), &[d, mlp], d);
        }
        if s + 1 < stages {
            let k = format!("{AUDIO}.layers.{s}.downsample");
            put(&mut t, &format!("{k}.norm"), &[4 * d], 4 * d);
            put(&mut t, &format!("{k}.reduction"), &[2 * d, 4 * d], 0);
        }
    }
    let last = c.hidden_size();
    put(&mut t, &format!("{AUDIO}.norm"), &[last], last);
    projection(&mut t, "audio_projection", last, projection_dim);
    t
}

/// Every tensor of a checkpoint with this config, besides those with an
/// [`unused_reason`].
pub fn expected_tensors(c: &ClapConfig) -> Shapes {
    let mut t = text_tensors(&c.text, c.projection_dim);
    t.extend(audio_tensors(&c.audio, c.projection_dim));
    t.push(("logit_scale_a".into(), vec![]));
    t.push(("logit_scale_t".into(), vec![]));
    t
}

/// Fails on missing, misshapen and unknown tensors.
pub fn check(c: &ClapConfig, w: &WeightMap) -> Result<()> {
    let want = expected_tensors(c);
    let mut bad = vec![];
    for (k, shape) in &want {
        match w.get(k) {
            None => bad.push(format!("{k} is missing")),
            Some((_, got)) if got != shape => {
                bad.push(format!("{k} is {got:?}, expected {shape:?}"));
            }
            Some(_) => {}
        }
    }
    let known: BTreeSet<&str> = want.iter().map(|(k, _)| k.as_str()).collect();
    let extra: BTreeSet<&str> = w
        .keys()
        .filter(|k| !known.contains(k) && unused_reason(k).is_none())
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

/// A folder's weights: `model.safetensors` (or its shards), else `pytorch_model.bin`.
/// No pickle code is run.
pub fn load(dir: &Path) -> Result<WeightMap> {
    let bin = dir.join("pytorch_model.bin");
    let has = |f: &str| dir.join(f).is_file();
    if has("model.safetensors") || has("model.safetensors.index.json") || !bin.is_file() {
        return WeightMap::from_resolved_safetensors_only(dir, "rlx-clap");
    }
    let pt = PtModel::open(&bin).with_context(|| format!("reading {}", bin.display()))?;
    let mut all = HashMap::new();
    for name in pt.names() {
        if unused_reason(&name).is_none() {
            let t = pt.tensor(&name)?;
            all.insert(name, (t.data, t.shape));
        }
    }
    Ok(WeightMap::from_tensors(all))
}
