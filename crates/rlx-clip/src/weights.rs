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
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use rlx_core::weight_map::{WeightMap, read_file_to_string};
use rlx_torch_ckpt::PtModel;

use crate::config::{ClipConfig, TextConfig, VisionConfig};

/// Buffers older `transformers` versions saved: `0..n`, the row numbers of the
/// position table. Never read.
pub const UNUSED: [&str; 2] = [
    "text_model.embeddings.position_ids",
    "vision_model.embeddings.position_ids",
];

type Shapes = Vec<(String, Vec<usize>)>;

fn encoder(out: &mut Shapes, prefix: &str, layers: usize, d: usize, mlp: usize) {
    let mut two = |k: String, w: Vec<usize>, b: usize| {
        out.push((format!("{k}.weight"), w));
        out.push((format!("{k}.bias"), vec![b]));
    };
    for i in 0..layers {
        let k = format!("{prefix}.encoder.layers.{i}");
        for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            two(format!("{k}.self_attn.{p}"), vec![d, d], d);
        }
        two(format!("{k}.layer_norm1"), vec![d], d);
        two(format!("{k}.layer_norm2"), vec![d], d);
        two(format!("{k}.mlp.fc1"), vec![mlp, d], mlp);
        two(format!("{k}.mlp.fc2"), vec![d, mlp], d);
    }
}

/// Every tensor of the text tower.
pub fn text_tensors(c: &TextConfig) -> Shapes {
    let d = c.hidden_size;
    let (emb, ln) = ("text_model.embeddings", "text_model.final_layer_norm");
    let mut t = vec![
        (
            format!("{emb}.token_embedding.weight"),
            vec![c.vocab_size, d],
        ),
        (
            format!("{emb}.position_embedding.weight"),
            vec![c.max_position_embeddings, d],
        ),
        (format!("{ln}.weight"), vec![d]),
        (format!("{ln}.bias"), vec![d]),
        ("text_projection.weight".into(), vec![c.projection_dim, d]),
    ];
    encoder(
        &mut t,
        "text_model",
        c.num_hidden_layers,
        d,
        c.intermediate_size,
    );
    t
}

/// Every tensor of the vision tower.
pub fn vision_tensors(c: &VisionConfig) -> Shapes {
    let (d, p) = (c.hidden_size, c.patch_size);
    let emb = "vision_model.embeddings";
    let mut t = vec![
        (format!("{emb}.class_embedding"), vec![d]),
        (format!("{emb}.patch_embedding.weight"), vec![d, 3, p, p]),
        (
            format!("{emb}.position_embedding.weight"),
            vec![c.seq_len(), d],
        ),
        ("visual_projection.weight".into(), vec![c.projection_dim, d]),
    ];
    // "layrnorm" is the checkpoint's spelling
    for ln in ["pre_layrnorm", "post_layernorm"] {
        t.push((format!("vision_model.{ln}.weight"), vec![d]));
        t.push((format!("vision_model.{ln}.bias"), vec![d]));
    }
    encoder(
        &mut t,
        "vision_model",
        c.num_hidden_layers,
        d,
        c.intermediate_size,
    );
    t
}

/// Every tensor of a checkpoint with this config, besides [`UNUSED`].
pub fn expected_tensors(c: &ClipConfig) -> Shapes {
    let mut t = vec![];
    t.extend(c.text.iter().flat_map(text_tensors));
    t.extend(c.vision.iter().flat_map(vision_tensors));
    if c.text.is_some() && c.vision.is_some() {
        t.push(("logit_scale".into(), vec![]));
    }
    t
}

/// Fails on missing, misshapen and unknown tensors.
pub fn check(c: &ClipConfig, w: &WeightMap) -> Result<()> {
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
    let known: BTreeSet<&str> = want.iter().map(|(k, _)| k.as_str()).chain(UNUSED).collect();
    let extra: BTreeSet<&str> = w.keys().filter(|k| !known.contains(k)).collect();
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

/// A folder's weights: `model.safetensors`, its sharded form, or
/// `pytorch_model.bin`, in this order. Or a file of either kind.
pub fn load(path: &Path) -> Result<WeightMap> {
    let file = if path.is_dir() {
        let names = [
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
        ];
        let found = names.iter().map(|n| path.join(n)).find(|p| p.is_file());
        found.with_context(|| format!("none of {names:?} in {}", path.display()))?
    } else {
        path.to_path_buf()
    };
    match file.extension().and_then(|e| e.to_str()) {
        Some("safetensors") => safetensors(&file),
        Some("json") => sharded(&file),
        Some("bin" | "pt" | "pth") => torch(&file),
        _ => bail!("{}: not a .safetensors or .bin file", file.display()),
    }
}

fn safetensors(file: &Path) -> Result<WeightMap> {
    WeightMap::from_file(file.to_str().context("non-UTF-8 weights path")?)
        .with_context(|| format!("reading {}", file.display()))
}

fn sharded(index: &Path) -> Result<WeightMap> {
    let v: serde_json::Value = serde_json::from_str(&read_file_to_string(index)?)
        .with_context(|| format!("parsing {}", index.display()))?;
    let map = v["weight_map"].as_object().context("no weight_map")?;
    let files: BTreeSet<&str> = map.values().filter_map(|f| f.as_str()).collect();
    let dir = index.parent().unwrap_or(Path::new("."));
    let mut all = HashMap::new();
    for f in files {
        let f = PathBuf::from(f);
        let name = f.file_name().context("shard name")?;
        all.extend(safetensors(&dir.join(name))?.take_all());
    }
    Ok(WeightMap::from_tensors(all))
}

/// A `torch.save` state dict; no pickle code is run.
fn torch(file: &Path) -> Result<WeightMap> {
    let pt = PtModel::open(file).with_context(|| format!("reading {}", file.display()))?;
    let mut all = HashMap::new();
    for name in pt.names() {
        if !UNUSED.contains(&name.as_str()) {
            let t = pt.tensor(&name)?;
            all.insert(name, (t.data, t.shape));
        }
    }
    Ok(WeightMap::from_tensors(all))
}
