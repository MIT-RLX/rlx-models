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

//! The two text encoders. The UNet reads their hidden states before the last layer, and of the
//! second one also the projected end token. `rlx-clip` has the settings and the tokenizer; its
//! graph returns the projection only, so the towers are built here.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_clip::{Activation, ClipTokenizer, TextConfig};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_runtime::Device;
use serde_json::Value;

use crate::config::{get, object};
use crate::graph::Builder;
use crate::weights::Weights;

/// Tokens the encoders take.
pub const TOKENS: usize = 77;
/// CLIP's end token.
const END: u32 = 49407;
const TABLE: &str = "text_model.embeddings.token_embedding.weight";

/// CLIP's tokenizer with the padding of one encoder.
pub struct PromptTokenizer {
    tokenizer: ClipTokenizer,
    /// Never cuts, to see what is cut.
    whole: ClipTokenizer,
    pad: u32,
}

impl PromptTokenizer {
    /// Open a directory with `tokenizer.json` or `vocab.json` and `merges.txt`, padding as
    /// published for the first or the second encoder.
    pub fn open(dir: &Path, second: bool) -> Result<Self> {
        let open = |n| {
            ClipTokenizer::from_dir(dir, n).with_context(|| format!("tokenizer {}", dir.display()))
        };
        Ok(Self {
            tokenizer: open(TOKENS)?,
            whole: open(usize::MAX)?,
            pad: if second { 0 } else { END },
        })
    }

    /// The same, but padding as the directory says, if it does.
    pub fn open_own(dir: &Path, second: bool) -> Result<Self> {
        let mut out = Self::open(dir, second)?;
        for file in ["special_tokens_map.json", "tokenizer_config.json"] {
            let file = dir.join(file);
            if !file.is_file() {
                continue;
            }
            let json = object(&file)?;
            let token = get(&json, "pad_token");
            let token = token.map(|t| t.get("content").unwrap_or(t));
            if let Some(t) = token.and_then(Value::as_str) {
                out.pad = match t {
                    "<|endoftext|>" => END,
                    "!" => 0,
                    _ => bail!("{}: padding with {t} is not supported", dir.display()),
                };
                break;
            }
        }
        Ok(out)
    }

    /// The ids of a prompt, padded, and how many tokens did not fit.
    pub fn encode(&self, prompt: &str) -> Result<(Vec<u32>, usize)> {
        let mut ids = self.tokenizer.encode(prompt)?;
        let cut = self.whole.encode(prompt)?.len() - ids.len();
        ids.resize(TOKENS, self.pad);
        Ok((ids, cut))
    }
}

/// What an encoder makes of one prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Encoded {
    /// `[77, width]` for each number of skipped layers asked for.
    pub hidden: Vec<Vec<f32>>,
    /// The projected end token.
    pub pooled: Option<Vec<f32>>,
}

/// Encode prompts of 77 ids. `skips` are layers left out at the end besides the last one; with
/// `pooled` the whole network is run for the projection.
pub fn encode(
    cfg: &TextConfig,
    weights: &Weights,
    ids: &[Vec<u32>],
    skips: &[usize],
    pooled: bool,
    device: Device,
) -> Result<Vec<Encoded>> {
    let (b, outputs) = build(cfg, weights, skips, pooled, device)?;
    let d = cfg.hidden_size;
    let mut network = b.compile(outputs)?;
    let mut all = Vec::with_capacity(ids.len());
    for ids in ids {
        ensure!(ids.len() == TOKENS, "{} ids, expected {TOKENS}", ids.len());
        let x = weights.rows(TABLE, [cfg.vocab_size, d], ids)?;
        let mut inputs = vec![("tokens", &x[..])];
        let mut pool = vec![0f32; TOKENS];
        pool[cfg.pool_index(ids)?] = 1.0;
        if pooled {
            inputs.push(("pool", &pool));
        }
        let mut hidden = network.run(&inputs)?;
        let pooled = if pooled { hidden.pop() } else { None };
        all.push(Encoded { hidden, pooled });
    }
    Ok(all)
}

/// Check the names and shapes of the tensors that are used.
pub fn check(cfg: &TextConfig, weights: &Weights, pooled: bool) -> Result<()> {
    weights.check(TABLE, &[cfg.vocab_size, cfg.hidden_size])?;
    build(cfg, weights, &[0], pooled, Device::Cpu).map(|_| ())
}

/// Every module a LoRA can change, also those of layers that are not run.
pub fn modules(cfg: &TextConfig) -> Vec<(String, usize)> {
    let all = rlx_clip::weights::text_tensors(cfg).into_iter();
    all.filter(|(name, shape)| shape.len() == 2 && !name.contains(".embeddings."))
        .filter_map(|(name, shape)| Some((name.strip_suffix(".weight")?.to_string(), shape[0])))
        .collect()
}

fn build<'a>(
    cfg: &TextConfig,
    weights: &'a Weights,
    skips: &[usize],
    pooled: bool,
    device: Device,
) -> Result<(Builder<'a>, Vec<NodeId>)> {
    cfg.validate()?;
    let (d, layers) = (cfg.hidden_size, cfg.num_hidden_layers);
    ensure!(
        cfg.max_position_embeddings == TOKENS,
        "a text encoder for {} tokens, SDXL's take {TOKENS}",
        cfg.max_position_embeddings
    );
    ensure!(
        skips.iter().all(|s| s + 1 < layers),
        "{skips:?} layers skipped of an encoder with {layers}"
    );
    let mut b = Builder::new("sdxl_text", weights, device);
    let x = b.input("tokens", &[1, TOKENS, d]);
    let positions = b.tensor(
        "text_model.embeddings.position_embedding.weight",
        &[TOKENS, d],
    )?;
    let positions = b.reshape(positions, &[1, TOKENS, d]);
    let mut x = b.g.add(x, positions);
    let mut states = vec![x];
    let last = layers - 1 - skips.iter().min().copied().unwrap_or(0);
    for i in 0..if pooled { layers } else { last } {
        x = layer(&mut b, cfg, x, i)?;
        states.push(x);
    }
    let mut outputs = Vec::new();
    for skip in skips {
        outputs.push(b.own(states[layers - 1 - skip]));
    }
    if pooled {
        let x = b.layer_norm(x, "text_model.final_layer_norm", cfg.layer_norm_eps)?;
        let pool = b.input("pool", &[1, 1, TOKENS]);
        let x = b.g.mm(pool, x);
        outputs.push(b.linear(x, "text_projection", cfg.projection_dim, false)?);
    }
    Ok((b, outputs))
}

fn layer(b: &mut Builder, cfg: &TextConfig, x: NodeId, i: usize) -> Result<NodeId> {
    let (d, eps) = (cfg.hidden_size, cfg.layer_norm_eps);
    let name = format!("text_model.encoder.layers.{i}");
    let y = b.layer_norm(x, &format!("{name}.layer_norm1"), eps)?;
    let mut project = |l: &str| b.linear(y, &format!("{name}.self_attn.{l}"), d, true);
    let qkv = [project("q_proj")?, project("k_proj")?, project("v_proj")?];
    let y = b.attention(qkv, cfg.num_attention_heads, MaskKind::Causal);
    let y = b.linear(y, &format!("{name}.self_attn.out_proj"), d, true)?;
    let x = b.g.add(x, y);
    let y = b.layer_norm(x, &format!("{name}.layer_norm2"), eps)?;
    let y = b.linear(y, &format!("{name}.mlp.fc1"), cfg.intermediate_size, true)?;
    let y = match cfg.hidden_act {
        Activation::Gelu => b.g.gelu(y),
        Activation::QuickGelu => {
            let k = b.values(vec![1.702], &[1]);
            let s = b.g.mul(y, k);
            let s = b.g.sigmoid(s);
            b.g.mul(y, s)
        }
    };
    let y = b.linear(y, &format!("{name}.mlp.fc2"), d, true)?;
    Ok(b.g.add(x, y))
}
