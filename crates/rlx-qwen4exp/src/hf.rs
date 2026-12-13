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

//! HF safetensors Qwen4 checkpoints (`qwen4_moe`), read as the GGUF the
//! emitters were written against.
//!
//! The emitters take llama.cpp's tensor names *and values*, and the converter
//! (`conversion/qwen4exp.py`) does more than rename. [`HfQwen4Loader`] answers
//! every GGUF key by applying the same transforms to the HF tensors on demand:
//!
//! * every norm gain except `ssm_norm` gets the `+1` the converter folds in
//!   (the config is then read with `rms_norm_offset = false`, as for a GGUF);
//! * `ssm_a = -exp(A_log)`;
//! * the linear layers' value heads move from grouped order (HF: by key head)
//!   to tiled order — `in_proj_qkv`'s v rows, `in_proj_z`, `in_proj_b/a`,
//!   the convolution's v channels, `dt_bias`, `A_log` and `out_proj`'s columns;
//! * the two depthwise convolutions lose their unit middle axis;
//! * two fused tensors are split: the indexer's `index_qk_proj` into q / k, and
//!   the experts' `gate_up_proj` into the gate and up banks.
//!
//! With that, the graph built from an HF directory is the graph built from its
//! GGUF conversion. The n-gram table is not a graph weight: [`HfPleRows`] reads
//! its rows straight from the checkpoint's shards.

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::SafetensorsCheckpoint;
use rlx_core::weight_loader::WeightLoader;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::config::{LayerKind, PleConstants, Qwen4ExpConfig};
use crate::ple::{PleRowSource, PleTelemetry};

/// Where an HF `Qwen4MoeForConditionalGeneration` keeps its text model.
pub const HF_TEXT_PREFIX: &str = "model.language_model.";

/// The config of an HF Qwen4 directory, as the GGUF path would describe it.
///
/// Reads `config.json`, switches the norm convention to the GGUF one (the
/// loader folds the `+1` in) and attaches the n-gram hash constants the
/// checkpoint publishes, so [`Qwen4ExpConfig::validate`] can check the
/// derived hash against them.
pub fn hf_config(dir: &Path) -> Result<Qwen4ExpConfig> {
    let mut cfg = Qwen4ExpConfig::from_hf_path(dir.join("config.json"))?;
    cfg.rms_norm_offset = false;
    let ckpt = SafetensorsCheckpoint::open(dir)?;
    cfg.ple_constants = read_ple_constants(&ckpt, &cfg)?;
    cfg.validate()?;
    Ok(cfg)
}

/// The int64 hash constants of the first PLE layer, read exactly — through
/// f32 their 45-bit multipliers would round.
pub fn read_ple_constants(
    ckpt: &SafetensorsCheckpoint,
    cfg: &Qwen4ExpConfig,
) -> Result<Option<PleConstants>> {
    let Some(&layer) = cfg.ple_layers.first() else {
        return Ok(None);
    };
    let base = format!("{HF_TEXT_PREFIX}layers.{layer}.ple.ple_embedding.");
    let ints = |name: &str| -> Result<Vec<u64>> {
        let key = format!("{base}{name}");
        let (bytes, dtype, _) = ckpt.tensor_raw(&key)?;
        if dtype != safetensors::Dtype::I64 {
            bail!("qwen4exp: {key} is {dtype:?}, expected I64");
        }
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as u64)
            .collect())
    };
    Ok(Some(PleConstants {
        layer_multipliers: ints("layer_multipliers")?,
        head_offsets: ints("ngram_heads_offsets")?,
        head_vocab_sizes: ints("ngram_heads_vocab_sizes")?,
    }))
}

/// How a GGUF key is produced from the HF checkpoint.
enum Rule {
    /// Read as is.
    Plain(String),
    /// A norm gain: `+1`.
    Gain(String),
    /// `[C, 1, K] → [C, K]`, the v channels (from `v_from`) reordered.
    Conv { hf: String, v_from: usize },
    /// Rows `[v_from..]` hold value heads of `per_head` rows each: reorder.
    TileRows {
        hf: String,
        v_from: usize,
        per_head: usize,
    },
    /// Columns hold value heads of `per_head` columns each: reorder.
    TileCols { hf: String, per_head: usize },
    /// `-exp(A_log)`, per value head, reordered.
    DecayA(String),
    /// `[1, n] → [n]`.
    Flatten(String),
    /// Rows `[..split]` of a fused tensor (first = true) or the rest.
    SplitRows {
        hf: String,
        split: usize,
        first: bool,
        sibling: String,
    },
    /// One half of every expert's `[2·F, H]` slab of `gate_up_proj`.
    ExpertHalf {
        hf: String,
        first: bool,
        sibling: String,
    },
}

/// [`WeightLoader`] over an HF Qwen4 directory that serves the GGUF keys and
/// values the emitters read (see the module docs for the transforms).
pub struct HfQwen4Loader {
    ckpt: SafetensorsCheckpoint,
    cfg: Qwen4ExpConfig,
    /// The other half of a split tensor, kept from when the first was read.
    pending: HashMap<String, (Vec<f32>, Vec<usize>)>,
    served: HashSet<String>,
}

impl HfQwen4Loader {
    /// `cfg` should come from [`hf_config`].
    pub fn open(dir: &Path, cfg: &Qwen4ExpConfig) -> Result<Self> {
        if cfg.rms_norm_offset {
            bail!("qwen4exp: HfQwen4Loader folds the norm offset; read the config with hf_config");
        }
        Ok(Self {
            ckpt: SafetensorsCheckpoint::open(dir)?,
            cfg: cfg.clone(),
            pending: HashMap::new(),
            served: HashSet::new(),
        })
    }

    /// The trunk's GGUF keys: the manifest without the MTP block, which an HF
    /// directory keeps in a separate `mtp.*` module this loader does not map,
    /// and without the n-gram table, which [`HfPleRows`] reads.
    pub fn trunk_keys(cfg: &Qwen4ExpConfig) -> Vec<String> {
        let mut keys: Vec<String> = cfg
            .tensor_manifest()
            .into_iter()
            .filter(|k| k != crate::ple::PLE_TABLE_TENSOR)
            .filter(|k| block_of(k).is_none_or(|(b, _)| b < cfg.num_hidden_layers))
            .collect();
        keys.sort();
        keys
    }

    fn convert(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some(v) = self.pending.remove(key) {
            return Ok(v);
        }
        let (nk, nv) = (self.cfg.n_k_heads(), self.cfg.n_v_heads());
        let load = |hf: &str| {
            self.ckpt
                .load_tensor_f32(hf)
                .with_context(|| format!("qwen4exp: reading `{hf}` for `{key}`"))
        };
        Ok(match rule(&self.cfg, key)? {
            Rule::Plain(hf) => load(&hf)?,
            Rule::Gain(hf) => {
                let (mut d, s) = load(&hf)?;
                d.iter_mut().for_each(|v| *v += 1.0);
                (d, s)
            }
            Rule::Flatten(hf) => {
                let (d, _) = load(&hf)?;
                let n = d.len();
                (d, vec![n])
            }
            Rule::DecayA(hf) => {
                let (d, s) = load(&hf)?;
                let mut d: Vec<f32> = d.iter().map(|a| -a.exp()).collect();
                tile_rows(&mut d, 0, 1, 1, nk, nv)?;
                (d, s)
            }
            Rule::TileRows {
                hf,
                v_from,
                per_head,
            } => {
                let (mut d, s) = load(&hf)?;
                let cols = s.get(1).copied().unwrap_or(1);
                tile_rows(&mut d, v_from, per_head, cols, nk, nv)?;
                (d, s)
            }
            Rule::Conv { hf, v_from } => {
                let (mut d, s) = load(&hf)?;
                let (ch, k) = match s.as_slice() {
                    [c, 1, k] | [c, k] => (*c, *k),
                    _ => bail!("qwen4exp: `{hf}` has shape {s:?}, expected [C, 1, K]"),
                };
                if v_from != usize::MAX {
                    tile_rows(&mut d, v_from, self.cfg.ssm_state_size, k, nk, nv)?;
                }
                (d, vec![ch, k])
            }
            Rule::TileCols { hf, per_head } => {
                let (d, s) = load(&hf)?;
                let [rows, cols] = s[..] else {
                    bail!("qwen4exp: `{hf}` has shape {s:?}, expected 2-D");
                };
                let mut t = transpose(&d, rows, cols);
                tile_rows(&mut t, 0, per_head, rows, nk, nv)?;
                (transpose(&t, cols, rows), s)
            }
            Rule::SplitRows {
                hf,
                split,
                first,
                sibling,
            } => {
                let (d, s) = load(&hf)?;
                let [rows, cols] = s[..] else {
                    bail!("qwen4exp: `{hf}` has shape {s:?}, expected 2-D");
                };
                if split >= rows {
                    bail!("qwen4exp: `{hf}` has {rows} rows, cannot split at {split}");
                }
                let a = (d[..split * cols].to_vec(), vec![split, cols]);
                let b = (d[split * cols..].to_vec(), vec![rows - split, cols]);
                let (mine, theirs) = if first { (a, b) } else { (b, a) };
                self.pending.insert(sibling, theirs);
                mine
            }
            Rule::ExpertHalf { hf, first, sibling } => {
                let (d, s) = load(&hf)?;
                let [e, two_f, h] = s[..] else {
                    bail!("qwen4exp: `{hf}` has shape {s:?}, expected [E, 2F, H]");
                };
                if two_f % 2 != 0 {
                    bail!("qwen4exp: `{hf}` has an odd fused width {two_f}");
                }
                let half = two_f / 2 * h;
                let (mut gate, mut up) =
                    (Vec::with_capacity(e * half), Vec::with_capacity(e * half));
                for slab in d.chunks_exact(2 * half) {
                    gate.extend_from_slice(&slab[..half]);
                    up.extend_from_slice(&slab[half..]);
                }
                let shape = vec![e, two_f / 2, h];
                let (mine, theirs) = if first { (gate, up) } else { (up, gate) };
                self.pending.insert(sibling, (theirs, shape.clone()));
                (mine, shape)
            }
        })
    }
}

/// The HF name, and transform, behind GGUF key `key`.
fn rule(c: &Qwen4ExpConfig, key: &str) -> Result<Rule> {
    let p = HF_TEXT_PREFIX;
    let mixer = format!("{p}hyper_connection_mixer.");
    let global = match key {
        "token_embd.weight" => Some(Rule::Plain(format!("{p}embed_tokens.weight"))),
        "output.weight" => Some(Rule::Plain("lm_head.weight".into())),
        "output_hc_norm.weight" => Some(Rule::Gain(format!("{mixer}hc_norm.weight"))),
        "output_hc_down.weight" => {
            Some(Rule::Plain(format!("{mixer}input_mix_weight_down.weight")))
        }
        "output_hc_up.weight" => Some(Rule::Plain(format!("{mixer}input_mix_weight_up.weight"))),
        _ => None,
    };
    if let Some(r) = global {
        return Ok(r);
    }
    let (b, tail) = block_of(key).ok_or_else(|| anyhow!("qwen4exp: no HF tensor for `{key}`"))?;
    if b >= c.num_hidden_layers {
        bail!("qwen4exp: `{key}` is in the MTP block, which the HF loader does not map");
    }
    let l = format!("{p}layers.{b}.");
    let blk = |t: &str| format!("blk.{b}.{t}");
    let (kd, dv) = (c.gdn_key_dim(), c.ssm_state_size);
    let n_q = c.indexer_n_heads * c.indexer_head_dim;

    if let Some(site) = tail
        .strip_prefix("hc_attn_")
        .map(|s| ("attn", s))
        .or_else(|| tail.strip_prefix("hc_ffn_").map(|s| ("mlp", s)))
    {
        let hc = format!("{l}{}_hyper_connection.", site.0);
        return Ok(match site.1 {
            "norm.weight" => Rule::Gain(format!("{hc}hc_norm.weight")),
            "down.weight" => Rule::Plain(format!("{hc}input_mix_weight_down.weight")),
            "up.weight" => Rule::Plain(format!("{hc}input_mix_weight_up.weight")),
            "inject.weight" => Rule::Plain(format!("{hc}block_inject_weight.weight")),
            _ => bail!("qwen4exp: no HF tensor for `{key}`"),
        });
    }

    let la = format!("{l}linear_attn.");
    let sa = format!("{l}self_attn.");
    let ple = format!("{l}ple.");
    let mlp = format!("{l}mlp.");
    let linear = c.layer_kind(b) == LayerKind::Linear;
    Ok(match tail {
        "attn_qkv.weight" if linear => Rule::TileRows {
            hf: format!("{la}in_proj_qkv.weight"),
            v_from: 2 * kd,
            per_head: dv,
        },
        "attn_gate.weight" if linear => Rule::TileRows {
            hf: format!("{la}in_proj_z.weight"),
            v_from: 0,
            per_head: dv,
        },
        "ssm_beta.weight" => Rule::TileRows {
            hf: format!("{la}in_proj_b.weight"),
            v_from: 0,
            per_head: 1,
        },
        "ssm_alpha.weight" => Rule::TileRows {
            hf: format!("{la}in_proj_a.weight"),
            v_from: 0,
            per_head: 1,
        },
        "ssm_conv1d.weight" => Rule::Conv {
            hf: format!("{la}conv1d.weight"),
            v_from: 2 * kd,
        },
        "ssm_dt.bias" => Rule::TileRows {
            hf: format!("{la}dt_bias"),
            v_from: 0,
            per_head: 1,
        },
        "ssm_a" => Rule::DecayA(format!("{la}A_log")),
        "ssm_norm.weight" => Rule::Plain(format!("{la}norm.weight")),
        "ssm_out.weight" => Rule::TileCols {
            hf: format!("{la}out_proj.weight"),
            per_head: dv,
        },

        "attn_q.weight" => Rule::Plain(format!("{sa}q_proj.weight")),
        "attn_k.weight" => Rule::Plain(format!("{sa}k_proj.weight")),
        "attn_v.weight" => Rule::Plain(format!("{sa}v_proj.weight")),
        "attn_output.weight" => Rule::Plain(format!("{sa}o_proj.weight")),
        "attn_q_norm.weight" => Rule::Gain(format!("{sa}q_norm.weight")),
        "attn_k_norm.weight" => Rule::Gain(format!("{sa}k_norm.weight")),
        "indexer.q_proj.weight" | "indexer.k_proj.weight" => {
            let first = tail == "indexer.q_proj.weight";
            let other = if first {
                "indexer.k_proj.weight"
            } else {
                "indexer.q_proj.weight"
            };
            Rule::SplitRows {
                hf: format!("{sa}indexer.index_qk_proj.weight"),
                split: n_q,
                first,
                sibling: blk(other),
            }
        }
        "indexer.q_norm.weight" => Rule::Gain(format!("{sa}indexer.q_layernorm.weight")),
        "indexer.k_norm.weight" => Rule::Gain(format!("{sa}indexer.k_layernorm.weight")),

        "ple_key.weight" => Rule::Plain(format!("{ple}key_proj.weight")),
        "ple_value.weight" => Rule::Plain(format!("{ple}value_proj.weight")),
        "ple_norm_key.weight" => Rule::Gain(format!("{ple}norm_key.weight")),
        "ple_norm_query.weight" => Rule::Gain(format!("{ple}norm_query.weight")),
        "ple_norm_conv.weight" => Rule::Gain(format!("{ple}norm_conv.weight")),
        "ple_conv1d.weight" => Rule::Conv {
            hf: format!("{ple}conv1d.weight"),
            v_from: usize::MAX,
        },

        "ffn_gate_inp.weight" => Rule::Plain(format!("{mlp}gate.weight")),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
            let first = tail == "ffn_gate_exps.weight";
            let other = if first {
                "ffn_up_exps.weight"
            } else {
                "ffn_gate_exps.weight"
            };
            Rule::ExpertHalf {
                hf: format!("{mlp}experts.gate_up_proj"),
                first,
                sibling: blk(other),
            }
        }
        "ffn_down_exps.weight" => Rule::Plain(format!("{mlp}experts.down_proj")),
        "ffn_gate_inp_shexp.weight" => Rule::Flatten(format!("{mlp}shared_expert_gate.weight")),
        "ffn_gate_shexp.weight" => Rule::Plain(format!("{mlp}shared_expert.gate_proj.weight")),
        "ffn_up_shexp.weight" => Rule::Plain(format!("{mlp}shared_expert.up_proj.weight")),
        "ffn_down_shexp.weight" => Rule::Plain(format!("{mlp}shared_expert.down_proj.weight")),
        _ => bail!("qwen4exp: no HF tensor for `{key}`"),
    })
}

/// The HF tensor GGUF key `key` is read from — for checking a manifest
/// without the weights.
pub fn hf_name(cfg: &Qwen4ExpConfig, key: &str) -> Result<String> {
    Ok(match rule(cfg, key)? {
        Rule::Plain(h) | Rule::Gain(h) | Rule::DecayA(h) | Rule::Flatten(h) => h,
        Rule::Conv { hf, .. }
        | Rule::TileRows { hf, .. }
        | Rule::TileCols { hf, .. }
        | Rule::SplitRows { hf, .. }
        | Rule::ExpertHalf { hf, .. } => hf,
    })
}

impl WeightLoader for HfQwen4Loader {
    fn format_id(&self) -> &'static str {
        "safetensors"
    }

    fn len(&self) -> usize {
        Self::trunk_keys(&self.cfg)
            .iter()
            .filter(|k| !self.served.contains(*k))
            .count()
    }

    fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if !self.served.insert(key.to_string()) {
            bail!("qwen4exp: weight already taken: {key}");
        }
        self.convert(key)
    }

    fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (d, s) = self.take(key)?;
        match s[..] {
            [_] => Ok((d, s)),
            [r, c] => Ok((transpose(&d, r, c), vec![c, r])),
            _ => bail!("qwen4exp: transpose of `{key}` needs 2-D, got {s:?}"),
        }
    }

    fn remaining_keys(&self) -> Vec<String> {
        Self::trunk_keys(&self.cfg)
            .into_iter()
            .filter(|k| !self.served.contains(k))
            .collect()
    }
}

/// `(block, tail)` of `blk.{block}.{tail}`.
fn block_of(key: &str) -> Option<(usize, &str)> {
    let rest = key.strip_prefix("blk.")?;
    let (b, tail) = rest.split_once('.')?;
    Some((b.parse().ok()?, tail))
}

fn transpose(d: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; d.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = d[r * cols + c];
        }
    }
    t
}

/// Reorder the `nv` value heads that start at row `v_from` from grouped order
/// (HF: the `nv / nk` heads of key head 0, then of key head 1, …) to tiled
/// order (llama.cpp: head `j` pairs with key head `j % nk`). Each head is
/// `per_head` rows of `cols` values.
fn tile_rows(
    d: &mut [f32],
    v_from: usize,
    per_head: usize,
    cols: usize,
    nk: usize,
    nv: usize,
) -> Result<()> {
    if nk == 0 || !nv.is_multiple_of(nk) {
        bail!("qwen4exp: {nv} value heads do not group over {nk} key heads");
    }
    let head = per_head * cols;
    let start = v_from * cols;
    if start + nv * head != d.len() {
        bail!(
            "qwen4exp: {} values, but {nv} value heads of {per_head}x{cols} from row {v_from}",
            d.len()
        );
    }
    let per_k = nv / nk;
    let grouped = d[start..].to_vec();
    for j in 0..nv {
        let src = (j % nk) * per_k + j / nk;
        d[start + j * head..start + (j + 1) * head]
            .copy_from_slice(&grouped[src * head..(src + 1) * head]);
    }
    Ok(())
}

/// The n-gram table of an HF checkpoint, row by row from its shards.
///
/// HF splits the table into `split_ngram_parts` shards along the rows
/// (`ngram_embedding.shard_{i}.weight`); global row `r` lives in the shard
/// whose row range covers it. An FP8 table carries one scale for all shards
/// (`ngram_embedding.weight_scale`), applied here.
pub struct HfPleRows {
    ckpt: SafetensorsCheckpoint,
    /// `(first global row, tensor name)`, by shard index.
    shards: Vec<(u64, String)>,
    rows: u64,
    head_dim: usize,
    scale: f32,
    telemetry: PleTelemetry,
}

impl HfPleRows {
    /// The table of `layer` (zero-based) in the checkpoint at `dir`.
    pub fn open(dir: &Path, layer: usize, head_dim: usize) -> Result<Self> {
        let ckpt = SafetensorsCheckpoint::open(dir)?;
        let base = format!("{HF_TEXT_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.");
        let mut found: Vec<(usize, String)> = ckpt
            .keys()
            .filter_map(|k| {
                let i = k
                    .strip_prefix(&base)?
                    .strip_prefix("shard_")?
                    .strip_suffix(".weight")?;
                Some((i.parse().ok()?, k.to_string()))
            })
            .collect();
        if found.is_empty() {
            bail!("qwen4exp: no n-gram table shards under `{base}` in {dir:?}");
        }
        found.sort();
        let mut shards = Vec::with_capacity(found.len());
        let mut rows = 0u64;
        for (want, (i, name)) in found.into_iter().enumerate() {
            if i != want {
                bail!("qwen4exp: n-gram table shard {want} is missing (next is {i})");
            }
            let shape = ckpt.shape_of(&name).context("shard shape")?;
            if shape.len() != 2 || shape[1] != head_dim {
                bail!("qwen4exp: `{name}` has shape {shape:?}, expected [rows, {head_dim}]");
            }
            shards.push((rows, name));
            rows += shape[0] as u64;
        }
        let scale_key = format!("{base}weight_scale");
        let scale = if ckpt.contains(&scale_key) {
            let (s, _) = ckpt.load_tensor_f32(&scale_key)?;
            match s[..] {
                [v] => v,
                _ => bail!(
                    "qwen4exp: `{scale_key}` must be a scalar, got {} values",
                    s.len()
                ),
            }
        } else {
            1.0
        };
        Ok(Self {
            ckpt,
            shards,
            rows,
            head_dim,
            scale,
            telemetry: PleTelemetry::default(),
        })
    }

    /// Rows across all shards.
    pub fn rows(&self) -> u64 {
        self.rows
    }
}

impl PleRowSource for HfPleRows {
    fn row(&mut self, index: u32) -> Result<Vec<f32>> {
        let r = u64::from(index);
        if r >= self.rows {
            bail!(
                "qwen4exp: n-gram row {r} past the table's {} rows",
                self.rows
            );
        }
        let s = self.shards.partition_point(|(start, _)| *start <= r) - 1;
        let (start, name) = &self.shards[s];
        let mut row = self
            .ckpt
            .load_tensor_rows_f32(name, &[(r - start) as u32], self.head_dim)?
            .pop()
            .expect("one row requested");
        if self.scale != 1.0 {
            row.iter_mut().for_each(|v| *v *= self.scale);
        }
        self.telemetry.rows_requested += 1;
        self.telemetry.bytes_transferred += (self.head_dim * 4) as u64;
        Ok(row)
    }

    fn telemetry(&self) -> PleTelemetry {
        self.telemetry
    }
}

#[cfg(test)]
mod tests {
    use super::tile_rows;

    /// 4 value heads over 2 key heads: grouped `[k0a, k0b, k1a, k1b]` becomes
    /// tiled `[k0a, k1a, k0b, k1b]`.
    #[test]
    fn grouped_heads_become_tiled() {
        let mut d = vec![0.0, 1.0, 2.0, 3.0];
        tile_rows(&mut d, 0, 1, 1, 2, 4).unwrap();
        assert_eq!(d, vec![0.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn rows_before_v_from_are_left_alone() {
        // 2 q/k rows, then 4 value heads of one row of 2 values.
        let mut d: Vec<f32> = (0..12).map(|i| i as f32).collect();
        tile_rows(&mut d, 2, 1, 2, 2, 4).unwrap();
        assert_eq!(&d[..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&d[4..], &[4.0, 5.0, 8.0, 9.0, 6.0, 7.0, 10.0, 11.0]);
    }
}
