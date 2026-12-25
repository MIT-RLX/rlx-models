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

//! Checkpoint access: which tensors the config calls for, which ones a
//! checkpoint may carry without their being read, and nothing else.

use crate::config::T5Config;
use anyhow::{Context, Result, bail, ensure};
use rlx_nllb::weight_source::Checkpoint;
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const SHARED: &str = "shared.weight";
pub const LM_HEAD: &str = "lm_head.weight";
const ENC_EMBED: &str = "encoder.embed_tokens.weight";
const DEC_EMBED: &str = "decoder.embed_tokens.weight";
/// Left over from the original Mesh TensorFlow export.
const DEAD_CROSS_BIAS: &str =
    "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight";

pub fn encoder_bias_key(layer: usize) -> String {
    format!("encoder.block.{layer}.layer.0.SelfAttention.relative_attention_bias.weight")
}

pub fn decoder_bias_key(layer: usize) -> String {
    format!("decoder.block.{layer}.layer.0.SelfAttention.relative_attention_bias.weight")
}

/// An open checkpoint whose tensor names and shapes match the config.
pub struct Weights {
    pub src: Checkpoint,
    /// Token embedding key.
    pub embed_key: &'static str,
    /// LM head key: its own tensor when there is one, else the embedding.
    pub head_key: &'static str,
    /// Tensors present but not read, with the reason.
    pub unused: Vec<(String, &'static str)>,
}

impl Weights {
    /// Open `path` (a model directory or a weights file) and check it against
    /// `cfg`. With `decoder` false only the encoder half is required.
    pub fn open(path: &Path, cfg: &T5Config, decoder: bool) -> Result<Self> {
        let file = weights_path(path)?;
        let mut src = Checkpoint::open(&file)?;
        let names = match &src {
            Checkpoint::Torch(m) => m.names().into_iter().collect(),
            _ => safetensors_names(&file)?,
        };
        let has = |k: &str| names.contains(k);

        let embed_key = [SHARED, ENC_EMBED]
            .into_iter()
            .find(|k| has(k))
            .with_context(|| format!("t5: checkpoint has neither {SHARED} nor {ENC_EMBED}"))?;
        // Like transformers 5: a separate head is used whenever it is stored,
        // whatever tie_word_embeddings says.
        let head_key = if has(LM_HEAD) { LM_HEAD } else { embed_key };
        ensure!(
            !decoder || head_key == LM_HEAD || cfg.tie_word_embeddings != Some(false),
            "t5: tie_word_embeddings is false but the checkpoint has no {LM_HEAD}"
        );

        let mut want = expected_encoder(cfg);
        want.push((embed_key.to_string(), vec![cfg.vocab_size, cfg.d_model]));
        if decoder {
            want.extend(expected_decoder(cfg));
            if head_key == LM_HEAD {
                want.push((LM_HEAD.to_string(), vec![cfg.vocab_size, cfg.d_model]));
            }
        }
        for (key, shape) in &want {
            let got = src
                .shape(key)
                .with_context(|| format!("t5: checkpoint has no tensor `{key}`"))?;
            ensure!(
                &got == shape,
                "t5: `{key}` has shape {got:?}, the config needs {shape:?}"
            );
        }

        let want: BTreeSet<&str> = want.iter().map(|(k, _)| k.as_str()).collect();
        let mut unused = Vec::new();
        let mut unknown = Vec::new();
        for name in &names {
            if want.contains(name.as_str()) {
                continue;
            }
            let reason = if !decoder && (name.starts_with("decoder.") || name == LM_HEAD) {
                "decoder half; only the encoder is loaded"
            } else if name == ENC_EMBED || name == DEC_EMBED {
                // Reading one table for all is only right if they agree.
                let (a, b) = (src.read(embed_key)?, src.read(name)?);
                ensure!(
                    a == b,
                    "t5: `{name}` differs from `{embed_key}`; untied input embeddings are not supported"
                );
                "copy of the shared embedding"
            } else if name == DEAD_CROSS_BIAS {
                "cross-attention has no position bias; transformers ignores it too"
            } else {
                unknown.push(name.as_str());
                continue;
            };
            unused.push((name.clone(), reason));
        }
        if !unknown.is_empty() {
            bail!("t5: checkpoint tensors this model has no use for: {unknown:?}");
        }
        Ok(Self {
            src,
            embed_key,
            head_key,
            unused,
        })
    }
}

fn weights_path(path: &Path) -> Result<PathBuf> {
    if !path.is_dir() {
        ensure!(path.is_file(), "t5: {} does not exist", path.display());
        return Ok(path.to_path_buf());
    }
    for name in ["model.safetensors", "pytorch_model.bin"] {
        let f = path.join(name);
        if f.is_file() {
            return Ok(f);
        }
    }
    // Shards: the directory itself.
    ensure!(
        !safetensors_files(path)?.is_empty(),
        "t5: no *.safetensors or pytorch_model.bin in {}",
        path.display()
    );
    Ok(path.to_path_buf())
}

fn safetensors_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut out = Vec::new();
    for e in std::fs::read_dir(path)? {
        let p = e?.path();
        if p.extension().is_some_and(|x| x == "safetensors") {
            out.push(p);
        }
    }
    Ok(out)
}

/// Tensor names from the file header(s).
fn safetensors_names(path: &Path) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for f in safetensors_files(path)? {
        let mut r = std::fs::File::open(&f)?;
        let mut n = [0u8; 8];
        r.read_exact(&mut n)?;
        let mut header = Vec::new();
        r.take(u64::from_le_bytes(n)).read_to_end(&mut header)?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)
            .with_context(|| format!("t5: header of {}", f.display()))?;
        names.extend(
            header
                .into_iter()
                .map(|(k, _)| k)
                .filter(|k| k != "__metadata__"),
        );
    }
    Ok(names)
}

type Spec = Vec<(String, Vec<usize>)>;

fn attention(cfg: &T5Config, prefix: &str, out: &mut Spec) {
    let (d, inner) = (cfg.d_model, cfg.inner_dim());
    for p in ["q", "k", "v"] {
        out.push((format!("{prefix}.{p}.weight"), vec![inner, d]));
    }
    out.push((format!("{prefix}.o.weight"), vec![d, inner]));
}

fn feed_forward(cfg: &T5Config, prefix: &str, out: &mut Spec) {
    let (d, ff) = (cfg.d_model, cfg.d_ff);
    let wi: &[&str] = if cfg.gated {
        &["wi_0", "wi_1"]
    } else {
        &["wi"]
    };
    for w in wi {
        out.push((format!("{prefix}.DenseReluDense.{w}.weight"), vec![ff, d]));
    }
    out.push((format!("{prefix}.DenseReluDense.wo.weight"), vec![d, ff]));
    out.push((format!("{prefix}.layer_norm.weight"), vec![d]));
}

fn expected_encoder(cfg: &T5Config) -> Spec {
    let mut out = Vec::new();
    for i in 0..cfg.num_layers {
        let p = format!("encoder.block.{i}.layer");
        attention(cfg, &format!("{p}.0.SelfAttention"), &mut out);
        out.push((format!("{p}.0.layer_norm.weight"), vec![cfg.d_model]));
        if cfg.owns_bias(i) {
            out.push((encoder_bias_key(i), bias_shape(cfg)));
        }
        feed_forward(cfg, &format!("{p}.1"), &mut out);
    }
    out.push(("encoder.final_layer_norm.weight".into(), vec![cfg.d_model]));
    out
}

fn expected_decoder(cfg: &T5Config) -> Spec {
    let mut out = Vec::new();
    for i in 0..cfg.num_decoder_layers {
        let p = format!("decoder.block.{i}.layer");
        attention(cfg, &format!("{p}.0.SelfAttention"), &mut out);
        out.push((format!("{p}.0.layer_norm.weight"), vec![cfg.d_model]));
        if cfg.owns_bias(i) {
            out.push((decoder_bias_key(i), bias_shape(cfg)));
        }
        attention(cfg, &format!("{p}.1.EncDecAttention"), &mut out);
        out.push((format!("{p}.1.layer_norm.weight"), vec![cfg.d_model]));
        feed_forward(cfg, &format!("{p}.2"), &mut out);
    }
    out.push(("decoder.final_layer_norm.weight".into(), vec![cfg.d_model]));
    out
}

fn bias_shape(cfg: &T5Config) -> Vec<usize> {
    vec![cfg.relative_attention_num_buckets, cfg.num_heads]
}
