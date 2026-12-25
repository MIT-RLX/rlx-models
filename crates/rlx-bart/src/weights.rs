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

use crate::config::{BartConfig, Family, Task};
use anyhow::{Context, Result, bail, ensure};
use rlx_nllb::weight_source::Checkpoint;
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const LM_HEAD: &str = "lm_head.weight";
pub const LOGITS_BIAS: &str = "final_logits_bias";
/// Names of the one token embedding.
const EMBED_NAMES: [&str; 3] = [
    "shared.weight",
    "encoder.embed_tokens.weight",
    "decoder.embed_tokens.weight",
];

/// An open checkpoint whose tensor names and shapes match the config.
pub struct Weights {
    pub src: Checkpoint,
    /// `model.`, or nothing for a bare `BartModel`.
    pub prefix: &'static str,
    /// The token embedding under whichever of its names is stored.
    pub embed_key: String,
    /// LM head key: its own tensor when there is one, else the embedding.
    pub head_key: String,
    /// Whether `final_logits_bias` is stored (zero otherwise).
    pub has_logits_bias: bool,
    /// Tensors present but not read, with the reason.
    pub unused: Vec<(String, &'static str)>,
    file: PathBuf,
}

type Spec = Vec<(String, Vec<usize>)>;

impl Weights {
    /// Open `path` (a model directory or a weights file) and check it against
    /// `cfg`.
    pub fn open(path: &Path, cfg: &BartConfig) -> Result<Self> {
        let file = weights_path(path)?;
        let mut src = Checkpoint::open(&file)?;
        let names: BTreeSet<String> = match &src {
            Checkpoint::Torch(m) => m.names().into_iter().collect(),
            _ => safetensors_names(&file)?,
        };
        let has = |k: &str| names.contains(k);
        let prefix = if names.iter().any(|n| n.starts_with("model.")) {
            "model."
        } else {
            ""
        };
        // safetensors files keep one name of the tensors torch saw as one.
        let shared = EMBED_NAMES
            .iter()
            .map(|t| format!("{prefix}{t}"))
            .find(|k| has(k))
            .with_context(|| {
                format!(
                    "bart: checkpoint has no tensor `{prefix}{}`",
                    EMBED_NAMES[0]
                )
            })?;
        // Like transformers 5: a stored head is used whatever
        // tie_word_embeddings says.
        let head_key = if has(LM_HEAD) {
            LM_HEAD.to_string()
        } else {
            shared.clone()
        };

        let mut want = expected(cfg, prefix, &shared);
        let (d, vocab) = (cfg.d_model, cfg.vocab_size);
        match cfg.task {
            Task::Generation => {
                ensure!(
                    has(LM_HEAD) || cfg.tie_word_embeddings,
                    "bart: tie_word_embeddings is false but the checkpoint has no {LM_HEAD}"
                );
                if has(LM_HEAD) {
                    want.push((LM_HEAD.into(), vec![vocab, d]));
                }
                if has(LOGITS_BIAS) {
                    want.push((LOGITS_BIAS.into(), vec![1, vocab]));
                }
            }
            Task::Classification => {
                let n = cfg.labels.len();
                linear("classification_head.dense", d, d, &mut want);
                linear("classification_head.out_proj", d, n, &mut want);
            }
        }
        for (key, shape) in &want {
            let got = src
                .shape(key)
                .with_context(|| format!("bart: checkpoint has no tensor `{key}`"))?;
            ensure!(
                &got == shape,
                "bart: `{key}` has shape {got:?}, the config needs {shape:?}"
            );
        }

        let wanted: BTreeSet<&str> = want.iter().map(|(k, _)| k.as_str()).collect();
        let mut unused = Vec::new();
        let mut unknown = Vec::new();
        for name in &names {
            if wanted.contains(name.as_str()) {
                continue;
            }
            let tail = name.strip_prefix(prefix).unwrap_or(name);
            let reason = match tail {
                t if EMBED_NAMES.contains(&t) => {
                    // Reading one table for all is only right if they agree.
                    ensure!(
                        src.read(&shared)? == src.read(name)?,
                        "bart: `{name}` differs from `{shared}`; untied input embeddings are not supported"
                    );
                    "copy of the shared embedding"
                }
                "encoder.version" | "decoder.version" => {
                    "fairseq format marker; transformers ignores it too"
                }
                _ => {
                    unknown.push(name.as_str());
                    continue;
                }
            };
            unused.push((name.clone(), reason));
        }
        if !unknown.is_empty() {
            bail!("bart: checkpoint tensors this model has no use for: {unknown:?}");
        }
        Ok(Self {
            src,
            prefix,
            embed_key: shared,
            head_key,
            has_logits_bias: has(LOGITS_BIAS),
            unused,
            file,
        })
    }

    /// Give back the file pages read so far, which a mapped checkpoint
    /// otherwise keeps in the process next to the graphs' copies.
    pub fn release(&mut self) -> Result<()> {
        if matches!(self.src, Checkpoint::Safetensors(_)) {
            self.src = Checkpoint::open(&self.file)?;
        }
        Ok(())
    }
}

fn weights_path(path: &Path) -> Result<PathBuf> {
    if !path.is_dir() {
        ensure!(path.is_file(), "bart: {} does not exist", path.display());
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
        "bart: no *.safetensors or pytorch_model.bin in {}",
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
            .with_context(|| format!("bart: header of {}", f.display()))?;
        names.extend(
            header
                .into_iter()
                .map(|(k, _)| k)
                .filter(|k| k != "__metadata__"),
        );
    }
    Ok(names)
}

fn linear(key: &str, from: usize, to: usize, out: &mut Spec) {
    out.push((format!("{key}.weight"), vec![to, from]));
    out.push((format!("{key}.bias"), vec![to]));
}

fn norm(key: &str, d: usize, out: &mut Spec) {
    out.push((format!("{key}.weight"), vec![d]));
    out.push((format!("{key}.bias"), vec![d]));
}

fn attention(key: &str, d: usize, out: &mut Spec) {
    for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        linear(&format!("{key}.{p}"), d, d, out);
    }
    norm(&format!("{key}_layer_norm"), d, out);
}

/// Everything but the heads.
fn expected(cfg: &BartConfig, prefix: &str, embed: &str) -> Spec {
    let d = cfg.d_model;
    let mut out = vec![(embed.to_string(), vec![cfg.vocab_size, d])];
    for (side, layers, ffn) in [
        ("encoder", cfg.encoder_layers, cfg.encoder_ffn_dim),
        ("decoder", cfg.decoder_layers, cfg.decoder_ffn_dim),
    ] {
        let s = format!("{prefix}{side}");
        out.push((
            format!("{s}.embed_positions.weight"),
            vec![
                cfg.max_position_embeddings + crate::model::POSITION_OFFSET,
                d,
            ],
        ));
        norm(&format!("{s}.layernorm_embedding"), d, &mut out);
        if cfg.family == Family::MBart {
            norm(&format!("{s}.layer_norm"), d, &mut out);
        }
        for i in 0..layers {
            let p = format!("{s}.layers.{i}");
            attention(&format!("{p}.self_attn"), d, &mut out);
            if side == "decoder" {
                attention(&format!("{p}.encoder_attn"), d, &mut out);
            }
            linear(&format!("{p}.fc1"), d, ffn, &mut out);
            linear(&format!("{p}.fc2"), ffn, d, &mut out);
            norm(&format!("{p}.final_layer_norm"), d, &mut out);
        }
    }
    out
}
