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

//! Speculative decoding of a Glimmer model with its released DFlash /
//! DFlash2 drafter (`dflash-*.gguf`), through `rlx-dflash`.
//!
//! The drafter reads the target's residual stream after a few layers and
//! proposes a block of tokens; the target checks the block in one run. Greedy
//! drafts are kept while they equal the target's own argmax, so the output is
//! plain greedy decoding's, faster or slower but not different.

use crate::session::{MuseModel, MuseOptions, Prompt};
use anyhow::{Context, Result, bail};
use rlx_core::weight_loader::GgufLoader;
use rlx_dflash::{
    DflashConfig, DflashDrafter, DflashLoop, DflashTarget, DrafterOptions, TargetStep,
};
use rlx_runtime::Device;
use rlx_runtime::samplers::argmax_logits;
use rlx_runtime::spec_decode::SparseDist;
use std::path::Path;

/// A [`MuseModel`] that reports its layer taps.
pub struct MuseTarget {
    pub model: MuseModel,
    /// Tokens per verification run (`block_size`).
    block: usize,
    /// Cached tokens before the last [`DflashTarget::step`].
    before: usize,
    /// Rows for the media tokens of the next prefill.
    pub media_rows: Vec<f32>,
}

impl MuseTarget {
    /// `block`: most tokens one [`DflashTarget::step`] runs, anchor included;
    /// the model needs as much [`MuseOptions::rollback`].
    pub fn new(model: MuseModel, block: usize) -> Self {
        Self {
            model,
            block,
            before: 0,
            media_rows: Vec::new(),
        }
    }
}

fn greedy(logits: &[f32]) -> SparseDist {
    SparseDist {
        ids: vec![argmax_logits(logits)],
        probs: vec![1.0],
    }
}

/// Layer taps `[tokens · hidden]` each → `[tokens, taps · hidden]`.
fn by_token(taps: &[Vec<f32>], d: usize) -> Vec<f32> {
    let n = taps.first().map_or(0, |t| t.len() / d);
    (0..n)
        .flat_map(|i| taps.iter().flat_map(move |t| &t[i * d..(i + 1) * d]))
        .copied()
        .collect()
}

impl DflashTarget for MuseTarget {
    fn tap_dim(&self) -> usize {
        self.model.options().taps.len() * self.model.cfg.hidden
    }

    fn prefill(&mut self, prompt: &[u32]) -> Result<TargetStep> {
        self.model.reset();
        let p = Prompt {
            ids: prompt.to_vec(),
            rows: std::mem::take(&mut self.media_rows),
        };
        let o = self.model.step(&p, false)?;
        Ok(TargetStep {
            dists: vec![greedy(&o.logits)],
            taps: by_token(&o.taps, self.model.cfg.hidden),
        })
    }

    fn step(&mut self, anchor: u32, draft: &[u32]) -> Result<TargetStep> {
        self.before = self.model.position();
        let ids: Vec<u32> = std::iter::once(anchor)
            .chain(draft.iter().copied())
            .collect();
        let o = self.model.verify(&ids, self.block.max(ids.len()))?;
        Ok(TargetStep {
            dists: o.logits.chunks(self.model.cfg.vocab).map(greedy).collect(),
            taps: by_token(&o.taps, self.model.cfg.hidden),
        })
    }

    fn rollback(&mut self, keep: usize) -> Result<()> {
        // The anchor always stays.
        self.model.truncate(self.before + 1 + keep)
    }
}

/// Open `weights` on `opts.device` with the drafter GGUF `draft` on `device`.
///
/// The drafter borrows the target's embedding and LM head, as f32: 2 × 5.4 GB
/// for the released 30B. Prompt and output together must fit the drafter's
/// 2048-token window.
pub fn open(
    weights: impl AsRef<Path>,
    draft: impl AsRef<Path>,
    mut opts: MuseOptions,
    device: Device,
) -> Result<DflashLoop<MuseTarget>> {
    let draft = draft.as_ref();
    let head = rlx_gguf::GgufFile::header_from_path(draft)
        .with_context(|| format!("muse: reading {}", draft.display()))?;
    let cfg = DflashConfig::from_gguf(&head)?;
    // A drafter GGUF counts layer inputs: input `i` is the output of `i − 1`.
    opts.taps = cfg
        .target_layers
        .iter()
        .map(|&l| {
            l.checked_sub(1)
                .context("muse: the drafter taps the embedding")
        })
        .collect::<Result<_>>()?;
    let block = cfg.block_size;
    opts.rollback = opts.rollback.max(block);
    opts.context = opts.context.min(cfg.sliding_window.unwrap_or(usize::MAX));
    let context = opts.context;
    let model = MuseModel::open(weights, opts)?;
    if (cfg.hidden_size, cfg.vocab_size) != (model.cfg.hidden, model.cfg.vocab) {
        bail!(
            "muse: this drafter is for a model {} wide with {} tokens",
            cfg.hidden_size,
            cfg.vocab_size
        );
    }
    let mut loader = GgufLoader::from_gguf_file(rlx_gguf::GgufFile::from_path_mmap(draft)?);
    let mut drafter = DflashDrafter::new(
        cfg,
        &mut loader,
        DrafterOptions {
            device,
            max_context: context,
            // One graph: each would hold its own copy of the shared matrices.
            min_bucket: context,
            ..DrafterOptions::default()
        },
    )?;
    for name in drafter.missing_shared().to_vec() {
        let data = match name.as_str() {
            // The stored rows: the drafter skips the target's embedding norm
            // (transformers `_get_noise_embeds`, llama.cpp `get_tok_embd`).
            "token_embd.weight" => model.source().tensor("token_embd.weight")?.0,
            "output.weight" => {
                let (w, s) = model.source().tensor("output.weight")?;
                crate::builder::transpose(&w, s[0], s[1])
            }
            other => bail!("muse: the drafter shares an unknown tensor `{other}`"),
        };
        drafter.set_shared_param(&name, &data)?;
    }
    DflashLoop::new(drafter, MuseTarget::new(model, block), 0)
}
