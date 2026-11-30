// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! [`KimiRunner`] — Kimi-K3 / K3.1 behind the shared [`LmRunner`] interface,
//! so `rlx_models::run::auto_runner`, `rlx-run` and `rlx-openai` serve it.
//!
//! The runner keeps one sequence's decode state (KDA conv/scan, MLA K/V and the
//! DSA indexer keys) between calls. A prompt that extends the previous one only
//! runs the new tokens; any other prompt starts over. Inside a tensor-parallel
//! group ([`KimiRunner::with_tp`]) every call runs under the group's
//! [`crate::tp::TpScope`]: all ranks must receive the same calls in the same
//! order, as with any collective program.

use crate::config::KimiLinearConfig;
use crate::flow::FlowConfig;
use crate::loader::CheckpointLoader;
use crate::runner::{DecodeState, HeadCache, LayerCache, apply_head_cached, decode_forward_range};
use crate::source::{CheckpointSource, EMBED};
use crate::tp::{TpGroup, TpScope, local_config};
use anyhow::{Result, bail};
use rlx_runtime::Device;
use rlx_runtime::lm::LmRunner;
use std::path::Path;

/// Name of the runner in `rlx_core::lm_registry` / `model_registry`.
pub const RUNNER: &str = "kimi-k3";

pub struct KimiRunner {
    ck: CheckpointLoader,
    tc: KimiLinearConfig,
    tp: TpGroup,
    device: Device,
    state: DecodeState,
    cache: LayerCache,
    head: HeadCache,
    history: Vec<u32>,
    last: Vec<f32>,
}

impl KimiRunner {
    /// A checkpoint directory (`config.json` + sharded safetensors).
    pub fn open(model_dir: &Path, device: Device) -> Result<Self> {
        Self::with_tp(model_dir, device, TpGroup::single())
    }

    /// This rank's runner of a tensor-parallel group: loads and keeps only its
    /// shard of every layer.
    pub fn with_tp(model_dir: &Path, device: Device, tp: TpGroup) -> Result<Self> {
        let tc = CheckpointSource::open(model_dir)?.text_config().clone();
        let cfg1 = local_config(&tc.flow_config(1, 1), &tp)?;
        Ok(Self {
            ck: CheckpointLoader::open(model_dir)?,
            state: DecodeState::zeros(&tc, &cfg1),
            tc,
            tp,
            device,
            cache: LayerCache::from_env(),
            head: HeadCache::from_env(),
            history: Vec::new(),
            last: Vec::new(),
        })
    }

    fn cfg(&self, seq: usize) -> Result<FlowConfig> {
        local_config(&self.tc.flow_config(1, seq), &self.tp)
    }

    /// Run `tokens` from the current state; returns the last position's logits.
    fn run(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let _scope = TpScope::new(self.tp);
        let cfg = self.cfg(tokens.len())?;
        let hidden = cfg.hidden;
        let h0 = self.ck.gather_embed(EMBED, tokens, hidden)?;
        let n = self.tc.num_hidden_layers;
        let (h, snaps) = decode_forward_range(
            &mut self.ck,
            &self.tc,
            &cfg,
            h0,
            Vec::new(),
            &mut self.state,
            0,
            n,
            &mut self.cache,
            self.device,
        )?;
        let last = tokens.len() - 1;
        let h_last = &h[last * hidden..(last + 1) * hidden];
        let snaps_last: Vec<Vec<f32>> = snaps
            .iter()
            .map(|s| s[last * hidden..(last + 1) * hidden].to_vec())
            .collect();
        let cfg1 = self.cfg(1)?;
        apply_head_cached(
            &mut self.ck,
            &cfg1,
            h_last,
            &snaps_last,
            &mut self.head,
            self.device,
        )
    }

    /// Make the state hold exactly `prompt`; returns its last logits.
    fn sync(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            bail!("kimi-k3: empty prompt");
        }
        if prompt == self.history.as_slice() {
            return Ok(self.last.clone());
        }
        if !(prompt.len() > self.history.len() && prompt.starts_with(&self.history)) {
            self.state = DecodeState::zeros(&self.tc, &self.cfg(1)?);
            self.history.clear();
        }
        let new = prompt[self.history.len()..].to_vec();
        self.last = self.run(&new)?;
        self.history.extend(new);
        Ok(self.last.clone())
    }

    fn feed(&mut self, token: u32) -> Result<Vec<f32>> {
        self.last = self.run(&[token])?;
        self.history.push(token);
        Ok(self.last.clone())
    }
}

impl LmRunner for KimiRunner {
    fn family(&self) -> &'static str {
        RUNNER
    }

    fn vocab_size(&self) -> usize {
        self.tc.vocab_size
    }

    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.sync(prompt_ids)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mut logits = self.sync(prompt_ids)?;
        let mut out = Vec::with_capacity(n_new);
        for i in 0..n_new {
            let next = rlx_runtime::search::argmax_u32(&logits);
            out.push(next);
            if !on_token(next) || i + 1 == n_new {
                break;
            }
            logits = self.feed(next)?;
        }
        Ok(out)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.sync(prompt_ids)
    }

    fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.feed(token)
    }
}

/// Register [`KimiRunner`] with `rlx_core::lm_registry` under [`RUNNER`]
/// (single node; for tensor parallelism build [`KimiRunner::with_tp`]).
pub fn register() {
    use rlx_core::lm_registry::{LmRunnerRegistration, register_lm_runner};
    register_lm_runner(
        LmRunnerRegistration::new(RUNNER, |path, opts| {
            Ok(Box::new(KimiRunner::open(path, opts.device_or_auto())?))
        })
        .mmproj_note("the MoonViT vision tower is not wired into the runner yet; text only"),
    );
}
