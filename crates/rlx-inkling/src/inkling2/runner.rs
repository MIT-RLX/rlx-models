// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! [`LmRunner`] for Inkling 2, registered as runner [`RUNNER`].

use crate::inkling2::session::{Inkling2Model, Inkling2Options};
use anyhow::{Result, bail};
use rlx_runtime::LmRunner;
use std::path::Path;

pub const RUNNER: &str = "inkling2";

pub struct Inkling2Runner {
    model: Inkling2Model,
    /// Tokens the cached state holds, in order.
    history: Vec<u32>,
    /// Logits after the last token of `history`.
    last: Vec<f32>,
}

impl Inkling2Runner {
    pub fn open(path: impl AsRef<Path>, opts: Inkling2Options) -> Result<Self> {
        Ok(Self {
            model: Inkling2Model::open(path, opts)?,
            history: Vec::new(),
            last: Vec::new(),
        })
    }

    pub fn model(&self) -> &Inkling2Model {
        &self.model
    }

    /// Make the state hold exactly `prompt`; returns its last logits.
    fn sync(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            bail!("inkling2: empty prompt");
        }
        if prompt == self.history.as_slice() {
            return Ok(self.last.clone());
        }
        if !prompt.starts_with(&self.history) {
            self.model.reset();
            self.history.clear();
        }
        self.last = self.model.feed(&prompt[self.history.len()..])?;
        self.history = prompt.to_vec();
        Ok(self.last.clone())
    }

    fn feed(&mut self, token: u32) -> Result<Vec<f32>> {
        self.last = self.model.feed(&[token])?;
        self.history.push(token);
        Ok(self.last.clone())
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv { (i, x) } else { (bi, bv) }
        })
        .0 as u32
}

impl LmRunner for Inkling2Runner {
    fn family(&self) -> &'static str {
        RUNNER
    }

    fn vocab_size(&self) -> usize {
        self.model.cfg.unpadded_vocab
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
            let next = argmax(&logits);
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

/// Runner options from the generic registry's build options.
pub fn options(opts: &rlx_core::lm_registry::LmBuildOptions) -> Inkling2Options {
    let device = opts.device_or_auto();
    let mut o = Inkling2Options {
        device,
        prefill_chunk: if matches!(
            device,
            rlx_runtime::Device::Cuda | rlx_runtime::Device::Metal
        ) {
            512
        } else {
            32
        },
        ..Inkling2Options::default()
    };
    if let Some(n) = opts.max_seq {
        o.context = n;
    }
    o
}

/// Make [`RUNNER`] constructible through `rlx_core::lm_registry` (for crates
/// that do not go through the `rlx-models` facade).
pub fn register() {
    use rlx_core::lm_registry::{LmRunnerRegistration, register_lm_runner};
    register_lm_runner(
        LmRunnerRegistration::new(RUNNER, |path, opts| {
            Ok(Box::new(Inkling2Runner::open(path, options(opts))?))
        })
        .mmproj_note("the Inkling 2 vision tower is not ported; text only"),
    );
}
