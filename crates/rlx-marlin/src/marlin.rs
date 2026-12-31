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

//! Marlin's two ways of running a looped model: silent slots committed right
//! after BOS ([`Marlin::commit_slots`]), and bounded silent reasoning
//! ([`Marlin::generate_silent`]).

use anyhow::{Result, bail};
use rlx_runtime::LmRunner;

use crate::model::Dory2;
use crate::ops::{self, Padding};

/// Settings of the projection back onto the input embeddings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Tokens mixed per slot. 1 feeds the top token's own embedding.
    pub k: usize,
    pub tau: f32,
}

/// Two-phase generation settings; the paper's Dory runs by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommitOptions {
    /// Slots `M`.
    pub slots: usize,
    pub projection: Projection,
    /// Recurrent loops of phase 1 (writing the slots) and phase 2 (reading).
    pub loops: (usize, usize),
}

impl Default for CommitOptions {
    fn default() -> Self {
        Self {
            slots: 4,
            projection: Projection { k: 128, tau: 1.0 },
            loops: (1, 1),
        }
    }
}

/// Bounded silent reasoning; Marlin-4B-Dory's evaluated mode by default.
#[derive(Clone, Debug, PartialEq)]
pub struct SilentOptions {
    /// Most reasoning slots before the block is closed (`B`).
    pub budget: usize,
    pub projection: Projection,
    pub loops: usize,
    /// `</think>`: ends the block when the model picks it, and is fed when
    /// the budget runs out.
    pub think_end: u32,
}

impl SilentOptions {
    pub fn new(think_end: u32) -> Self {
        Self {
            budget: 512,
            projection: Projection { k: 8, tau: 1.0 },
            loops: 2,
            think_end,
        }
    }
}

/// Slots written by phase 1.
#[derive(Clone, Debug)]
pub struct Slots {
    /// `M × hidden` input embeddings.
    pub embeddings: Vec<f32>,
    /// The top token of each slot.
    pub tokens: Vec<u32>,
}

/// What a silent generation produced.
#[derive(Clone, Debug, PartialEq)]
pub struct SilentOutput {
    /// Top token of each reasoning slot.
    pub reasoning: Vec<u32>,
    /// Whether the model closed the block itself.
    pub self_halted: bool,
    pub answer: Vec<u32>,
}

/// A Dory 2.0 model run the Marlin way.
pub struct Marlin {
    pub model: Dory2,
}

impl Marlin {
    pub fn new(model: Dory2) -> Self {
        Self { model }
    }

    /// One slot from `logits`: the embedding to feed next.
    fn project(&mut self, logits: &[f32], p: Projection) -> Result<Vec<f32>> {
        if p.k == 1 {
            return self.model.embedding(argmax(logits));
        }
        let rms = self.model.embedding_rms()?;
        ops::soft_decode_topk(logits, p.k, p.tau, Some(rms), |id| self.model.embedding(id))
    }

    /// Phase 1: roll `slots` silent slots out after `prompt`, each fed back
    /// for the next.
    pub fn write_slots(&mut self, prompt: &[u32], slots: usize, p: Projection) -> Result<Slots> {
        let mut out = Slots {
            embeddings: Vec::new(),
            tokens: Vec::new(),
        };
        if slots == 0 {
            return Ok(out);
        }
        self.model.reset();
        let mut logits = self.model.feed(prompt)?;
        for s in 0..slots {
            // The reference projects at k = 1 through the same RMS match.
            let rms = self.model.embedding_rms()?;
            let z = ops::soft_decode_topk(&logits, p.k, p.tau, Some(rms), |id| {
                self.model.embedding(id)
            })?;
            out.tokens.push(argmax(&logits));
            if s + 1 < slots {
                logits = self.model.feed_embeddings(&z)?;
            }
            out.embeddings.extend(z);
        }
        Ok(out)
    }

    /// Both phases: write the slots, then feed `[BOS, z₁…z_M, x₂…x_T]`.
    /// `prompt` must start with BOS. Returns the slots and the logits after
    /// the prompt; the model is left ready to decode.
    pub fn commit_slots(&mut self, prompt: &[u32], o: &CommitOptions) -> Result<(Slots, Vec<f32>)> {
        if prompt.is_empty() || self.model.config().bos.is_some_and(|b| prompt[0] != b) {
            bail!("marlin: the prompt must start with BOS");
        }
        self.model.set_loops(o.loops.0)?;
        self.model.reserve(prompt.len() + o.slots)?;
        let slots = self.write_slots(prompt, o.slots, o.projection)?;
        self.model.set_loops(o.loops.1)?;
        let x = self.model.embeddings(prompt)?;
        let dim = self.model.config().hidden;
        let (x, _) =
            ops::inject_virtual_prefix(&x, &slots.embeddings, dim, None, 1, Padding::Right)?;
        let logits = self.model.feed_embeddings(&x)?;
        Ok((slots, logits))
    }

    /// Greedy answer after [`Self::commit_slots`], ending at an end token
    /// (left out) or `max_new` tokens.
    pub fn generate_committed(
        &mut self,
        prompt: &[u32],
        o: &CommitOptions,
        max_new: usize,
    ) -> Result<(Slots, Vec<u32>)> {
        let (slots, logits) = self.commit_slots(prompt, o)?;
        let answer = self.decode(logits, max_new, &mut |_| true)?;
        Ok((slots, answer))
    }

    /// Reason in at most `o.budget` silent slots, then answer greedily.
    ///
    /// `prompt` ends inside an open reasoning block. Every slot feeds the
    /// projection of the current logits instead of a sampled token, so
    /// nothing is emitted until the block closes. `on_token` sees the answer.
    pub fn generate_silent(
        &mut self,
        prompt: &[u32],
        o: &SilentOptions,
        max_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<SilentOutput> {
        self.model.set_loops(o.loops)?;
        self.model.reserve(prompt.len() + o.budget + 1 + max_new)?;
        let mut logits = self.model.feed(prompt)?;
        let mut reasoning = Vec::new();
        let mut self_halted = false;
        while reasoning.len() < o.budget {
            let top = argmax(&logits);
            if top == o.think_end {
                self_halted = true;
                break;
            }
            if self.model.config().eos.contains(&top) {
                // The model ended its turn inside the block.
                return Ok(SilentOutput {
                    reasoning,
                    self_halted,
                    answer: Vec::new(),
                });
            }
            reasoning.push(top);
            let z = self.project(&logits, o.projection)?;
            logits = self.model.feed_embeddings(&z)?;
        }
        logits = self.model.feed(&[o.think_end])?;
        let answer = self.decode(logits, max_new, on_token)?;
        Ok(SilentOutput {
            reasoning,
            self_halted,
            answer,
        })
    }

    /// Plain greedy decoding with `loops` loops: every token, reasoning
    /// included, is emitted.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        loops: usize,
        max_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.model.set_loops(loops)?;
        self.model.reserve(prompt.len() + max_new)?;
        let logits = self.model.feed(prompt)?;
        self.decode(logits, max_new, on_token)
    }

    fn decode(
        &mut self,
        mut logits: Vec<f32>,
        max_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        while out.len() < max_new {
            let t = argmax(&logits);
            if self.model.config().eos.contains(&t) {
                break;
            }
            out.push(t);
            if !on_token(t) || out.len() == max_new {
                break;
            }
            logits = self.model.feed(&[t])?;
        }
        Ok(out)
    }
}

/// Plain decoding (`k = 1` drop-in) behind the shared LM interface.
pub struct Dory2Runner {
    model: Dory2,
    /// Tokens behind the model's state.
    fed: Vec<u32>,
    logits: Vec<f32>,
}

impl Dory2Runner {
    pub fn new(model: Dory2) -> Self {
        Self {
            model,
            fed: Vec::new(),
            logits: Vec::new(),
        }
    }
}

impl LmRunner for Dory2Runner {
    fn family(&self) -> &'static str {
        "dory2"
    }

    fn vocab_size(&self) -> usize {
        self.model.config().vocab
    }

    /// Continues from the carried state when `prompt_ids` extends what was
    /// fed last; starts over otherwise.
    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        if self.fed.is_empty() || !prompt_ids.starts_with(&self.fed) {
            self.model.reset();
            self.fed.clear();
        }
        let new = &prompt_ids[self.fed.len()..];
        if !new.is_empty() {
            // Cleared first: a failed step leaves no state to continue from.
            let fed = std::mem::take(&mut self.fed);
            self.logits = self.model.feed(new)?;
            self.fed = fed;
            self.fed.extend_from_slice(new);
        }
        if self.fed.is_empty() {
            bail!("dory2: empty prompt");
        }
        Ok(self.logits.clone())
    }
}

/// The largest logit's index (the first on ties).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
