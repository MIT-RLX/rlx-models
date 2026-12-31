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

//! Text generation from token ids.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rlx_ir::Philox4x32;
use rlx_runtime::samplers::{SamplerChain, SamplerState, Temperature, TopP, argmax_logits};

use crate::config::KvCache;
use crate::model::{CHUNK, Dory, Options, Sequence};

/// A prompt and how to continue it.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    /// Passes through the recurrent block; the default is the checkpoint's.
    pub loops: Option<usize>,
    pub kv_cache: Option<KvCache>,
    /// Prompt tokens that run at once.
    pub chunk: usize,
    /// 0 takes the most likely token.
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Tokens to draft with one loop before all loops verify them; 0 is plain decoding. Greedy
    /// decoding only, and the text is the same.
    pub draft: usize,
    /// Tokens that end the text; the default is the checkpoint's.
    pub stop: Option<Vec<u32>>,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompt: Vec::new(),
            max_tokens: 256,
            loops: None,
            kv_cache: None,
            chunk: CHUNK,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            draft: 0,
            stop: None,
        }
    }
}

/// The generated tokens and how it went.
#[derive(Clone, Debug, Default)]
pub struct Generated {
    /// Without the token that ended the text.
    pub tokens: Vec<u32>,
    /// Whether a stop token ended the text, not the limit or the caller.
    pub stopped: bool,
    pub prompt_seconds: f64,
    pub decode_seconds: f64,
    /// Drafted tokens, and how many of them were accepted.
    pub drafted: usize,
    pub accepted: usize,
    pub cache_bytes: usize,
}

/// New tokens the caches have room for at the start.
const FIRST_TOKENS: usize = 512;

/// Most tokens drafted at once.
pub const MAX_DRAFT: usize = 7;

impl Dory {
    /// Continue a prompt. `each` gets every token as it is chosen and says whether to go on.
    pub fn generate(
        &self,
        r: &Request,
        each: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<Generated> {
        ensure!(!r.prompt.is_empty(), "an empty prompt");
        ensure!(
            r.temperature >= 0.0 && r.temperature.is_finite(),
            "temperature {}",
            r.temperature
        );
        ensure!(
            r.top_p > 0.0 && r.top_p <= 1.0,
            "top-p {}, expected above 0 to 1",
            r.top_p
        );
        ensure!(
            r.draft <= MAX_DRAFT,
            "{} drafted tokens, at most {MAX_DRAFT}",
            r.draft
        );
        ensure!(
            r.draft == 0 || r.temperature == 0.0,
            "speculative decoding is greedy: it needs temperature 0"
        );
        let most = r.prompt.len().saturating_add(r.max_tokens);
        let context = self.config().context;
        ensure!(
            most <= context,
            "{most} tokens, but the model takes {context}"
        );
        // The text may end long before the limit; the caches grow if it does not.
        let room = r.prompt.len() + r.max_tokens.min(FIRST_TOKENS);
        let options = Options {
            loops: r.loops,
            kv_cache: r.kv_cache,
            chunk: r.chunk,
            room,
        };
        let mut s = Sequence::new(self, &options)?;
        if r.draft > 0 {
            s = s.with_draft()?;
        }
        let stop = r.stop.as_ref().unwrap_or(&self.config().eos);
        let sampler = SamplerChain::builder()
            .push(Temperature { t: r.temperature })
            .push(TopP {
                p: r.top_p,
                min_keep: 1,
            })
            .build();
        let mut state = SamplerState::new();
        let mut rng = Philox4x32::new(r.seed);
        let mut choose = |mut logits: Vec<f32>, history: &[u32]| {
            if r.temperature == 0.0 {
                argmax_logits(&logits)
            } else {
                sampler.sample(&mut logits, history, &mut state, &mut rng)
            }
        };

        let mut out = Generated::default();
        let start = Instant::now();
        let logits = s.push(&r.prompt)?;
        // Every graph has read its tensors now.
        self.unread()?;
        out.prompt_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut ready = vec![choose(logits, &[])];
        'text: while out.tokens.len() < r.max_tokens {
            for token in std::mem::take(&mut ready) {
                if stop.contains(&token) {
                    out.stopped = true;
                    break 'text;
                }
                out.tokens.push(token);
                if !each(token)? || out.tokens.len() == r.max_tokens {
                    break 'text;
                }
            }
            let last = *out.tokens.last().context("no token")?;
            // The round itself gives one token more than it drafts.
            let draft = r.draft.min(r.max_tokens - out.tokens.len() - 1);
            if draft > 0 {
                let round = s.speculate(last, draft)?;
                out.drafted += draft;
                out.accepted += round.tokens.len();
                ready = round.tokens;
                ready.push(round.next);
            } else {
                let logits = s.push(&[last])?;
                ready.push(choose(logits, &out.tokens));
            }
        }
        out.decode_seconds = start.elapsed().as_secs_f64();
        out.cache_bytes = s.cache_bytes();
        Ok(out)
    }
}
