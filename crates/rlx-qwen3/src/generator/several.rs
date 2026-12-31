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

//! Decode steps of several tokens, on the packed CPU path.
//!
//! A decode step there reads every weight from RAM for one token, and RAM sets
//! its pace. [`TOKENS`] rows at once read them no more often. Two uses:
//!
//! * text already known (a chat's next turn, the end of a prompt whose start is
//!   cached) is folded into the cache several tokens a step;
//! * while text repeats something before it (code, quotes, lists), the tokens
//!   that followed last time are a guess at the next ones. One step checks them
//!   all: each row's token is sampled in turn, and counts as long as the token
//!   fed to that row was the one just sampled ([`Lookup`]).
//!
//! Each row gets the bits a step of its own would give
//! ([`rlx_runtime::cpu_few_rows_match_one`]; elsewhere this is off), so guesses
//! change the time and never the tokens. `RLX_QWEN3_LOOKUP=0` takes one token a
//! step throughout.

use super::*;
use std::time::Instant;

/// Tokens a step takes. The packed kernels unpack a weight once per four rows.
const TOKENS: usize = 4;
/// Tokens that must match earlier text for what followed it to be a guess.
const MATCH: usize = 3;
/// Known tokens for which building the graph pays, if it is not there yet.
const FEED_MIN: usize = 8;
/// The same for tokens still to generate.
const CHECK_MIN: usize = 16;

/// The graph of [`TOKENS`] tokens, and what guessing has been worth.
#[derive(Default)]
pub(super) struct Several {
    /// One graph at a time, for the bucket the cache is in.
    graphs: Option<BucketedCompileCache>,
    /// How often a guessed token is right, over the last dozen or so.
    right: f32,
    /// Seconds a step of one token takes, and of several.
    one: f32,
    several: f32,
    steps: usize,
}

/// Move `mean` an eighth of the way to `x`; the first one sets it.
fn blend(mean: &mut f32, x: f32) {
    *mean = if *mean == 0.0 {
        x
    } else {
        *mean + (x - *mean) / 8.0
    };
}

impl Several {
    fn guessed(&mut self, right: bool) {
        self.right += (f32::from(u8::from(right)) - self.right) / 8.0;
    }

    /// Whether checking `guesses` tokens gives more tokens a second than plain
    /// steps do.
    fn pays(&self, guesses: usize) -> bool {
        let tokens: f32 = (0..=guesses).map(|i| self.right.powi(i as i32)).sum();
        let cost = if self.one > 0.0 && self.several > 0.0 {
            self.several / self.one
        } else {
            1.7
        };
        tokens > 1.1 * cost
    }
}

/// Where each run of [`MATCH`] tokens last occurred: the place after it.
#[derive(Default)]
pub(super) struct Lookup {
    after: HashMap<[u32; MATCH], usize>,
    indexed: usize,
}

impl Lookup {
    /// Up to `n` tokens that followed the last ones when they came before.
    fn guess(&mut self, tokens: &[u32], n: usize) -> Vec<u32> {
        let run = |end: usize| -> [u32; MATCH] { tokens[end - MATCH..end].try_into().unwrap() };
        for end in self.indexed.max(MATCH)..tokens.len() {
            self.after.insert(run(end), end);
        }
        self.indexed = tokens.len();
        if tokens.len() < MATCH {
            return Vec::new();
        }
        match self.after.get(&run(tokens.len())) {
            // Past the end the text goes round again, as it does in a loop.
            Some(&at) => (0..n)
                .map(|i| tokens[at + i % (tokens.len() - at)])
                .collect(),
            None => Vec::new(),
        }
    }
}

/// The K and V rows a step wrote, by layer, and each token's logits.
struct Rows {
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    logits: Vec<f32>,
}

impl Qwen3Generator {
    /// How many decode steps so far took several tokens.
    #[doc(hidden)]
    pub fn steps_of_several(&self) -> usize {
        self.several.steps
    }

    /// Whether a step of several tokens can stand in for steps of one: the
    /// resident packed CPU path, with nothing else reshaping the cache.
    fn takes_several(&self) -> bool {
        let fits = |c: &KvCacheState| {
            c.past_len + 1 == self.tokens.len() && self.several_upper(c.past_len).is_some()
        };
        !cfg!(target_family = "wasm")
            && self.device == Device::Cpu
            && self.native_packed_gguf.is_some()
            && self.use_gpu_kv
            && self.retention.is_none()
            && self.kv_store_absent()
            && !self.q_scoring
            && !self.cfg.use_sliding_window
            && self.cfg.layer_moe(0).is_none()
            && self.cfg.layer_moe(self.cfg.num_hidden_layers - 1).is_none()
            && self.cache.as_ref().is_some_and(fits)
            && !rlx_ir::env::flag("RLX_QWEN3_NO_GPU_KV")
            && !rlx_ir::env::flag("RLX_QWEN3_KV_QUANT")
            && rlx_ir::env::var("RLX_QWEN3_LOOKUP").as_deref() != Some("0")
            && rlx_runtime::cpu_few_rows_match_one()
    }

    /// The bucket `past` rows are in.
    fn several_upper(&self, past: usize) -> Option<usize> {
        let cache = self.decode_compile_cache.as_ref()?;
        cache
            .bucket_upper_for_key(decode_key(past))
            .map(|u| u as usize)
    }

    /// Whether the graph for the cache's bucket is there.
    fn several_built(&self) -> bool {
        let upper = self
            .cache
            .as_ref()
            .and_then(|c| self.several_upper(c.past_len));
        self.gpu_kv_binding.several_upper != 0
            && upper == Some(self.gpu_kv_binding.several_upper as usize)
    }

    /// The next tokens, at most `left`: one from a plain step, or as many as a
    /// step that checks guesses confirms. Not yet pushed to `self.tokens`; the
    /// cache has the rows of all but the last.
    pub(super) fn step_or_check(
        &mut self,
        lookup: &mut Lookup,
        left: usize,
        opts: SampleOpts,
    ) -> Result<Vec<u32>> {
        let guesses = if left > 1 && self.takes_several() {
            lookup.guess(&self.tokens, (left - 1).min(TOKENS - 1))
        } else {
            Vec::new()
        };
        let start = Instant::now();
        let built = self.several_built();
        if guesses.is_empty() || !self.several.pays(guesses.len()) || !(built || left >= CHECK_MIN)
        {
            let seeded = self.cache.is_some();
            let tok = self.step_cached(opts)?;
            self.tokens.pop();
            if seeded {
                blend(&mut self.several.one, start.elapsed().as_secs_f32());
            }
            if let Some(&guess) = guesses.first() {
                self.several.guessed(guess == tok);
            }
            return Ok(vec![tok]);
        }
        let next = self.check(&guesses, opts)?;
        // The step that built the graph says nothing about the next.
        if built {
            blend(&mut self.several.several, start.elapsed().as_secs_f32());
        }
        Ok(next)
    }

    /// One step over the pending token and `guesses` (fewer than [`TOKENS`]): the
    /// next tokens, as many as the guesses hold for and one more.
    fn check(&mut self, guesses: &[u32], opts: SampleOpts) -> Result<Vec<u32>> {
        let mut fed = vec![*self.tokens.last().context("no pending token")?];
        fed.extend(guesses);
        let rows = self.run_several(&fed)?;
        let mut next = Vec::with_capacity(fed.len());
        for (i, logits) in rows.logits.chunks_exact(self.cfg.vocab_size).enumerate() {
            let tok = sample_token(logits, opts) as u32;
            next.push(tok);
            let Some(&guess) = guesses.get(i) else { break };
            self.several.guessed(guess == tok);
            if guess != tok {
                break;
            }
        }
        self.keep_rows(&rows, next.len())?;
        Ok(next)
    }

    /// Fold the pending token and `new_ids` into the cache several at a time, up
    /// to the last, which is left pending. How many of `new_ids` were taken.
    pub(super) fn feed_several(&mut self, new_ids: &[u32]) -> Result<usize> {
        let mut done = 0;
        while new_ids.len() - done >= 2
            && self.takes_several()
            && (self.several_built() || new_ids.len() - done >= FEED_MIN)
        {
            let n = (new_ids.len() - done).min(TOKENS);
            let mut fed = vec![*self.tokens.last().context("no pending token")?];
            fed.extend(&new_ids[done..done + n - 1]);
            let rows = self.run_several(&fed)?;
            self.keep_rows(&rows, n)?;
            self.tokens.extend(&new_ids[done..done + n]);
            done += n;
        }
        Ok(done)
    }

    /// Forget cache rows past what `self.tokens` has, less the pending one: the
    /// caller stopped within a step's tokens.
    pub(super) fn keep_rows_for_tokens(&mut self) {
        let kv_dim = self.cfg.kv_proj_dim();
        let rows = self.tokens.len().saturating_sub(1);
        if !self.takes_rows_back(rows) {
            return;
        }
        if let Some(cache) = self.cache.as_mut() {
            for layer in cache.layers_k.iter_mut().chain(&mut cache.layers_v) {
                layer.truncate(rows * kv_dim);
            }
            cache.past_len = rows;
        }
        let held = &mut self.gpu_kv_binding;
        held.rows = held.rows.min(rows);
        held.several_rows = held.several_rows.min(rows);
    }

    /// Only a step of several tokens leaves more rows than tokens; a spliced or
    /// windowed cache has its own count.
    fn takes_rows_back(&self, rows: usize) -> bool {
        self.gpu_kv_binding.several_upper != 0
            && self.cache.as_ref().is_some_and(|c| c.past_len > rows)
    }

    /// Append the first `n` of `rows` to the host cache. The graph that wrote
    /// them has them already.
    fn keep_rows(&mut self, rows: &Rows, n: usize) -> Result<()> {
        let kv_dim = self.cfg.kv_proj_dim();
        let cache = self.cache.as_mut().context("decode cache missing")?;
        for (i, (k, v)) in rows.kv.iter().enumerate() {
            cache.layers_k[i].extend_from_slice(&k[..n * kv_dim]);
            cache.layers_v[i].extend_from_slice(&v[..n * kv_dim]);
        }
        cache.past_len += n;
        self.gpu_kv_binding.several_rows = cache.past_len;
        Ok(())
    }

    /// Run `fed` (at most [`TOKENS`], the pending token first) after the cache.
    fn run_several(&mut self, fed: &[u32]) -> Result<Rows> {
        let past = self
            .cache
            .as_ref()
            .context("decode cache missing")?
            .past_len;
        let upper = self
            .several_upper(past)
            .context("past the decode buckets")?;
        let (kv_dim, layers) = (self.cfg.kv_proj_dim(), self.cfg.num_hidden_layers);
        let keys = upper + TOKENS;
        self.build_several(past, upper)?;

        // Short of `TOKENS`, the rest are padding after every real row: hidden
        // from them, and overwritten by the next step.
        let mut ids: Vec<f32> = fed.iter().map(|&t| t as f32).collect();
        ids.resize(TOKENS, 0.0);
        let embeds = match &self.host_embed {
            Some(he) => Some(he.rows(&ids)?),
            None => None,
        };
        let tokens = match &embeds {
            Some(e) => ("inputs_embeds", e.as_slice()),
            None => ("input_ids", ids.as_slice()),
        };
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        let mut head = Vec::with_capacity(TOKENS * keys);
        for t in 0..TOKENS {
            let (c, s) = compute_rope_slice(&self.cfg, past + t);
            cos.extend(c);
            sin.extend(s);
            head.extend((0..keys).map(|k| if k <= past + t { 0.0 } else { -1e9 }));
        }
        let mask = head.repeat(self.cfg.num_attention_heads);

        let held = self.gpu_kv_binding.several_rows;
        let compiled = self
            .several
            .graphs
            .as_mut()
            .and_then(|c| c.compiled_for_key_mut(decode_key(past)))
            .context("graph of several tokens missing")?;
        if let Some(cache) = &self.cache {
            catch_up(compiled, cache, kv_dim, held);
        }
        self.several.steps += 1;
        let logits = compiled
            .run_read_outputs(
                &[
                    tokens,
                    ("rope_cos", &cos),
                    ("rope_sin", &sin),
                    ("mask", &mask),
                    ("start", &[past as f32]),
                ],
                Some(&[0]),
            )
            .into_iter()
            .next()
            .context("logits missing")?;
        anyhow::ensure!(
            logits.len() == TOKENS * self.cfg.vocab_size,
            "{} logits for {TOKENS} tokens",
            logits.len()
        );
        let written = |out: usize| -> Result<Vec<f32>> {
            let mut rows = Vec::with_capacity(fed.len() * kv_dim);
            for t in 0..fed.len() {
                let row = compiled.read_output_row(out, past + t, kv_dim);
                rows.extend(row.context("K/V row missing")?);
            }
            Ok(rows)
        };
        let kv = (0..layers)
            .map(|i| Ok((written(1 + 2 * i)?, written(2 + 2 * i)?)))
            .collect::<Result<_>>()?;
        Ok(Rows { kv, logits })
    }

    /// The graph for the bucket up to `upper`, its K/V handles bound.
    fn build_several(&mut self, past: usize, upper: usize) -> Result<()> {
        if self.gpu_kv_binding.several_upper == upper as u64 {
            return Ok(());
        }
        let gguf = self
            .native_packed_gguf
            .clone()
            .context("no packed weights")?;
        let decode_opts = self.profile_compile_options(true);
        let sizes_only = self.packed_weights_resident;
        let (cfg, host_embed) = (&self.cfg, self.host_embed.is_some());
        let build = |upper: u64, sizes_only: bool| -> Result<_> {
            let mut loader = open_packed_gguf_with(&gguf, sizes_only)?;
            crate::builder::build_qwen3_several_graph_packed(
                cfg,
                &mut loader,
                upper as usize,
                host_embed,
                TOKENS,
            )
        };
        let buckets = self
            .decode_compile_cache
            .as_ref()
            .context("no decode compile cache")?
            .buckets();
        let device = self.device;
        let graphs = self.several.graphs.get_or_insert_with(|| {
            let mut c = BucketedCompileCache::new(device, buckets.cloned().collect());
            c.set_param_sharing_scope(Some(gguf.clone()));
            c
        });
        let key = decode_key(past);
        if graphs.compiled_for_key_mut(key).is_none() {
            // It holds a cache of its own; the bucket before is done with.
            graphs.clear_compiled();
        }
        let mut names: Vec<String> = Vec::new();
        let (upper, compiled) = graphs
            .ensure_graph_with_packed(
                key,
                |upper| {
                    let built = build(upper, sizes_only).expect("graph of several tokens");
                    names.extend(built.2.iter().map(|(n, _)| n.clone()));
                    built
                },
                &decode_opts,
            )
            .context("decode bucket outside compile-cache range")?;
        if sizes_only {
            upload_unshared(compiled, &names, || Ok(build(upper, false)?.2))?;
        }
        let kv_dim = self.cfg.kv_proj_dim();
        let cache = self.cache.as_ref().context("decode cache missing")?;
        for (kind, layers) in [("k", &cache.layers_k), ("v", &cache.layers_v)] {
            for (i, rows) in layers.iter().enumerate() {
                let rows = pad_rows(rows, kv_dim, upper + TOKENS as u64);
                compiled.bind_gpu_handle(&format!("past_{kind}_{i}"), &rows);
            }
        }
        self.gpu_kv_binding.several_upper = upper;
        self.gpu_kv_binding.several_rows = past;
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever is guessed, a check gives the tokens plain steps give, and leaves
    /// a cache from which they go on.
    #[test]
    fn right_and_wrong_guesses_give_the_same_tokens() {
        use rlx_gguf::GgmlType;
        if !rlx_runtime::cpu_few_rows_match_one() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let opts = SampleOpts::greedy();
        for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0] {
            let path = dir.path().join(format!("{ty:?}.gguf"));
            common::write_gguf(&path, ty, true);
            let generator = || {
                let mut cfg = crate::qwen3_config_from_gguf_path(&path).unwrap();
                cfg.max_position_embeddings = 256;
                let path = path.to_str().unwrap();
                let mut g =
                    Qwen3Generator::new_native_packed_decode(cfg, path, Device::Cpu).unwrap();
                g.prefill(&(0..20).map(|i| i * 37 + 11).collect::<Vec<u32>>());
                g.step_cached(opts).unwrap();
                g
            };
            let mut plain = generator();
            for _ in 0..130 {
                plain.step_cached(opts).unwrap();
            }
            let want = plain.tokens.clone();
            let mut g = generator();
            let mut turn = 0;
            while g.tokens.len() + TOKENS < want.len() {
                let at = g.tokens.len();
                // 0 to 3 guesses, the first `right` of them right.
                let (n, right) = (turn % 4, turn / 4 % 4);
                let guesses: Vec<u32> = (0..n)
                    .map(|i| want[at + i] ^ u32::from(i >= right))
                    .collect();
                // Plain steps between, for the other graph to catch up.
                if turn % 5 == 4 {
                    g.step_cached(opts).unwrap();
                } else {
                    assert!(g.takes_several());
                    let next = g.check(&guesses, opts).unwrap();
                    assert_eq!(next.len(), n.min(right) + 1);
                    g.tokens.extend(next);
                }
                assert_eq!(g.tokens, want[..g.tokens.len()], "{ty:?}, turn {turn}");
                turn += 1;
            }
            while g.tokens.len() < want.len() {
                g.step_cached(opts).unwrap();
            }
            let logits = g.step_cached_logits().unwrap();
            assert_eq!(logits, plain.step_cached_logits().unwrap(), "{ty:?}");
        }
    }

    #[test]
    fn a_guess_is_what_followed_last_time() {
        let mut l = Lookup::default();
        assert!(l.guess(&[1, 2], 3).is_empty());
        assert!(l.guess(&[1, 2, 3, 4, 5, 6], 3).is_empty());
        assert_eq!(l.guess(&[1, 2, 3, 4, 5, 6, 1, 2, 3], 3), [4, 5, 6]);
        // The later of two places, and round again past the end.
        let mut l = Lookup::default();
        assert_eq!(l.guess(&[1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3], 2), [7, 1]);
        assert_eq!(Lookup::default().guess(&[5, 5, 5, 5], 3), [5, 5, 5]);
    }

    #[test]
    fn checking_waits_until_guesses_are_right() {
        let mut s = Several::default();
        assert!(!s.pays(3));
        for _ in 0..12 {
            s.guessed(true);
        }
        assert!(s.pays(3));
        (s.one, s.several) = (0.01, 0.04);
        assert!(!s.pays(3), "a step of several this slow never pays");
    }
}
