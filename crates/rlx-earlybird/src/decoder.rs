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

//! The decoder, cached. Weights sit in one set of graphs of a fixed number of rows
//! (consecutive token positions run together); attention, which has no weights, runs in
//! graphs of its own whose key count grows by doubling. So a longer recording never
//! copies or recompiles the weights, and attention costs what the audio so far needs.
//!
//! Greedy decoding is by verification: the tokens the last step ended with are fed in
//! again, several rows at a time, and stand as long as each is still the best choice.

use std::ops::Range;

use anyhow::{Result, anyhow, ensure};
use rlx_ir::hir::HirGraphExt;
use rlx_ir::op::{MaskKind, RopeStyle};
use rlx_runtime::{CompiledGraph, Device};

use crate::config::Config;
use crate::encoder::EncoderStep;
use crate::graph::{MASKED, Net};
use crate::weights::Checkpoint;

/// Token positions one pass computes.
pub(crate) const ROWS: usize = 8;
/// Positions the output layer scores at once.
const HEAD_ROWS: usize = 8;
/// Best tokens remembered per position, see [`Scored`].
const KEPT: usize = 64;
/// Largest error a probability may have for want of scoring the whole vocabulary.
const PROB_ERROR: f32 = 0.05;
/// The share of the largest possible movement of a score that is allowed for when the
/// result need not be proven. In 320 dimensions the movement is hardly ever along a
/// row, so this is still several times the usual one.
const LIKELY: f32 = 0.3;
/// Scores closer than this are compared in full: they come from different products.
const ROUNDING: f32 = 1e-3;
/// Smallest key counts of the attention graphs.
const MIN_SELF: usize = 64;
const MIN_CROSS: usize = 128;

/// A transcript in progress.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Hypothesis {
    pub tokens: Vec<u32>,
    pub probs: Vec<f32>,
    /// Tokens expected after the transcript.
    pub guess: Vec<u32>,
    pub guess_probs: Vec<f32>,
}

pub(crate) struct Decoder {
    cfg: Config,
    device: Device,
    /// Layer 0's queries, keys and values.
    first: CompiledGraph,
    /// After self-attention: residual and cross-attention queries.
    middle: Vec<CompiledGraph>,
    /// After cross-attention: MLP, then the next layer's queries, keys and values, or
    /// the final norm.
    last: Vec<CompiledGraph>,
    head: CompiledGraph,
    /// The same for one row, with the matrix the other way round: a column at a time
    /// costs four times as much per row as [`HEAD_ROWS`] together, a row at a time half.
    head_one: CompiledGraph,
    /// Name of the output layer's matrix and the largest norm of its rows.
    table: (&'static str, f32),
    /// Whether a token that is only almost certainly the best will do.
    pub likely: bool,
    /// The last full scoring at each position.
    scored: Vec<Option<Scored>>,
    own: Vec<Attention>,
    cross: Vec<Attention>,
}

impl Decoder {
    pub fn new(ck: &Checkpoint, cfg: &Config, device: Device) -> Result<Self> {
        let d = cfg.hidden;
        let layer = |l: usize| format!("model.decoder.layers.{l}");
        // Queries, keys and values of layer `l`, rotated by position.
        let project = |n: &mut Net, x, l: usize| -> Result<Vec<_>> {
            let half = cfg.head_dim / 2;
            let cos = n.input("cos", &[ROWS, half]);
            let sin = n.input("sin", &[ROWS, half]);
            let p = layer(l);
            let h = n.norm(ck, x, &format!("{p}.input_layernorm.weight"), 0.0)?;
            ["q", "k", "v"]
                .iter()
                .map(|name| {
                    let y = n.linear(ck, h, ROWS, &format!("{p}.self_attn.{name}_proj"), false)?;
                    Ok(if *name == "v" {
                        y
                    } else {
                        n.g()
                            .rope_n_styled(y, cos, sin, cfg.head_dim, cfg.n_rot, RopeStyle::GptJ)
                    })
                })
                .collect()
        };

        let mut n = Net::new("earlybird_decoder_first");
        let x = n.input("x", &[1, ROWS, d]);
        let out = project(&mut n, x, 0)?;
        let first = n.compile(out, device)?;

        let (mut middle, mut last) = (Vec::new(), Vec::new());
        let width = cfg.heads * cfg.head_dim;
        for l in 0..cfg.layers {
            let p = layer(l);
            let mut n = Net::new("earlybird_decoder_middle");
            let x = n.input("x", &[1, ROWS, d]);
            let a = n.input("attended", &[1, ROWS, width]);
            let a = n.linear(ck, a, ROWS, &format!("{p}.self_attn.o_proj"), false)?;
            let x = n.g().add(x, a);
            let h = n.norm(ck, x, &format!("{p}.post_attention_layernorm.weight"), 0.0)?;
            let q = n.linear(ck, h, ROWS, &format!("{p}.encoder_attn.q_proj"), false)?;
            middle.push(n.compile(vec![x, q], device)?);

            let mut n = Net::new("earlybird_decoder_last");
            let x = n.input("x", &[1, ROWS, d]);
            let a = n.input("attended", &[1, ROWS, width]);
            let a = n.linear(ck, a, ROWS, &format!("{p}.encoder_attn.o_proj"), false)?;
            let x = n.g().add(x, a);
            let h = n.norm(ck, x, &format!("{p}.final_layernorm.weight"), 0.0)?;
            let h = n.linear(ck, h, ROWS, &format!("{p}.mlp.fc1"), true)?;
            let up = n.g().narrow_(h, 2, 0, cfg.ff);
            let gate = n.g().narrow_(h, 2, cfg.ff, cfg.ff);
            let gate = n.g().silu(gate);
            let h = n.g().mul(up, gate);
            let h = n.linear(ck, h, ROWS, &format!("{p}.mlp.fc2"), true)?;
            let x = n.g().add(x, h);
            let out = if l + 1 < cfg.layers {
                let mut out = vec![x];
                out.extend(project(&mut n, x, l + 1)?);
                out
            } else {
                vec![n.norm(ck, x, "model.decoder.norm.weight", 0.0)?]
            };
            last.push(n.compile(out, device)?);
        }

        let mut n = Net::new("earlybird_head");
        let x = n.input("x", &[HEAD_ROWS, d]);
        let own_head = ck.has("proj_out.weight");
        let table = ["model.decoder.embed_tokens", "proj_out"][usize::from(own_head)];
        let logits = n.linear(ck, x, HEAD_ROWS, table, false)?;
        let head = n.compile(vec![logits], device)?;
        let (w, _) = ck.tensor(&format!("{table}.weight"))?;
        let mut columns = vec![0.0; w.len()];
        for (t, row) in w.chunks_exact(d).enumerate() {
            for (c, v) in row.iter().enumerate() {
                columns[c * cfg.vocab + t] = *v;
            }
        }
        let mut n = Net::new("earlybird_head_one");
        let x = n.input("x", &[1, d]);
        let w = n.param("columns", columns, &[d, cfg.vocab]);
        let logits = n.g().mm(x, w);
        let head_one = n.compile(vec![logits], device)?;
        let table = ["model.decoder.embed_tokens.weight", "proj_out.weight"][usize::from(own_head)];
        let mut row = vec![0.0; d];
        let mut longest = 0.0f32;
        for i in 0..cfg.vocab {
            ck.row(table, i, &mut row)?;
            longest = longest.max(dot(&row, &row));
        }

        let heads = |kind, min| -> Result<Vec<Attention>> {
            (0..cfg.layers)
                .map(|_| Attention::new(kind, cfg.heads, cfg.head_dim, min, device))
                .collect()
        };
        Ok(Self {
            first,
            middle,
            last,
            head,
            head_one,
            table: (table, longest.sqrt()),
            likely: false,
            scored: Vec::new(),
            own: heads(MaskKind::Bias, MIN_SELF)?,
            cross: heads(MaskKind::Custom, MIN_CROSS)?,
            cfg: cfg.clone(),
            device,
        })
    }

    /// Store the cross-attention keys and values of an encoder step. Rows that were
    /// provisional last time are overwritten.
    pub fn hear(&mut self, step: &EncoderStep) -> Result<()> {
        let width = self.cfg.heads * self.cfg.head_dim;
        let skip = (-step.first).max(0) as usize;
        let at = (step.first + skip as isize) as usize;
        let rows = (step.kv[0].len() / width).min((step.total as isize - step.first) as usize);
        for (a, kv) in self.cross.iter_mut().zip(step.kv.chunks_exact(2)) {
            a.reserve(at + rows - skip, self.device)?;
            for (slot, data) in kv.iter().enumerate() {
                a.write(slot, at, &data[skip * width..rows * width]);
            }
        }
        Ok(())
    }

    /// Hidden states of `inputs` (at most [`ROWS`] tokens) at positions `at..`, attending
    /// to the cached positions before them and to encoder frames `0..frames`.
    pub fn hidden(
        &mut self,
        ck: &Checkpoint,
        inputs: &[u32],
        at: usize,
        frames: usize,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (d, half) = (c.hidden, c.head_dim / 2);
        ensure!(
            !inputs.is_empty() && inputs.len() <= ROWS,
            "earlybird: {} rows in a pass",
            inputs.len()
        );
        let mut x = vec![0.0; ROWS * d];
        for (id, row) in inputs.iter().zip(x.chunks_exact_mut(d)) {
            ck.row("model.decoder.embed_tokens.weight", *id as usize, row)?;
        }
        let (mut cos, mut sin) = (vec![1.0; ROWS * half], vec![0.0; ROWS * half]);
        for r in 0..ROWS {
            for i in 0..c.n_rot / 2 {
                let freq = 1.0 / c.rope_theta.powf((2 * i) as f32 / c.n_rot as f32);
                let (s, k) = ((at + r) as f32 * freq).sin_cos();
                cos[r * half + i] = k;
                sin[r * half + i] = s;
            }
        }
        for a in &mut self.own {
            a.reserve(at + ROWS, self.device)?;
        }
        let keys = self.own[0].keys;
        let mut causal = vec![MASKED; ROWS * keys];
        for (r, row) in causal.chunks_exact_mut(keys).enumerate() {
            row[..=at + r].fill(0.0);
        }
        let causal = causal.repeat(c.heads);
        let mut live = vec![0.0; self.cross[0].keys];
        live[..frames].fill(1.0);

        let (cos, sin) = (("cos", &cos[..]), ("sin", &sin[..]));
        let mut qkv = self.first.run(&[("x", &x), cos, sin]);
        for l in 0..c.layers {
            let [q, k, v] = &qkv[qkv.len() - 3..] else {
                return Err(anyhow!("earlybird: a decoder graph lost an output"));
            };
            self.own[l].write(0, at, k);
            self.own[l].write(1, at, v);
            let a = self.own[l].attend(q, &causal)?;
            let mid = self.middle[l].run(&[("x", &x), ("attended", &a)]);
            let a = self.cross[l].attend(&mid[1], &live)?;
            let mut inputs = vec![("x", &mid[0][..]), ("attended", &a)];
            if l + 1 < c.layers {
                inputs.extend([cos, sin]);
            }
            qkv = self.last[l].run(&inputs);
            x = std::mem::take(&mut qkv[0]);
        }
        Ok(x)
    }

    /// Values per frame in each layer's cross-attention keys.
    #[cfg(test)]
    pub fn width(&self) -> usize {
        self.cfg.heads * self.cfg.head_dim
    }

    /// Scores over the vocabulary of one row or [`HEAD_ROWS`] rows of hidden states.
    pub fn logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        let one = hidden.len() == self.cfg.hidden;
        let head = if one {
            &mut self.head_one
        } else {
            &mut self.head
        };
        head.run(&[("x", hidden)])
            .pop()
            .ok_or_else(|| anyhow!("earlybird: the output layer gave nothing"))
    }

    /// The most probable token after row `row` of a pass over `inputs`, and its
    /// probability: from what is remembered of the position if that settles it, else
    /// from the output layer, which then scores the next rows in doubt as well.
    fn score(
        &mut self,
        ck: &Checkpoint,
        s: &mut Scores,
        row: usize,
        inputs: &[u32],
    ) -> Result<(u32, f32)> {
        let known = |this: &Self, r: usize| {
            let old = this.scored.get(s.at + r)?.as_ref()?;
            let reach = this.table.1 * if this.likely { LIKELY } else { 1.0 };
            old.settle(&s.hidden[r * s.width..(r + 1) * s.width], reach)
        };
        let v = self.cfg.vocab;
        let mut part = s.full.iter().position(|r| *r == row);
        if part.is_none() {
            if let Some(best) = known(self, row) {
                return Ok(best);
            }
            let mut batch = vec![row];
            for r in row + 1..inputs.len() {
                if batch.len() == HEAD_ROWS {
                    break;
                }
                match known(self, r) {
                    None => batch.push(r),
                    // Rows after a wrong token will not be used.
                    Some((t, _)) if inputs.get(r + 1).is_some_and(|i| *i != t) => break,
                    Some(_) => {}
                }
            }
            let rows = if batch.len() == 1 { 1 } else { HEAD_ROWS };
            let mut x = vec![0.0; rows * s.width];
            for (r, x) in batch.iter().zip(x.chunks_exact_mut(s.width)) {
                x.copy_from_slice(&s.hidden[r * s.width..(r + 1) * s.width]);
            }
            s.logits = self.logits(&x)?;
            s.full = batch;
            part = Some(0);
        }
        let part = part.unwrap_or(0);
        let hidden = &s.hidden[row * s.width..(row + 1) * s.width];
        let new = Scored::new(
            ck,
            self.table.0,
            hidden,
            &s.logits[part * v..(part + 1) * v],
        )?;
        let best = (new.tokens[0], new.prob);
        let at = s.at + row;
        if self.scored.len() <= at {
            self.scored.resize_with(at + 1, || None);
        }
        self.scored[at] = Some(new);
        Ok(best)
    }

    /// Run the tokens of `hyp` at positions `range`, one pass of them at most, over
    /// again, so that later tokens see them in the light of all the audio. Returns the
    /// first one the model no longer says; the leading `settled` ones are not asked for.
    pub fn check(
        &mut self,
        ck: &Checkpoint,
        hyp: &mut Hypothesis,
        settled: usize,
        frames: usize,
        range: Range<usize>,
    ) -> Result<Option<usize>> {
        let from = range.start;
        let input = |i: usize| i.checked_sub(1).map_or(self.cfg.bos, |i| hyp.tokens[i]);
        let rows: Vec<u32> = range.take(ROWS).map(input).collect();
        let hidden = self.hidden(ck, &rows, from, frames)?;
        let mut scores = Scores::new(&hidden, self.cfg.hidden, from);
        for row in settled.saturating_sub(from)..rows.len() {
            let (token, p) = self.score(ck, &mut scores, row, &rows)?;
            if token != hyp.tokens[from + row] {
                return Ok(Some(from + row));
            }
            hyp.probs[from + row] = p;
        }
        Ok(None)
    }

    /// Bring `hyp` from token `from` on up to date with encoder frames `0..frames`: the
    /// greedy transcript of at most `max` tokens, then up to `guess` words beyond it.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        ck: &Checkpoint,
        hyp: &mut Hypothesis,
        from: usize,
        frames: usize,
        max: usize,
        guess: usize,
        starts_word: impl Fn(u32) -> bool,
    ) -> Result<()> {
        let eos = self.cfg.eos;
        if hyp.tokens.is_empty() && hyp.guess.is_empty() {
            // A new transcript: its numbers do not depend on the one before.
            self.scored.clear();
        }
        // What the model is expected to say: what it said last time.
        let mut draft = hyp.tokens.split_off(from);
        hyp.probs.truncate(from);
        if guess > 0 {
            draft.push(eos);
            draft.append(&mut hyp.guess);
        }
        hyp.guess.clear();
        hyp.guess_probs.clear();
        if hyp.tokens.len() >= max {
            return Ok(());
        }
        let mut input = hyp.tokens.last().copied().unwrap_or(self.cfg.bos);
        let mut at = hyp.tokens.len();
        let (mut guessing, mut words, mut left) = (false, 0, 4 * guess + 2);
        loop {
            let mut rows = vec![input];
            rows.extend(draft.iter().take(ROWS - 1));
            let hidden = self.hidden(ck, &rows, at, frames)?;
            let mut scores = Scores::new(&hidden, self.cfg.hidden, at);
            for row in 0..rows.len() {
                let (token, p) = self.score(ck, &mut scores, row, &rows)?;
                at += 1;
                input = token;
                if guessing {
                    left -= 1;
                    if token == eos {
                        return Ok(());
                    }
                    if starts_word(token) {
                        words += 1;
                        if words > guess {
                            return Ok(());
                        }
                    }
                    hyp.guess.push(token);
                    hyp.guess_probs.push(p);
                    if left == 0 {
                        return Ok(());
                    }
                } else if token == eos {
                    if guess == 0 {
                        return Ok(());
                    }
                    guessing = true;
                } else {
                    hyp.tokens.push(token);
                    hyp.probs.push(p);
                    if hyp.tokens.len() >= max {
                        return Ok(());
                    }
                }
                if draft.first() == Some(&token) {
                    draft.remove(0);
                } else {
                    redraft(&mut draft, token, eos, guessing, &starts_word);
                    break;
                }
            }
        }
    }
}

/// The rows of one pass and those of them scored in full so far.
struct Scores<'a> {
    hidden: &'a [f32],
    width: usize,
    /// Position of the first row.
    at: usize,
    full: Vec<usize>,
    logits: Vec<f32>,
}

impl<'a> Scores<'a> {
    fn new(hidden: &'a [f32], width: usize, at: usize) -> Self {
        Self {
            hidden,
            width,
            at,
            full: Vec::new(),
            logits: Vec::new(),
        }
    }
}

/// One full scoring of the vocabulary, kept to avoid the next. The score of token `j`
/// is `w_j · h`, so when `h` moves by `d` no score moves by more than `max |w| · |d|`.
/// If with that much added the tokens not kept here stay below the best one, scoring the
/// kept ones is enough.
struct Scored {
    hidden: Vec<f32>,
    /// The best tokens, best first, and their rows of the output matrix.
    tokens: Vec<u32>,
    rows: Vec<f32>,
    prob: f32,
    top: f32,
    /// Best score among the rest and the sum of their `exp(score - top)`.
    next: f32,
    rest: f32,
}

impl Scored {
    fn new(ck: &Checkpoint, table: &str, hidden: &[f32], logits: &[f32]) -> Result<Self> {
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let kept = KEPT.min(order.len() - 1);
        let score = |t: &u32| logits[*t as usize];
        let by_score = |a: &u32, b: &u32| score(b).total_cmp(&score(a)).then(a.cmp(b));
        order.select_nth_unstable_by(kept, by_score);
        let next = score(&order[kept]);
        order.truncate(kept);
        order.sort_unstable_by(by_score);
        let top = score(&order[0]);
        let all = exp_sum(logits, top);
        let best: f32 = order.iter().map(|t| exp(score(t) - top)).sum();
        let mut rows = vec![0.0; kept * hidden.len()];
        for (t, row) in order.iter().zip(rows.chunks_exact_mut(hidden.len())) {
            ck.row(table, *t as usize, row)?;
        }
        Ok(Self {
            hidden: hidden.to_vec(),
            tokens: order,
            rows,
            prob: 1.0 / all,
            top,
            next,
            rest: (all - best).max(0.0),
        })
    }

    /// The best token for `hidden` and its probability, if this is enough to tell.
    /// Scores move by up to `reach` times as far as `hidden` has.
    fn settle(&self, hidden: &[f32], reach: f32) -> Option<(u32, f32)> {
        let moved: f32 = hidden
            .iter()
            .zip(&self.hidden)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let slack = reach * moved.sqrt() + ROUNDING;
        let scores: Vec<f32> = self
            .rows
            .chunks_exact(hidden.len())
            .map(|w| dot(w, hidden))
            .collect();
        let at = (0..scores.len()).max_by(|a, b| scores[*a].total_cmp(&scores[*b]))?;
        let top = scores[at];
        let second = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != at)
            .fold(self.next + slack, |a, (_, s)| a.max(*s));
        if second + ROUNDING >= top {
            return None;
        }
        let rest = self.rest * (self.top - top).exp();
        let sum = exp_sum(&scores, top) + rest;
        let error = rest * slack.exp_m1() / (sum * sum);
        (error <= PROB_ERROR).then_some((self.tokens[at], 1.0 / sum))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0.0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = x
        .remainder()
        .iter()
        .zip(y.remainder())
        .map(|(a, b)| a * b)
        .sum();
    for (a, b) in x.zip(y) {
        for i in 0..8 {
            sum[i] += a[i] * b[i];
        }
    }
    sum.iter().sum::<f32>() + tail
}

/// Sum of `e^(v - top)`, in eight lanes, which the compiler turns into vector code.
fn exp_sum(values: &[f32], top: f32) -> f32 {
    let mut sum = [0.0f32; 8];
    let chunks = values.chunks_exact(8);
    let tail: f32 = chunks.remainder().iter().map(|v| exp(v - top)).sum();
    for c in chunks {
        for (s, v) in sum.iter_mut().zip(c) {
            *s += exp(v - top);
        }
    }
    sum.iter().sum::<f32>() + tail
}

/// `e^x` for `x <= 0`, to 2e-7 relative; 0 below -87.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E - 0.5) as i32;
    let k = n as f32;
    let r = (x - k * 0.693_359_4) + k * 2.121_944_4e-4;
    let p = 1.0 / 5040.0;
    let p = p * r + 1.0 / 720.0;
    let p = p * r + 1.0 / 120.0;
    let p = p * r + 1.0 / 24.0;
    let p = p * r + 1.0 / 6.0;
    let p = p * r + 0.5;
    let p = p * r + 1.0;
    let p = p * r + 1.0;
    p * f32::from_bits(((n + 127) << 23) as u32)
}

/// The model said `token` where `draft` had something else: what to expect next. Only
/// the number of passes depends on this, never the result.
fn redraft(
    draft: &mut Vec<u32>,
    token: u32,
    eos: u32,
    guessing: bool,
    starts_word: impl Fn(u32) -> bool,
) {
    let end = draft.iter().position(|t| *t == eos);
    if token == eos {
        // The transcript got shorter: what it lost may now be the guess.
        if let Some(e) = end {
            draft.remove(e);
        }
    } else if guessing || end != Some(0) {
        // One token for another.
        if !draft.is_empty() {
            draft.remove(0);
        }
    } else if draft.get(1) == Some(&token) {
        // The guess came true: the rest of that word, the end, the rest of the guess.
        let word = 2 + draft[2..].iter().take_while(|t| !starts_word(**t)).count();
        draft.drain(..2);
        draft.insert(word - 2, eos);
    }
}

/// Scaled dot-product attention of [`ROWS`] queries over keys and values that stay in
/// the graph.
struct Attention {
    graph: CompiledGraph,
    kind: MaskKind,
    heads: usize,
    head_dim: usize,
    keys: usize,
    /// Keys and values on the host, for a device that cannot keep them in the graph.
    host: Option<[Vec<f32>; 2]>,
}

const KV: [&str; 2] = ["k", "v"];

impl Attention {
    fn new(
        kind: MaskKind,
        heads: usize,
        head_dim: usize,
        keys: usize,
        device: Device,
    ) -> Result<Self> {
        let width = heads * head_dim;
        let mut n = Net::new("earlybird_attention");
        let q = n.input("q", &[1, ROWS, width]);
        let k = n.input("k", &[1, keys, width]);
        let v = n.input("v", &[1, keys, width]);
        let mask = match kind {
            MaskKind::Custom => n.input("mask", &[1, keys]),
            _ => n.input("mask", &[1, heads, ROWS, keys]),
        };
        let y = n.attention([q, k, v, mask], kind, heads, head_dim, ROWS);
        let mut graph = n.compile(vec![y], device)?;
        let zeros = vec![0.0; keys * width];
        let resident = KV.iter().all(|name| graph.bind_gpu_handle(name, &zeros));
        Ok(Self {
            graph,
            kind,
            heads,
            head_dim,
            keys,
            host: (!resident).then(|| [zeros.clone(), zeros]),
        })
    }

    /// Make room for `keys` keys, keeping those there are.
    fn reserve(&mut self, keys: usize, device: Device) -> Result<()> {
        if keys <= self.keys {
            return Ok(());
        }
        let grown = self.keys.max(1) * keys.div_ceil(self.keys).next_power_of_two();
        let mut new = Self::new(self.kind, self.heads, self.head_dim, grown, device)?;
        for (slot, name) in KV.iter().enumerate() {
            let old = match &mut self.host {
                Some(kv) => std::mem::take(&mut kv[slot]),
                None => self
                    .graph
                    .read_gpu_handle(name)
                    .ok_or_else(|| anyhow!("earlybird: cached {name} cannot be read back"))?,
            };
            new.write(slot, 0, &old);
        }
        *self = new;
        Ok(())
    }

    /// Replace keys (slot 0) or values (slot 1) from row `at` on.
    fn write(&mut self, slot: usize, at: usize, rows: &[f32]) {
        let from = at * self.heads * self.head_dim;
        match &mut self.host {
            Some(kv) => kv[slot][from..from + rows.len()].copy_from_slice(rows),
            None => {
                self.graph.update_gpu_handle_slice(KV[slot], from, rows);
            }
        }
    }

    fn attend(&mut self, q: &[f32], mask: &[f32]) -> Result<Vec<f32>> {
        let mut inputs = vec![("q", q), ("mask", mask)];
        if let Some([k, v]) = &self.host {
            inputs.extend([("k", &k[..]), ("v", &v[..])]);
        }
        self.graph
            .run(&inputs)
            .pop()
            .ok_or_else(|| anyhow!("earlybird: attention gave no output"))
    }
}
