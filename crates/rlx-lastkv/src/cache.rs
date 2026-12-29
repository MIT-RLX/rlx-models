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

//! Host-side LastKV cache: the reference `LastKVCache`, in fixed-capacity
//! buffers a compiled step graph can read.
//!
//! | reference field     | here                         | rows            |
//! |---------------------|------------------------------|-----------------|
//! | `deep[:, :, :-C]`   | `deep_k` / `deep_v`          | `deep_rows`     |
//! | `deep[:, :, -C:]`   | `last_k` / `last_v`          | `C` when `has_last` |
//! | `previous[l]`       | `prev[l]`                    | `C` when `has_last` |
//! | `current[l]`        | `cur[l]`                     | `cur_rows`      |
//!
//! The reference's `deep` is one growing tensor whose tail chunk is blended;
//! keeping that tail apart (`last`) lets the graph address it at a fixed
//! offset. At a chunk boundary the old tail moves into `deep`, the final
//! layer's `current` becomes the new tail, and every layer's `current` becomes
//! its `previous` — the same three assignments as the reference's
//! `forward` loop.

use anyhow::{Result, bail};

use crate::config::LastKvConfig;
use crate::step::{
    KEY_MASK, ROPE_COS, ROPE_SIN, StepDims, StepLayout, cur_input, deep_input, last_input,
    prev_input,
};

/// Precomputed input names, so [`LastKvState::inputs`] can borrow them.
#[derive(Debug, Clone)]
pub struct InputNames {
    deep: [String; 2],
    last: [String; 2],
    prev: Vec<[String; 2]>,
    cur: Vec<[String; 2]>,
}

impl InputNames {
    pub fn new(layers: usize) -> Self {
        let pair = |f: &dyn Fn(&str) -> String| [f("k"), f("v")];
        Self {
            deep: pair(&deep_input),
            last: pair(&last_input),
            prev: (0..layers).map(|l| pair(&|w| prev_input(l, w))).collect(),
            cur: (0..layers).map(|l| pair(&|w| cur_input(l, w))).collect(),
        }
    }
}

/// One sequence's cache plus the per-step input buffers.
#[derive(Debug, Clone)]
pub struct LastKvState {
    chunk: usize,
    kvw: usize,
    half: usize,
    deep_cap: usize,
    names: InputNames,
    /// Tokens consumed so far (the reference's `seen_tokens`).
    seen: usize,
    deep_k: Vec<f32>,
    deep_v: Vec<f32>,
    deep_rows: usize,
    last_k: Vec<f32>,
    last_v: Vec<f32>,
    has_last: bool,
    prev: Vec<(Vec<f32>, Vec<f32>)>,
    cur: Vec<(Vec<f32>, Vec<f32>)>,
    cur_rows: usize,
    /// A chunk completed with no room left in `deep`; the next step fails.
    overflow: bool,
    /// Names the contents of every cache buffer but the `cur` rows appended
    /// since: new on creation and at every chunk boundary, the only times
    /// `deep`, `last` and `prev` change. A graph holding the cache on the
    /// device rebinds it when this changes and otherwise uploads only the new
    /// `cur` rows.
    epoch: u64,
    // Per-step inputs, sized for the graph's `step`.
    step: usize,
    ids: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    mask: Vec<f32>,
    real: usize,
}

impl LastKvState {
    pub fn new(cfg: &LastKvConfig, dims: StepDims) -> Self {
        let (chunk, kvw) = (cfg.chunk_size, cfg.kv_width());
        let seg = |rows: usize| vec![0f32; rows * kvw];
        let layers = cfg.layers();
        let mut s = Self {
            chunk,
            kvw,
            half: cfg.head_dim() / 2,
            deep_cap: dims.deep_cap,
            names: InputNames::new(layers),
            seen: 0,
            deep_k: seg(dims.deep_cap),
            deep_v: seg(dims.deep_cap),
            deep_rows: 0,
            last_k: seg(chunk),
            last_v: seg(chunk),
            has_last: false,
            prev: (0..layers).map(|_| (seg(chunk), seg(chunk))).collect(),
            cur: (0..layers).map(|_| (seg(chunk), seg(chunk))).collect(),
            cur_rows: 0,
            overflow: false,
            epoch: next_epoch(),
            step: 0,
            ids: Vec::new(),
            cos: Vec::new(),
            sin: Vec::new(),
            mask: Vec::new(),
            real: 0,
        };
        s.set_step(dims.step);
        s
    }

    /// Re-size the per-step inputs for a graph advancing `step` tokens per
    /// run. The cache itself does not depend on it.
    pub fn set_step(&mut self, step: usize) {
        self.step = step;
        self.ids = vec![0.0; step];
        self.cos = vec![0.0; step * self.half];
        self.sin = vec![0.0; step * self.half];
        self.mask = vec![0.0; self.deep_cap + 2 * self.chunk + step];
    }

    /// Tokens the step graph these inputs are sized for advances per run.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Tokens consumed so far.
    pub fn seen(&self) -> usize {
        self.seen
    }

    /// Tokens that fit before the next chunk boundary.
    pub fn room(&self) -> usize {
        self.chunk - self.seen % self.chunk
    }

    /// Bytes of cache state fed to the graph every run.
    pub fn input_bytes(&self) -> usize {
        let per = |p: &(Vec<f32>, Vec<f32>)| p.0.len() + p.1.len();
        let n = self.deep_k.len()
            + self.deep_v.len()
            + self.last_k.len()
            + self.last_v.len()
            + self.prev.iter().map(per).sum::<usize>()
            + self.cur.iter().map(per).sum::<usize>();
        n * 4
    }

    /// Fill the per-step inputs for `tokens`, which must fit in the step and
    /// before the next chunk boundary.
    pub fn prepare(&mut self, tokens: &[u32], inv_freq: &[f64]) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > self.step {
            bail!("lastkv: {n} tokens for a step graph of {}", self.step);
        }
        if n > self.room() {
            bail!(
                "lastkv: {n} tokens cross a chunk boundary ({} fit) — split them",
                self.room()
            );
        }
        if self.overflow {
            bail!(
                "lastkv: context capacity exceeded — the deep history holds {} rows",
                self.deep_cap
            );
        }
        for (i, slot) in self.ids.iter_mut().enumerate() {
            *slot = tokens.get(i).copied().unwrap_or(0) as f32;
        }
        // Padded rows rotate at the following positions; no real query sees
        // them (they come later in causal order) and their rows are dropped.
        for i in 0..self.step {
            let pos = (self.seen + i) as f64;
            for (j, &freq) in inv_freq.iter().enumerate() {
                let (s, c) = (pos * freq).sin_cos();
                self.cos[i * self.half + j] = c as f32;
                self.sin[i * self.half + j] = s as f32;
            }
        }
        let (dc, c) = (self.deep_cap, self.chunk);
        let live = |b: bool| if b { 1.0 } else { 0.0 };
        for (i, m) in self.mask.iter_mut().enumerate() {
            *m = if i < dc {
                live(i < self.deep_rows)
            } else if i < dc + c {
                live(self.has_last)
            } else if i < dc + 2 * c {
                live(i - dc - c < self.cur_rows)
            } else {
                1.0
            };
        }
        self.real = n;
        Ok(())
    }

    /// Input bindings for the prepared step (`input_ids` included).
    pub fn inputs(&self) -> Vec<(&str, &[f32])> {
        let mut v = self.step_inputs();
        v.extend(self.cache_inputs());
        v
    }

    /// The inputs that change on every step: ids, RoPE rows and key mask.
    pub fn step_inputs(&self) -> Vec<(&str, &[f32])> {
        vec![
            (crate::step::INPUT_IDS, &self.ids),
            (ROPE_COS, &self.cos),
            (ROPE_SIN, &self.sin),
            (KEY_MASK, &self.mask),
        ]
    }

    /// See the `epoch` field.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Rows of the current chunk stored so far.
    pub fn cur_rows(&self) -> usize {
        self.cur_rows
    }

    /// `cur` rows `from..to` of every layer, as `(input, element offset,
    /// data)`, for a device copy that already holds the rows before `from`.
    pub fn cur_row_updates(&self, from: usize, to: usize) -> Vec<(&str, usize, &[f32])> {
        let (a, b) = (from * self.kvw, to.min(self.cur_rows) * self.kvw);
        if a >= b {
            return Vec::new();
        }
        let mut v = Vec::with_capacity(2 * self.cur.len());
        for (l, (k, val)) in self.cur.iter().enumerate() {
            v.push((self.names.cur[l][0].as_str(), a, &k[a..b]));
            v.push((self.names.cur[l][1].as_str(), a, &val[a..b]));
        }
        v
    }

    /// The cache inputs: deep history, last chunk, and every layer's
    /// previous and current chunk.
    pub fn cache_inputs(&self) -> Vec<(&str, &[f32])> {
        let mut v: Vec<(&str, &[f32])> = Vec::with_capacity(4 * self.cur.len() + 4);
        if self.deep_cap > 0 {
            v.push((&self.names.deep[0], &self.deep_k));
            v.push((&self.names.deep[1], &self.deep_v));
        }
        v.push((&self.names.last[0], &self.last_k));
        v.push((&self.names.last[1], &self.last_v));
        for (l, (p, c)) in self.prev.iter().zip(&self.cur).enumerate() {
            v.push((&self.names.prev[l][0], &p.0));
            v.push((&self.names.prev[l][1], &p.1));
            v.push((&self.names.cur[l][0], &c.0));
            v.push((&self.names.cur[l][1], &c.1));
        }
        v
    }

    /// Store the prepared step's K/V rows from `packed`, advance, and cross a
    /// chunk boundary when one is reached. Returns the logits of every real
    /// token, row-major `[real, vocab]`.
    pub fn commit<'a>(&mut self, layout: &StepLayout, packed: &'a [f32]) -> Result<&'a [f32]> {
        if packed.len() < layout.total || layout.step != self.step {
            bail!(
                "lastkv: step output is {} wide for step {}, expected {} for step {}",
                packed.len(),
                self.step,
                layout.total,
                layout.step
            );
        }
        let (n, w) = (self.real, self.kvw);
        if n == 0 {
            bail!("lastkv: commit without prepare");
        }
        let at = self.cur_rows * w;
        for (l, (ck, cv)) in self.cur.iter_mut().enumerate() {
            let o = layout.kv_offset(l);
            let vo = o + self.step * w;
            ck[at..at + n * w].copy_from_slice(&packed[o..o + n * w]);
            cv[at..at + n * w].copy_from_slice(&packed[vo..vo + n * w]);
        }
        self.cur_rows += n;
        self.seen += n;
        self.real = 0;
        if self.seen.is_multiple_of(self.chunk) {
            self.cross_boundary();
        }
        Ok(&packed[..n * layout.vocab])
    }

    fn cross_boundary(&mut self) {
        let cw = self.chunk * self.kvw;
        if self.has_last {
            if self.deep_rows + self.chunk > self.deep_cap {
                self.overflow = true;
            } else {
                let at = self.deep_rows * self.kvw;
                self.deep_k[at..at + cw].copy_from_slice(&self.last_k);
                self.deep_v[at..at + cw].copy_from_slice(&self.last_v);
                self.deep_rows += self.chunk;
            }
        }
        let (fk, fv) = self.cur.last().expect("at least one layer");
        self.last_k.copy_from_slice(fk);
        self.last_v.copy_from_slice(fv);
        self.has_last = true;
        // `previous = current`; the old `previous` buffers become the next
        // `current`, whose stale rows the mask hides.
        std::mem::swap(&mut self.prev, &mut self.cur);
        self.cur_rows = 0;
        self.epoch = next_epoch();
    }
}

fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
