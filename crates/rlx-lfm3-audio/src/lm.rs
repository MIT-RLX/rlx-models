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

//! An LFM3 text model on its own: the trunk of [`crate::trunk`] fed token ids,
//! with logits from `lm_head` (or the tied embedding), read from an HF
//! directory ([`crate::hf`]).
//!
//! The step graphs are the ones [`crate::Lfm3Audio`] runs its LM through —
//! one position at a time, or `CHUNK` positions for prompts — with K/V caches
//! and convolution windows carried between calls. An [`LmExtension`] adds
//! work after chosen layers (a module writing into the residual stream, such
//! as an n-gram memory), with host inputs derived from the token ids and
//! state of its own carried alongside the caches.

use anyhow::{Result, anyhow, bail};
use rlx_core::weight_loader::WeightLoader;
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_runtime::{CompiledGraph, Device};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::graph::{self, Gb};
use crate::hf::{HfLfm3Config, HfLfm3Loader};
use crate::trunk::{self, StateOut, StepState};

/// Prompt rows per chunked step.
pub const CHUNK: usize = 16;
/// Cache capacity is grown in multiples of this.
const KV_ROUND: usize = 256;
const MASKED: f32 = -1e9;

/// A module run after some layers of the LM, writing into the residual.
pub trait LmExtension {
    /// Graph work after layer `layer` of a step graph over `rows` positions:
    /// return the residual the next layer reads (`x` itself for layers it
    /// leaves alone). Carried state goes onto `state`.
    fn after_layer(
        &self,
        gb: &mut Gb,
        layer: usize,
        x: NodeId,
        rows: usize,
        state: &mut StateOut,
    ) -> Result<NodeId>;

    /// Host inputs for the step that feeds `ids`, advancing any host state.
    fn step_inputs(&mut self, ids: &[u32]) -> Result<Vec<(String, Vec<f32>)>>;

    /// Forget everything carried between steps.
    fn reset(&mut self);
}

struct Step {
    compiled: CompiledGraph,
    state: StepState,
}

/// An LFM3 text model.
pub struct Lfm3Lm {
    dir: PathBuf,
    pub cfg: HfLfm3Config,
    device: Device,
    storage: crate::WeightStorage,
    /// `[vocab, hidden]`, gathered on the host.
    embed: Vec<f32>,
    ext: Option<Box<dyn LmExtension>>,
    max_kv: usize,
    one: Option<Step>,
    chunk: Option<Step>,
    pos: usize,
    caches: HashMap<String, Vec<f32>>,
}

impl Lfm3Lm {
    /// An HF directory (`config.json` + safetensors).
    pub fn open_hf(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let cfg = HfLfm3Config::from_dir(&dir)?;
        let (embed, shape) = HfLfm3Loader::open(&dir)?.take("token_embd.weight")?;
        if shape != [cfg.vocab_size, cfg.spec.hidden] {
            bail!(
                "lfm3: embed_tokens is {shape:?}, expected [{}, {}]",
                cfg.vocab_size,
                cfg.spec.hidden
            );
        }
        Ok(Self {
            dir,
            cfg,
            device,
            storage: graph::default_storage(),
            embed,
            ext: None,
            max_kv: 0,
            one: None,
            chunk: None,
            pos: 0,
            caches: HashMap::new(),
        })
    }

    /// Run `ext` after its layers from now on (drops compiled graphs).
    pub fn with_extension(mut self, ext: Box<dyn LmExtension>) -> Self {
        self.ext = Some(ext);
        self.one = None;
        self.chunk = None;
        self.max_kv = 0;
        self
    }

    pub fn set_weight_storage(&mut self, storage: crate::WeightStorage) {
        self.storage = storage;
        self.one = None;
        self.chunk = None;
        self.max_kv = 0;
    }

    /// Positions fed since the last [`Self::reset`].
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Start a new sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        for v in self.caches.values_mut() {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
        if let Some(e) = self.ext.as_mut() {
            e.reset();
        }
    }

    fn build(&self, rows: usize, max_kv: usize) -> Result<Step> {
        let mut loader = HfLfm3Loader::open(&self.dir)?;
        let w: &mut dyn WeightLoader = &mut loader;
        let mut gb =
            Gb::new("lfm3_lm_step", w, self.storage).dense_only(graph::dense_only(self.device));
        let spec = &self.cfg.spec;
        let x = gb.input("x", &[rows, spec.hidden]);
        let (h, caches, state) = match self.ext.as_deref() {
            Some(ext) => {
                let mut after = |gb: &mut Gb, i: usize, x: NodeId, st: &mut StateOut| {
                    ext.after_layer(gb, i, x, rows, st)
                };
                trunk::step_with(&mut gb, spec, x, rows, max_kv, Some(&mut after))?
            }
            None => trunk::step(&mut gb, spec, x, rows, max_kv)?,
        };
        let last = if rows == 1 {
            h
        } else {
            gb.g.narrow_(h, 0, rows - 1, 1)
        };
        let head = if self.cfg.tied {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let logits = gb.linear(last, head, 1)?;
        let mut outs = vec![logits];
        outs.extend(caches);
        gb.g.set_outputs(outs);
        let compiled = graph::compile(gb, self.device, &self.dir)?;
        Ok(Step { compiled, state })
    }

    /// Room for `need` positions, rebuilding the graphs if there is less.
    fn ensure(&mut self, need: usize) -> Result<()> {
        if self.one.is_some() && need <= self.max_kv {
            return Ok(());
        }
        if self.pos > 0 && self.one.is_some() {
            bail!("lfm3: cache full at {} positions; reset first", self.max_kv);
        }
        let max_kv = need.max(1).div_ceil(KV_ROUND) * KV_ROUND;
        let one = self.build(1, max_kv)?;
        let chunk = self.build(CHUNK, max_kv)?;
        self.caches = one
            .state
            .names
            .iter()
            .zip(&one.state.sizes)
            .map(|(n, &s)| (n.clone(), vec![0f32; s]))
            .collect();
        self.one = Some(one);
        self.chunk = Some(chunk);
        self.max_kv = max_kv;
        Ok(())
    }

    /// Reserve room for `capacity` positions (before the first feed).
    pub fn reserve(&mut self, capacity: usize) -> Result<()> {
        self.ensure(capacity)
    }

    /// Feed `ids` at the current position; logits of the last one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            bail!("lfm3: nothing to feed");
        }
        self.ensure(self.pos + ids.len())?;
        let mut out = None;
        let mut i = 0;
        while i < ids.len() {
            let rows = if ids.len() - i >= CHUNK { CHUNK } else { 1 };
            out = Some(self.run(&ids[i..i + rows])?);
            i += rows;
        }
        Ok(out.expect("ids is not empty"))
    }

    fn run(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let rows = ids.len();
        let (pos, max_kv) = (self.pos, self.max_kv);
        if pos + rows > max_kv {
            bail!("lfm3: cache full: {pos} + {rows} > {max_kv}");
        }
        let spec = &self.cfg.spec;
        let h = spec.hidden;
        let mut x = Vec::with_capacity(rows * h);
        for &id in ids {
            let r = id as usize;
            x.extend_from_slice(
                self.embed
                    .get(r * h..(r + 1) * h)
                    .ok_or_else(|| anyhow!("lfm3: token {id} past the vocabulary"))?,
            );
        }
        let mut feeds: Vec<(String, Vec<f32>)> = Vec::new();
        for (r, rope) in spec.ropes.iter().enumerate() {
            let (cos, sin) = trunk::rope_tables(*rope, spec.head_dim, pos..pos + rows);
            feeds.push((format!("rope{r}_cos"), cos));
            feeds.push((format!("rope{r}_sin"), sin));
        }
        let mut write = vec![0f32; max_kv * rows];
        let mut keep = vec![1f32; max_kv];
        for j in 0..rows {
            write[(pos + j) * rows + j] = 1.0;
            keep[pos + j] = 0.0;
        }
        feeds.push(("kv_write".into(), write));
        feeds.push(("kv_keep".into(), keep));
        for w in spec.windows() {
            let visible = |q: usize, k: usize| k <= q && w.is_none_or(|w| k + w > q);
            let mask = if rows == 1 {
                (0..max_kv).map(|k| visible(pos, k) as u8 as f32).collect()
            } else {
                let mut m = vec![MASKED; rows * max_kv];
                for j in 0..rows {
                    for k in 0..max_kv {
                        if visible(pos + j, k) {
                            m[j * max_kv + k] = 0.0;
                        }
                    }
                }
                m
            };
            feeds.push((trunk::mask_name(w), mask));
        }
        if let Some(e) = self.ext.as_mut() {
            feeds.extend(e.step_inputs(ids)?);
        }
        let step = if rows == 1 {
            self.one.as_mut()
        } else {
            self.chunk.as_mut()
        }
        .ok_or_else(|| anyhow!("lfm3: graphs not built"))?;
        let mut inputs: Vec<(&str, &[f32])> = vec![("x", x.as_slice())];
        inputs.extend(feeds.iter().map(|(n, v)| (n.as_str(), v.as_slice())));
        for name in &step.state.names {
            inputs.push((name.as_str(), self.caches[name].as_slice()));
        }
        let mut outs = step.compiled.run(&inputs).into_iter();
        let logits = outs.next().ok_or_else(|| anyhow!("lfm3: no logits"))?;
        for (name, v) in step.state.names.iter().zip(outs) {
            self.caches.insert(name.clone(), v);
        }
        self.pos += rows;
        Ok(logits)
    }

    /// Greedy continuation of `prompt` (from a fresh sequence), stopping at
    /// an end-of-sequence id or after `max_new` tokens.
    pub fn generate_greedy(&mut self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        self.reset();
        self.ensure(prompt.len() + max_new)?;
        let mut logits = self.feed(prompt)?;
        let mut out = Vec::new();
        for _ in 0..max_new {
            let next = argmax(&logits);
            out.push(next);
            if self.cfg.eos.contains(&next) {
                break;
            }
            logits = self.feed(&[next])?;
        }
        Ok(out)
    }
}

/// The index of the largest logit (the first on ties).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
