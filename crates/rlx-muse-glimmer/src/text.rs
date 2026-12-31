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

//! The language model.
//!
//! Three of four layers see the last 2048 positions with rotary embeddings, the fourth sees all of
//! them and has no positions. Prompts are read in blocks of [`BLOCK`] tokens and answers token by
//! token; both graphs share one copy of the weights. Keys and values are kept outside the graphs:
//! a ring of the last `window` positions for the sliding layers, all positions for the others.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_gguf::GgufFile;
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::RopeStyle;
use rlx_runtime::{CompiledGraph, Device};
use rlx_z_image::Checkpoint;

use crate::config::{TextConfig, from_json, read_json};
use crate::graph::{Builder, scope};
use crate::weights;

/// Tokens of a prompt read at once.
pub const BLOCK: usize = 64;
/// Positions there is room for at first; the room doubles when it is full.
const FIRST_ROOM: usize = 256;
/// Added to the score of a position that is not seen.
const HIDDEN: f32 = -1e30;

const EMBED: &str = "language_model.embed_tokens.weight";

/// Keys and values of one layer, each `[kv_heads, slots, head_dim]`. Position `p` is in slot
/// `p % slots`.
struct Cache {
    slots: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// The graphs for one size of the cache.
struct Graphs {
    room: usize,
    block: CompiledGraph,
    one: CompiledGraph,
}

/// The language model and the positions it has read.
pub struct Text {
    config: TextConfig,
    ck: Checkpoint,
    device: Device,
    scope: String,
    style: RopeStyle,
    graphs: Option<Graphs>,
    caches: Vec<Cache>,
    len: usize,
}

impl Text {
    /// Open a repository or a GGUF file.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let config = if weights::is_gguf(path) {
            let file = GgufFile::header_from_path(path);
            let file = file.with_context(|| format!("reading {}", path.display()))?;
            TextConfig::from_gguf(&file)?
        } else {
            ensure!(
                path.is_dir(),
                "{} is neither a directory nor a GGUF file",
                path.display()
            );
            from_json(&read_json(&path.join("config.json"))?)?.0
        };
        let ck = weights::open(path)?;
        let layers = ck.count("language_model.layers");
        ensure!(
            layers == config.layers.len(),
            "the file has {layers} decoder layers, its configuration {}",
            config.layers.len()
        );
        // The converter to GGUF reorders queries and keys for the interleaved rotary embedding.
        let gguf = ck.has("language_model.layers.0.self_attn.q_norm.weight");
        Ok(Self {
            style: if gguf {
                RopeStyle::GptJ
            } else {
                RopeStyle::NeoX
            },
            config,
            ck,
            device,
            scope: scope(),
            graphs: None,
            caches: Vec::new(),
            len: 0,
        })
    }

    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    /// Positions read so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forget all positions. The weights stay.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// The normed embeddings `[ids, hidden]` of `ids`, read from the file.
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let c = &self.config;
        if let Some(id) = ids.iter().find(|&&id| id as usize >= c.vocab) {
            anyhow::bail!("token {id} is not among the {} of the model", c.vocab);
        }
        let mut x = self.ck.rows(EMBED, c.vocab, c.hidden, ids)?;
        for row in x.chunks_exact_mut(c.hidden) {
            let mean = row.iter().map(|v| v * v).sum::<f32>() / c.hidden as f32;
            let factor = (mean + c.eps).sqrt().recip();
            row.iter_mut().for_each(|v| *v *= factor);
        }
        Ok(x)
    }

    /// Read normed embeddings `[n, hidden]` after what was read before, and return the logits
    /// that follow the last of them. If the model fails half-way, all positions are forgotten.
    pub fn read(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let hidden = self.config.hidden;
        ensure!(
            !x.is_empty() && x.len().is_multiple_of(hidden),
            "{} values are not embeddings of {hidden}",
            x.len()
        );
        ensure!(x.iter().all(|v| v.is_finite()), "embeddings are not finite");
        let end = self.len + x.len() / hidden;
        ensure!(
            end <= self.config.max_positions,
            "{end} tokens, the model takes {}",
            self.config.max_positions
        );
        let start = self.len;
        let result = self.read_blocks(x, end);
        if result.is_err() && self.len != start {
            // The rings have lost what the call wrote over.
            self.len = 0;
        }
        result
    }

    fn read_blocks(&mut self, x: &[f32], end: usize) -> Result<Vec<f32>> {
        self.make_room(end)?;
        let mut logits = Vec::new();
        for x in x.chunks(BLOCK * self.config.hidden) {
            logits = self.step(x)?;
        }
        Ok(logits)
    }

    fn slots(&self, layer: usize, room: usize) -> usize {
        if self.config.layers[layer].sliding {
            room.min(self.config.window)
        } else {
            room
        }
    }

    /// Have graphs and caches for `end` positions.
    fn make_room(&mut self, end: usize) -> Result<()> {
        if self.graphs.as_ref().is_some_and(|g| g.room >= end) {
            return Ok(());
        }
        let mut room = FIRST_ROOM;
        while room < end {
            room *= 2;
        }
        // The old graphs go after the new ones have their weights, which they share.
        let graphs = Graphs {
            room,
            block: self.graph(BLOCK, room)?,
            one: self.graph(1, room)?,
        };
        let c = &self.config;
        let (heads, dim) = (c.kv_heads, c.head_dim);
        let mut caches = Vec::new();
        for layer in 0..c.layers.len() {
            let slots = self.slots(layer, room);
            let mut new = Cache {
                slots,
                keys: vec![0.0; heads * slots * dim],
                values: vec![0.0; heads * slots * dim],
            };
            if let Some(old) = self.caches.get(layer) {
                for p in self.len.saturating_sub(old.slots)..self.len {
                    for h in 0..heads {
                        let from = (h * old.slots + p % old.slots) * dim;
                        let to = (h * slots + p % slots) * dim;
                        new.keys[to..to + dim].copy_from_slice(&old.keys[from..from + dim]);
                        new.values[to..to + dim].copy_from_slice(&old.values[from..from + dim]);
                    }
                }
            }
            caches.push(new);
        }
        self.caches = caches;
        self.graphs = Some(graphs);
        Ok(())
    }

    /// Scores added for `rows` new positions, of which `used` are real, over a cache of `slots`
    /// and the new positions themselves.
    fn mask(&self, slots: usize, sliding: bool, rows: usize, used: usize) -> Vec<f32> {
        let reach = if sliding {
            self.config.window
        } else {
            usize::MAX
        };
        let mut out = vec![HIDDEN; rows * (slots + rows)];
        for (i, row) in out.chunks_exact_mut(slots + rows).enumerate() {
            let at = self.len + i;
            for p in self.len.saturating_sub(slots)..self.len {
                if at - p < reach {
                    row[p % slots] = 0.0;
                }
            }
            // Rows past the end see themselves, so that no row is empty.
            let first = if i < used {
                (i + 1).saturating_sub(reach)
            } else {
                i
            };
            row[slots + first..=slots + i].fill(0.0);
        }
        out
    }

    /// Read up to one block.
    fn step(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        let used = x.len() / c.hidden;
        let rows = if used == 1 { 1 } else { BLOCK };
        let mut padded = x.to_vec();
        padded.resize(rows * c.hidden, 0.0);
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        let half = c.head_dim / 2;
        for p in self.len..self.len + rows {
            for i in 0..half {
                let angle = p as f64 / c.theta.powf(i as f64 / half as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let room = self.graphs.as_ref().context("no graphs")?.room;
        let near = self.mask(room.min(c.window), true, rows, used);
        let far = self.mask(room, false, rows, used);
        let last = [(used - 1) as f32];
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("x", &padded),
            ("cos", &cos),
            ("sin", &sin),
            ("last", &last),
        ];
        if c.layers.iter().any(|l| l.sliding) {
            inputs.push(("near", &near));
        }
        if c.layers.iter().any(|l| !l.sliding) {
            inputs.push(("far", &far));
        }
        let names: Vec<[String; 2]> = (0..c.layers.len())
            .map(|i| [format!("k{i}"), format!("v{i}")])
            .collect();
        for (cache, [k, v]) in self.caches.iter().zip(&names) {
            inputs.push((k, &cache.keys));
            inputs.push((v, &cache.values));
        }
        let graphs = self.graphs.as_mut().context("no graphs")?;
        let graph = if rows == 1 {
            &mut graphs.one
        } else {
            &mut graphs.block
        };
        let mut out = graph.run(&inputs).into_iter();
        let logits = out.next().context("the graph returned nothing")?;
        ensure!(
            logits.len() == c.vocab && logits.iter().all(|v| v.is_finite()),
            "the language model returned {} logits, some of them not finite, expected {}",
            logits.len(),
            c.vocab
        );
        let new: Vec<Vec<f32>> = out.collect();
        let (heads, dim) = (c.kv_heads, c.head_dim);
        ensure!(
            new.len() == 2 * self.caches.len() && new.iter().all(|t| t.len() == heads * rows * dim),
            "the language model returned keys and values of another size"
        );
        for (cache, new) in self.caches.iter_mut().zip(new.chunks_exact(2)) {
            for h in 0..heads {
                for i in 0..used {
                    let from = (h * rows + i) * dim;
                    let to = (h * cache.slots + (self.len + i) % cache.slots) * dim;
                    cache.keys[to..to + dim].copy_from_slice(&new[0][from..from + dim]);
                    cache.values[to..to + dim].copy_from_slice(&new[1][from..from + dim]);
                }
            }
        }
        self.len += used;
        Ok(logits)
    }

    /// The graph that reads `rows` positions with `room` for earlier ones.
    fn graph(&self, rows: usize, room: usize) -> Result<CompiledGraph> {
        let c = &self.config;
        let (d, dim, kv) = (c.hidden, c.head_dim, c.kv_heads);
        // Queries that share a key head are rows of one attention head.
        let share = c.heads / kv;
        let mut b = Builder::new("muse-glimmer-text", &self.ck);
        let mut x = b.input("x", &[1, rows, d]);
        let cos = b.input("cos", &[rows, dim / 2]);
        let sin = b.input("sin", &[rows, dim / 2]);
        let last = b.input("last", &[1]);
        let mask = |b: &mut Builder, sliding: bool| -> Option<NodeId> {
            let mut layers = (0..c.layers.len()).filter(|&i| c.layers[i].sliding == sliding);
            let seen = self.slots(layers.next()?, room) + rows;
            let m = b.input(if sliding { "near" } else { "far" }, &[rows, seen]);
            let m = b.reshape(m, &[1, rows, 1, seen]);
            let m = b.expand(m, &[kv, rows, share, seen]);
            Some(b.reshape(m, &[kv, 1, rows * share, seen]))
        };
        let near = mask(&mut b, true);
        let far = mask(&mut b, false);
        let mut outputs = Vec::new();
        for (i, layer) in c.layers.iter().enumerate() {
            let name = |part: &str| format!("language_model.layers.{i}.{part}");
            let slots = self.slots(i, room);
            let y = self.norm(&mut b, x, &name("input_layernorm"), c.eps)?;
            let q = b.linear(y, &name("self_attn.q_proj"), c.heads * dim, false)?;
            let k = b.linear(y, &name("self_attn.k_proj"), kv * dim, false)?;
            let v = b.linear(y, &name("self_attn.v_proj"), kv * dim, false)?;
            let gate = b.linear(y, &name("self_attn.gate_proj"), c.heads * dim, false)?;
            let [q, k] = [(q, "q", c.heads, c.query_scale), (k, "k", kv, 1.0)].map(
                |(x, kind, heads, scale)| -> Result<NodeId> {
                    let file = name(&format!("self_attn.{kind}_norm.weight"));
                    let scale = if self.ck.has(&file) {
                        self.ck.floats(&file, &[dim])?
                    } else {
                        vec![scale]
                    };
                    let x = b.reshape(x, &[rows * heads, dim]);
                    let x = b.rms_norm(x, scale, c.eps);
                    let x = b.reshape(x, &[1, rows, heads * dim]);
                    Ok(if layer.rotary {
                        b.g.rope_styled(x, cos, sin, dim, self.style)
                    } else {
                        x
                    })
                },
            );
            let q = b.reshape(q?, &[rows, kv, share * dim]);
            let q = b.g.transpose_(q, vec![1, 0, 2]);
            let q = b.reshape(q, &[kv, rows * share, dim]);
            let [k, v] = [(k?, "k"), (v, "v")].map(|(x, kind)| {
                let x = b.reshape(x, &[rows, kv, dim]);
                let x = b.g.transpose_(x, vec![1, 0, 2]);
                let new = b.own(x);
                outputs.push(new);
                let old = b.input(&format!("{kind}{i}"), &[kv, slots, dim]);
                b.g.concat_(vec![old, new], 1)
            });
            let mask = if layer.sliding { near } else { far };
            let y = b.attention([q, k, v], 1, dim, mask);
            let y = b.reshape(y, &[kv, rows, share * dim]);
            let y = b.g.transpose_(y, vec![1, 0, 2]);
            let y = b.reshape(y, &[1, rows, c.heads * dim]);
            let gate = b.g.sigmoid(gate);
            let y = b.g.mul(y, gate);
            let y = b.linear(y, &name("self_attn.o_proj"), d, false)?;
            let y = self.norm(&mut b, y, &name("post_attention_layernorm"), c.post_eps)?;
            x = b.g.add(x, y);
            let y = self.norm(&mut b, x, &name("pre_feedforward_layernorm"), c.eps)?;
            let gate = b.linear(y, &name("mlp.gate_proj"), c.ffn, false)?;
            let gate = b.g.silu(gate);
            let up = b.linear(y, &name("mlp.up_proj"), c.ffn, false)?;
            let y = b.g.mul(gate, up);
            let y = b.linear(y, &name("mlp.down_proj"), d, false)?;
            let y = self.norm(&mut b, y, &name("post_feedforward_layernorm"), c.post_eps)?;
            x = b.g.add(x, y);
        }
        let x = b.reshape(x, &[rows, d]);
        let x = b.g.gather_(x, last, 0);
        let scale = self.ck.floats("language_model.norm.weight", &[d])?;
        let x = b.rms_norm(x, scale, c.eps);
        let x = b.linear(x, "lm_head", c.vocab, false)?;
        let scale = b.scalar(c.logit_scale / c.logit_cap);
        let x = b.g.mul(x, scale);
        let x = b.g.tanh(x);
        let cap = b.scalar(c.logit_cap);
        let logits = b.g.mul(x, cap);
        outputs.insert(0, logits);
        b.compile(self.device, &self.scope, outputs)
    }

    /// An RMSNorm of the decoder. Safetensors files hold its factors less one.
    fn norm(&self, b: &mut Builder, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let mut scale = self
            .ck
            .floats(&format!("{name}.weight"), &[self.config.hidden])?;
        if self.style == RopeStyle::NeoX {
            scale.iter_mut().for_each(|v| *v += 1.0);
        }
        Ok(b.rms_norm(x, scale, eps))
    }

    /// The tensors of the file the model did not use, each with the reason. To be asked after
    /// [`Self::read`]. A tensor without a known reason is an error.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| {
            let vision = ["vision_tower.", "vision_adapter.", "vision_projection."];
            let vision = vision.iter().any(|p| name.starts_with(p));
            vision.then_some("of the encoder")
        })
    }
}
