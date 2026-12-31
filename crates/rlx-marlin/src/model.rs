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

//! Running a Dory 2.0 checkpoint: chunked prefill and one-row steps over
//! carried state, fed token ids or embeddings.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use rlx_core::safetensors_checkpoint::{SafetensorsCheckpoint, SafetensorsMmapLoader, raw_to_f32};
use rlx_core::weight_storage::{WeightStorage, encode_f32};
use rlx_gguf::GgmlType;
use rlx_ir::DType;
use rlx_lfm3_audio::graph::{self as gb, Gb};
use rlx_runtime::{CompiledGraph, Device};
use safetensors::Dtype;
use safetensors::tensor::TensorView;

use crate::config::{Dory2Config, ids};
use crate::graph::{self, GraphKey};
use crate::ops;
use crate::precision::{Precision, packed_name, stored_block};

/// Prompt rows per prefill chunk.
pub const CHUNK: usize = 64;
/// Smallest K/V capacity; it doubles from here.
const MIN_CAPACITY: usize = 256;
const MASKED: f32 = -1e30;
const EMBED: &str = "model.embed_tokens.weight";

/// A Dory 2.0 model with its decoding state.
pub struct Dory2 {
    cfg: Dory2Config,
    dir: PathBuf,
    device: Device,
    storage: WeightStorage,
    precision: Precision,
    /// Kept mapped for the embedding rows.
    ckpt: SafetensorsCheckpoint,
    embed_rms: Option<f32>,
    graphs: HashMap<GraphKey, CompiledGraph>,
    loops: usize,
    capacity: usize,
    len: usize,
    /// Carried tensors on the host, current unless `home` is set.
    state: HashMap<String, Vec<f32>>,
    /// The executable whose device handles hold the state.
    home: Option<GraphKey>,
    /// Keep the state on the device between steps.
    resident: bool,
}

impl Dory2 {
    /// Open a checkpoint directory (`config.json` + safetensors), or the one
    /// around a given weights file, running the config's loop count. BF16
    /// weights stay BF16 (`RLX_WEIGHT_STORAGE` overrides).
    pub fn open(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::open_with(dir, device, Precision::Stored)
    }

    /// [`Self::open`] with the large matrices held as `precision`. Matrices
    /// that [`Self::save`] packed keep their blocks under every setting.
    pub fn open_with(dir: impl AsRef<Path>, device: Device, precision: Precision) -> Result<Self> {
        let given = dir.as_ref();
        let dir = match given.parent() {
            Some(parent) if given.is_file() => parent,
            _ => given,
        };
        let read = |name: &str| -> Result<serde_json::Value> {
            let p = dir.join(name);
            let s = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
            serde_json::from_str(&s).with_context(|| format!("parse {}", p.display()))
        };
        let mut cfg = Dory2Config::from_json(&read("config.json")?)?;
        if dir.join("generation_config.json").exists() {
            for id in ids(&read("generation_config.json")?["eos_token_id"]) {
                if !cfg.eos.contains(&id) {
                    cfg.eos.push(id);
                }
            }
        }
        let ckpt = SafetensorsCheckpoint::open(dir)?;
        let want = [cfg.vocab, cfg.hidden];
        match ckpt.shape_of(EMBED) {
            Some(s) if s == want => {}
            s => bail!("dory2: {EMBED} is {s:?}, expected {want:?}"),
        }
        Ok(Self {
            loops: cfg.loops,
            cfg,
            dir: dir.to_path_buf(),
            device,
            storage: WeightStorage::from_env().unwrap_or(WeightStorage::Auto),
            precision,
            ckpt,
            embed_rms: None,
            graphs: HashMap::new(),
            capacity: MIN_CAPACITY,
            len: 0,
            state: HashMap::new(),
            home: None,
            resident: rlx_core::gpu_kv::device_supports_resident_kv_row_feed(device),
        })
    }

    pub fn config(&self) -> &Dory2Config {
        &self.cfg
    }

    /// Recurrent loops per forward.
    pub fn loops(&self) -> usize {
        self.loops
    }

    /// Run `loops` recurrent loops from now on. Starts a new sequence: the
    /// state is per loop.
    pub fn set_loops(&mut self, loops: usize) -> Result<()> {
        if loops == 0 {
            bail!("dory2: loops must be >= 1");
        }
        self.loops = loops;
        self.reset();
        Ok(())
    }

    /// Keep carried state on the host between steps instead of in device
    /// handles (slower; for checks).
    pub fn set_resident(&mut self, resident: bool) -> Result<()> {
        self.pull_state()?;
        if !resident {
            // An executable reads a bound handle over a fed input (MLX).
            self.graphs.clear();
        }
        self.resident = resident;
        Ok(())
    }

    /// Positions fed since the last [`Self::reset`].
    pub fn position(&self) -> usize {
        self.len
    }

    /// Start a new sequence.
    pub fn reset(&mut self) {
        self.len = 0;
        self.home = None;
        self.state.clear();
    }

    /// Make room for `positions` up front, so that no graph is rebuilt while
    /// the sequence grows to them.
    pub fn reserve(&mut self, positions: usize) -> Result<()> {
        if positions <= self.capacity {
            return Ok(());
        }
        self.pull_state()?;
        let old = self.capacity;
        self.capacity = positions.next_power_of_two();
        for (name, v) in self.state.iter_mut() {
            if is_kv(name) {
                // `[K/V heads, capacity, head dim]`
                let hd = self.cfg.head_dim;
                let mut grown = vec![0f32; v.len() / old * self.capacity];
                for (to, from) in grown
                    .chunks_exact_mut(self.capacity * hd)
                    .zip(v.chunks_exact(old * hd))
                {
                    to[..from.len()].copy_from_slice(from);
                }
                *v = grown;
            }
        }
        // Graphs of the old capacity would only hold memory.
        self.graphs.clear();
        Ok(())
    }

    /// The input embedding of `id`.
    pub fn embedding(&self, id: u32) -> Result<Vec<f32>> {
        let mut rows = self
            .ckpt
            .load_tensor_rows_f32(EMBED, &[id], self.cfg.hidden)?;
        Ok(rows.pop().expect("one row per id"))
    }

    /// Input embeddings of `ids`, one row each.
    pub fn embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self
            .ckpt
            .load_tensor_rows_f32(EMBED, ids, self.cfg.hidden)?
            .concat())
    }

    /// Mean RMS of the embedding rows (read once).
    pub fn embedding_rms(&mut self) -> Result<f32> {
        if let Some(r) = self.embed_rms {
            return Ok(r);
        }
        let ids: Vec<u32> = (0..self.cfg.vocab as u32).collect();
        let mut sum = 0f64;
        for chunk in ids.chunks(4096) {
            for row in self
                .ckpt
                .load_tensor_rows_f32(EMBED, chunk, self.cfg.hidden)?
            {
                sum += ops::row_rms(&row);
            }
        }
        let r = (sum / self.cfg.vocab as f64) as f32;
        self.embed_rms = Some(r);
        Ok(r)
    }

    /// Append `ids`; logits after the last one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let x = self.embeddings(ids)?;
        self.feed_embeddings(&x)
    }

    /// Append embedding rows (`n × hidden`); logits after the last one.
    pub fn feed_embeddings(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        self.advance(x, false)
    }

    /// Append `ids`; the logits after each of them, one row per id.
    pub fn feed_all_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let x = self.embeddings(ids)?;
        self.advance(&x, true)
    }

    fn advance(&mut self, x: &[f32], all: bool) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        if x.is_empty() || !x.len().is_multiple_of(h) {
            bail!("dory2: {} values are not rows of {h}", x.len());
        }
        let n = x.len() / h;
        self.reserve(self.len + n)?;
        let mut out = Vec::new();
        let mut at = 0;
        while at < n {
            let live = (n - at).min(CHUNK);
            let logits = self.step(&x[at * h..(at + live) * h], live, all)?;
            if all {
                out.extend_from_slice(&logits[..live * self.cfg.vocab]);
            } else {
                out = logits;
            }
            at += live;
        }
        Ok(out)
    }

    /// One graph run over `live` rows.
    fn step(&mut self, x: &[f32], live: usize, all: bool) -> Result<Vec<f32>> {
        let rows = if live == 1 { 1 } else { CHUNK };
        let key = GraphKey {
            rows,
            loops: self.loops,
            capacity: self.capacity,
            // A one-row graph already gives every row.
            all_logits: all && rows > 1,
        };
        self.compile(key)?;
        let names = graph::state_list(&self.cfg, key.loops, key.capacity);
        self.settle(key, &names)?;

        let (cap, pos, taps) = (key.capacity, self.len, self.cfg.conv_kernel - 1);
        let mut padded = x.to_vec();
        padded.resize(rows * self.cfg.hidden, 0.0);
        // Columns: the cache, then this step's own rows.
        let mut bias = vec![MASKED; rows * (cap + rows)];
        for (r, bias) in bias.chunks_exact_mut(cap + rows).enumerate() {
            bias[..pos].fill(0.0);
            bias[cap..][..(r + 1).min(live)].fill(0.0);
        }
        let mut feeds: Vec<(&str, &[f32])> = vec![("x", &padded), ("key_bias", &bias)];
        let valid: Vec<f32> = (0..rows).map(|r| (r < live) as u8 as f32).collect();
        let mut conv_pick = vec![0f32; taps * (taps + rows)];
        for t in 0..taps {
            conv_pick[t * (taps + rows) + live + t] = 1.0;
        }
        let mut row_pick = vec![0f32; rows];
        row_pick[live - 1] = 1.0;
        if rows > 1 {
            feeds.push(("valid", &valid));
            feeds.push(("conv_pick", &conv_pick));
            if !key.all_logits {
                feeds.push(("row_pick", &row_pick));
            }
        }
        let logits = if self.home == Some(key) {
            let g = self.graphs.get_mut(&key).expect("compiled above");
            let logits = g.run_read_outputs(&feeds, Some(&[0])).into_iter().next();
            // Move the new K/V rows into the caches. A chunk at a multiple of
            // its size goes as one piece per head: its padding lands past the
            // end, where nothing reads before it is overwritten.
            let piece = if pos.is_multiple_of(rows) { rows } else { 1 };
            for h in 0..self.cfg.kv_heads {
                for r in (0..live).step_by(piece) {
                    let (from, to) = ((h * rows + r) / piece, (h * cap + pos + r) / piece);
                    if !g.feed_kv_row(from, to, piece * self.cfg.head_dim) {
                        bail!("dory2: the device refused to write K/V rows");
                    }
                }
            }
            logits
        } else {
            let carried: Vec<Vec<f32>> = names
                .iter()
                .map(|(name, _)| self.graph_state(key, name))
                .collect();
            for ((name, _), v) in names.iter().zip(&carried) {
                feeds.push((name, v));
            }
            let g = self.graphs.get_mut(&key).expect("compiled above");
            let mut outs = g.run(&feeds).into_iter();
            let logits = outs.next();
            for ((name, _), mut v) in names.into_iter().zip(outs) {
                if is_kv(&name) {
                    let hd = self.cfg.head_dim;
                    let cache = self.state.get_mut(&name).expect("settled above");
                    for (to, new) in cache
                        .chunks_exact_mut(cap * hd)
                        .zip(v.chunks_exact(rows * hd))
                    {
                        to[pos * hd..][..live * hd].copy_from_slice(&new[..live * hd]);
                    }
                    continue;
                }
                if name.starts_with("gdp.") {
                    v = graph::gdp_from_graph(&self.cfg, key.rows, &v);
                }
                self.state.insert(name, v);
            }
            logits
        };
        self.len += live;
        logits.context("dory2: the step returned no logits")
    }

    /// Bring the state to where the graph `key` reads it.
    fn settle(&mut self, key: GraphKey, names: &graph::StateList) -> Result<()> {
        if self.home == Some(key) {
            return Ok(());
        }
        self.pull_state()?;
        for (name, size) in names {
            self.state
                .entry(name.clone())
                .or_insert_with(|| vec![0.0; *size]);
        }
        if !self.resident {
            return Ok(());
        }
        let mut bound = true;
        for (i, (name, _)) in names.iter().enumerate() {
            let v = self.graph_state(key, name);
            let g = self.graphs.get_mut(&key).expect("compiled by the caller");
            let fed = g.bind_gpu_handle(name, &v)
                && if is_kv(name) {
                    g.register_kv_row_feed(name, i + 1)
                } else {
                    g.set_gpu_handle_feed(name, i + 1)
                };
            if !fed {
                bound = false;
                break;
            }
        }
        if bound {
            self.home = Some(key);
        } else {
            // No handles on this backend: the host carries the state, through
            // an executable without the handles that were taken before the
            // refusal.
            self.resident = false;
            self.graphs.remove(&key);
            self.compile(key)?;
        }
        Ok(())
    }

    /// Values of a carried tensor in the graph `key`, `kept` of them on the host.
    fn graph_size(&self, key: GraphKey, name: &str, kept: usize) -> usize {
        if key.rows > 1 && name.starts_with("gdp.") {
            kept / self.cfg.gdp_value_dim * self.cfg.gdp_key_dim
        } else {
            kept
        }
    }

    /// A carried tensor in the layout of the graph `key`.
    fn graph_state(&self, key: GraphKey, name: &str) -> Vec<f32> {
        let v = &self.state[name];
        if name.starts_with("gdp.") {
            graph::gdp_to_graph(&self.cfg, key.rows, v)
        } else {
            v.clone()
        }
    }

    /// Copy the state back from the device handles, if it lives there.
    fn pull_state(&mut self) -> Result<()> {
        let Some(key) = self.home.take() else {
            return Ok(());
        };
        let g = &self.graphs[&key];
        for (name, kept) in graph::state_list(&self.cfg, key.loops, key.capacity) {
            let size = self.graph_size(key, &name, kept);
            let mut v = g
                .read_gpu_handle(&name)
                .with_context(|| format!("dory2: cannot read {name} back from the device"))?;
            if v.len() < size {
                bail!("dory2: {name} has {} values, expected {size}", v.len());
            }
            v.truncate(size);
            if name.starts_with("gdp.") {
                v = graph::gdp_from_graph(&self.cfg, key.rows, &v);
            }
            self.state.insert(name, v);
        }
        Ok(())
    }

    /// The checkpoint matrix `m.name`, transposed, as bytes of `m.dtype`.
    fn transposed(&self, m: &graph::Matrix) -> Result<Vec<u8>> {
        let (raw, stored, shape) = self.ckpt.tensor_raw(&m.name)?;
        let &[rows, cols] = shape.as_slice() else {
            bail!("dory2: {} has shape {shape:?}", m.name);
        };
        let same = matches!(
            (stored, m.dtype),
            (Dtype::BF16, DType::BF16) | (Dtype::F16, DType::F16) | (Dtype::F32, DType::F32)
        );
        let raw = if same {
            raw
        } else {
            encode_f32(&raw_to_f32(&m.name, stored, &raw)?, m.dtype)
        };
        Ok(match m.dtype {
            DType::F32 => transpose::<4>(&raw, rows, cols),
            _ => transpose::<2>(&raw, rows, cols),
        })
    }

    /// The block type the matrix `name` is held as, if any.
    fn block(&self, name: &str, cols: usize) -> Option<GgmlType> {
        stored_block(name, |n| self.ckpt.contains(n)).or_else(|| self.precision.block(name, cols))
    }

    /// The rows of the checkpoint matrix `name` as blocks of `kind`.
    fn packed(&self, name: &str, kind: GgmlType) -> Result<Vec<u8>> {
        let stored = packed_name(name, kind);
        if self.ckpt.contains(&stored) {
            return Ok(self.ckpt.tensor_raw(&stored)?.0);
        }
        let (raw, dtype, shape) = self.ckpt.tensor_raw(name)?;
        let &[rows, cols] = shape.as_slice() else {
            bail!("dory2: {name} has shape {shape:?}");
        };
        let encoded: Vec<Vec<u8>> = raw
            .par_chunks(raw.len() / rows)
            .map(|row| {
                let row = raw_to_f32(name, dtype, row)?;
                debug_assert_eq!(row.len(), cols);
                rlx_gguf::quantize(&row, kind)
            })
            .collect::<Result<_>>()?;
        Ok(encoded.concat())
    }

    /// Write the checkpoint to the new directory `out` with its matrices held
    /// as this model holds them, so that opening it packs nothing again.
    /// Returns the size of the weights file.
    pub fn save(&self, out: &Path) -> Result<u64> {
        std::fs::create_dir_all(out)?;
        let file = out.join("model.safetensors");
        if file.exists() {
            bail!("{} exists already", file.display());
        }
        let mut names: Vec<String> = self.ckpt.keys().map(str::to_string).collect();
        names.sort();
        let mut tensors = Vec::with_capacity(names.len());
        for name in names {
            let shape = self.ckpt.shape_of(&name).unwrap_or_default();
            let block = match shape.as_slice() {
                &[_, cols] if name != EMBED && !is_host(&name) => self.block(&name, cols),
                _ => None,
            };
            tensors.push(match block {
                Some(kind) => {
                    let bytes = self.packed(&name, kind)?;
                    let n = bytes.len();
                    (packed_name(&name, kind), bytes, Dtype::U8, vec![n])
                }
                None => {
                    let (bytes, dtype, shape) = self.ckpt.tensor_raw(&name)?;
                    (name, bytes, dtype, shape)
                }
            });
        }
        let views = tensors
            .iter()
            .map(|(name, bytes, dtype, shape)| {
                Ok((
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        // Under another name until it is whole.
        let part = out.join("model.safetensors.part");
        safetensors::serialize_to_file(views, None, &part)?;
        for entry in std::fs::read_dir(&self.dir)? {
            let from = entry?.path();
            let side = from
                .extension()
                .is_some_and(|e| e == "json" || e == "jinja")
                && !from.to_string_lossy().ends_with(".index.json");
            if side && let Some(name) = from.file_name() {
                std::fs::copy(&from, out.join(name))?;
            }
        }
        std::fs::rename(&part, &file)?;
        Ok(std::fs::metadata(&file)?.len())
    }

    fn compile(&mut self, key: GraphKey) -> Result<()> {
        if self.graphs.contains_key(&key) {
            return Ok(());
        }
        let mut w = SafetensorsMmapLoader::open(&self.dir)?;
        let mut b = Gb::new("dory2", &mut w, self.storage).dense_only(gb::dense_only(self.device));
        let packing = |name: &str, cols: usize| self.block(name, cols);
        let matrices = graph::build(&mut b, &self.cfg, self.storage, &packing, key)?;
        let mut compiled = gb::compile(b, self.device, &self.dir)?;
        for m in matrices {
            // Another graph of this checkpoint may have uploaded it already.
            if !compiled.param_already_set(&m.param) {
                let bytes = match m.block {
                    Some(kind) => self.packed(&m.name, kind)?,
                    None => self.transposed(&m)?,
                };
                compiled.set_param_typed(&m.param, &bytes, m.dtype);
            }
        }
        self.graphs.insert(key, compiled);
        Ok(())
    }
}

/// Whether the matrix `name` is read on the host only: the heads that turn the
/// loop conditioning into per-loop constants.
fn is_host(name: &str) -> bool {
    name.starts_with("model.loop_conditioner.")
        || name.starts_with("model.loop_seam.")
        || name.contains(".loop_conditioning.")
}

/// Whether the carried tensor `name` is a K/V cache.
fn is_kv(name: &str) -> bool {
    name.starts_with("k.") || name.starts_with("v.")
}

/// Whether `dir` holds a Dory 2.0 checkpoint.
pub fn is_dory2_dir(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .is_some_and(|v| v["model_type"] == "dory2")
}

/// Row-major `[rows, cols]` elements of `N` bytes, transposed.
fn transpose<const N: usize>(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    const BLOCK: usize = 32;
    let (src, _) = src.as_chunks::<N>();
    let mut out = vec![0u8; rows * cols * N];
    out.par_chunks_mut(rows * N * BLOCK)
        .enumerate()
        .for_each(|(b, out)| {
            let (out, _) = out.as_chunks_mut::<N>();
            let first = b * BLOCK;
            let n = out.len() / rows;
            for r0 in (0..rows).step_by(BLOCK) {
                for r in r0..(r0 + BLOCK).min(rows) {
                    let row = &src[r * cols + first..][..n];
                    for (c, x) in row.iter().enumerate() {
                        out[c * rows + r] = *x;
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_handles_partial_blocks() {
        let (rows, cols) = (37usize, 70usize);
        let v: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
        let t = transpose::<4>(&encode_f32(&v, DType::F32), rows, cols);
        let (t, _) = t.as_chunks::<4>();
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(f32::from_le_bytes(t[c * rows + r]), v[r * cols + c]);
            }
        }
    }
}
