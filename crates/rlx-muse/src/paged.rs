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

//! Muse Spark with its experts read from disk.
//!
//! The routed banks are almost the whole checkpoint (816B parameters, 42B of
//! them active per token), so only the rest stays in memory. Each layer runs
//! as three graphs:
//!
//! ```text
//! A  attention, router           x, cache → x', z, expert ids, weights
//!    host: read the fired experts into the slot banks of E
//! E  experts over the slots      z, slot ids, weights → latent sum
//! C  latent up, residual gate    x', sum → x
//! ```
//!
//! The ids come out of graph A, so the routing is the resident model's own.
//! `E` does not depend on the layer: one executable per run length serves all
//! layers whose banks share quantized types. A chunk that fires more distinct
//! experts than `E` has slots runs `E` several times and adds the sums.

use crate::builder::{Packing, Profile, compile};
use crate::config::MuseConfig;
use crate::graph::{
    EXPERT_GAIN, EXPERT_IDX, EXPERT_W, LATENT_SUM, Logits, SLOT_BANKS, Sizes, SlotBank, X,
    build_experts, build_head, build_layer_tail, build_routed_layer,
};
use crate::session::{MuseOptions, Positions, RunTables, Stage};
use crate::source::MuseSource;
use anyhow::{Result, anyhow, bail};
use rlx_distributed::{BankIx, ExpertPager, GGUF_MOE_BANKS, register_gguf_expert_banks};
use rlx_gguf::GgmlType;
use rlx_ir::DType;
use rlx_runtime::{CompiledGraph, Device};
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const BANKS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

/// Where the time of the paged runs went.
#[derive(Debug, Clone, Copy, Default)]
pub struct Times {
    pub attention: Duration,
    pub reading: Duration,
    pub experts: Duration,
    pub rest: Duration,
}

/// A float `[out, in]` matrix as the bytes of its f32 transpose.
fn widen(b: &[u8], dtype: GgmlType, out: usize) -> Vec<u8> {
    let v: Vec<f32> = match dtype {
        GgmlType::F32 => {
            let c = b.as_chunks::<4>().0;
            c.iter().map(|c| f32::from_le_bytes(*c)).collect()
        }
        GgmlType::F16 => {
            let c = b.as_chunks::<2>().0;
            c.iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect()
        }
        _ => {
            let c = b.as_chunks::<2>().0;
            c.iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect()
        }
    };
    crate::builder::transpose(&v, out, v.len() / out)
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

/// One expert's gate / up / down bytes.
type Expert = [Arc<Vec<u8>>; 3];

/// Expert bytes by (layer, id), cached up to a budget.
enum Store {
    Gguf {
        pager: ExpertPager,
        banks: Vec<[BankIx; 3]>,
    },
    /// Safetensors: experts are re-blocked on the way in, so the cache holds
    /// the converted bytes.
    Hf { budget: u64, cache: Mutex<HfCache> },
}

#[derive(Default)]
struct HfCache {
    held: HashMap<(usize, usize), (Expert, u64)>,
    clock: u64,
    bytes: u64,
    hits: u64,
    misses: u64,
}

impl Store {
    fn open(cfg: &MuseConfig, src: &MuseSource, budget: u64) -> Result<Self> {
        let Some(paths) = src.gguf_paths() else {
            return Ok(Store::Hf {
                budget,
                cache: Mutex::default(),
            });
        };
        let mut pager = ExpertPager::new(budget);
        for p in paths {
            register_gguf_expert_banks(&mut pager, p, &GGUF_MOE_BANKS)?;
        }
        let banks = (0..cfg.layers)
            .map(|l| {
                let ix = |b: &str| {
                    pager
                        .bank_ix(l, b)
                        .ok_or_else(|| anyhow!("muse: layer {l} has no `{b}` bank"))
                };
                Ok([ix(BANKS[0])?, ix(BANKS[1])?, ix(BANKS[2])?])
            })
            .collect::<Result<_>>()?;
        Ok(Store::Gguf { pager, banks })
    }

    fn one(&self, src: &MuseSource, l: usize, id: usize) -> Result<Expert> {
        let (budget, cache) = match self {
            Store::Gguf { pager, banks } => {
                let [g, u, d] = banks[l];
                return Ok([
                    pager.expert_at(g, id)?,
                    pager.expert_at(u, id)?,
                    pager.expert_at(d, id)?,
                ]);
            }
            Store::Hf { budget, cache } => (*budget, cache),
        };
        let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut c = lock();
            c.clock += 1;
            let now = c.clock;
            if let Some((e, used)) = c.held.get_mut(&(l, id)) {
                *used = now;
                let e = e.clone();
                c.hits += 1;
                return Ok(e);
            }
            c.misses += 1;
        }
        let read = |b: &str| {
            Ok::<_, anyhow::Error>(Arc::new(
                src.expert_bytes(&format!("blk.{l}.{b}.weight"), id)?,
            ))
        };
        let e = [read(BANKS[0])?, read(BANKS[1])?, read(BANKS[2])?];
        let size = |e: &Expert| e.iter().map(|b| b.len() as u64).sum::<u64>();
        let mut c = lock();
        let now = c.clock;
        if c.held.insert((l, id), (e.clone(), now)).is_none() {
            c.bytes += size(&e);
        }
        while c.bytes > budget && c.held.len() > 1 {
            let old = *c.held.iter().min_by_key(|(_, (_, used))| *used).unwrap().0;
            let (gone, _) = c.held.remove(&old).unwrap();
            c.bytes -= size(&gone);
        }
        Ok(e)
    }

    /// Several experts of layer `l`, read concurrently.
    fn many(&self, src: &MuseSource, l: usize, ids: &[usize]) -> Result<Vec<Expert>> {
        if ids.len() < 2 {
            return ids.iter().map(|&i| self.one(src, l, i)).collect();
        }
        let per = ids.len().div_ceil(8);
        std::thread::scope(|s| {
            let hs: Vec<_> = ids
                .chunks(per)
                .map(|c| {
                    s.spawn(move || {
                        c.iter()
                            .map(|&i| self.one(src, l, i))
                            .collect::<Result<Vec<_>>>()
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(ids.len());
            for h in hs {
                out.extend(
                    h.join()
                        .map_err(|_| anyhow!("muse: expert reader panicked"))??,
                );
            }
            Ok(out)
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExpertGraph {
    t: usize,
    slots: usize,
    banks: [SlotBank; 3],
}

pub struct Paged {
    device: Device,
    stages: Vec<Stage>,
    /// Layer tails by (layer, t); heads by t.
    tails: HashMap<(usize, usize), CompiledGraph>,
    heads: HashMap<usize, CompiledGraph>,
    experts: HashMap<ExpertGraph, CompiledGraph>,
    banks: Vec<[SlotBank; 3]>,
    /// Per bank and layer: the type on disk.
    stored: [Vec<GgmlType>; 3],
    /// Per layer: gain on the experts' outputs, and per bank the experts'
    /// factors when the stored values need one.
    gains: Vec<Vec<f32>>,
    factors: Vec<[Option<Vec<f32>>; 3]>,
    store: Store,
    times: Times,
}

impl Paged {
    pub(crate) fn new(
        cfg: &MuseConfig,
        src: &MuseSource,
        opts: &MuseOptions,
        sizes: Sizes,
        resident_kv: bool,
    ) -> Result<Self> {
        let experts = cfg
            .moe
            .as_ref()
            .ok_or_else(|| anyhow!("muse: this model has no experts to page"))?
            .experts;
        let packing = opts.packing.unwrap_or(Packing::for_device(opts.device));
        let (mut banks, mut gains, mut factors) = (Vec::new(), Vec::new(), Vec::new());
        let mut stored = [Vec::new(), Vec::new(), Vec::new()];
        for l in 0..cfg.layers {
            let key = |b: &str| format!("blk.{l}.{b}.weight");
            let slot = |b: &str| -> Result<SlotBank> {
                let i = src.info(&key(b))?;
                let float = matches!(i.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
                // Floats without a packed kernel are widened on the way in.
                Ok(
                    if float
                        && packing
                            .bank(i.dtype)
                            .is_none_or(|_| i.dtype == GgmlType::F32)
                    {
                        SlotBank {
                            dtype: GgmlType::F32,
                            bytes: i.shape.iter().product::<usize>() / experts * 4,
                        }
                    } else {
                        SlotBank {
                            dtype: i.dtype,
                            bytes: i.bytes()? / experts,
                        }
                    },
                )
            };
            for (t, b) in stored.iter_mut().zip(BANKS) {
                t.push(src.info(&key(b))?.dtype);
            }
            banks.push([slot(BANKS[0])?, slot(BANKS[1])?, slot(BANKS[2])?]);
            gains.push(src.tensor(&key("ffn_post_exp_norm"))?.0);
            factors.push([
                src.factor(&key(BANKS[0]))?,
                src.factor(&key(BANKS[1]))?,
                src.factor(&key(BANKS[2]))?,
            ]);
        }
        Ok(Self {
            device: opts.device,
            stages: (0..cfg.layers)
                .map(|l| Stage::new(cfg, l..l + 1, sizes, resident_kv))
                .collect(),
            tails: HashMap::new(),
            heads: HashMap::new(),
            experts: HashMap::new(),
            banks,
            stored,
            gains,
            factors,
            store: Store::open(cfg, src, opts.cache_bytes)?,
            times: Times::default(),
        })
    }

    pub fn times(&self) -> Times {
        self.times
    }

    /// Expert reads served from memory and from disk. A GGUF counts banks,
    /// safetensors whole experts.
    pub fn reads(&self) -> (u64, u64) {
        match &self.store {
            Store::Gguf { pager, .. } => {
                let s = pager.stats();
                (s.hits, s.misses)
            }
            Store::Hf { cache, .. } => {
                let c = cache.lock().unwrap_or_else(|e| e.into_inner());
                (c.hits, c.misses)
            }
        }
    }

    /// `Σ w · rms(E(z)·g)` of layer `l` for the `n` real rows of `z`.
    #[allow(clippy::too_many_arguments)]
    fn latent_sum(
        &mut self,
        cfg: &MuseConfig,
        src: &MuseSource,
        packing: Packing,
        l: usize,
        t: usize,
        z: &[f32],
        ids: &[usize],
        weights: &[f32],
    ) -> Result<Vec<f32>> {
        let m = cfg.moe.as_ref().unwrap();
        // One token never fires more than k; chunks repeat many experts.
        let slots = if t == 1 {
            m.top_k
        } else {
            (t * m.top_k).min(64).max(m.top_k)
        }
        .min(m.experts);
        let key = ExpertGraph {
            t,
            slots,
            banks: self.banks[l],
        };
        if !self.experts.contains_key(&key) {
            let built = build_experts(cfg, src, packing, t, slots, key.banks)?;
            // Not in the weight-sharing scope: the slots are rewritten per run.
            let g = rlx_core::flow_util::compile_graph_llama32_prefill_with_params(
                self.device,
                built.graph,
                built.params,
            )?;
            self.experts.insert(key, g);
        }
        let mut unique: Vec<usize> = ids.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let mut sum = vec![0f32; t * m.latent];
        for part in unique.chunks(slots) {
            let at = Instant::now();
            let mut bytes = self.store.many(src, l, part)?;
            for (b, out) in [m.inter, m.inter, m.latent].into_iter().enumerate() {
                if key.banks[b].dtype == GgmlType::F32 {
                    for e in &mut bytes {
                        e[b] = Arc::new(widen(&e[b], self.stored[b][l], out));
                    }
                }
            }
            let g = self.experts.get_mut(&key).unwrap();
            for (b, name) in SLOT_BANKS.iter().enumerate() {
                let per = key.banks[b].bytes;
                let ranged = bytes
                    .iter()
                    .enumerate()
                    .all(|(s, e)| g.set_param_range(name, s * per, &e[b]));
                if !ranged {
                    let mut all = Vec::with_capacity(slots * per);
                    bytes.iter().for_each(|e| all.extend_from_slice(&e[b]));
                    all.resize(slots * per, 0);
                    let dt = if key.banks[b].dtype == GgmlType::F32 {
                        DType::F32
                    } else {
                        DType::U8
                    };
                    g.set_param_typed(name, &all, dt);
                }
            }
            self.times.reading += at.elapsed();
            let at = Instant::now();
            // Rows whose expert is in another part, and padding, weigh nothing.
            let (mut eidx, mut w) = (vec![0f32; t * m.top_k], vec![0f32; t * m.top_k]);
            for (i, id) in ids.iter().enumerate() {
                if let Ok(s) = part.binary_search(id) {
                    (eidx[i], w[i]) = (s as f32, weights[i]);
                }
            }
            let f: Vec<Vec<f32>> = self.factors[l]
                .iter()
                .map(|f| {
                    let mut v = vec![1.0; slots];
                    if let Some(f) = f {
                        for (o, &id) in v.iter_mut().zip(part) {
                            *o = if f.len() == 1 { f[0] } else { f[id] };
                        }
                    }
                    v
                })
                .collect();
            let names = crate::graph::SLOT_FACTORS;
            let y = g
                .run(&[
                    (X, z),
                    (EXPERT_IDX, &eidx),
                    (EXPERT_W, &w),
                    (EXPERT_GAIN, &self.gains[l]),
                    (names[0], &f[0]),
                    (names[1], &f[1]),
                    (names[2], &f[2]),
                ])
                .remove(0);
            sum.iter_mut().zip(y).for_each(|(a, b)| *a += b);
            self.times.experts += at.elapsed();
        }
        Ok(sum)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        cfg: &MuseConfig,
        src: &MuseSource,
        packing: Packing,
        sizes: Sizes,
        mut x: Vec<f32>,
        n: usize,
        p: &Positions,
        tables: &RunTables,
    ) -> Result<Vec<f32>> {
        let m = cfg.moe.as_ref().unwrap();
        let (t, d, lat, k) = (sizes.t, cfg.hidden, m.latent, m.top_k);
        let device = self.device;
        // The layer graphs do not depend on which logits are wanted.
        let layer = Sizes {
            logits: Logits::None,
            ..sizes
        };
        for l in 0..cfg.layers {
            let at = Instant::now();
            self.stages[l].ensure(layer, || {
                compile(
                    build_routed_layer(cfg, src, packing, layer, l)?,
                    src,
                    device,
                    Profile::Decoder,
                )
            })?;
            let out = self.stages[l].run(cfg, layer, &x, n, p, tables)?;
            self.times.attention += at.elapsed();
            let w = d + lat + 2 * k;
            let (mut mid, mut z) = (vec![0f32; t * d], vec![0f32; t * lat]);
            let (mut ids, mut weights) = (Vec::new(), Vec::new());
            for (i, row) in out.chunks(w).take(n).enumerate() {
                mid[i * d..][..d].copy_from_slice(&row[..d]);
                z[i * lat..][..lat].copy_from_slice(&row[d..d + lat]);
                for &v in &row[d + lat..d + lat + k] {
                    if !(v >= 0.0 && v < m.experts as f32) {
                        bail!("muse: layer {l} routed to expert {v}");
                    }
                    ids.push(v.round() as usize);
                }
                weights.extend_from_slice(&row[d + lat + k..]);
            }
            let sum = self.latent_sum(cfg, src, packing, l, t, &z, &ids, &weights)?;
            let at = Instant::now();
            if let Entry::Vacant(e) = self.tails.entry((l, t)) {
                let b = build_layer_tail(cfg, src, packing, t, l)?;
                e.insert(compile(b, src, device, Profile::Decoder)?);
            }
            x = self
                .tails
                .get_mut(&(l, t))
                .unwrap()
                .run(&[(X, &mid), (LATENT_SUM, &sum)])
                .remove(0);
            self.times.rest += at.elapsed();
        }
        let rows = match sizes.logits {
            Logits::None => return Ok(vec![0.0]),
            Logits::Last => {
                x = x[(n - 1) * d..n * d].to_vec();
                1
            }
            Logits::All => t,
        };
        let at = Instant::now();
        if let Entry::Vacant(e) = self.heads.entry(rows) {
            let b = build_head(cfg, src, packing, rows)?;
            e.insert(compile(b, src, device, Profile::Decoder)?);
        }
        let y = self.heads.get_mut(&rows).unwrap().run(&[(X, &x)]).remove(0);
        self.times.rest += at.elapsed();
        Ok(y)
    }
}
