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

//! Host side of generation: positions, masks, the K / V cache, chunking.
//!
//! Sliding-window layers keep a ring of rows (`row = pos % capacity`), global
//! layers one row per position. Masks are built on the host from the position
//! each row holds, so the graphs never know where a row came from, padding at
//! the end of a chunk is invisible, and [`MuseModel::truncate`] only has to
//! forget positions. The ring is [`MuseOptions::rollback`] rows longer than the
//! window, which is how far back a speculative decoder can go without
//! recomputing.
//!
//! Where the backend keeps persistent handles the cache lives in the
//! executable and each run copies only its new rows there; otherwise it stays
//! on the host and goes in with every run.

use crate::builder::{Packing, Profile, compile, limit_device_weights, release};
use crate::config::MuseConfig;
use crate::graph::{
    COS, K_STATE, LAST, Logits, MASKS, OUT, OUT_K, OUT_V, SIN, Sizes, V_STATE, X, build_model,
    slots,
};
use crate::paged::Paged;
use crate::source::MuseSource;
use anyhow::{Result, anyhow, bail};
use rlx_runtime::{CompiledGraph, Device};
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::ops::Range;
use std::path::Path;

const MASKED: f32 = -1e30;

/// Where a mixture model's experts live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Experts {
    /// Paged when the banks are larger than half of physical memory.
    #[default]
    Auto,
    Resident,
    /// Read from disk as they are routed to, with an LRU cache of
    /// [`MuseOptions::cache_bytes`].
    Paged,
}

#[derive(Debug, Clone)]
pub struct MuseOptions {
    pub device: Device,
    /// Tokens the global layers can hold.
    pub context: usize,
    /// Tokens per prefill run. `None`: 32 on the CPU, 128 on a GPU, up
    /// to 512 on CUDA where they fit next to the weights.
    pub prefill_chunk: Option<usize>,
    /// Keep the K / V cache in the executable where the backend can.
    pub resident_kv: bool,
    /// Keep one executable at a time: the prompt's is dropped before the
    /// decode step's is built, and back. Each holds its own K / V cache and
    /// scratch, which a 30B model leaves no room for on a 16 GB GPU; the price
    /// is a compile (weights stay on the device) at every switch.
    pub one_graph: bool,
    /// Tokens [`MuseModel::truncate`] can take back past the sliding window.
    pub rollback: usize,
    /// Layers whose output [`MuseModel::step`] returns (draft models read them).
    pub taps: Vec<usize>,
    pub experts: Experts,
    pub cache_bytes: u64,
    /// `None`: [`Packing::for_device`].
    pub packing: Option<Packing>,
}

impl Default for MuseOptions {
    fn default() -> Self {
        Self::new(Device::Cpu)
    }
}

impl MuseOptions {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            context: 4096,
            prefill_chunk: None,
            resident_kv: true,
            one_graph: device == Device::Cuda,
            rollback: 0,
            taps: Vec::new(),
            experts: Experts::Auto,
            cache_bytes: 8 << 30,
            packing: None,
        }
    }
}

/// Which position every cache row holds, for both attention kinds
/// (`[window, global]`, the order of [`MASKS`]).
pub(crate) struct Positions {
    rows: [Vec<Option<usize>>; 2],
    window: usize,
    pub pos: usize,
}

impl Positions {
    fn new(cap_window: usize, cap_global: usize, window: usize) -> Self {
        Self {
            rows: [vec![None; cap_window], vec![None; cap_global]],
            window,
            pos: 0,
        }
    }

    /// Cache row of position `p`. A ring for both kinds: the global one never
    /// wraps because the context is checked first.
    fn row(&self, window: bool, p: usize) -> usize {
        p % self.rows[usize::from(!window)].len()
    }

    /// Additive mask `[t, cap + t]` for new tokens at `pos..pos + t`.
    fn mask(&self, kind: usize, t: usize) -> Vec<f32> {
        let rows = &self.rows[kind];
        let cols = rows.len() + t;
        let mut m = vec![MASKED; t * cols];
        for (i, line) in m.chunks_mut(cols).enumerate() {
            let q = self.pos + i;
            let first = if kind == 0 {
                (q + 1).saturating_sub(self.window)
            } else {
                0
            };
            let (old, new) = line.split_at_mut(rows.len());
            for (o, p) in old.iter_mut().zip(rows) {
                if p.is_some_and(|p| p >= first) {
                    *o = 0.0;
                }
            }
            for (j, o) in new[..=i].iter_mut().enumerate() {
                if self.pos + j >= first {
                    *o = 0.0;
                }
            }
        }
        m
    }

    fn commit(&mut self, n: usize) {
        for r in &mut self.rows {
            let cap = r.len();
            for p in self.pos..self.pos + n {
                r[p % cap] = Some(p);
            }
        }
        self.pos += n;
    }

    fn truncate(&mut self, n: usize) -> Result<()> {
        if n > self.pos {
            bail!("muse: truncate to {n} of {} tokens", self.pos);
        }
        // Rows the next token will read must not have been overwritten.
        let cap = self.rows[0].len();
        let lost = (n + 1).saturating_sub(self.window)..n;
        if let Some(p) = lost.into_iter().find(|&p| self.rows[0][p % cap] != Some(p)) {
            bail!(
                "muse: cannot go back from {} to {n} tokens: position {p} has left the \
                 sliding-window cache (raise MuseOptions::rollback)",
                self.pos
            );
        }
        for r in &mut self.rows {
            for p in r.iter_mut() {
                if p.is_some_and(|p| p >= n) {
                    *p = None;
                }
            }
        }
        self.pos = n;
        Ok(())
    }

    fn clear(&mut self) {
        self.rows.iter_mut().for_each(|r| r.fill(None));
        self.pos = 0;
    }
}

/// Rotary tables `[t, 1, head_dim]` for positions `pos..pos + t`.
fn rotary(cfg: &MuseConfig, pos: usize, t: usize) -> (Vec<f32>, Vec<f32>) {
    let hd = cfg.head_dim;
    let (mut c, mut s) = (Vec::with_capacity(t * hd), Vec::with_capacity(t * hd));
    for p in pos..pos + t {
        for i in 0..hd {
            let a = p as f64 * cfg.theta.powf(-((i / 2 * 2) as f64) / hd as f64);
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
    }
    (c, s)
}

/// Per-run inputs that depend only on the position.
pub(crate) struct RunTables {
    cos: Vec<f32>,
    sin: Vec<f32>,
    masks: [Vec<f32>; 2],
}

impl RunTables {
    pub fn new(cfg: &MuseConfig, p: &Positions, t: usize) -> Self {
        let (cos, sin) = rotary(cfg, p.pos, t);
        Self {
            cos,
            sin,
            masks: [p.mask(0, t), p.mask(1, t)],
        }
    }
}

enum KvState {
    /// Host rows `[rows, head_dim]` each.
    Host { k: Vec<f32>, v: Vec<f32> },
    /// The handles of the graph compiled for these sizes.
    Resident(Sizes),
}

/// The cached K / V rows of consecutive layers and the graphs that extend them.
pub(crate) struct Stage {
    layers: Range<usize>,
    graphs: HashMap<Sizes, CompiledGraph>,
    kv: KvState,
    registered: HashSet<Sizes>,
    resident_ok: bool,
    /// [`MuseOptions::one_graph`].
    pub single: bool,
    uses: [bool; 2],
    rope: bool,
}

impl Stage {
    pub fn new(cfg: &MuseConfig, layers: Range<usize>, sizes: Sizes, resident: bool) -> Self {
        let n = slots(cfg, layers.clone(), sizes).1 * cfg.head_dim;
        Self {
            uses: [true, false].map(|w| layers.clone().any(|l| cfg.swa[l] == w)),
            rope: layers.clone().any(|l| cfg.rope[l]),
            layers,
            graphs: HashMap::new(),
            kv: KvState::Host {
                k: vec![0.0; n],
                v: vec![0.0; n],
            },
            registered: HashSet::new(),
            resident_ok: resident,
            single: false,
        }
    }

    /// The graph for `sizes`, built by `f` on first use.
    pub fn ensure(
        &mut self,
        sizes: Sizes,
        f: impl FnOnce() -> Result<CompiledGraph>,
    ) -> Result<()> {
        if self.single && !self.graphs.contains_key(&sizes) {
            self.unload()?;
        }
        if let Entry::Vacant(e) = self.graphs.entry(sizes) {
            e.insert(f()?);
        }
        Ok(())
    }

    /// Bring the cache to the host and drop every executable.
    fn unload(&mut self) -> Result<()> {
        if let KvState::Resident(s) = &self.kv {
            let (k, v) = self.read_handles(s)?;
            self.kv = KvState::Host { k, v };
        }
        self.graphs.clear();
        self.registered.clear();
        Ok(())
    }

    fn read_handles(&self, s: &Sizes) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = &self.graphs[s];
        match (g.read_gpu_handle(K_STATE), g.read_gpu_handle(V_STATE)) {
            (Some(k), Some(v)) => Ok((k, v)),
            _ => bail!("muse: could not read the K/V handles back"),
        }
    }

    /// Move the cache into `sizes`' executable; true when it lives there now.
    fn make_resident(&mut self, sizes: Sizes) -> Result<bool> {
        if !self.resident_ok {
            return Ok(false);
        }
        let (k, v) = match &mut self.kv {
            KvState::Resident(s) if *s == sizes => return Ok(true),
            KvState::Host { k, v } => (std::mem::take(k), std::mem::take(v)),
            KvState::Resident(s) => {
                let s = *s;
                self.read_handles(&s)?
            }
        };
        let g = self.graphs.get_mut(&sizes).unwrap();
        let bound = g.bind_gpu_handle(K_STATE, &k) && g.bind_gpu_handle(V_STATE, &v);
        let fed = bound
            && (self.registered.contains(&sizes)
                || (g.register_kv_row_feed(K_STATE, OUT_K)
                    && g.register_kv_row_feed(V_STATE, OUT_V)));
        if !fed {
            self.resident_ok = false;
            self.kv = KvState::Host { k, v };
            return Ok(false);
        }
        self.registered.insert(sizes);
        self.kv = KvState::Resident(sizes);
        Ok(true)
    }

    /// Run the graph on `x` (`[sizes.t, hidden]`, `n` rows of it real) and
    /// store the real tokens' K / V rows. Returns output [`OUT`].
    pub fn run(
        &mut self,
        cfg: &MuseConfig,
        sizes: Sizes,
        x: &[f32],
        n: usize,
        p: &Positions,
        tables: &RunTables,
    ) -> Result<Vec<f32>> {
        let resident = self.make_resident(sizes)?;
        let last = [(n - 1) as f32];
        let mut inputs: Vec<(&str, &[f32])> = vec![(X, x)];
        if self.rope {
            inputs.extend([(COS, &tables.cos[..]), (SIN, &tables.sin[..])]);
        }
        for (k, used) in self.uses.into_iter().enumerate() {
            if used {
                inputs.push((MASKS[k], &tables.masks[k]));
            }
        }
        if sizes.logits == Logits::Last {
            inputs.push((LAST, &last));
        }
        if let KvState::Host { k, v } = &self.kv {
            inputs.extend([(K_STATE, &k[..]), (V_STATE, &v[..])]);
        }
        let graph = self.graphs.get_mut(&sizes).unwrap();
        let (out, rows) = if resident {
            (
                graph.run_read_outputs(&inputs, Some(&[OUT])).remove(0),
                None,
            )
        } else {
            let mut o = graph.run(&inputs);
            let (v, k) = (std::mem::take(&mut o[OUT_V]), std::mem::take(&mut o[OUT_K]));
            (std::mem::take(&mut o[OUT]), Some((k, v)))
        };
        let w = cfg.head_dim;
        for s in slots(cfg, self.layers.clone(), sizes).0 {
            for j in 0..n {
                let at = p.row(s.window, p.pos + j);
                for h in 0..cfg.kv_heads {
                    let (dst, src) = (s.row + h * s.cap + at, s.new_row + j * cfg.kv_heads + h);
                    match (&mut self.kv, &rows) {
                        (KvState::Host { k, v }, Some((nk, nv))) => {
                            k[dst * w..][..w].copy_from_slice(&nk[src * w..][..w]);
                            v[dst * w..][..w].copy_from_slice(&nv[src * w..][..w]);
                        }
                        _ => {
                            if !graph.feed_kv_row(src, dst, w) {
                                bail!("muse: the backend holds the K/V cache but cannot update it");
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

enum Body {
    Whole(Stage),
    Paged(Box<Paged>),
}

/// What one run returned.
#[derive(Debug, Clone, Default)]
pub struct StepOut {
    /// `[rows · vocab]`: none, the last token's, or every token's.
    pub logits: Vec<f32>,
    /// Output of every [`MuseOptions::taps`] layer, `[tokens · hidden]` each.
    pub taps: Vec<Vec<f32>>,
}

/// A prompt: token ids, and one `hidden`-wide row for every image, video or
/// audio token among them, in order.
#[derive(Debug, Clone, Default)]
pub struct Prompt {
    pub ids: Vec<u32>,
    pub rows: Vec<f32>,
}

impl From<&[u32]> for Prompt {
    fn from(ids: &[u32]) -> Self {
        Self {
            ids: ids.to_vec(),
            rows: Vec::new(),
        }
    }
}

/// One Muse language model with one conversation's state.
pub struct MuseModel {
    pub cfg: MuseConfig,
    source: MuseSource,
    opts: MuseOptions,
    packing: Packing,
    chunk: usize,
    host_weights: usize,
    body: Body,
    p: Positions,
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Tokens of a run on a GPU for a short prompt, and for the rest of a long one.
const TAIL: usize = 128;

/// Device bytes one executable of `t` tokens needs next to the weights: the
/// K / V cache, a layer's K and V joined with the new rows, the masks and the
/// feed-forward block's activations.
fn private_bytes(cfg: &MuseConfig, sizes: Sizes, t: usize) -> usize {
    // Dequantization slices, compiled kernels, the driver's own allocations.
    const RESERVE: usize = 320 << 20;
    let kv = slots(cfg, 0..cfg.layers, sizes).1 * cfg.head_dim * 8;
    let joined = 8 * cfg.kv_heads * cfg.head_dim * sizes.cap_global.max(sizes.cap_window);
    let per_token = 4 * (sizes.cap_global + sizes.cap_window) + 24 * cfg.inter;
    kv + joined + t * per_token + RESERVE
}

/// Physical memory in bytes, when the platform says.
fn physical_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let o = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        String::from_utf8(o.stdout).ok()?.trim().parse().ok()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = s
            .lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))?
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
}

impl Drop for MuseModel {
    fn drop(&mut self) {
        release(&self.source, Profile::Decoder);
    }
}

impl MuseModel {
    pub fn open(path: impl AsRef<Path>, opts: MuseOptions) -> Result<Self> {
        Self::from_source(MuseSource::open(path)?, opts)
    }

    pub fn from_source(source: MuseSource, opts: MuseOptions) -> Result<Self> {
        let cfg = source.config()?.clone();
        if opts.context == 0 {
            bail!("muse: empty context");
        }
        for (key, shape) in cfg.expected_tensors() {
            let info = source.info(&key)?;
            if info.shape != shape {
                bail!(
                    "muse: `{key}` is {:?}, the config says {shape:?}",
                    info.shape
                );
            }
        }
        let packing = opts.packing.unwrap_or(Packing::for_device(opts.device));
        let mut banks = 0u64;
        for l in 0..if cfg.is_spark() { cfg.layers } else { 0 } {
            for b in crate::paged::BANKS {
                banks += source.info(&format!("blk.{l}.{b}.weight"))?.bytes()? as u64;
            }
        }
        let paged = match opts.experts {
            Experts::Resident => false,
            Experts::Paged if !cfg.is_spark() => bail!("muse: this model has no experts to page"),
            Experts::Paged => true,
            Experts::Auto => banks > physical_memory().map_or(u64::MAX, |m| m / 2),
        };
        if paged && !opts.taps.is_empty() {
            bail!("muse: layer taps need resident experts");
        }
        let cap_window = (cfg.window + opts.rollback).min(opts.context);
        let sizes = Sizes {
            t: 1,
            cap_window,
            cap_global: opts.context,
            logits: Logits::Last,
        };
        let resident =
            opts.resident_kv && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(opts.device);
        let chunk = match opts.prefill_chunk {
            Some(c) => c.max(1),
            None if matches!(opts.device, Device::Cuda | Device::Metal | Device::Mlx) => TAIL,
            None => 32,
        };
        let mut chunk = chunk.min(cap_window);
        let mut host_weights = 0;
        if !paged && let Some((free, _)) = rlx_runtime::device_memory(opts.device) {
            let weights = cfg
                .expected_tensors()
                .iter()
                .filter(|(k, _)| k != "token_embd.weight")
                .map(|(k, _)| packing.bound_bytes(&source.info(k)?))
                .sum::<Result<usize>>()?;
            // Wider runs are faster, but not worth moving weights off the device.
            if opts.prefill_chunk.is_none() {
                chunk = [4 * TAIL, 2 * TAIL]
                    .into_iter()
                    .find(|&t| t <= cap_window && weights + private_bytes(&cfg, sizes, t) <= free)
                    .unwrap_or(chunk);
            }
            let private = private_bytes(&cfg, sizes, chunk);
            let limit = |b| limit_device_weights(&source, Profile::Decoder, opts.device, b);
            let room = free.saturating_sub(private);
            if weights > room {
                host_weights = weights - room;
                if private > free || !limit(Some(room)) {
                    bail!(
                        "muse: {:.1} GiB of weights and {:.1} GiB for a context of {} tokens do \
                         not fit the {:.1} GiB free on {:?}; lower the context or use a smaller \
                         quantization",
                        gib(weights),
                        gib(private),
                        opts.context,
                        gib(free),
                        opts.device
                    );
                }
            } else {
                limit(None);
            }
        }
        let body = if paged {
            Body::Paged(Box::new(Paged::new(&cfg, &source, &opts, sizes, resident)?))
        } else {
            let mut stage = Stage::new(&cfg, 0..cfg.layers, sizes, resident);
            stage.single = opts.one_graph;
            Body::Whole(stage)
        };
        Ok(Self {
            p: Positions::new(cap_window, opts.context, cfg.window),
            cfg,
            source,
            opts,
            packing,
            chunk,
            host_weights,
            body,
        })
    }

    pub fn source(&self) -> &MuseSource {
        &self.source
    }

    pub fn options(&self) -> &MuseOptions {
        &self.opts
    }

    /// Bytes of weights that did not fit the device next to the context and are
    /// read from host memory (CUDA).
    pub fn host_weights(&self) -> usize {
        self.host_weights
    }

    /// Tokens in the cache.
    pub fn position(&self) -> usize {
        self.p.pos
    }

    /// The paged experts' statistics, when they are paged.
    pub fn paged(&self) -> Option<&Paged> {
        match &self.body {
            Body::Paged(p) => Some(p),
            Body::Whole(_) => None,
        }
    }

    /// Forget the conversation.
    pub fn reset(&mut self) {
        self.p.clear();
    }

    /// Keep the first `n` tokens. Fails, changing nothing, when the sliding
    /// layers no longer hold the rows the next token would read.
    pub fn truncate(&mut self, n: usize) -> Result<()> {
        self.p.truncate(n)
    }

    /// The rows of `x` for `ids`: token embeddings, and `rows` for media tokens.
    fn rows(&self, ids: &[u32], rows: &mut &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.hidden;
        let mut x = self.source.embed_rows(ids)?;
        for (i, id) in ids.iter().enumerate() {
            if self.cfg.is_media(*id) {
                let (r, rest) = rows
                    .split_at_checked(d)
                    .ok_or_else(|| anyhow!("muse: more image/video/audio tokens than rows"))?;
                x[i * d..][..d].copy_from_slice(r);
                *rows = rest;
            }
        }
        Ok(x)
    }

    /// One run: `ids` (padded to `t`) after the cached tokens.
    fn run(&mut self, ids: &[u32], rows: &mut &[f32], t: usize, logits: Logits) -> Result<StepOut> {
        let n = ids.len();
        if n == 0 || n > t {
            bail!("muse: {n} tokens for a run of {t}");
        }
        if self.p.pos + n > self.opts.context {
            bail!(
                "muse: {} tokens exceed the context of {}",
                self.p.pos + n,
                self.opts.context
            );
        }
        if t > self.p.rows[0].len() {
            bail!("muse: a run of {t} tokens does not fit the sliding-window cache");
        }
        let mut x = self.rows(ids, rows)?;
        x.resize(t * self.cfg.hidden, 0.0);
        let sizes = Sizes {
            t,
            cap_window: self.p.rows[0].len(),
            cap_global: self.opts.context,
            logits,
        };
        let tables = RunTables::new(&self.cfg, &self.p, t);
        let (cfg, src, packing, device) = (&self.cfg, &self.source, self.packing, self.opts.device);
        let mut out = match &mut self.body {
            Body::Whole(stage) => {
                let taps = &self.opts.taps;
                stage.ensure(sizes, || {
                    compile(
                        build_model(cfg, src, packing, sizes, taps)?,
                        src,
                        device,
                        Profile::Decoder,
                    )
                })?;
                stage.run(cfg, sizes, &x, n, &self.p, &tables)?
            }
            Body::Paged(p) => p.run(cfg, src, packing, sizes, x, n, &self.p, &tables)?,
        };
        self.p.commit(n);
        let (lr, d) = (
            match logits {
                Logits::None => 0,
                Logits::Last => 1,
                Logits::All => t,
            } * self.cfg.vocab,
            self.cfg.hidden,
        );
        let taps = (0..self.opts.taps.len())
            .map(|i| out[lr + i * t * d..][..n * d].to_vec())
            .collect();
        out.truncate(if logits == Logits::All {
            n * self.cfg.vocab
        } else {
            lr
        });
        Ok(StepOut { logits: out, taps })
    }

    /// Feed `prompt` in chunks. Logits after its last token (or after every
    /// token with `all`), and the taps of all of it.
    pub fn step(&mut self, prompt: &Prompt, all: bool) -> Result<StepOut> {
        let d = self.cfg.hidden;
        let media = prompt.ids.iter().filter(|&&i| self.cfg.is_media(i)).count();
        if prompt.rows.len() != media * d {
            bail!(
                "muse: {media} image/video/audio tokens, but {} values of rows ({d} each)",
                prompt.rows.len()
            );
        }
        if self.p.pos + prompt.ids.len() > self.opts.context {
            bail!(
                "muse: {} tokens exceed the context of {}",
                self.p.pos + prompt.ids.len(),
                self.opts.context
            );
        }
        let chunk = self.chunk;
        if let Some(id) = prompt.ids.iter().find(|&&i| i as usize >= self.cfg.vocab) {
            bail!(
                "muse: token id {id} past the vocabulary ({})",
                self.cfg.vocab
            );
        }
        let mut rows = &prompt.rows[..];
        let mut out = StepOut {
            logits: Vec::new(),
            taps: vec![Vec::new(); self.opts.taps.len()],
        };
        let mut at = 0;
        while at < prompt.ids.len() {
            let left = prompt.ids.len() - at;
            // Runs are padded: a short rest takes one or two narrow ones.
            let width = if left <= 2 * TAIL {
                chunk.min(TAIL)
            } else {
                chunk
            };
            let n = left.min(width);
            let logits = if all {
                Logits::All
            } else if at + n == prompt.ids.len() || matches!(self.body, Body::Whole(_)) {
                // The head reads one row: running it for every chunk costs less
                // than a second prompt graph.
                Logits::Last
            } else {
                Logits::None
            };
            let t = if n == 1 { 1 } else { width };
            let o = self.run(&prompt.ids[at..at + n], &mut rows, t, logits)?;
            if all {
                out.logits.extend(o.logits);
            } else {
                // Whole-model chunks each return their last row; the prompt's
                // is the final one.
                out.logits = o.logits;
            }
            for (a, b) in out.taps.iter_mut().zip(o.taps) {
                a.extend(b);
            }
            at += n;
        }
        Ok(out)
    }

    /// One run of `ids`, padded to `width` tokens: logits and taps of each.
    pub fn verify(&mut self, ids: &[u32], width: usize) -> Result<StepOut> {
        self.run(&self.spoken(ids), &mut &[][..], width, Logits::All)
    }

    /// `ids` as generated text: a placeholder the model itself wrote stands for
    /// no media and is embedded as token 0, as in transformers.
    fn spoken(&self, ids: &[u32]) -> Vec<u32> {
        let id = |&i: &u32| if self.cfg.is_media(i) { 0 } else { i };
        ids.iter().map(id).collect()
    }

    /// Feed generated tokens; logits after the last one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let ids = self.spoken(ids);
        Ok(self.step(&Prompt::from(&ids[..]), false)?.logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(p: &Positions, kind: usize, t: usize) -> Vec<Vec<usize>> {
        let m = p.mask(kind, t);
        let cap = p.rows[kind].len();
        m.chunks(cap + t)
            .map(|line| {
                let mut v: Vec<usize> = line
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| **x == 0.0)
                    .map(|(c, _)| {
                        if c < cap {
                            p.rows[kind][c].unwrap()
                        } else {
                            p.pos + c - cap
                        }
                    })
                    .collect();
                v.sort_unstable();
                v
            })
            .collect()
    }

    #[test]
    fn window_ring_and_rollback() {
        // Window 4 with one spare row.
        let mut p = Positions::new(5, 32, 4);
        for n in [3, 3, 3] {
            for (i, s) in seen(&p, 0, 3).iter().enumerate() {
                let q = p.pos + i;
                assert_eq!(*s, (q.saturating_sub(3)..=q).collect::<Vec<_>>());
            }
            assert_eq!(seen(&p, 1, 1)[0], (0..=p.pos).collect::<Vec<_>>());
            p.commit(n);
        }
        // 9 tokens, rows hold 4..9: 7 needs 4..7, 6 would need 3.
        assert!(p.truncate(6).is_err());
        assert_eq!(p.pos, 9);
        p.truncate(7).unwrap();
        assert_eq!(seen(&p, 0, 2), [vec![4, 5, 6, 7], vec![5, 6, 7, 8]]);
    }
}
