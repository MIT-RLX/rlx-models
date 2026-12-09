// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Host side of Inkling 2 generation: cached state, tables, chunking.
//!
//! Every cache slot keeps K / V rows and convolution tails. Sliding-window
//! slots keep a ring of `window` rows (row = `pos % window`); full-attention
//! slots keep `context` rows (row = `pos`). All slots' K rows are one tensor
//! ([`K_STATE`]), the V rows another; where the backend keeps persistent
//! handles (`rlx_core::gpu_kv::device_supports_resident_kv_row_feed`) the two
//! live in the executable and each run copies only its new rows there
//! (`feed_kv_row`, one head row per slot and token), so a decode step moves
//! `slots × kv_heads × 2` small rows instead of the whole cache. Otherwise they stay on the host and go in with every run.
//! The prefill and decode executables each hold their own handles; switching
//! between them moves the cache once. Convolution tails (`K-1` rows per slot)
//! stay on the host. Each run gets, per
//! attention kind, an additive mask, a relative-distance index and an
//! in-extent flag over `[cached rows | new tokens]`, so the graph never needs
//! to know where a row came from.
//!
//! A prompt is fed in chunks of [`Inkling2Options::prefill_chunk`] tokens
//! (the last one padded at the end) and generation one token at a time. Pad
//! tokens are harmless: queries never see later keys, their K / V rows are not
//! stored, and the convolution tails and logits are gathered at the last real
//! row.

use crate::inkling2::config::Inkling2Config;
use crate::inkling2::flow::{
    ChunkGraph, ChunkLayout, ChunkShape, K_STATE, Kind, LAST_INPUT, OUT_K, OUT_PACKED, OUT_V,
    RAW_INPUT, TABLES, TAIL_INPUT, TAU_INPUT, V_STATE, X_INPUT, build_chunk_graph, slot_input,
    table_input,
};
use crate::inkling2::source::Inkling2Source;
use anyhow::{Result, bail};
use rlx_runtime::{CompiledGraph, Device};
use std::collections::HashMap;
use std::path::Path;

const MASKED: f32 = -1e30;

#[derive(Debug, Clone)]
pub struct Inkling2Options {
    pub device: Device,
    /// Tokens of context the full-attention slots can hold.
    pub context: usize,
    /// Tokens per prefill run.
    pub prefill_chunk: usize,
    /// Passes of the looped core, for checkpoints trained with a variable
    /// count (`is_varloop`); `None` = the stored count. Refused for fixed loops.
    pub passes: Option<usize>,
    /// Keep the K / V cache in the executable where the backend can
    /// (`RLX_DISABLE_GPU_KV=1` also turns it off).
    pub resident_kv: bool,
}

impl Default for Inkling2Options {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            context: 4096,
            prefill_chunk: 32,
            passes: None,
            resident_kv: true,
        }
    }
}

/// Compile a chunk graph with the tier-1 prefill profile, then upload the
/// packed blobs a weight-sharing scope does not already hold — GGUF ones
/// straight from the mmap, so no host copy of the checkpoint is made.
pub fn compile_chunk(
    chunk: ChunkGraph,
    device: Device,
    src: &Inkling2Source,
) -> Result<(CompiledGraph, ChunkLayout)> {
    let ChunkGraph {
        graph,
        params,
        packed,
        layout,
    } = chunk;
    let mut compiled =
        rlx_core::flow_util::compile_graph_llama32_prefill_with_params(device, graph, params)?;
    for (name, bytes) in packed {
        if !compiled.param_already_set(&name) {
            compiled.set_param_typed(&name, &src.packed_bytes_cow(&bytes)?, rlx_ir::DType::U8);
        }
    }
    Ok((compiled, layout))
}

struct Slot {
    conv: Vec<f32>,
}

/// Where the K / V state is current.
enum KvState {
    /// Host buffers, `[cache_rows, kv_row]` each.
    Host { k: Vec<f32>, v: Vec<f32> },
    /// The handles of the graph compiled for this shape.
    Resident(ChunkShape),
}

/// One Inkling 2 model with one conversation's state.
pub struct Inkling2Model {
    pub cfg: Inkling2Config,
    source: Inkling2Source,
    opts: Inkling2Options,
    /// Relative-bias extent per kind, read from `attn_rel_bias`.
    extent: HashMap<Kind, usize>,
    graphs: HashMap<ChunkShape, (CompiledGraph, ChunkLayout)>,
    scope: String,
    slots: Vec<Slot>,
    kv: KvState,
    /// Rows and row width of the K / V state.
    cache_rows: usize,
    kv_row: usize,
    /// Graphs whose state handles are registered (bound at least once).
    registered: std::collections::HashSet<ChunkShape>,
    resident_ok: bool,
    /// Position held by each row, per kind (`None` = empty).
    rows: HashMap<Kind, Vec<Option<usize>>>,
    pos: usize,
}

impl Inkling2Model {
    pub fn open(path: impl AsRef<Path>, opts: Inkling2Options) -> Result<Self> {
        // BF16 expert banks stay packed where grouped GGUF-BF16 is read, BF16
        // linears where the single-matrix op has a GEMV.
        let bf16 = matches!(opts.device, Device::Cpu | Device::Metal);
        let source = Inkling2Source::open(path)?
            .with_bf16_banks(bf16)
            .with_bf16_linears(opts.device == Device::Metal);
        Self::from_source(source, opts)
    }

    pub fn from_source(source: Inkling2Source, opts: Inkling2Options) -> Result<Self> {
        let mut cfg = source.config().clone();
        if let Some(p) = opts.passes {
            match &mut cfg.looped {
                Some(l) if l.varying => l.passes = p,
                Some(l) if p == l.passes => {}
                Some(l) => bail!(
                    "inkling2: this checkpoint's loop is fixed at {} passes (not is_varloop)",
                    l.passes
                ),
                None => bail!("inkling2: --passes for a checkpoint without a looped core"),
            }
            cfg.validate()?;
        }
        let mut extent = HashMap::new();
        for l in 0..cfg.layers {
            let (_, shape) = source.tensor(&format!("blk.{l}.attn_rel_bias.weight"))?;
            let kind = Kind::of(&cfg, l);
            let e = *extent.entry(kind).or_insert(shape[0]);
            if e != shape[0] || shape.get(1) != Some(&cfg.d_rel) {
                bail!(
                    "inkling2: layer {l} relative bias is {shape:?}; {} layers use extent {e} \
                     with d_rel {}",
                    kind.name(),
                    cfg.d_rel
                );
            }
        }
        let scope = format!("inkling2:{}", source.path().display());
        let probe = ChunkLayout::new(
            &cfg,
            ChunkShape {
                t: 1,
                cap_swa: cfg.window.min(opts.context),
                cap_full: opts.context,
                all_logits: false,
                skip_logits: false,
            },
        );
        let resident_ok =
            opts.resident_kv && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(opts.device);
        let mut m = Self {
            cfg,
            source,
            opts,
            extent,
            graphs: HashMap::new(),
            scope,
            slots: Vec::new(),
            kv: KvState::Host {
                k: Vec::new(),
                v: Vec::new(),
            },
            cache_rows: probe.cache_rows,
            kv_row: probe.kv_row,
            registered: Default::default(),
            resident_ok,
            rows: HashMap::new(),
            pos: 0,
        };
        m.reset();
        Ok(m)
    }

    pub fn source(&self) -> &Inkling2Source {
        &self.source
    }

    /// Canonical keys of the packed weights (`"{key}\0q"` blobs) the compiled
    /// graphs bind.
    pub fn packed_weights(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .graphs
            .values()
            .flat_map(|(g, _)| g.params())
            .filter_map(|p| p.name.strip_suffix("\0q").map(str::to_string))
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// Replace the packed bytes of canonical weight `key` (a carried linear or
    /// expert bank, see [`Inkling2Source::with_carrier`]) in every compiled
    /// graph; returns how many graphs held it. The bytes must keep the
    /// blob's scheme and length.
    pub fn set_packed_weight(&mut self, key: &str, bytes: &[u8]) -> Result<usize> {
        let name = format!("{key}\0q");
        let mut n = 0;
        for (g, _) in self.graphs.values_mut() {
            let Some(p) = g.params().into_iter().find(|p| p.name == name) else {
                continue;
            };
            if p.shape.as_deref() != Some(&[bytes.len()][..]) {
                bail!(
                    "inkling2: `{key}` blob is {:?} bytes, got {}",
                    p.shape,
                    bytes.len()
                );
            }
            g.set_param_typed(&name, bytes, rlx_ir::DType::U8);
            n += 1;
        }
        Ok(n)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Whether the K / V cache lives in an executable right now (false
    /// before the first run, on backends without handles, and with
    /// [`Inkling2Options::resident_kv`] off).
    pub fn kv_resident(&self) -> bool {
        matches!(self.kv, KvState::Resident(_))
    }

    fn cap(&self, kind: Kind) -> usize {
        match kind {
            Kind::Swa => self.cfg.window.min(self.opts.context),
            Kind::Full => self.opts.context,
        }
    }

    /// Forget the conversation.
    pub fn reset(&mut self) {
        let cfg = &self.cfg;
        let mut slots: Vec<Option<Slot>> = (0..cfg.n_slots()).map(|_| None).collect();
        for a in cfg.applications() {
            slots[a.slot] = Some(Slot {
                conv: vec![0.0; (cfg.conv_k - 1) * cfg.conv_channels(a.layer)],
            });
        }
        self.slots = slots.into_iter().map(Option::unwrap).collect();
        // Old rows are masked off (`rows` below), so resident handles keep
        // their contents; the host state is cleared to stay finite.
        if let KvState::Host { k, v } = &mut self.kv {
            let n = self.cache_rows * self.kv_row;
            k.clear();
            k.resize(n, 0.0);
            v.clear();
            v.resize(n, 0.0);
        }
        self.rows = [Kind::Swa, Kind::Full]
            .into_iter()
            .map(|k| (k, vec![None; self.cap(k)]))
            .collect();
        self.pos = 0;
    }

    fn shape(&self, t: usize, all_logits: bool) -> ChunkShape {
        ChunkShape {
            t,
            cap_swa: self.cap(Kind::Swa),
            cap_full: self.cap(Kind::Full),
            all_logits,
            skip_logits: false,
        }
    }

    fn ensure_graph(&mut self, shape: ChunkShape) -> Result<()> {
        if self.graphs.contains_key(&shape) {
            return Ok(());
        }
        let chunk = build_chunk_graph(&self.cfg, &self.source, shape)?;
        let device = self.opts.device;
        let built = rlx_runtime::with_param_sharing_scope(&self.scope, || {
            compile_chunk(chunk, device, &self.source)
        })?;
        self.graphs.insert(shape, built);
        Ok(())
    }

    /// Put the K / V state into `shape`'s executable, if the backend keeps
    /// handles; true when it lives there now.
    fn make_resident(&mut self, shape: ChunkShape) -> Result<bool> {
        if !self.resident_ok {
            return Ok(false);
        }
        let (k, v) = match &self.kv {
            KvState::Resident(s) if *s == shape => return Ok(true),
            KvState::Resident(s) => {
                let g = &self.graphs[s].0;
                match (g.read_gpu_handle(K_STATE), g.read_gpu_handle(V_STATE)) {
                    (Some(k), Some(v)) => (k, v),
                    _ => bail!("inkling2: could not read the K/V handles back"),
                }
            }
            KvState::Host { k, v } => (k.clone(), v.clone()),
        };
        let g = &mut self.graphs.get_mut(&shape).unwrap().0;
        let bound = g.bind_gpu_handle(K_STATE, &k) && g.bind_gpu_handle(V_STATE, &v);
        let fed = bound
            && (self.registered.contains(&shape)
                || (g.register_kv_row_feed(K_STATE, OUT_K)
                    && g.register_kv_row_feed(V_STATE, OUT_V)));
        if !fed {
            // This backend keeps no handles: the host holds the state from now on.
            self.resident_ok = false;
            self.kv = KvState::Host { k, v };
            return Ok(false);
        }
        self.registered.insert(shape);
        self.kv = KvState::Resident(shape);
        Ok(true)
    }

    /// Run `ids` (≤ `shape.t`, padded) at the current position; stores the
    /// state of the real tokens and returns the packed output.
    fn run_chunk(
        &mut self,
        ids: &[u32],
        images: &mut ImageRows<'_>,
        shape: ChunkShape,
    ) -> Result<Vec<f32>> {
        let (t, n) = (shape.t, ids.len());
        if n == 0 || n > t {
            bail!("inkling2: {n} tokens for a chunk of {t}");
        }
        if self.pos + n > self.opts.context {
            bail!(
                "inkling2: {} tokens exceed the context of {}",
                self.pos + n,
                self.opts.context
            );
        }
        self.ensure_graph(shape)?;
        let cfg = &self.cfg;
        let mut padded = ids.to_vec();
        padded.resize(t, 0);
        let d = cfg.hidden;
        let mut raw = vec![0f32; t];
        for (i, &id) in ids.iter().enumerate() {
            if id == cfg.image_token && images.left() > 0 {
                padded[i] = 0;
                raw[i] = 1.0;
            }
        }
        let mut x = self.source.embed_rows(&padded)?;
        for (i, r) in raw.iter().enumerate() {
            if *r != 0.0 {
                x[i * d..(i + 1) * d].copy_from_slice(images.next(d)?);
            }
        }
        let tau: Vec<f32> = (0..t).map(|i| cfg.tau(self.pos + i)).collect();
        let tail: Vec<f32> = (0..cfg.conv_k - 1).map(|i| (n + i) as f32).collect();
        let last = [(n - 1) as f32];

        let mut tables: Vec<(String, Vec<f32>)> = Vec::new();
        for kind in [Kind::Swa, Kind::Full] {
            if !(0..cfg.layers).any(|l| Kind::of(cfg, l) == kind) {
                continue;
            }
            let rows = &self.rows[&kind];
            let cap = rows.len();
            let ext = self.extent[&kind];
            let cols = cap + t;
            let (mut mask, mut rel, mut keep) = (
                vec![MASKED; t * cols],
                vec![0f32; t * cols],
                vec![0f32; t * cols],
            );
            for i in 0..t {
                let pq = self.pos + i;
                for c in 0..cols {
                    let pk = if c < cap {
                        rows[c]
                    } else {
                        Some(self.pos + c - cap)
                    };
                    let Some(pk) = pk else { continue };
                    if pk > pq || (kind == Kind::Swa && pq - pk >= cfg.window) {
                        continue;
                    }
                    let dist = pq - pk;
                    let o = i * cols + c;
                    mask[o] = 0.0;
                    rel[o] = dist.min(ext - 1) as f32;
                    keep[o] = if dist < ext { 1.0 } else { 0.0 };
                }
            }
            for (name, data) in TABLES.iter().zip([mask, rel, keep]) {
                tables.push((table_input(kind, name), data));
            }
        }

        let resident = self.make_resident(shape)?;
        let conv_names: Vec<String> = (0..self.slots.len())
            .map(|s| slot_input(s, "conv"))
            .collect();
        let mut inputs: Vec<(&str, &[f32])> = vec![
            (X_INPUT, &x),
            (RAW_INPUT, &raw),
            (TAU_INPUT, &tau),
            (TAIL_INPUT, &tail),
        ];
        if !shape.all_logits && !shape.skip_logits {
            inputs.push((LAST_INPUT, &last));
        }
        for (n, d) in &tables {
            inputs.push((n.as_str(), d.as_slice()));
        }
        for (s, name) in self.slots.iter().zip(&conv_names) {
            inputs.push((name.as_str(), &s.conv));
        }
        if let KvState::Host { k, v } = &self.kv {
            inputs.push((K_STATE, k));
            inputs.push((V_STATE, v));
        }
        let (graph, layout) = self.graphs.get_mut(&shape).unwrap();
        let (out, new_rows) = if resident {
            let out = graph
                .run_read_outputs(&inputs, Some(&[OUT_PACKED]))
                .remove(0);
            (out, None)
        } else {
            let mut outs = graph.run(&inputs);
            let v = std::mem::take(&mut outs[OUT_V]);
            let k = std::mem::take(&mut outs[OUT_K]);
            (std::mem::take(&mut outs[OUT_PACKED]), Some((k, v)))
        };
        if out.len() != layout.total {
            bail!(
                "inkling2: graph returned {} values, expected {}",
                out.len(),
                layout.total
            );
        }
        let layout = layout.clone();
        let graph = &mut self.graphs.get_mut(&shape).unwrap().0;

        // Commit the real tokens: head `h` of token `j` (new row
        // `new_row + j·kv + h`) goes to row `h·cap + p` of the slot's cache,
        // `p` the cache position of `pos + j`.
        let w = layout.kv_row;
        for so in &layout.slots {
            let cap = shape.cap(so.kind);
            for j in 0..n {
                let p = match so.kind {
                    Kind::Swa => (self.pos + j) % cap,
                    Kind::Full => self.pos + j,
                };
                for h in 0..so.kv_heads {
                    let row = so.row + h * cap + p;
                    let src = so.new_row + j * so.kv_heads + h;
                    match (&mut self.kv, &new_rows) {
                        (KvState::Host { k, v }, Some((nk, nv))) => {
                            k[row * w..(row + 1) * w].copy_from_slice(&nk[src * w..][..w]);
                            v[row * w..(row + 1) * w].copy_from_slice(&nv[src * w..][..w]);
                        }
                        _ => {
                            if !graph.feed_kv_row(src, row, w) {
                                bail!(
                                    "inkling2: the backend took the K/V handles but cannot \
                                     update them"
                                );
                            }
                        }
                    }
                }
            }
            let slot = &mut self.slots[so.slot];
            let len = slot.conv.len();
            slot.conv.copy_from_slice(&out[so.conv..so.conv + len]);
        }
        for kind in [Kind::Swa, Kind::Full] {
            let rows = self.rows.get_mut(&kind).unwrap();
            let cap = rows.len();
            for i in 0..n {
                let p = self.pos + i;
                let row = match kind {
                    Kind::Swa => p % cap,
                    Kind::Full => p,
                };
                rows[row] = Some(p);
            }
        }
        self.pos += n;
        Ok(out[..layout.logit_rows * layout.vocab].to_vec())
    }

    /// Feed `ids` after the current state; logits after the last one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.feed_with_images(ids, &[])
    }

    /// [`feed`](Self::feed) with image features: each image token of `ids`
    /// (`cfg.image_token`) takes the next `hidden` values of `image_rows`, in
    /// order (`VisionTower::encode` output, images concatenated).
    pub fn feed_with_images(&mut self, ids: &[u32], image_rows: &[f32]) -> Result<Vec<f32>> {
        self.feed_with_images_opts(ids, image_rows, false)
    }

    /// Feed `ids` in chunks, omitting the final norm and LM head on
    /// intermediate prefill chunks whose logits are discarded.
    pub fn feed_prompt_only(&mut self, ids: &[u32], image_rows: &[f32]) -> Result<Vec<f32>> {
        self.feed_with_images_opts(ids, image_rows, true)
    }

    fn feed_with_images_opts(
        &mut self,
        ids: &[u32],
        image_rows: &[f32],
        skip_intermediate_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut images = ImageRows::new(image_rows, self.cfg.hidden)?;
        let mut last = Vec::new();
        let chunk = self.opts.prefill_chunk.max(1);
        let mut rest = ids;
        while !rest.is_empty() {
            let take = if rest.len() == 1 {
                1
            } else {
                rest.len().min(chunk)
            };
            let t = if take == 1 { 1 } else { chunk };
            let is_last = rest.len() == take;
            let mut shape = self.shape(t, false);
            if skip_intermediate_logits && !is_last {
                shape.skip_logits = true;
            }
            last = self.run_chunk(&rest[..take], &mut images, shape)?;
            rest = &rest[take..];
        }
        images.finish()?;
        Ok(last)
    }

    /// Logits after every token of `ids`, from a fresh state, in one run.
    pub fn forward_all(&mut self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.forward_all_with_images(ids, &[])
    }

    /// [`forward_all`](Self::forward_all) with image features, as in
    /// [`feed_with_images`](Self::feed_with_images).
    pub fn forward_all_with_images(
        &mut self,
        ids: &[u32],
        image_rows: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        self.reset();
        let mut images = ImageRows::new(image_rows, self.cfg.hidden)?;
        let shape = self.shape(ids.len(), true);
        let out = self.run_chunk(ids, &mut images, shape)?;
        images.finish()?;
        let v = self.cfg.unpadded_vocab;
        Ok(out.chunks(v).map(<[f32]>::to_vec).collect())
    }
}

/// Image features handed out one row per image token.
struct ImageRows<'a> {
    rows: &'a [f32],
    used: usize,
    d: usize,
}

impl<'a> ImageRows<'a> {
    fn new(rows: &'a [f32], d: usize) -> Result<Self> {
        if !rows.len().is_multiple_of(d) {
            bail!(
                "inkling2: image features of {} values are not rows of {d}",
                rows.len()
            );
        }
        Ok(Self { rows, used: 0, d })
    }

    fn left(&self) -> usize {
        self.rows.len() / self.d - self.used
    }

    fn next(&mut self, d: usize) -> Result<&'a [f32]> {
        let r = self
            .rows
            .get(self.used * d..(self.used + 1) * d)
            .ok_or_else(|| anyhow::anyhow!("inkling2: more image tokens than image features"))?;
        self.used += 1;
        Ok(r)
    }

    fn finish(&self) -> Result<()> {
        if self.left() != 0 {
            bail!(
                "inkling2: {} image feature rows left over (fewer image tokens than features)",
                self.left()
            );
        }
        Ok(())
    }
}
