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

//! The Magenta RT3 depthformer (2.3 B), teacher-forced over a whole clip.
//!
//! ```text
//! encoder tokens [T, 24]: 12 MusicCoCa | 8 input SpectroStream | role | 3 guidance
//!   embed: mean( W_a · Σ mulan_table[k·1031 + id_k],  mean_c regular_table[off_c + id_c] )
//!   10 × block(self-attn) → LayerNorm                                → source [T, 3072]
//! decoder: x_t = mean_k emb(target_{t−1, k}) · √3072   (SOS row 0 at t = 0)
//!   10 × block(self-attn, cross-attn on source)                         → h [T, 3072]
//! depth (per frame): [h_t, emb(target_{t,0..10})] · W_adapt → 6 × block (causal over 12)
//!   → LayerNorm → logits [12, 12294] → 30 · tanh(· / 30)
//! block: x += post_rms(attn(pre_rms x)); x += post_rms(W₂ gelu_tanh(W₁ pre_rms x + b₁) + b₂)
//! attn: RoPE (NeoX, base 10⁴, per-position), q / √128, window: keys t−50 … t
//!       (depth: 12, no sink), softmax over [sink scalar ‖ logits], sink value 0;
//!       temporal self-attention also scales its probabilities by
//!       `1 − max(0, 0.999 − 0.9^distance)` (inference-time DistanceAwareDropout)
//! ```

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_lfm3_audio::graph::{self, Gb, WeightStorage};
use rlx_runtime::{CompiledGraph, Device};
use std::path::{Path, PathBuf};

const D: usize = 3072;
const HEADS: usize = 24;
const HD: usize = 128;
const DEPTH_D: usize = 1024;
const DEPTH_HEADS: usize = 8;
const LAYERS: usize = 10;
const DEPTH_LAYERS: usize = 6;
/// Output RVQ levels.
pub const LEVELS: usize = 12;
pub const CODEBOOK: usize = 1024;
pub const RESERVED: usize = 6;
pub const VOCAB: usize = LEVELS * CODEBOOK + RESERVED;
/// Attention look-back of the encoder and temporal decoder, in frames.
pub const WINDOW: usize = 50;
const MASKED: f32 = -1e9;
/// Encoder input channels: (embeddings per channel, channels).
pub const MULAN: (usize, usize) = (1031, 12);
pub const REGULAR: [(usize, usize); 5] = [(1031, 8), (14, 1), (32, 1), (27, 1), (32, 1)];
const P: &str = "params/depthformer";

/// The depthformer with its host-side embedding tables.
pub struct Depthformer {
    ckpt: PathBuf,
    device: Device,
    mulan_table: Vec<f32>,
    mulan_adapter: Vec<f32>,
    regular_table: Vec<f32>,
    decoder_table: Vec<f32>,
    graphs: Vec<(Kind, usize, CompiledGraph)>,
    /// Depth decoder output head `[1024, 12294]` and bias, for streaming.
    head: Option<(Vec<f32>, Vec<f32>)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Encoder,
    Temporal,
    Depth,
    EncoderStep,
    TemporalStep,
    DepthStep,
}

impl Depthformer {
    /// `ckpt` is `checkpoints/mrt3_base.safetensors`.
    pub fn open(ckpt: &Path, device: Device) -> Result<Self> {
        let mut w = loader(ckpt)?;
        let e = format!("{P}/encoder/body/layers_1");
        let (mulan_table, _) = w.take(&format!(
            "{e}/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding"
        ))?;
        let (mulan_adapter, _) = w.take(&format!(
            "{e}/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel"
        ))?;
        let (regular_table, _) = w.take(&format!(
            "{e}/branched_regular_embedder/regular_embedder/embedding"
        ))?;
        let (decoder_table, s) = w.take(&format!(
            "{P}/decoder/decoder_embedding/embedding/embedding"
        ))?;
        if s != [VOCAB, D] {
            bail!("depthformer: decoder embedding is {s:?}");
        }
        Ok(Self {
            ckpt: ckpt.to_path_buf(),
            device,
            mulan_table,
            mulan_adapter,
            regular_table,
            decoder_table,
            graphs: Vec::new(),
            head: None,
        })
    }

    /// Encoder input rows `[T, 3072]` of tokens `[T, 24]` (raw per-channel ids).
    pub fn embed_inputs(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let width = MULAN.1 + REGULAR.iter().map(|c| c.1).sum::<usize>();
        let frames = tokens.len() / width;
        let mulan_dim = self.mulan_table.len() / (MULAN.0 * MULAN.1);
        let mut out = vec![0f32; frames * D];
        for (t, row) in tokens.chunks(width).enumerate() {
            // MusicCoCa: Σ_k table[k · 1031 + id] → adapter.
            let mut m = vec![0f32; mulan_dim];
            for (k, &id) in row[..MULAN.1].iter().enumerate() {
                if id as usize >= MULAN.0 {
                    bail!("depthformer: MusicCoCa token {id} ≥ {}", MULAN.0);
                }
                let r = &self.mulan_table[(k * MULAN.0 + id as usize) * mulan_dim..][..mulan_dim];
                m.iter_mut().zip(r).for_each(|(a, b)| *a += b);
            }
            let mut a = vec![0f32; D];
            for (i, &mi) in m.iter().enumerate() {
                let w = &self.mulan_adapter[i * D..][..D];
                a.iter_mut().zip(w).for_each(|(x, y)| *x += mi * y);
            }
            // Regular channels: mean of per-channel rows.
            let mut r = vec![0f32; D];
            let (mut off, mut c) = (0usize, MULAN.1);
            for &(vocab, n) in &REGULAR {
                for _ in 0..n {
                    let id = row[c] as usize;
                    if id >= vocab {
                        bail!("depthformer: channel {c} token {id} ≥ {vocab}");
                    }
                    let e = &self.regular_table[(off + id) * D..][..D];
                    r.iter_mut().zip(e).for_each(|(x, y)| *x += y);
                    off += vocab;
                    c += 1;
                }
            }
            let nreg = (width - MULAN.1) as f32;
            for (o, (x, y)) in out[t * D..][..D].iter_mut().zip(a.iter().zip(&r)) {
                *o = 0.5 * (x + y / nreg);
            }
        }
        Ok(out)
    }

    /// Decoder embedding row of token `id`, scaled by √3072.
    fn emb(&self, id: u32) -> impl Iterator<Item = f32> + '_ {
        let s = (D as f32).sqrt();
        self.decoder_table[id as usize * D..][..D]
            .iter()
            .map(move |x| x * s)
    }

    /// Source `[T, 3072]` of encoder rows `[T, 3072]`.
    pub fn encode(&mut self, rows: &[f32]) -> Result<Vec<f32>> {
        let t = rows.len() / D;
        let gi = self.ensure(Kind::Encoder, t)?;
        first(self.graphs[gi].2.run(&[
            ("x", rows),
            ("cos", &rope(t, HD).0),
            ("sin", &rope(t, HD).1),
            ("bias", &band(t, t, WINDOW)),
        ]))
    }

    /// Temporal-decoder output `[T, 3072]` for targets `[T, 12]` (teacher
    /// forcing) over `source` `[T, 3072]`.
    pub fn temporal(&mut self, targets: &[u32], source: &[f32]) -> Result<Vec<f32>> {
        let t = targets.len() / LEVELS;
        let mut x = vec![0f32; t * D];
        for f in 0..t {
            let dst = &mut x[f * D..][..D];
            if f == 0 {
                dst.iter_mut().zip(self.emb(0)).for_each(|(a, b)| *a = b);
                continue;
            }
            for &id in &targets[(f - 1) * LEVELS..f * LEVELS] {
                dst.iter_mut()
                    .zip(self.emb(id))
                    .for_each(|(a, b)| *a += b / LEVELS as f32);
            }
        }
        let gi = self.ensure(Kind::Temporal, t)?;
        let (cos, sin) = rope(t, HD);
        first(self.graphs[gi].2.run(&[
            ("x", &x),
            ("source", source),
            ("cos", &cos),
            ("sin", &sin),
            ("bias", &band(t, t, WINDOW)),
            ("keep", &distance_keep(t)),
        ]))
    }

    /// Logits `[T, 12, 12294]` for temporal outputs `[T, 3072]` and targets.
    pub fn depth(&mut self, temporal: &[f32], targets: &[u32]) -> Result<Vec<f32>> {
        let t = temporal.len() / D;
        let mut x = vec![0f32; t * LEVELS * D];
        for f in 0..t {
            x[f * LEVELS * D..][..D].copy_from_slice(&temporal[f * D..][..D]);
            for k in 1..LEVELS {
                let dst = &mut x[(f * LEVELS + k) * D..][..D];
                dst.iter_mut()
                    .zip(self.emb(targets[f * LEVELS + k - 1]))
                    .for_each(|(a, b)| *a = b);
            }
        }
        let gi = self.ensure(Kind::Depth, t)?;
        let (cos, sin) = rope(LEVELS, HD);
        first(self.graphs[gi].2.run(&[
            ("x", &x),
            ("cos", &cos),
            ("sin", &sin),
            ("bias", &band(LEVELS, LEVELS, LEVELS)),
        ]))
    }

    /// A new stream: compiles the per-frame graphs on first use and reads the
    /// depth decoder's output head.
    pub fn stream(&mut self, sampling: Sampling) -> Result<Stream> {
        for k in [Kind::EncoderStep, Kind::TemporalStep, Kind::DepthStep] {
            self.ensure(k, 1)?;
        }
        if self.head.is_none() {
            let mut w = loader(&self.ckpt)?;
            let b = format!("{P}/decoder/depth_body/to_logits");
            let (wt, s) = w.take(&format!("{b}/kernel"))?;
            if s != [DEPTH_D, VOCAB] {
                bail!("depthformer: to_logits is {s:?}");
            }
            let (bias, _) = w.take(&format!("{b}/bias"))?;
            self.head = Some((wt, bias));
        }
        Ok(Stream::new(sampling))
    }

    /// One 40 ms frame: encoder inputs `[24]` (raw per-channel ids) → the 12
    /// sampled target ids (`6 + level · 1024 + code`). `forced` replaces the
    /// sample of each level that is `Some`.
    pub fn step(
        &mut self,
        st: &mut Stream,
        inputs: &[u32],
        forced: Option<&[u32]>,
    ) -> Result<[u32; LEVELS]> {
        let h = self.advance(st, inputs)?;
        let mut out = [0u32; LEVELS];
        let mut depth = DepthCache::new();
        let mut x: Vec<f32> = h;
        for (k, o) in out.iter_mut().enumerate() {
            let hidden = self.depth_step(&mut depth, &x, k)?;
            let lo = RESERVED + k * CODEBOOK;
            let id = match forced.map(|f| f[k]) {
                Some(f) => f,
                None => {
                    let z = self.level_logits(&hidden, k);
                    (lo + st.sample(&z)) as u32
                }
            };
            *o = id;
            x = self.emb(id).collect();
        }
        st.prev = Some(out);
        Ok(out)
    }

    /// Teacher-forced frame: temporal output `[3072]` and each level's logits
    /// over its own codebook `[12, 1024]`, then commits `targets` as the frame.
    pub fn step_teacher(
        &mut self,
        st: &mut Stream,
        inputs: &[u32],
        targets: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.advance(st, inputs)?;
        let mut logits = Vec::with_capacity(LEVELS * CODEBOOK);
        let mut depth = DepthCache::new();
        let mut x = h.clone();
        for k in 0..LEVELS {
            let hidden = self.depth_step(&mut depth, &x, k)?;
            logits.extend(self.level_logits(&hidden, k));
            x = self.emb(targets[k]).collect();
        }
        let mut prev = [0u32; LEVELS];
        prev.copy_from_slice(&targets[..LEVELS]);
        st.prev = Some(prev);
        Ok((h, logits))
    }

    /// Encoder and temporal-decoder steps of one frame → temporal output.
    fn advance(&mut self, st: &mut Stream, inputs: &[u32]) -> Result<Vec<f32>> {
        let row = self.embed_inputs(inputs)?;
        let (cos, sin) = rope_at(st.t, HD);
        let mut bias = vec![MASKED; WINDOW + 1];
        bias[WINDOW - st.filled..].iter_mut().for_each(|b| *b = 0.0);
        let gi = self.ensure(Kind::EncoderStep, 1)?;
        let out = self.graphs[gi].2.run(&[
            ("x", &row),
            ("cos", &cos),
            ("sin", &sin),
            ("pk", &st.enc.k),
            ("pv", &st.enc.v),
            ("bias", &bias),
        ]);
        let [src, kn, vn] = three(out)?;
        st.enc.push(&kn, &vn, D);

        let mut x = vec![0f32; D];
        match st.prev {
            None => x.iter_mut().zip(self.emb(0)).for_each(|(a, b)| *a = b),
            Some(prev) => {
                for &id in &prev {
                    x.iter_mut()
                        .zip(self.emb(id))
                        .for_each(|(a, b)| *a += b / LEVELS as f32);
                }
            }
        }
        let keep: Vec<f32> = (0..=WINDOW)
            .map(|j| {
                if bias[j] == 0.0 {
                    1.0 - (0.999f32 - 0.9f32.powi((WINDOW - j) as i32)).max(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        let gi = self.ensure(Kind::TemporalStep, 1)?;
        let out = self.graphs[gi].2.run(&[
            ("x", &x),
            ("source", &src),
            ("cos", &cos),
            ("sin", &sin),
            ("pk", &st.tem.k),
            ("pv", &st.tem.v),
            ("xk", &st.crs.k),
            ("xv", &st.crs.v),
            ("bias", &bias),
            ("keep", &keep),
        ]);
        let [h, kn, vn, xkn, xvn] = five(out)?;
        st.tem.push(&kn, &vn, D);
        st.crs.push(&xkn, &xvn, D);
        st.t += 1;
        st.filled = (st.filled + 1).min(WINDOW);
        Ok(h)
    }

    /// Depth decoder at level `k` for input row `x` (temporal output at 0,
    /// else the previous level's token embedding) → hidden `[1024]`.
    fn depth_step(&mut self, c: &mut DepthCache, x: &[f32], k: usize) -> Result<Vec<f32>> {
        let (cos, sin) = rope_at(k, HD);
        let mut bias = vec![MASKED; LEVELS];
        bias[LEVELS - 1 - k..].iter_mut().for_each(|b| *b = 0.0);
        let gi = self.ensure(Kind::DepthStep, 1)?;
        let out = self.graphs[gi].2.run(&[
            ("x", x),
            ("cos", &cos),
            ("sin", &sin),
            ("pk", &c.0.k),
            ("pv", &c.0.v),
            ("bias", &bias),
        ]);
        let [h, kn, vn] = three(out)?;
        c.0.push(&kn, &vn, DEPTH_D);
        Ok(h)
    }

    /// `30 · tanh(z / 30)` of level `k`'s 1024 logits.
    fn level_logits(&self, hidden: &[f32], k: usize) -> Vec<f32> {
        let (w, b) = self.head.as_ref().expect("stream() reads the head");
        let lo = RESERVED + k * CODEBOOK;
        let mut z: Vec<f32> = b[lo..lo + CODEBOOK].to_vec();
        for (i, &h) in hidden.iter().enumerate() {
            let row = &w[i * VOCAB + lo..i * VOCAB + lo + CODEBOOK];
            z.iter_mut().zip(row).for_each(|(a, r)| *a += h * r);
        }
        z.iter().map(|v| 30.0 * (v / 30.0).tanh()).collect()
    }

    fn ensure(&mut self, kind: Kind, t: usize) -> Result<usize> {
        if let Some(i) = self.graphs.iter().position(|g| g.0 == kind && g.1 == t) {
            return Ok(i);
        }
        let mut w = loader(&self.ckpt)?;
        let mut gb = Gb::new("depthformer", &mut w, WeightStorage::F32)
            .dense_only(graph::dense_only(self.device));
        match kind {
            Kind::Encoder => build_encoder(&mut gb, t)?,
            Kind::Temporal => build_temporal(&mut gb, t)?,
            Kind::Depth => build_depth(&mut gb, t)?,
            Kind::EncoderStep => build_encoder_step(&mut gb)?,
            Kind::TemporalStep => build_temporal_step(&mut gb)?,
            Kind::DepthStep => build_depth_step(&mut gb)?,
        }
        let c = graph::compile(gb, self.device, &self.ckpt)?;
        self.graphs.push((kind, t, c));
        Ok(self.graphs.len() - 1)
    }
}

fn first(v: Vec<Vec<f32>>) -> Result<Vec<f32>> {
    v.into_iter()
        .next()
        .ok_or_else(|| anyhow!("depthformer: graph produced nothing"))
}

fn three(v: Vec<Vec<f32>>) -> Result<[Vec<f32>; 3]> {
    v.try_into()
        .map_err(|v: Vec<Vec<f32>>| anyhow!("depthformer: step graph gave {} outputs", v.len()))
}

fn five(v: Vec<Vec<f32>>) -> Result<[Vec<f32>; 5]> {
    v.try_into()
        .map_err(|v: Vec<Vec<f32>>| anyhow!("depthformer: step graph gave {} outputs", v.len()))
}

/// Sampling of each level: top-k, then temperature (Gumbel-max), as upstream.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for Sampling {
    /// The release's defaults: temperature 1.3, top-k 40.
    fn default() -> Self {
        Self {
            temperature: 1.3,
            top_k: 40,
            seed: 0,
        }
    }
}

/// Past keys / values of one attention stack, `[layers, cap, width]`,
/// oldest first.
struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    cap: usize,
}

impl KvCache {
    fn new(layers: usize, cap: usize, width: usize) -> Self {
        Self {
            k: vec![0.0; layers * cap * width],
            v: vec![0.0; layers * cap * width],
            cap,
        }
    }

    /// Drop each layer's oldest row and append `[layers, width]`.
    fn push(&mut self, k: &[f32], v: &[f32], width: usize) {
        let per = self.cap * width;
        for (l, (kr, vr)) in k.chunks(width).zip(v.chunks(width)).enumerate() {
            for (buf, row) in [(&mut self.k, kr), (&mut self.v, vr)] {
                let layer = &mut buf[l * per..(l + 1) * per];
                layer.copy_within(width.., 0);
                layer[per - width..].copy_from_slice(row);
            }
        }
    }
}

struct DepthCache(KvCache);

impl DepthCache {
    fn new() -> Self {
        Self(KvCache::new(DEPTH_LAYERS, LEVELS - 1, DEPTH_D))
    }
}

/// Streaming state: per-layer caches of the last 50 frames, the previous
/// frame's tokens and the sampler's random state.
pub struct Stream {
    t: usize,
    filled: usize,
    enc: KvCache,
    tem: KvCache,
    crs: KvCache,
    prev: Option<[u32; LEVELS]>,
    sampling: Sampling,
    rng: u64,
}

impl Stream {
    fn new(sampling: Sampling) -> Self {
        Self {
            t: 0,
            filled: 0,
            enc: KvCache::new(LAYERS, WINDOW, D),
            tem: KvCache::new(LAYERS, WINDOW, D),
            crs: KvCache::new(LAYERS, WINDOW, D),
            prev: None,
            sampling,
            rng: sampling.seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    /// Frames generated so far.
    pub fn frames(&self) -> usize {
        self.t
    }

    fn uniform(&mut self) -> f64 {
        // SplitMix64.
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Index into `z`: keep the top-k logits (ties at the k-th kept), add
    /// `temperature · Gumbel` noise, take the argmax.
    fn sample(&mut self, z: &[f32]) -> usize {
        let Sampling {
            temperature, top_k, ..
        } = self.sampling;
        let mut sorted = z.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[top_k.clamp(1, z.len()) - 1];
        let mut best = (f64::NEG_INFINITY, 0usize);
        for (i, &v) in z.iter().enumerate() {
            let g = -(-self.uniform().ln()).ln();
            if v < kth {
                continue;
            }
            let s = v as f64 + temperature as f64 * g;
            if s > best.0 {
                best = (s, i);
            }
        }
        best.1
    }
}

/// NeoX RoPE tables `[1, hd/2]` at position `p`.
fn rope_at(p: usize, hd: usize) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    (0..half)
        .map(|i| {
            let a = p as f32 / 10000f32.powf(2.0 * i as f32 / hd as f32);
            (a.cos(), a.sin())
        })
        .unzip()
}

fn loader(path: &Path) -> Result<Box<dyn rlx_core::weight_loader::WeightLoader>> {
    rlx_core::weight_loader::load_from_path(
        path.to_str()
            .ok_or_else(|| anyhow!("depthformer: non-UTF-8 path"))?,
    )
    .with_context(|| format!("opening {}", path.display()))
}

/// NeoX RoPE tables `[n, hd/2]` at positions `0..n`.
fn rope(n: usize, hd: usize) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let (mut c, mut s) = (Vec::with_capacity(n * half), Vec::with_capacity(n * half));
    for p in 0..n {
        for i in 0..half {
            let ts = 10000f32.powf(2.0 * i as f32 / hd as f32);
            let a = p as f32 / ts;
            c.push(a.cos());
            s.push(a.sin());
        }
    }
    (c, s)
}

/// The temporal self-attention's inference-time `DistanceAwareDropout`
/// (rate 0.999, α 0.9): weight at distance `d` × `1 − max(0, 0.999 − 0.9^d)`.
fn distance_keep(t: usize) -> Vec<f32> {
    let mut m = vec![0f32; t * t];
    for i in 0..t {
        for j in i.saturating_sub(WINDOW)..=i {
            let d = (i - j) as i32;
            m[i * t + j] = 1.0 - (0.999f32 - 0.9f32.powi(d)).max(0.0);
        }
    }
    m
}

/// Additive mask `[q, k]`: key `j` visible to query `i` iff `0 ≤ i − j ≤ w`.
fn band(q: usize, k: usize, w: usize) -> Vec<f32> {
    let mut m = vec![MASKED; q * k];
    for i in 0..q {
        for j in i.saturating_sub(w)..=i.min(k - 1) {
            m[i * k + j] = 0.0;
        }
    }
    m
}

fn rms(gb: &mut Gb, x: NodeId, key: &str) -> Result<NodeId> {
    gb.rms(x, key, 1e-6)
}

fn layer_norm(gb: &mut Gb, x: NodeId, key: &str) -> Result<NodeId> {
    let (s, _) = gb.take(&format!("{key}/scale"))?;
    let n = s.len();
    let s = gb.constant(&format!("{key}/scale"), s, &[n]);
    let (b, _) = gb.take(&format!("{key}/bias"))?;
    let b = gb.constant(&format!("{key}/bias"), b, &[n]);
    let shape = gb.g.shape(x).clone();
    Ok(gb.g.layer_norm(x, s, b, -1, 1e-6, shape))
}

/// `x @ W (+ b)` for a stored `[in, out]` kernel (projections `[in, H, h]`
/// read as `[in, H·h]`).
fn dense(gb: &mut Gb, x: NodeId, key: &str, bias: bool) -> Result<NodeId> {
    let (w, s) = gb.take(&format!("{key}/kernel"))?;
    let out: usize = s[1..].iter().product();
    let w = gb.constant(&format!("{key}/kernel"), w, &[s[0], out]);
    let y = gb.g.mm(x, w);
    if !bias {
        return Ok(y);
    }
    let (b, _) = gb.take(&format!("{key}/bias"))?;
    let b = gb.constant(&format!("{key}/bias"), b, &[1, out]);
    Ok(gb.g.add(y, b))
}

/// Output projection `'...nh,dnh->...d'`: stored `[d, H, h]`, applied as `· Wᵀ`.
fn out_proj(gb: &mut Gb, x: NodeId, key: &str) -> Result<NodeId> {
    let (w, s) = gb.take(&format!("{key}/kernel"))?;
    let (d, inner) = (s[0], s[1] * s[2]);
    let mut t = vec![0f32; w.len()];
    for i in 0..d {
        for j in 0..inner {
            t[j * d + i] = w[i * inner + j];
        }
    }
    let w = gb.constant(&format!("{key}/kernel"), t, &[inner, d]);
    Ok(gb.g.mm(x, w))
}

/// Multi-head attention of `q` `[b·q, H·h]` over `k`, `v` `[b·k, H·h]`, in
/// `b` independent batches, plus an additive mask `[q, k]` and optional sink
/// scalars per head.
#[allow(clippy::too_many_arguments)]
fn attention(
    gb: &mut Gb,
    q: NodeId,
    k: NodeId,
    v: NodeId,
    mask: NodeId,
    sinks: Option<NodeId>,
    keep: Option<NodeId>,
    b: usize,
    nq: usize,
    nk: usize,
    heads: usize,
) -> NodeId {
    let (b, nq, nk, h, hd) = (b as i64, nq as i64, nk as i64, heads as i64, HD as i64);
    let q = gb.g.reshape_(q, vec![b, nq, h, hd]);
    let q = gb.g.transpose_(q, vec![0, 2, 1, 3]);
    let q = gb.g.reshape_(q, vec![b * h, nq, hd]);
    let k = gb.g.reshape_(k, vec![b, nk, h, hd]);
    let k = gb.g.transpose_(k, vec![0, 2, 3, 1]);
    let k = gb.g.reshape_(k, vec![b * h, hd, nk]);
    let scale = gb.shared("df.qscale", &[1], || vec![(HD as f32).powf(-0.5)]);
    let q = gb.g.mul(q, scale);
    let s = gb.g.mm(q, k);
    let s = gb.g.add(s, mask);
    let p = match sinks {
        Some(sk) => {
            // [b·H, q, 1] column of the head's sink scalar, softmax over it too.
            let col = gb.g.reshape_(sk, vec![1, h, 1, 1]);
            let col = gb.g.tile_(col, vec![b as usize, 1, nq as usize, 1]);
            let col = gb.g.reshape_(col, vec![b * h, nq, 1]);
            let s = gb.g.concat_(vec![col, s], 2);
            let p = gb.g.sm(s, -1);
            gb.g.narrow_(p, 2, 1, nk as usize)
        }
        None => gb.g.sm(s, -1),
    };
    let p = match keep {
        Some(k) => gb.g.mul(p, k),
        None => p,
    };
    let v = gb.g.reshape_(v, vec![b, nk, h, hd]);
    let v = gb.g.transpose_(v, vec![0, 2, 1, 3]);
    let v = gb.g.reshape_(v, vec![b * h, nk, hd]);
    let o = gb.g.mm(p, v);
    let o = gb.g.reshape_(o, vec![b, h, nq, hd]);
    let o = gb.g.transpose_(o, vec![0, 2, 1, 3]);
    gb.g.reshape_(o, vec![b * nq, h * hd])
}

struct Ctx {
    cos: NodeId,
    sin: NodeId,
    mask: NodeId,
    b: usize,
    n: usize,
    heads: usize,
    sinks: bool,
    /// Temporal self-attention: probabilities × keep `[q, k]`, no renormalizing.
    keep: Option<NodeId>,
}

/// One attention residual: `x + post_rms(W_o attn(rope W_q x̂, rope W_k s, W_v s))`
/// with `x̂ = pre_rms x` and `s = x̂` (self) or the source.
fn attn_block(
    gb: &mut Gb,
    x: NodeId,
    key: &str,
    c: &Ctx,
    source: Option<(NodeId, NodeId, usize)>,
) -> Result<NodeId> {
    let xn = rms(gb, x, &format!("{key}/pre_norm/scale"))?;
    let a = format!("{key}/attention");
    let q = dense(gb, xn, &format!("{a}/query_projection"), false)?;
    let q = gb.g.rope(q, c.cos, c.sin, HD);
    let (kv_in, kcos, ksin, nk, mask) = match source {
        Some((s, m, nk)) => (s, c.cos, c.sin, nk, m),
        None => (xn, c.cos, c.sin, c.n, c.mask),
    };
    let k = dense(gb, kv_in, &format!("{a}/key_projection"), false)?;
    let k = gb.g.rope(k, kcos, ksin, HD);
    let v = dense(gb, kv_in, &format!("{a}/value_projection"), false)?;
    let sinks = if c.sinks {
        let (s, _) = gb.take(&format!("{a}/sink_scalars"))?;
        Some(gb.constant(&format!("{a}/sink_scalars"), s, &[c.heads]))
    } else {
        None
    };
    let keep = if source.is_none() { c.keep } else { None };
    let o = attention(gb, q, k, v, mask, sinks, keep, c.b, c.n, nk, c.heads);
    let o = out_proj(gb, o, &format!("{key}/output_projection"))?;
    let o = rms(gb, o, &format!("{key}/post_norm/scale"))?;
    Ok(gb.g.add(x, o))
}

fn ffn_block(gb: &mut Gb, x: NodeId, key: &str) -> Result<NodeId> {
    let xn = rms(gb, x, &format!("{key}/pre_norm/scale"))?;
    let h = dense(gb, xn, &format!("{key}/ffn_layer1"), true)?;
    let h = gb.g.gelu_approx(h);
    let h = dense(gb, h, &format!("{key}/ffn_layer2"), true)?;
    let h = rms(gb, h, &format!("{key}/post_norm/scale"))?;
    Ok(gb.g.add(x, h))
}

fn build_encoder(gb: &mut Gb, t: usize) -> Result<()> {
    let mut x = gb.input("x", &[t, D]);
    let c = Ctx {
        cos: gb.input("cos", &[t, HD / 2]),
        sin: gb.input("sin", &[t, HD / 2]),
        mask: gb.input("bias", &[t, t]),
        b: 1,
        n: t,
        heads: HEADS,
        sinks: true,
        keep: None,
    };
    for l in 0..10 {
        let p = format!("{P}/encoder/body/transformer/x_layers_{l}");
        x = attn_block(gb, x, &format!("{p}/self_attention"), &c, None)?;
        x = ffn_block(gb, x, &format!("{p}/ffn"))?;
    }
    let y = layer_norm(gb, x, &format!("{P}/encoder/body/encoder_ln"))?;
    gb.g.set_outputs(vec![y]);
    Ok(())
}

fn build_temporal(gb: &mut Gb, t: usize) -> Result<()> {
    let mut x = gb.input("x", &[t, D]);
    let src = gb.input("source", &[t, D]);
    let c = Ctx {
        cos: gb.input("cos", &[t, HD / 2]),
        sin: gb.input("sin", &[t, HD / 2]),
        mask: gb.input("bias", &[t, t]),
        b: 1,
        n: t,
        heads: HEADS,
        sinks: true,
        keep: Some(gb.input("keep", &[t, t])),
    };
    for l in 0..10 {
        let p = format!("{P}/decoder/temporal_body/transformer/x_layers_{l}");
        x = attn_block(gb, x, &format!("{p}/self_attention"), &c, None)?;
        x = attn_block(
            gb,
            x,
            &format!("{p}/cross_attention"),
            &c,
            Some((src, c.mask, t)),
        )?;
        x = ffn_block(gb, x, &format!("{p}/ffn"))?;
    }
    gb.g.set_outputs(vec![x]);
    Ok(())
}

fn build_depth(gb: &mut Gb, frames: usize) -> Result<()> {
    let rows = frames * LEVELS;
    let x = gb.input("x", &[rows, D]);
    let b = format!("{P}/decoder/depth_body");
    let mut x = dense(gb, x, &format!("{b}/depth_input_adapter"), false)?;
    let cos = gb.input("cos", &[LEVELS, HD / 2]);
    let sin = gb.input("sin", &[LEVELS, HD / 2]);
    let cos = gb.g.tile_(cos, vec![frames, 1]);
    let sin = gb.g.tile_(sin, vec![frames, 1]);
    let c = Ctx {
        cos,
        sin,
        mask: gb.input("bias", &[LEVELS, LEVELS]),
        b: frames,
        n: LEVELS,
        heads: DEPTH_HEADS,
        sinks: false,
        keep: None,
    };
    for l in 0..6 {
        let p = format!("{b}/transformer/x_layers_{l}");
        x = attn_block(gb, x, &format!("{p}/self_attention"), &c, None)?;
        x = ffn_block(gb, x, &format!("{p}/ffn"))?;
    }
    let x = layer_norm(gb, x, &format!("{b}/final_ln"))?;
    let y = dense(gb, x, &format!("{b}/to_logits"), true)?;
    let cap = gb.shared("df.cap", &[1], || vec![30.0]);
    let inv = gb.shared("df.invcap", &[1], || vec![1.0 / 30.0]);
    let y = gb.g.mul(y, inv);
    let y = gb.g.tanh(y);
    let y = gb.g.mul(y, cap);
    gb.g.set_outputs(vec![y]);
    Ok(())
}

/// One attention residual for a single new row over `cap` cached rows plus
/// itself; returns the new `x` and the row's (RoPE'd) key and value.
#[allow(clippy::too_many_arguments)]
fn attn_step(
    gb: &mut Gb,
    x: NodeId,
    key: &str,
    rot: (NodeId, NodeId),
    past: (NodeId, NodeId),
    mask: NodeId,
    keep: Option<NodeId>,
    sinks: bool,
    heads: usize,
    cap: usize,
    source: Option<NodeId>,
) -> Result<(NodeId, NodeId, NodeId)> {
    let width = heads * HD;
    let xn = rms(gb, x, &format!("{key}/pre_norm/scale"))?;
    let a = format!("{key}/attention");
    let q = dense(gb, xn, &format!("{a}/query_projection"), false)?;
    let q = gb.g.rope(q, rot.0, rot.1, HD);
    let kv_in = source.unwrap_or(xn);
    let k = dense(gb, kv_in, &format!("{a}/key_projection"), false)?;
    let k = gb.g.rope(k, rot.0, rot.1, HD);
    let v = dense(gb, kv_in, &format!("{a}/value_projection"), false)?;
    let pk = gb.g.reshape_(past.0, vec![cap as i64, width as i64]);
    let pv = gb.g.reshape_(past.1, vec![cap as i64, width as i64]);
    let ka = gb.g.concat_(vec![pk, k], 0);
    let va = gb.g.concat_(vec![pv, v], 0);
    let sinks = if sinks {
        let (s, _) = gb.take(&format!("{a}/sink_scalars"))?;
        Some(gb.constant(&format!("{a}/sink_scalars"), s, &[heads]))
    } else {
        None
    };
    let o = attention(gb, q, ka, va, mask, sinks, keep, 1, 1, cap + 1, heads);
    let o = out_proj(gb, o, &format!("{key}/output_projection"))?;
    let o = rms(gb, o, &format!("{key}/post_norm/scale"))?;
    Ok((gb.g.add(x, o), k, v))
}

/// Layer `l` of a `[layers, cap, width]` cache input.
fn past_layer(gb: &mut Gb, c: NodeId, l: usize) -> NodeId {
    gb.g.narrow_(c, 0, l, 1)
}

fn build_encoder_step(gb: &mut Gb) -> Result<()> {
    let mut x = gb.input("x", &[1, D]);
    let rot = (gb.input("cos", &[1, HD / 2]), gb.input("sin", &[1, HD / 2]));
    let pk = gb.input("pk", &[LAYERS, WINDOW, D]);
    let pv = gb.input("pv", &[LAYERS, WINDOW, D]);
    let mask = gb.input("bias", &[1, WINDOW + 1]);
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    for l in 0..LAYERS {
        let p = format!("{P}/encoder/body/transformer/x_layers_{l}");
        let past = (past_layer(gb, pk, l), past_layer(gb, pv, l));
        let (y, k, v) = attn_step(
            gb,
            x,
            &format!("{p}/self_attention"),
            rot,
            past,
            mask,
            None,
            true,
            HEADS,
            WINDOW,
            None,
        )?;
        x = ffn_block(gb, y, &format!("{p}/ffn"))?;
        ks.push(k);
        vs.push(v);
    }
    let y = layer_norm(gb, x, &format!("{P}/encoder/body/encoder_ln"))?;
    let k = gb.g.concat_(ks, 0);
    let v = gb.g.concat_(vs, 0);
    gb.g.set_outputs(vec![y, k, v]);
    Ok(())
}

fn build_temporal_step(gb: &mut Gb) -> Result<()> {
    let mut x = gb.input("x", &[1, D]);
    let src = gb.input("source", &[1, D]);
    let rot = (gb.input("cos", &[1, HD / 2]), gb.input("sin", &[1, HD / 2]));
    let pk = gb.input("pk", &[LAYERS, WINDOW, D]);
    let pv = gb.input("pv", &[LAYERS, WINDOW, D]);
    let xk = gb.input("xk", &[LAYERS, WINDOW, D]);
    let xv = gb.input("xv", &[LAYERS, WINDOW, D]);
    let mask = gb.input("bias", &[1, WINDOW + 1]);
    let keep = gb.input("keep", &[1, WINDOW + 1]);
    let (mut ks, mut vs, mut xks, mut xvs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for l in 0..LAYERS {
        let p = format!("{P}/decoder/temporal_body/transformer/x_layers_{l}");
        let past = (past_layer(gb, pk, l), past_layer(gb, pv, l));
        let (y, k, v) = attn_step(
            gb,
            x,
            &format!("{p}/self_attention"),
            rot,
            past,
            mask,
            Some(keep),
            true,
            HEADS,
            WINDOW,
            None,
        )?;
        let past = (past_layer(gb, xk, l), past_layer(gb, xv, l));
        let (y, k2, v2) = attn_step(
            gb,
            y,
            &format!("{p}/cross_attention"),
            rot,
            past,
            mask,
            None,
            true,
            HEADS,
            WINDOW,
            Some(src),
        )?;
        x = ffn_block(gb, y, &format!("{p}/ffn"))?;
        ks.push(k);
        vs.push(v);
        xks.push(k2);
        xvs.push(v2);
    }
    let k = gb.g.concat_(ks, 0);
    let v = gb.g.concat_(vs, 0);
    let k2 = gb.g.concat_(xks, 0);
    let v2 = gb.g.concat_(xvs, 0);
    gb.g.set_outputs(vec![x, k, v, k2, v2]);
    Ok(())
}

fn build_depth_step(gb: &mut Gb) -> Result<()> {
    let cap = LEVELS - 1;
    let x = gb.input("x", &[1, D]);
    let b = format!("{P}/decoder/depth_body");
    let mut x = dense(gb, x, &format!("{b}/depth_input_adapter"), false)?;
    let rot = (gb.input("cos", &[1, HD / 2]), gb.input("sin", &[1, HD / 2]));
    let pk = gb.input("pk", &[DEPTH_LAYERS, cap, DEPTH_D]);
    let pv = gb.input("pv", &[DEPTH_LAYERS, cap, DEPTH_D]);
    let mask = gb.input("bias", &[1, cap + 1]);
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    for l in 0..DEPTH_LAYERS {
        let p = format!("{b}/transformer/x_layers_{l}");
        let past = (past_layer(gb, pk, l), past_layer(gb, pv, l));
        let (y, k, v) = attn_step(
            gb,
            x,
            &format!("{p}/self_attention"),
            rot,
            past,
            mask,
            None,
            false,
            DEPTH_HEADS,
            cap,
            None,
        )?;
        x = ffn_block(gb, y, &format!("{p}/ffn"))?;
        ks.push(k);
        vs.push(v);
    }
    let h = layer_norm(gb, x, &format!("{b}/final_ln"))?;
    let k = gb.g.concat_(ks, 0);
    let v = gb.g.concat_(vs, 0);
    gb.g.set_outputs(vec![h, k, v]);
    Ok(())
}
