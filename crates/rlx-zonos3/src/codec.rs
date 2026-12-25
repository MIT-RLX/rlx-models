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

//! The codec's decoder: frames of ten codes to 44.1 kHz samples.
//!
//! The network is causal: convolutions look back a few frames, attention a fixed number. One
//! graph of a few code frames is run again and again with what it has to remember, so a stream
//! gives the samples of a decode of the whole. What the graph makes are spectra;
//! [`crate::dsp::Synth`] turns them into samples.

use anyhow::{Context, Result, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{CodecConfig, Stage};
use crate::dsp::Synth;
use crate::graph::{Builder, MASKED, Table, rope_tables, run};
use crate::weights::Weights;

/// Taps of every ConvNeXt block's depthwise convolution.
const TAPS: usize = 7;
const CONVNEXT_EPS: f32 = 1e-6;
const STAGE_EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 10_000.0;

/// A codebook as vectors of the width the network wants, or as short codes and a projection.
struct Codebook {
    vectors: Table,
    /// `[out, codebook_dim]`.
    projection: Option<Vec<f32>>,
    bias: Vec<f32>,
}

impl Codebook {
    fn new(cfg: &CodecConfig, w: &Weights, name: &str, out: usize) -> Result<Self> {
        let size = cfg.codebook_size;
        let table = format!("codec.{name}.table");
        let (vectors, projection) = if w.has(&table) {
            (w.get(&table, &[size, out])?, None)
        } else {
            let dim = cfg.codebook_dim;
            let projection = w.f32(&format!("codec.{name}.proj"), &[out, dim])?;
            let codes = w.get(&format!("codec.{name}.codebook"), &[size, dim])?;
            (codes, Some(projection))
        };
        Ok(Self {
            vectors: Table::new(vectors)?,
            projection,
            bias: w.f32(&format!("codec.{name}.bias"), &[out])?,
        })
    }

    /// Add the vector of `code` to `out`.
    fn add(&self, code: i32, out: &mut [f32]) -> Result<()> {
        let code = usize::try_from(code).context("a negative code")?;
        for (o, b) in out.iter_mut().zip(&self.bias) {
            *o += b;
        }
        let Some(projection) = &self.projection else {
            return self.vectors.add_row(code, out);
        };
        let dim = projection.len() / out.len();
        let mut short = vec![0.0; dim];
        self.vectors.add_row(code, &mut short)?;
        for (o, w) in out.iter_mut().zip(projection.chunks_exact(dim)) {
            *o += w.iter().zip(&short).map(|(w, x)| w * x).sum::<f32>();
        }
        Ok(())
    }
}

/// The last keys and values of a stage's layer, `[context - 1, d_model]` each, the row for
/// position `p` at `p` modulo the length.
type Ring = [Vec<f32>; 2];

pub struct Decoder {
    cfg: CodecConfig,
    /// Code frames a run of the graph.
    frames: usize,
    graph: CompiledGraph,
    semantic: Codebook,
    residual: Vec<Codebook>,
    synth: Synth,
    /// What each depthwise convolution saw last.
    histories: Vec<Vec<f32>>,
    rings: Vec<Ring>,
    /// Code frames decoded.
    position: usize,
}

impl Decoder {
    /// Compile for `frames` code frames at a time.
    pub fn new(cfg: &CodecConfig, w: &Weights, frames: usize, device: Device) -> Result<Self> {
        let residual = (0..cfg.residual_codebooks)
            .map(|i| Codebook::new(cfg, w, &format!("res.{i}"), cfg.latent_dim))
            .collect::<Result<_>>()?;
        let filter = w.f32("codec.mixer", &[cfg.n_ffts.len(), cfg.fir_kernel])?;
        let span = 2 * cfg.resample_width + cfg.resample_orig;
        let kernel = w.f32("codec.resample", &[cfg.resample_new, span])?;
        let mut out = Self {
            frames,
            graph: build(cfg, w, frames)?.compile(device)?,
            semantic: Codebook::new(cfg, w, "sem", cfg.semantic_width)?,
            residual,
            synth: Synth::new(cfg, filter, &kernel),
            histories: Vec::new(),
            rings: Vec::new(),
            position: 0,
            cfg: cfg.clone(),
        };
        out.reset();
        Ok(out)
    }

    /// Code frames that take one run of the graph.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Start a new signal.
    pub fn reset(&mut self) {
        let cfg = &self.cfg;
        let width = cfg.stages.last().map_or(0, |s| s.d_model);
        self.histories = std::iter::repeat_n(cfg.semantic_width, cfg.semantic_depth)
            .chain(std::iter::repeat_n(width, cfg.head_depth))
            .map(|d| vec![0.0; (TAPS - 1) * d])
            .collect();
        self.rings = (cfg.stages.iter())
            .flat_map(|s| {
                let ring = vec![0.0; ring_rows(s) * s.d_model];
                std::iter::repeat_n([ring.clone(), ring], s.layers)
            })
            .collect();
        self.position = 0;
        self.synth.reset();
    }

    /// Decode the next frames, `[n, codebooks]`. Returns the samples that no later frame changes.
    pub fn push(&mut self, codes: &[i32]) -> Result<Vec<f32>> {
        let books = 1 + self.residual.len();
        if !codes.len().is_multiple_of(books) {
            bail!("{} codes in frames of {books}", codes.len());
        }
        if (codes.iter()).any(|&c| c < 0 || c as usize >= self.cfg.codebook_size) {
            bail!(
                "a code is outside the codebook of {}",
                self.cfg.codebook_size
            );
        }
        let mut out = Vec::new();
        for part in codes.chunks(self.frames * books) {
            out.extend(self.run(part)?);
        }
        Ok(out)
    }

    /// The samples still missing after the last frame.
    pub fn finish(&mut self) -> Vec<f32> {
        self.synth.finish()
    }

    fn run(&mut self, codes: &[i32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (books, n) = (
            1 + self.residual.len(),
            codes.len() / (1 + self.residual.len()),
        );
        let mut semantic = vec![0.0; self.frames * cfg.semantic_width];
        let mut residual = vec![0.0; self.frames * cfg.latent_dim];
        for (i, frame) in codes.chunks_exact(books).enumerate() {
            let row = &mut semantic[i * cfg.semantic_width..][..cfg.semantic_width];
            self.semantic.add(frame[0], row)?;
            let row = &mut residual[i * cfg.latent_dim..][..cfg.latent_dim];
            for (&code, book) in frame[1..].iter().zip(&self.residual) {
                book.add(code, row)?;
            }
        }

        // The stages run at one, two, four … times the rate of the code frames.
        let tables: Vec<[Vec<f32>; 3]> = (cfg.stages.iter().enumerate())
            .map(|(i, s)| {
                let (at, rows) = (self.position << i, self.frames << i);
                let [cos, sin] = rope_tables(at, rows, s.d_model / s.heads, ROPE_THETA);
                [cos, sin, stage_mask(s, at, rows)]
            })
            .collect();
        let names: Vec<[String; 3]> = (0..cfg.stages.len())
            .map(|i| ["cos", "sin", "mask"].map(|n| format!("{n}{i}")))
            .collect();
        let histories: Vec<String> = (0..self.histories.len())
            .map(|i| format!("history{i}"))
            .collect();
        let rings: Vec<[String; 2]> = (0..self.rings.len())
            .map(|i| ["k", "v"].map(|n| format!("{n}{i}")))
            .collect();
        let mut inputs: Vec<(&str, &[f32])> =
            vec![("semantic", &semantic), ("residual", &residual)];
        for (names, values) in names.iter().zip(&tables) {
            inputs.extend(names.iter().zip(values).map(|(n, v)| (&n[..], &v[..])));
        }
        inputs.extend((histories.iter().zip(&self.histories)).map(|(n, v)| (&n[..], &v[..])));
        for (names, ring) in rings.iter().zip(&self.rings) {
            inputs.extend(names.iter().zip(ring).map(|(n, v)| (&n[..], &v[..])));
        }
        let count = 1 + histories.len() + 2 * rings.len();
        let mut out = run(&mut self.graph, &inputs, count)?.into_iter();
        let mut next = || out.next().context("a graph's output");
        let spectra = next()?;
        if spectra.iter().any(|x| !x.is_finite()) {
            bail!("the codec gave a value that is not finite");
        }

        for (i, history) in self.histories.iter_mut().enumerate() {
            let seen = next()?;
            let d = history.len() / (TAPS - 1);
            let rows = match i < cfg.semantic_depth {
                true => n,
                false => n * cfg.head_frames(),
            };
            history.copy_from_slice(&seen[rows * d..][..(TAPS - 1) * d]);
        }
        let layers = (cfg.stages.iter().enumerate())
            .flat_map(|(i, s)| std::iter::repeat_n((i, s), s.layers));
        for ((i, s), ring) in layers.zip(&mut self.rings) {
            let (d, at) = (s.d_model, self.position << i);
            for part in ring {
                let new = next()?;
                for (j, row) in new.chunks_exact(d).take(n << i).enumerate() {
                    // A context of one row keeps nothing.
                    if ring_rows(s) > 0 {
                        let to = (at + j) % ring_rows(s) * d;
                        part[to..to + d].copy_from_slice(row);
                    }
                }
            }
        }
        self.position += n;
        let width: usize = cfg.n_ffts.iter().map(|n| n + 2).sum();
        Ok(self.synth.push(&spectra[..n * cfg.head_frames() * width]))
    }
}

/// Rows of the past a stage's query can see.
fn ring_rows(s: &Stage) -> usize {
    s.context - 1
}

/// The bias that lets each of `rows` queries from position `at` on see itself and the
/// `context - 1` rows before it, over the ring and then the queries' own rows.
fn stage_mask(s: &Stage, at: usize, rows: usize) -> Vec<f32> {
    let ring = ring_rows(s);
    let mut mask = vec![MASKED; rows * (ring + rows)];
    for (i, line) in mask.chunks_exact_mut(ring + rows).enumerate() {
        let query = at + i;
        for key in (query + 1).saturating_sub(s.context)..at {
            line[key % ring] = 0.0;
        }
        let own = (i + 1).saturating_sub(s.context);
        line[ring + own..=ring + i].fill(0.0);
    }
    mask
}

/// The network for `frames` code frames.
///
/// Inputs: `semantic` and `residual`, the summed code vectors; `cos`, `sin` and `mask` of each
/// stage; `history` of each depthwise convolution; `k` and `v` of each attention layer.
///
/// Outputs: the head's spectra, then for each convolution its input with the history, then the
/// new keys and values of each layer.
fn build<'w, 'a>(cfg: &CodecConfig, w: &'w Weights<'a>, frames: usize) -> Result<Builder<'w, 'a>> {
    let mut b = Builder::new("zonos3_codec", w);
    let mut histories = Vec::new();
    let x = b.input("semantic", &[frames, cfg.semantic_width]);
    let residual = b.input("residual", &[frames, cfg.latent_dim]);
    let mut x = x;
    for i in 0..cfg.semantic_depth {
        let name = format!("codec.sem_head.{i}");
        x = convnext(&mut b, x, &name, cfg.semantic_hidden, &mut histories)?;
    }
    let x = b.affine(x, "codec.sem_head.out", cfg.latent_dim)?;
    let mut x = b.g.add(x, residual);

    let mut kv = Vec::new();
    for (i, s) in cfg.stages.iter().enumerate() {
        if i > 0 {
            // Each row becomes two of half the width.
            let d = b.dims(x);
            x = b.reshape(x, &[d[0], d[1] / 2, 2]);
            x = b.g.transpose_(x, vec![0, 2, 1]);
            x = b.reshape(x, &[2 * d[0], d[1] / 2]);
        }
        x = stage(&mut b, x, i, s, &mut kv)?;
    }

    for i in 0..cfg.head_depth {
        let name = format!("codec.head.{i}");
        x = convnext(&mut b, x, &name, cfg.head_hidden, &mut histories)?;
    }
    let x = b.layer_norm(x, "codec.head.norm", CONVNEXT_EPS)?;
    let outs = (cfg.n_ffts.iter().enumerate())
        .map(|(i, n)| b.affine(x, &format!("codec.head.out.{i}"), n + 2))
        .collect::<Result<Vec<_>>>()?;
    let spectra = match outs[..] {
        [one] => one,
        _ => b.g.concat_(outs, 1),
    };
    let outputs = [spectra].into_iter().chain(histories).chain(kv).collect();
    b.g.set_outputs(outputs);
    Ok(b)
}

/// A causal ConvNeXt block over `[rows, width]`.
fn convnext(
    b: &mut Builder,
    x: NodeId,
    name: &str,
    hidden: usize,
    histories: &mut Vec<NodeId>,
) -> Result<NodeId> {
    let (rows, width) = (b.dims(x)[0], b.dims(x)[1]);
    let history = b.input(&format!("history{}", histories.len()), &[TAPS - 1, width]);
    let seen = b.g.concat_(vec![history, x], 0);
    let y = b.depthwise(seen, &format!("{name}.dw.weight"), rows)?;
    let bias = b.param(&format!("{name}.dw.bias"), &[width])?;
    let y = b.g.add(y, bias);
    let y = b.layer_norm(y, &format!("{name}.norm"), CONVNEXT_EPS)?;
    let y = b.affine(y, &format!("{name}.pw1"), hidden)?;
    let y = b.g.gelu(y);
    let y = b.affine(y, &format!("{name}.pw2"), width)?;
    histories.push(b.own(seen));
    Ok(b.g.add(x, y))
}

/// A transformer over `[rows, input]` with a sliding window of the past.
fn stage(b: &mut Builder, x: NodeId, i: usize, s: &Stage, kv: &mut Vec<NodeId>) -> Result<NodeId> {
    let rows = b.dims(x)[0];
    let (d, ring, half) = (s.d_model, ring_rows(s), s.d_model / s.heads / 2);
    let cos = b.input(&format!("cos{i}"), &[rows, 1, half]);
    let sin = b.input(&format!("sin{i}"), &[rows, 1, half]);
    let mask = b.input(&format!("mask{i}"), &[rows, ring + rows]);
    let mut x = b.linear(x, &format!("codec.stage.{i}.in"), d)?;
    for l in 0..s.layers {
        let name = |part: &str| format!("codec.stage.{i}.{l}.{part}");
        let y = b.layer_norm(x, &name("norm1"), STAGE_EPS)?;
        let qkv = b.linear(y, &name("qkv"), 3 * d)?;
        let turned = |b: &mut Builder, at: usize| {
            let part = b.g.narrow_(qkv, 1, at * d, d);
            let part = b.reshape(part, &[rows, s.heads, 2 * half]);
            let part = b.rope(part, cos, sin);
            b.reshape(part, &[rows, d])
        };
        let (q, k) = (turned(b, 0), turned(b, 1));
        let v = b.g.narrow_(qkv, 1, 2 * d, d);
        let layer = kv.len() / 2;
        let (all_k, all_v) = if ring > 0 {
            let old_k = b.input(&format!("k{layer}"), &[ring, d]);
            let old_v = b.input(&format!("v{layer}"), &[ring, d]);
            (
                b.g.concat_(vec![old_k, k], 0),
                b.g.concat_(vec![old_v, v], 0),
            )
        } else {
            (k, v)
        };
        kv.extend([b.own(k), b.own(v)]);
        let y = b.attention(q, all_k, all_v, mask, s.heads);
        let y = b.linear(y, &name("wo"), d)?;
        let scale = b.param(&name("attn_scale"), &[d])?;
        let y = b.g.mul(y, scale);
        x = b.g.add(x, y);

        let y = b.layer_norm(x, &name("norm2"), STAGE_EPS)?;
        let y = b.linear(y, &name("ffn1"), s.ffn)?;
        let y = b.g.gelu(y);
        let y = b.linear(y, &name("ffn2"), d)?;
        let scale = b.param(&name("ffn_scale"), &[d])?;
        let y = b.g.mul(y, scale);
        x = b.g.add(x, y);
    }
    match s.output {
        Some(out) => b.linear(x, &format!("codec.stage.{i}.out"), out),
        None => Ok(x),
    }
}
