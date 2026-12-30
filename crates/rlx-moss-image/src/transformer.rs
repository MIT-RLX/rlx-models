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

//! The single-stream diffusion transformer.
//!
//! The text tokens, the keys and values of the reference pictures and the denoising steps have
//! a graph each. Only the last runs more than once per picture; the others are freed after use.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, RopeStyle};
use rlx_ir::{DType, NodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};
use rlx_z_image::Checkpoint;
use rlx_z_image::graph::{Builder, Heads, run};

use crate::config::{TEXT_BLOCKS, TransformerConfig};
use crate::lora::{EMBEDDER, Lora};
use crate::text_encoder::Caption;

const EPS: f32 = 1e-6;
/// Shift, scale and gate of the attention, then of the feed-forward layer.
const MODULATIONS: usize = 6;

/// Blocks per graph for the reference pictures.
const REFERENCE_BLOCKS: usize = 2;

/// Soft-capped gated activation.
fn situ(b: &mut Builder, hidden: NodeId, gate: NodeId) -> NodeId {
    let capped = |b: &mut Builder, x: NodeId, cap: f32| {
        let (inner, outer) = (b.scalar(1.0 / cap), b.scalar(cap));
        let x = b.g.mul(x, inner);
        let x = b.g.tanh(x);
        b.g.mul(x, outer)
    };
    let open = b.g.sigmoid(gate);
    let gate = capped(b, gate, 4.0);
    let gate = b.g.mul(gate, open);
    let hidden = capped(b, hidden, 25.0);
    b.g.mul(gate, hidden)
}

/// `x · (1 + scale) + shift`
fn modulated(b: &mut Builder, x: NodeId, shift: NodeId, scale: NodeId) -> NodeId {
    let y = b.g.mul(x, scale);
    let x = b.g.add(x, y);
    b.g.add(x, shift)
}

/// `[cos, sin]` of the noise level, whose unit is a thousandth.
fn time_embedding(sigma: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let t = f64::from(sigma * 1000.0);
    let phase = |i: usize| t * 10_000f64.powf(-(i as f64) / half as f64);
    let cos = (0..half).map(|i| phase(i).cos() as f32);
    cos.chain((0..half).map(|i| phase(i).sin() as f32))
        .collect()
}

/// Rotary tables, `[tokens, head size / 2]`, of the positions (reference, sequence, row, column).
fn rope(c: &TransformerConfig, at: &[[f32; 4]]) -> [Vec<f32>; 2] {
    let n = c.head_dim() / 8;
    let bands: Vec<f32> = (0..n)
        .map(|i| 1.0 / (c.rope_base as f32).powf(i as f32 / n as f32))
        .collect();
    let phases: Vec<f32> = at
        .iter()
        .flatten()
        .flat_map(|p| bands.iter().map(move |b| p * b))
        .collect();
    [
        phases.iter().map(|p| p.cos()).collect(),
        phases.iter().map(|p| p.sin()).collect(),
    ]
}

/// Positions of a picture's tokens, with rows and columns counted from its middle.
fn grid(reference: usize, sequence: usize, [h, w]: [usize; 2]) -> Vec<[f32; 4]> {
    let middle = |i: usize, n: usize| i as f32 - (n - 1) as f32 / 2.0;
    let mut out = Vec::with_capacity(h * w);
    for r in 0..h {
        out.extend((0..w).map(|c| {
            let at = [reference, sequence].map(|v| v as f32);
            [at[0], at[1], middle(r, h), middle(c, w)]
        }));
    }
    out
}

/// `[channels, tokens]` to `[tokens, channels]` or, with the sizes swapped, back.
fn swapped(x: &[f32], outer: usize) -> Vec<f32> {
    let inner = x.len() / outer;
    let mut out = Vec::with_capacity(x.len());
    for i in 0..inner {
        out.extend((0..outer).map(|o| x[o * inner + i]));
    }
    out
}

/// A picture as the autoencoder encodes it, `[channels, h, w]`.
#[derive(Clone, Debug)]
pub struct Latent {
    pub size: [usize; 2],
    pub values: Vec<f32>,
}

/// Keys and values of the reference pictures for every block.
pub struct References {
    tokens: usize,
    /// Of each block, `[tokens, dim]`.
    states: Vec<[Vec<f32>; 2]>,
}

/// What the blocks of a graph have in common.
struct Shared {
    modulation: [NodeId; MODULATIONS],
    heads: Heads,
    mask: Option<NodeId>,
}

/// An open transformer.
pub struct Transformer {
    ck: Checkpoint,
    loras: Vec<Lora>,
    cfg: TransformerConfig,
    /// Channels of the latent image and the control maps.
    inputs: usize,
    device: Device,
}

impl Transformer {
    /// Open a directory with `config.json`, or a single file, whose settings follow from its
    /// tensors unless `cfg` is given.
    pub fn open(
        path: &Path,
        cfg: Option<TransformerConfig>,
        loras: Vec<Lora>,
        device: Device,
    ) -> Result<Self> {
        let prefixes = ["model.diffusion_model.", "diffusion_model."];
        let ck = Checkpoint::open(path, &prefixes, str::to_string)?;
        let json = path.join("config.json");
        let cfg = match cfg {
            Some(cfg) => cfg,
            None if json.is_file() => TransformerConfig::from_file(&json)?,
            None => TransformerConfig::infer(&ck)?,
        };
        let mut wider = Vec::new();
        for lora in &loras {
            wider.extend(lora.inputs()?);
        }
        ensure!(
            wider.len() < 2,
            "two LoRAs that replace the layer the latent image goes into"
        );
        let own = ck.shape(&format!("{EMBEDDER}.weight"))?.last().copied();
        let inputs = wider.first().copied().or(own).unwrap_or(0);
        let lc = cfg.latent_channels;
        ensure!(
            inputs >= lc && inputs.is_multiple_of(lc),
            "{EMBEDDER} takes {inputs} channels, a latent image has {lc}"
        );
        Ok(Self {
            ck,
            loras,
            cfg,
            inputs,
            device,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    /// Control maps the model takes next to the latent image.
    pub fn controls(&self) -> usize {
        self.inputs / self.cfg.latent_channels - 1
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
    }

    /// Tensors of the file that are not used, with the reason. An adapter must be used whole.
    pub fn unused(&self) -> Result<Vec<String>> {
        for lora in &self.loras {
            lora.all_used()?;
        }
        self.ck.unused(|name| match name {
            "rope.bands" => Some("rotary frequencies are computed"),
            _ if name.starts_with(EMBEDDER) => Some("replaced by the LoRA"),
            _ if name.ends_with(".comfy_attention.config") => Some("settings of ComfyUI"),
            _ => None,
        })
    }

    /// The linear layer `{layer}` with what the adapters add to it.
    fn linear(
        &self,
        b: &mut Builder,
        x: NodeId,
        layer: &str,
        rows: usize,
        bias: bool,
    ) -> Result<NodeId> {
        let y = b.linear(x, layer, rows, bias)?;
        self.adapted(b, x, y, layer)
    }

    fn adapted(&self, b: &mut Builder, x: NodeId, mut y: NodeId, layer: &str) -> Result<NodeId> {
        for lora in &self.loras {
            y = lora.add(b, x, y, layer)?;
        }
        Ok(y)
    }

    /// The layer that takes the latent image, `[1, tokens, channels]`.
    fn embedder(&self, b: &mut Builder, x: NodeId) -> Result<NodeId> {
        let dim = self.cfg.dim;
        for (i, lora) in self.loras.iter().enumerate() {
            if lora.inputs()?.is_some() {
                let mut y = lora.embedder(b, x, dim)?;
                for (j, other) in self.loras.iter().enumerate() {
                    if i != j {
                        y = other.add(b, x, y, EMBEDDER)?;
                    }
                }
                return Ok(y);
            }
        }
        self.linear(b, x, EMBEDDER, dim, true)
    }

    fn heads(&self, b: &mut Builder, tokens: usize) -> Heads {
        let half = self.cfg.head_dim() / 2;
        Heads {
            count: self.cfg.num_heads,
            dim: self.cfg.head_dim(),
            cos: b.input("cos", &[tokens, half]),
            sin: b.input("sin", &[tokens, half]),
            style: RopeStyle::NeoX,
        }
    }

    /// The text tokens, `[tokens, dim]`, of what the text encoder returned.
    pub fn embed_text(&self, caption: &Caption) -> Result<Vec<f32>> {
        let (c, n) = (&self.cfg, caption.len);
        ensure!(
            n > 0 && caption.states.len() == n * c.text_dim,
            "a prompt of {n} tokens in {} values",
            caption.states.len()
        );
        let mut builder = Builder::new("moss_image_text", &self.ck);
        let b = &mut builder;
        let x = b.input("states", &[1, n, c.text_dim]);
        let mut x = self.linear(b, x, "text_embedder.proj", c.dim, true)?;
        let heads = self.heads(b, n);
        for i in 0..TEXT_BLOCKS {
            let p = format!("text_embedder.blocks.{i}");
            let h = b.rms_norm(x, &format!("{p}.norm1.weight"), EPS)?;
            let qkv = self.linear(b, h, &format!("{p}.qkv"), 3 * c.dim, true)?;
            let [q, k, v] = [0, 1, 2].map(|i| b.g.narrow_(qkv, 2, i * c.dim, c.dim));
            let q = b.positioned(q, &format!("{p}.q_norm.weight"), EPS, &heads)?;
            let k = b.positioned(k, &format!("{p}.k_norm.weight"), EPS, &heads)?;
            let h = self.attend(b, [q, k, v], None);
            let h = self.linear(b, h, &format!("{p}.proj"), c.dim, true)?;
            x = b.g.add(x, h);
            let h = b.rms_norm(x, &format!("{p}.norm2.weight"), EPS)?;
            let up = self.linear(b, h, &format!("{p}.ffn_up"), c.ffn_dim, true)?;
            let gate = self.linear(b, h, &format!("{p}.ffn_gate"), c.ffn_dim, true)?;
            let h = situ(b, up, gate);
            let h = self.linear(b, h, &format!("{p}.ffn_down"), c.dim, true)?;
            x = b.g.add(x, h);
        }
        let x = b.own(x);
        let mut graph = builder
            .compile(self.device, vec![x])
            .context("text embedder")?;
        let at: Vec<_> = (0..n).map(|i| [0.0, i as f32, 0.0, 0.0]).collect();
        let [cos, sin] = rope(c, &at);
        let inputs: [(&str, &[f32]); 3] =
            [("states", &caption.states), ("cos", &cos), ("sin", &sin)];
        run(&mut graph, &inputs, n * c.dim)
    }

    fn attend(&self, b: &mut Builder, [q, k, v]: [NodeId; 3], mask: Option<NodeId>) -> NodeId {
        let (n, d) = (self.cfg.num_heads, self.cfg.head_dim());
        let out = Shape::new(&b.dims(q), DType::F32);
        match mask {
            Some(m) => b.g.attention(q, k, v, m, n, d, out),
            None => b.g.attention_kind(q, k, v, n, d, MaskKind::None, out),
        }
    }

    /// The time embedding and the modulation of the blocks.
    fn time(&self, b: &mut Builder) -> Result<(NodeId, [NodeId; MODULATIONS])> {
        let c = &self.cfg;
        let t = b.input("time", &[1, c.freq_dim]);
        let t = self.linear(b, t, "time_embedding.0", c.dim, true)?;
        let t = b.g.silu(t);
        let t = self.linear(b, t, "time_embedding.2", c.dim, true)?;
        let m = self.linear(b, t, "shared_block_modulation", MODULATIONS * c.dim, true)?;
        let parts = [0, 1, 2, 3, 4, 5].map(|i| b.g.narrow_(m, 1, i * c.dim, c.dim));
        Ok((t, parts))
    }

    /// Block `i`. `more` are keys and values that follow its own; `open` is multiplied with its
    /// gates. Returns the new tokens and the block's own keys and values.
    fn block(
        &self,
        b: &mut Builder,
        x: NodeId,
        i: usize,
        shared: &Shared,
        more: Option<[NodeId; 2]>,
        open: Option<NodeId>,
    ) -> Result<(NodeId, [NodeId; 2])> {
        let c = &self.cfg;
        let (heads, mut m) = (&shared.heads, shared.modulation);
        if let Some(open) = open {
            // A block with closed gates changes nothing.
            for gate in [2, 5] {
                m[gate] = b.g.mul(m[gate], open);
            }
        }
        let p = format!("layers.{i}");
        let h = b.rms_norm(x, &format!("{p}.norm1.weight"), EPS)?;
        let h = modulated(b, h, m[0], m[1]);
        let names = ["q", "k", "v"].map(|n| format!("{p}.proj.{n}"));
        // ComfyUI's files have the three in one matrix.
        let fused = format!("{p}.proj.qkv");
        let base = if self.ck.has(&format!("{fused}.weight")) {
            let all = self.linear(b, h, &fused, 3 * c.dim, false)?;
            [0, 1, 2].map(|i| b.g.narrow_(all, 2, i * c.dim, c.dim))
        } else {
            [
                b.linear(h, &names[0], c.dim, false)?,
                b.linear(h, &names[1], c.dim, false)?,
                b.linear(h, &names[2], c.dim, false)?,
            ]
        };
        let q = self.adapted(b, h, base[0], &names[0])?;
        let k = self.adapted(b, h, base[1], &names[1])?;
        let v = self.adapted(b, h, base[2], &names[2])?;
        let q = b.positioned(q, &format!("{p}.q_norm.weight"), EPS, heads)?;
        let k = b.positioned(k, &format!("{p}.k_norm.weight"), EPS, heads)?;
        let own = [k, v];
        let [k, v] = match more {
            Some([mk, mv]) => [b.g.concat_(vec![k, mk], 1), b.g.concat_(vec![v, mv], 1)],
            None => own,
        };
        let h = self.attend(b, [q, k, v], shared.mask);
        let h = self.linear(b, h, &format!("{p}.proj.o"), c.dim, false)?;
        let h = b.g.mul(h, m[2]);
        let x = b.g.add(x, h);
        let h = b.rms_norm(x, &format!("{p}.norm2.weight"), EPS)?;
        let h = modulated(b, h, m[3], m[4]);
        let h = self.linear(b, h, &format!("{p}.proj.ffn_up_gate"), 2 * c.ffn_dim, false)?;
        let [hidden, gate] = [0, 1].map(|i| b.g.narrow_(h, 2, i * c.ffn_dim, c.ffn_dim));
        let h = situ(b, hidden, gate);
        let h = self.linear(b, h, &format!("{p}.proj.ffn_down"), c.dim, false)?;
        let h = b.g.mul(h, m[5]);
        Ok((b.g.add(x, h), own))
    }

    /// Keys and values of reference pictures for the edit adapter: they see only each other, at
    /// time 0, so they are the same at every step.
    pub fn references(&self, pictures: &[Latent]) -> Result<References> {
        let c = &self.cfg;
        let lc = c.latent_channels;
        let (mut at, mut patches) = (Vec::new(), Vec::new());
        for (i, p) in pictures.iter().enumerate() {
            let [h, w] = p.size;
            ensure!(
                h > 0 && w > 0 && p.values.len() == lc * h * w,
                "a reference of {h}x{w} in {} values",
                p.values.len()
            );
            at.extend(grid(i + 1, 0, p.size));
            // A wider input layer also takes control maps, which references have none of.
            for token in swapped(&p.values, lc).chunks_exact(lc) {
                patches.extend_from_slice(token);
                patches.resize(patches.len() + self.inputs - lc, 0.0);
            }
        }
        let n = at.len();
        ensure!(n > 0, "no reference pictures");
        let [cos, sin] = rope(c, &at);
        let time = time_embedding(0.0, c.freq_dim);
        let mut states = Vec::with_capacity(c.num_layers);
        let mut tokens = patches;
        // What a graph returns is in memory twice until it is freed, so each has a few blocks.
        for first in (0..c.num_layers).step_by(REFERENCE_BLOCKS) {
            let end = (first + REFERENCE_BLOCKS).min(c.num_layers);
            let mut b = Builder::new("moss_image_references", &self.ck);
            let mut x = b.input("tokens", &[1, n, tokens.len() / n]);
            if first == 0 {
                x = self.embedder(&mut b, x)?;
            }
            let shared = Shared {
                heads: self.heads(&mut b, n),
                modulation: self.time(&mut b)?.1,
                mask: None,
            };
            let mut outputs = Vec::new();
            for i in first..end {
                let (next, own) = self.block(&mut b, x, i, &shared, None, None)?;
                x = next;
                outputs.extend(own.map(|t| b.own(t)));
            }
            if end < c.num_layers {
                outputs.push(b.own(x));
            }
            let mut graph = b.compile(self.device, outputs).context("references")?;
            let inputs: [(&str, &[f32]); 4] = [
                ("tokens", &tokens),
                ("time", &time),
                ("cos", &cos),
                ("sin", &sin),
            ];
            let mut out = graph.run(&inputs).into_iter();
            ensure!(
                out.as_slice().iter().all(|t| t.len() == n * c.dim),
                "the reference graph returned tensors of another size"
            );
            for _ in first..end {
                let (Some(k), Some(v)) = (out.next(), out.next()) else {
                    bail!("the reference graph is short");
                };
                states.push([k, v]);
            }
            tokens = out.next().unwrap_or_default();
        }
        Ok(References { tokens: n, states })
    }

    /// Compile the denoising step for latent images of `size` and texts of the lengths `texts`.
    /// The blocks `skippable` can be left out of a step.
    /// Takes `references`, which can be several GB, so that they are in memory once.
    pub fn denoiser(
        &self,
        size: [usize; 2],
        texts: &[usize],
        references: Option<References>,
        skippable: &[usize],
    ) -> Result<Denoiser> {
        let c = &self.cfg;
        let [h, w] = size;
        ensure!(h > 0 && w > 0, "a latent image of {h}x{w}");
        let text = texts.iter().copied().max().unwrap_or(0);
        ensure!(texts.iter().all(|&t| t > 0) && text > 0, "an empty prompt");
        if let Some(i) = skippable.iter().find(|&&i| i >= c.num_layers) {
            bail!("block {i} of {}", c.num_layers);
        }
        let masked = texts.iter().any(|&t| t != text);
        let (image, extra) = (h * w, references.as_ref().map_or(0, |r| r.tokens));
        let mut b = Builder::new("moss_image", &self.ck);
        let patches = b.input("patches", &[1, image, self.inputs]);
        let x = self.embedder(&mut b, patches)?;
        let tokens = b.input("text", &[1, text, c.dim]);
        let mut x = b.g.concat_(vec![x, tokens], 1);
        let (time, modulation) = self.time(&mut b)?;
        let shared = Shared {
            modulation,
            heads: self.heads(&mut b, image + text),
            mask: masked.then(|| b.input("seen", &[1, image + text + extra])),
        };
        let keep = (!skippable.is_empty()).then(|| b.input("keep", &[1, skippable.len()]));
        let mut states = references.into_iter().flat_map(|r| r.states);
        for i in 0..c.num_layers {
            let more = states.next();
            let more = more.map(|own| own.map(|t| b.values(t, &[1, extra, c.dim])));
            let at = skippable.iter().position(|&s| s == i);
            let open = keep.zip(at).map(|(k, at)| b.g.narrow_(k, 1, at, 1));
            (x, _) = self.block(&mut b, x, i, &shared, more, open)?;
        }
        let x = b.g.narrow_(x, 1, 0, image);
        let x = b.rms_norm(x, "final_norm_video.weight", EPS)?;
        let head = self.linear(&mut b, time, "video_head_modulation", 2 * c.dim, true)?;
        let [shift, scale] = [0, 1].map(|i| b.g.narrow_(head, 1, i * c.dim, c.dim));
        let x = modulated(&mut b, x, shift, scale);
        let x = self.linear(&mut b, x, "final_linear_video", c.latent_channels, false)?;
        let x = b.own(x);
        let graph = b.compile(self.device, vec![x]).context("transformer")?;
        Ok(Denoiser {
            cfg: c.clone(),
            graph,
            size,
            inputs: self.inputs,
            text,
            masked,
            extra,
            skippable: skippable.to_vec(),
        })
    }
}

/// One evaluation of the model.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    /// Latent image, `[channels, h, w]`.
    pub latent: &'a [f32],
    /// Control maps, `[controls · channels, h, w]`; empty for none.
    pub control: &'a [f32],
    /// Noise level, 1 to 0.
    pub sigma: f32,
    /// What [`Transformer::embed_text`] returned.
    pub text: &'a [f32],
    /// Blocks to leave out.
    pub skip: &'a [usize],
}

/// The compiled denoising step.
pub struct Denoiser {
    cfg: TransformerConfig,
    graph: CompiledGraph,
    size: [usize; 2],
    inputs: usize,
    text: usize,
    masked: bool,
    extra: usize,
    skippable: Vec<usize>,
}

impl Denoiser {
    /// The velocity, `[channels, h, w]`.
    pub fn predict(&mut self, s: &Step) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (lc, image) = (c.latent_channels, self.size[0] * self.size[1]);
        ensure!(
            s.latent.len() == lc * image,
            "a latent image of {} values, expected {}",
            s.latent.len(),
            lc * image
        );
        let more = (self.inputs - lc) * image;
        ensure!(
            s.control.is_empty() || s.control.len() == more,
            "control maps of {} values, the model takes {more}",
            s.control.len()
        );
        let len = s.text.len() / c.dim;
        ensure!(
            s.text.len() == len * c.dim
                && len > 0
                && (len == self.text || (self.masked && len < self.text)),
            "a text of {} values in a graph for {} tokens",
            s.text.len(),
            self.text
        );
        if let Some(i) = s.skip.iter().find(|i| !self.skippable.contains(i)) {
            bail!("the graph cannot leave out block {i}");
        }
        let mut channels = s.latent.to_vec();
        channels.extend_from_slice(s.control);
        channels.resize(self.inputs * image, 0.0);
        let patches = swapped(&channels, self.inputs);
        let mut text = s.text.to_vec();
        text.resize(self.text * c.dim, 0.0);
        let mut at = grid(0, len, self.size);
        at.extend((0..self.text).map(|i| [0.0, i as f32, 0.0, 0.0]));
        let [cos, sin] = rope(c, &at);
        let time = time_embedding(s.sigma, c.freq_dim);
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("patches", &patches),
            ("text", &text),
            ("time", &time),
            ("cos", &cos),
            ("sin", &sin),
        ];
        let mut seen = vec![1.0; image + self.text + self.extra];
        seen[image + len..image + self.text].fill(0.0);
        if self.masked {
            inputs.push(("seen", &seen));
        }
        let keep: Vec<f32> = self
            .skippable
            .iter()
            .map(|i| f32::from(u8::from(!s.skip.contains(i))))
            .collect();
        if !keep.is_empty() {
            inputs.push(("keep", &keep));
        }
        let y = run(&mut self.graph, &inputs, lc * image)?;
        Ok(swapped(&y, image))
    }
}
