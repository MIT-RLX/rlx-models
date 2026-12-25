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

//! Z-Image-Turbo text-to-image generation (6B diffusion transformer, 8 steps) on RLX.
//! The diffusion transformer: one stream of text, picture and noise tokens.
//!
//! Text and the pictures to edit see neither the noise nor the time, so their keys and values are
//! computed once ([`Prefix`]), by a graph of their own that is dropped before the one of the
//! steps is compiled: the weights are in memory once.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, RopeStyle};
use rlx_ir::{DType, NodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::graph::{Builder, Heads, Mask};
use rlx_z_image::text_encoder::Caption;

use crate::config::TransformerConfig;

/// Size of the sinusoidal embedding of the time.
const TIME_DIM: usize = 256;
const ROPE_THETA: f32 = 10_000.0;
/// Tokens of a picture for each of its tokens in the text encoder.
const PER_SLOT: usize = 4;

/// A run of the sequence before the noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// So many tokens of text.
    Text(usize),
    /// A picture of `[height, width]` latent pixels.
    Image([usize; 2]),
}

impl Part {
    fn len(self) -> usize {
        match self {
            Self::Text(n) => n,
            Self::Image([h, w]) => h * w,
        }
    }

    /// Its tokens in the text encoder.
    fn slots(self) -> usize {
        match self {
            Self::Text(n) => n,
            Self::Image([h, w]) => h * w / PER_SLOT,
        }
    }
}

/// The keys and values of what comes before the noise, for every layer.
#[derive(Clone, Debug)]
pub struct Prefix {
    len: usize,
    /// Where the noise is on the time axis.
    position: i64,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// What the graph of the steps is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Size {
    prefix: usize,
    image: [usize; 2],
    /// Some prefixes are shorter.
    masked: bool,
}

/// An open transformer.
pub struct Transformer {
    ck: Checkpoint,
    cfg: TransformerConfig,
    device: Device,
    time: Option<CompiledGraph>,
    steps: Option<(Size, CompiledGraph)>,
}

fn keep(name: &str) -> String {
    name.to_string()
}

impl Transformer {
    /// Open a directory with `config.json`, or a single file, whose settings follow from its
    /// tensors.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &["model.diffusion_model.", "diffusion_model."], keep)?;
        let json = path.join("config.json");
        let cfg = if json.is_file() {
            TransformerConfig::from_file(&json)?
        } else {
            TransformerConfig::infer(&ck)?
        };
        Ok(Self {
            ck,
            cfg,
            device,
            time: None,
            steps: None,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
        (self.time, self.steps) = (None, None);
    }

    /// The factors of the blocks and of the last norm at the time `t` (1 is noise).
    fn modulation(&mut self, t: f32) -> Result<[Vec<f32>; 2]> {
        let dim = self.cfg.dim();
        if self.time.is_none() {
            let mut b = Builder::new("qwen_image_time", &self.ck);
            let x = b.input("time", &[1, TIME_DIM]);
            let name = "time_text_embed.timestep_embedder";
            let x = b.linear(x, &format!("{name}.linear_1"), dim, false)?;
            let x = b.g.silu(x);
            let x = b.linear(x, &format!("{name}.linear_2"), dim, false)?;
            let x = b.g.silu(x);
            let blocks = b.linear(x, "modulation.1", 4 * dim, false)?;
            let last = b.linear(x, "norm_out.linear", dim, false)?;
            let outputs = vec![b.own(blocks), b.own(last)];
            self.time = Some(b.compile(self.device, outputs).context("time embedding")?);
        }
        let graph = self.time.as_mut().context("time embedding")?;
        run(graph, &[("time", &time_embedding(t))], &[4 * dim, dim])?
            .try_into()
            .map_err(|_| anyhow::anyhow!("time embedding"))
    }

    /// The keys and values of each prompt. The states of the text encoder in `captions` are those
    /// of the text in `parts` and of the pictures between them, of which `latents` are the
    /// `[tokens, channels]`, one after the other. Prompts may differ in their last text only.
    pub fn prefixes(
        &mut self,
        prompts: &[(&Caption, &[Part])],
        latents: &[f32],
    ) -> Result<Vec<Prefix>> {
        // The graph of the steps would hold the weights a second time.
        self.steps = None;
        let c = self.cfg.clone();
        let longest = prompts
            .iter()
            .max_by_key(|(_, parts)| parts.last().map(|p| p.len()));
        let Some(&(_, parts)) = longest else {
            return Ok(Vec::new());
        };
        ensure!(
            matches!(parts.last(), Some(Part::Text(n)) if *n > 0),
            "a prompt must end in text"
        );
        for (caption, own) in prompts {
            let slots: usize = own.iter().map(|p| p.slots()).sum();
            ensure!(
                caption.states.len() == slots * c.context_dim && caption.len == slots,
                "the text encoder gave {} values for {slots} tokens of {}",
                caption.states.len(),
                c.context_dim
            );
            ensure!(
                own.len() == parts.len()
                    && own[..own.len() - 1] == parts[..parts.len() - 1]
                    && matches!(own.last(), Some(Part::Text(n)) if *n > 0),
                "prompts must have the same pictures"
            );
        }
        let images: usize = parts
            .iter()
            .filter(|p| matches!(p, Part::Image(_)))
            .map(|p| p.len())
            .sum();
        ensure!(
            latents.len() == images * c.in_channels,
            "{} values for {images} picture tokens",
            latents.len()
        );
        let len: usize = parts.iter().map(|p| p.len()).sum();
        let slots: usize = parts.iter().map(|p| p.slots()).sum();
        let [blocks, _] = self.modulation(0.0)?;
        let (at, _) = positions(parts);
        let (cos, sin) = rope(&c, &at);

        let (b, outputs) = self.build_prefix(parts)?;
        let mut graph = b.compile(self.device, outputs).context("transformer")?;
        let sizes = vec![len * c.dim(); 2 * c.n_layers];
        let mut out = Vec::with_capacity(prompts.len());
        for (caption, own) in prompts {
            let mut states = caption.states.clone();
            // No token sees a later text, so what follows a shorter one does not matter.
            states.resize(slots * c.context_dim, 0.0);
            let mut inputs = vec![
                ("text", &states[..]),
                ("blocks", &blocks),
                ("cos", &cos),
                ("sin", &sin),
            ];
            if images > 0 {
                inputs.push(("latents", latents));
            }
            let mut keys = run(&mut graph, &inputs, &sizes)?;
            let own_len: usize = own.iter().map(|p| p.len()).sum();
            for v in &mut keys {
                v.truncate(own_len * c.dim());
                v.shrink_to_fit();
            }
            let values = keys.split_off(c.n_layers);
            out.push(Prefix {
                len: own_len,
                position: positions(own).1,
                keys,
                values,
            });
        }
        Ok(out)
    }

    fn build_prefix(&self, parts: &[Part]) -> Result<(Builder<'_>, Vec<NodeId>)> {
        let c = &self.cfg;
        let dim = c.dim();
        let len: usize = parts.iter().map(|p| p.len()).sum();
        let slots: usize = parts.iter().map(|p| p.slots()).sum();
        let images: usize = parts
            .iter()
            .filter(|p| matches!(p, Part::Image(_)))
            .map(|p| p.len())
            .sum();
        let mut b = Builder::new("qwen_image_prefix", &self.ck);
        let text = b.input("text", &[1, slots, c.context_dim]);
        let text = self.text_in(&mut b, text)?;
        let pictures = match images {
            0 => None,
            n => {
                let x = b.input("latents", &[1, n, c.in_channels]);
                Some(b.linear(x, "img_in", dim, false)?)
            }
        };
        let (mut slot, mut pixel) = (0, 0);
        let mut runs = Vec::with_capacity(parts.len());
        for part in parts {
            match (part, pictures) {
                (Part::Image(_), Some(x)) => {
                    runs.push(b.g.narrow_(x, 1, pixel, part.len()));
                    pixel += part.len();
                }
                _ if part.len() > 0 => runs.push(b.g.narrow_(text, 1, slot, part.len())),
                _ => {}
            }
            slot += part.slots();
        }
        let mut x = match runs[..] {
            [one] => one,
            _ => b.g.concat_(runs, 1),
        };

        let blocks = b.input("blocks", &[1, 4 * dim]);
        let heads = self.heads(&mut b, len);
        // Text after a picture sees all before it and the text up to itself.
        let mut masks = Vec::with_capacity(parts.len());
        let mut start = 0;
        for part in parts {
            let n = part.len();
            masks.push(match part {
                Part::Text(_) if start > 0 && n > 0 => {
                    let mut m = vec![0f32; n * (start + n)];
                    for q in 0..n {
                        m[q * (start + n) + start + q + 1..(q + 1) * (start + n)].fill(-1e9);
                    }
                    let m = b.values(m, &[1, 1, n, start + n]);
                    Some(b.expand(m, &[1, c.n_heads, n, start + n]))
                }
                _ => None,
            });
            start += n;
        }

        let (mut keys, mut values) = (Vec::new(), Vec::new());
        let ones = self.ones(&mut b);
        for i in 0..c.n_layers {
            let name = format!("transformer_blocks.{i}");
            let h = scaled_norm(&mut b, x, ones, c.eps, blocks, 0);
            let (q, k, v) = self.qkv(&mut b, h, &name, &heads, i + 1 < c.n_layers)?;
            keys.push(b.own(k));
            values.push(b.own(v));
            let Some(q) = q else { break };
            let mut out = Vec::with_capacity(parts.len());
            let mut start = 0;
            for (part, mask) in parts.iter().zip(&masks) {
                let n = part.len();
                if n == 0 {
                    continue;
                }
                let own = b.g.narrow_(q, 1, start, n);
                let seen = [k, v].map(|x| b.g.narrow_(x, 1, 0, start + n));
                let shape = Shape::new(&[1, n, dim], DType::F32);
                let (count, size) = (c.n_heads, c.head_dim);
                out.push(match (part, mask) {
                    (_, Some(m)) => {
                        b.g.attention_bias(own, seen[0], seen[1], *m, count, size, shape)
                    }
                    (Part::Text(_), None) => {
                        let kind = MaskKind::Causal;
                        b.g.attention_kind(own, seen[0], seen[1], count, size, kind, shape)
                    }
                    (Part::Image(_), None) => {
                        let kind = MaskKind::None;
                        b.g.attention_kind(own, seen[0], seen[1], count, size, kind, shape)
                    }
                });
                start += n;
            }
            let y = match out[..] {
                [one] => one,
                _ => b.g.concat_(out, 1),
            };
            x = self.rest(&mut b, x, y, &name, ones, blocks)?;
        }
        keys.append(&mut values);
        Ok((b, keys))
    }

    /// The graph for steps of an image of `[height, width]` latent pixels after any of
    /// `prefixes`.
    pub fn prepare(&mut self, image: [usize; 2], prefixes: &[Prefix]) -> Result<()> {
        let longest = prefixes.iter().map(|p| p.len).max().context("no prompt")?;
        let size = Size {
            prefix: longest,
            image,
            masked: prefixes.iter().any(|p| p.len < longest),
        };
        self.compile_steps(size)
    }

    fn compile_steps(&mut self, size: Size) -> Result<()> {
        if self.steps.as_ref().is_some_and(|(s, _)| *s == size) {
            return Ok(());
        }
        self.steps = None;
        let (b, out) = self.build_steps(size)?;
        let graph = b.compile(self.device, vec![out]).context("transformer")?;
        self.steps = Some((size, graph));
        Ok(())
    }

    fn build_steps(&self, size: Size) -> Result<(Builder<'_>, NodeId)> {
        let c = &self.cfg;
        let dim = c.dim();
        let n = size.image[0] * size.image[1];
        let mut b = Builder::new("qwen_image", &self.ck);
        let x = b.input("latents", &[1, n, c.in_channels]);
        let mut x = b.linear(x, "img_in", dim, false)?;
        let blocks = b.input("blocks", &[1, 4 * dim]);
        let last = b.input("last", &[1, dim]);
        let heads = self.heads(&mut b, n);
        let mask = match size.masked {
            true => Mask::Keys(b.input("seen", &[1, size.prefix + n])),
            false => Mask::All,
        };
        let ones = self.ones(&mut b);
        for i in 0..c.n_layers {
            let name = format!("transformer_blocks.{i}");
            let h = scaled_norm(&mut b, x, ones, c.eps, blocks, 0);
            let (q, k, v) = self.qkv(&mut b, h, &name, &heads, true)?;
            let q = q.context("queries")?;
            let [k, v] = [("k", k), ("v", v)].map(|(what, own)| {
                let before = b.input(&format!("{what}{i}"), &[1, size.prefix, dim]);
                b.g.concat_(vec![before, own], 1)
            });
            let shape = Shape::new(&[1, n, dim], DType::F32);
            let (count, head) = (c.n_heads, c.head_dim);
            let y = match mask {
                Mask::Keys(m) => b.g.attention(q, k, v, m, count, head, shape),
                _ => {
                    b.g.attention_kind(q, k, v, count, head, MaskKind::None, shape)
                }
            };
            x = self.rest(&mut b, x, y, &name, ones, blocks)?;
        }
        let x = scaled_norm(&mut b, x, ones, c.eps, last, 0);
        let x = b.linear(x, "proj_out", c.out_channels, false)?;
        let x = b.own(x);
        Ok((b, x))
    }

    /// The velocity of the latent image `[tokens, channels]` at the time `t` (1 is noise).
    pub fn predict(
        &mut self,
        latents: &[f32],
        image: [usize; 2],
        t: f32,
        prefix: &Prefix,
    ) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let (n, dim) = (image[0] * image[1], c.dim());
        ensure!(
            n > 0 && latents.len() == n * c.in_channels,
            "{} latent values for {image:?}",
            latents.len()
        );
        ensure!(prefix.keys.len() == c.n_layers, "a prefix of another model");
        let room = self.steps.as_ref().map(|(s, _)| *s);
        let room = room.filter(|s| {
            s.image == image && (s.prefix == prefix.len || s.masked && s.prefix > prefix.len)
        });
        let size = room.unwrap_or(Size {
            prefix: prefix.len,
            image,
            masked: false,
        });
        let [blocks, last] = self.modulation(t)?;
        self.compile_steps(size)?;
        let (cos, sin) = rope(&c, &grid(image, prefix.position));

        // A shorter prefix is filled up with keys that are not seen.
        let padded: Vec<Vec<f32>>;
        let all = prefix.keys.iter().chain(&prefix.values);
        let kv: Vec<&[f32]> = if prefix.len == size.prefix {
            all.map(Vec::as_slice).collect()
        } else {
            padded = all
                .map(|v| {
                    let mut v = v.clone();
                    v.resize(size.prefix * dim, 0.0);
                    v
                })
                .collect();
            padded.iter().map(Vec::as_slice).collect()
        };
        let names: Vec<String> = ["k", "v"]
            .iter()
            .flat_map(|what| (0..c.n_layers).map(move |i| format!("{what}{i}")))
            .collect();
        let mut inputs = vec![
            ("latents", latents),
            ("blocks", &blocks),
            ("last", &last),
            ("cos", &cos),
            ("sin", &sin),
        ];
        inputs.extend(names.iter().map(String::as_str).zip(kv));
        let seen: Vec<f32>;
        if size.masked {
            seen = (0..size.prefix + n)
                .map(|i| f32::from(u8::from(i < prefix.len || i >= size.prefix)))
                .collect();
            inputs.push(("seen", &seen));
        }
        let (_, graph) = self.steps.as_mut().context("transformer")?;
        let mut out = run(graph, &inputs, &[n * c.out_channels])?;
        out.pop().context("transformer")
    }

    /// Tensors of the file that are not used, with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| {
            let hint = name.ends_with(".comfy_attention.config");
            hint.then_some("a choice of ComfyUI's how to compute attention")
        })
    }

    fn text_in(&self, b: &mut Builder, x: NodeId) -> Result<NodeId> {
        let c = &self.cfg;
        // The scale of this norm is stored less one.
        let scale = self
            .ck
            .floats("txt_in.text_norm.weight", &[c.context_dim])?;
        let scale = scale.into_iter().map(|v| v + 1.0).collect();
        let scale = b.values(scale, &[c.context_dim]);
        let zero = b.values(vec![0.0; c.context_dim], &[c.context_dim]);
        let x = b.g.rms_norm(x, scale, zero, c.eps);
        let x = b.linear(x, "txt_in.in_layer", c.dim(), false)?;
        let x = b.g.gelu_approx(x);
        b.linear(x, "txt_in.out_layer", c.dim(), false)
    }

    fn heads(&self, b: &mut Builder, len: usize) -> Heads {
        let half = self.cfg.head_dim / 2;
        Heads {
            count: self.cfg.n_heads,
            dim: self.cfg.head_dim,
            cos: b.input("cos", &[len, half]),
            sin: b.input("sin", &[len, half]),
            style: RopeStyle::GptJ,
        }
    }

    /// Scale and shift of a norm that has none.
    fn ones(&self, b: &mut Builder) -> [NodeId; 2] {
        let dim = self.cfg.dim();
        [1.0, 0.0].map(|v| b.values(vec![v; dim], &[dim]))
    }

    /// Queries (if they are wanted), keys and values, with their norms and positions.
    fn qkv(
        &self,
        b: &mut Builder,
        x: NodeId,
        block: &str,
        heads: &Heads,
        queries: bool,
    ) -> Result<(Option<NodeId>, NodeId, NodeId)> {
        let (a, dim) = (format!("{block}.attn"), self.cfg.dim());
        let mut turned = |what: &str| -> Result<NodeId> {
            let y = b.linear(x, &format!("{a}.to_{what}"), dim, false)?;
            b.positioned(y, &format!("{a}.norm_{what}.weight"), self.cfg.eps, heads)
        };
        let q = queries.then(|| turned("q")).transpose()?;
        let k = turned("k")?;
        let v = b.linear(x, &format!("{a}.to_v"), dim, false)?;
        Ok((q, k, v))
    }

    /// A block after its attention `y`.
    fn rest(
        &self,
        b: &mut Builder,
        x: NodeId,
        y: NodeId,
        block: &str,
        ones: [NodeId; 2],
        factors: NodeId,
    ) -> Result<NodeId> {
        let c = &self.cfg;
        let dim = c.dim();
        let gate = |b: &mut Builder, y: NodeId, at: usize| {
            let g = b.g.narrow_(factors, 1, at * dim, dim);
            let g = b.reshape(g, &[1, 1, dim]);
            let g = b.g.tanh(g);
            b.g.mul(y, g)
        };
        let y = b.linear(y, &format!("{block}.attn.to_out.0"), dim, false)?;
        let y = gate(b, y, 1);
        let x = b.g.add(x, y);

        let h = scaled_norm(b, x, ones, c.eps, factors, 2);
        let m = format!("{block}.img_mlp");
        let wide = c.mlp_ratio * dim;
        let [act, up] = if self.ck.has(&format!("{m}.gate_up.weight")) {
            let both = b.linear(h, &format!("{m}.gate_up"), 2 * wide, false)?;
            [0, 1].map(|i| b.g.narrow_(both, 2, i * wide, wide))
        } else {
            [
                b.linear(h, &format!("{m}.gate_layer"), wide, false)?,
                b.linear(h, &format!("{m}.proj"), wide, false)?,
            ]
        };
        let act = b.g.silu(act);
        let y = b.g.mul(act, up);
        let y = b.linear(y, &format!("{m}.out"), dim, false)?;
        let y = gate(b, y, 3);
        Ok(b.g.add(x, y))
    }
}

/// LayerNorm without a scale of its own, times one plus the `at`th run of `factors`.
fn scaled_norm(
    b: &mut Builder,
    x: NodeId,
    [one, zero]: [NodeId; 2],
    eps: f32,
    factors: NodeId,
    at: usize,
) -> NodeId {
    let dim = b.dims(one)[0];
    let x = b.g.ln(x, one, zero, eps);
    let s = b.g.narrow_(factors, 1, at * dim, dim);
    let s = b.reshape(s, &[1, 1, dim]);
    let k = b.scalar(1.0);
    let s = b.g.add(s, k);
    b.g.mul(x, s)
}

/// The outputs of a run, checked against their sizes.
fn run(
    graph: &mut CompiledGraph,
    inputs: &[(&str, &[f32])],
    sizes: &[usize],
) -> Result<Vec<Vec<f32>>> {
    let out = graph.run(inputs);
    let got: Vec<usize> = out.iter().map(Vec::len).collect();
    ensure!(
        got == sizes,
        "a graph returned {got:?} values, not {sizes:?}"
    );
    Ok(out)
}

/// Frame, row and column of every token before the noise, and the frame of the noise.
fn positions(parts: &[Part]) -> (Vec<[i64; 3]>, i64) {
    let mut at = Vec::new();
    let mut next = 0i64;
    for part in parts {
        match *part {
            Part::Text(n) => {
                at.extend((next..next + n as i64).map(|p| [p; 3]));
                next += n as i64;
            }
            Part::Image([h, w]) => {
                at.extend(grid([h, w], next));
                next += h.max(w) as i64;
            }
        }
    }
    (at, next)
}

/// The tokens of a picture: rows and columns count from its middle.
fn grid([h, w]: [usize; 2], frame: i64) -> Vec<[i64; 3]> {
    let from = |n: usize| -((n - n / 2) as i64);
    let row = |y: usize| (0..w).map(move |x| [frame, from(h) + y as i64, from(w) + x as i64]);
    (0..h).flat_map(row).collect()
}

/// Cosines and sines, `[tokens, head size / 2]`.
fn rope(c: &TransformerConfig, at: &[[i64; 3]]) -> (Vec<f32>, Vec<f32>) {
    // As published, all in f32.
    let freqs = c.axes_dims.map(|d| -> Vec<f32> {
        let one = |i: usize| {
            let power = f64::from(ROPE_THETA).powf(f64::from((2 * i) as f32 / d as f32));
            1.0 / power as f32
        };
        (0..d / 2).map(one).collect()
    });
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for pos in at {
        for (&p, freqs) in pos.iter().zip(&freqs) {
            for f in freqs {
                let angle = f64::from(p as f32 * f);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    (cos, sin)
}

fn time_embedding(t: f32) -> Vec<f32> {
    let half = TIME_DIM / 2;
    let t = 1000.0 * t;
    let angle = |i: usize| {
        let exponent = -(10_000f64.ln() as f32) * i as f32 / half as f32;
        f64::from(t * f64::from(exponent).exp() as f32)
    };
    let cos = (0..half).map(|i| angle(i).cos() as f32);
    cos.chain((0..half).map(|i| angle(i).sin() as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_stand_between_texts() {
        let (at, next) = positions(&[Part::Text(2), Part::Image([2, 4]), Part::Text(1)]);
        let want = [
            [0, 0, 0],
            [1, 1, 1],
            [2, -1, -2],
            [2, -1, -1],
            [2, -1, 0],
            [2, -1, 1],
            [2, 0, -2],
            [2, 0, -1],
            [2, 0, 0],
            [2, 0, 1],
            [6, 6, 6],
        ];
        assert_eq!((at.as_slice(), next), (&want[..], 7));
        assert_eq!(grid([1, 3], 5), [[5, -1, -2], [5, -1, -1], [5, -1, 0]]);
    }
}
