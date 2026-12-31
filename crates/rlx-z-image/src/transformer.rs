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

//! The Z-Image diffusion transformer.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::RopeStyle;
use rlx_runtime::{CompiledGraph, Device};

use crate::checkpoint::Checkpoint;
use crate::config::{PATCH, TransformerConfig};
use crate::graph::{Builder, Heads, Mask, run};
use crate::text_encoder::Caption;

/// Image and caption are each padded to a multiple of this.
const MULTIPLE: usize = 32;
/// Size of the sinusoidal embedding of the time.
const TIME_DIM: usize = 256;
/// Hidden size of the time embedding.
const TIME_HIDDEN: usize = 1024;

/// diffusers names to those of the single-file checkpoint.
fn rename(name: &str) -> String {
    let mut name = name.to_string();
    for (from, to) in [
        ("all_final_layer.2-1.", "final_layer."),
        ("all_x_embedder.2-1.", "x_embedder."),
        (".attention.to_out.0.", ".attention.out."),
        (".attention.norm_q.", ".attention.q_norm."),
        (".attention.norm_k.", ".attention.k_norm."),
    ] {
        name = name.replace(from, to);
    }
    name
}

/// What a compiled graph is for: a latent size, room for a caption, and whether captions
/// shorter than that are masked.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Size {
    height: usize,
    width: usize,
    caption: usize,
    masked: bool,
}

/// An open transformer, with the graph of the last picture size.
pub struct Transformer {
    ck: Checkpoint,
    cfg: TransformerConfig,
    device: Device,
    graph: Option<(Size, CompiledGraph)>,
}

fn padded(n: usize) -> usize {
    n.next_multiple_of(MULTIPLE)
}

impl Transformer {
    /// Open a directory with `config.json`, or a single file, whose settings follow from its
    /// tensors unless `cfg` is given.
    pub fn open(path: &Path, cfg: Option<TransformerConfig>, device: Device) -> Result<Self> {
        let prefixes = ["model.diffusion_model.", "diffusion_model."];
        let ck = Checkpoint::open(path, &prefixes, rename)?;
        let json = path.join("config.json");
        let cfg = match cfg {
            Some(cfg) => cfg,
            None if json.is_file() => TransformerConfig::from_file(&json)?,
            None => TransformerConfig::infer(&ck)?,
        };
        Ok(Self {
            ck,
            cfg,
            device,
            graph: None,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
    }

    /// Whether the model can make a latent image of this size for a caption of `caption` tokens.
    pub fn check(cfg: &TransformerConfig, [h, w]: [usize; 2], caption: usize) -> Result<()> {
        ensure!(
            h > 0 && w > 0 && h.is_multiple_of(PATCH) && w.is_multiple_of(PATCH),
            "a latent image of {h}x{w}: both sizes must be positive multiples of {PATCH}"
        );
        ensure!(caption > 0, "an empty caption");
        let [len, rows, cols] = cfg.axes_lens;
        ensure!(
            h / PATCH <= rows && w / PATCH <= cols,
            "the picture has {}x{} tokens, the model allows {rows}x{cols}",
            h / PATCH,
            w / PATCH
        );
        ensure!(
            padded(caption) + 1 < len,
            "a caption of {caption} tokens, the model allows {}",
            (len - 2) / MULTIPLE * MULTIPLE
        );
        Ok(())
    }

    /// Compile for latent images of `size` and captions of these lengths. Without this,
    /// [`Self::predict`] compiles for each new caption length.
    pub fn prepare(&mut self, size: [usize; 2], captions: &[usize]) -> Result<()> {
        for &len in captions {
            Self::check(&self.cfg, size, len)?;
        }
        let lens = captions.iter().map(|&l| padded(l));
        let caption = lens.clone().max().context("no captions")?;
        let want = Size {
            height: size[0],
            width: size[1],
            caption,
            masked: lens.min() != Some(caption),
        };
        if self.graph.as_ref().is_none_or(|(have, _)| *have != want) {
            // Free the old one first.
            self.graph = None;
            self.graph = Some((want, self.compile(want)?));
        }
        Ok(())
    }

    /// The model's output for the latent image `x` (`[channels, h, w]`) at time `t`, which goes
    /// from 0 for noise to 1 for the picture.
    pub fn predict(
        &mut self,
        x: &[f32],
        [h, w]: [usize; 2],
        t: f32,
        caption: &Caption,
    ) -> Result<Vec<f32>> {
        Self::check(&self.cfg, [h, w], caption.len)?;
        let c = &self.cfg;
        ensure!(
            x.len() == c.in_channels * h * w
                && caption.states.len() == caption.len * c.cap_feat_dim,
            "a latent image of {} and a caption of {} values",
            x.len(),
            caption.states.len()
        );
        let len = padded(caption.len);
        let fits = self.graph.as_ref().is_some_and(|(s, _)| {
            [s.height, s.width] == [h, w] && (s.caption == len || (s.masked && s.caption > len))
        });
        if !fits {
            self.prepare([h, w], &[caption.len])?;
        }
        let c = &self.cfg;
        let (size, graph) = self.graph.as_mut().context("no graph")?;

        let mut states = caption.states.clone();
        states.resize(size.caption * c.cap_feat_dim, 0.0);
        let mut real = vec![1.0f32; caption.len];
        real.resize(size.caption, 0.0);
        let pad: Vec<f32> = real.iter().map(|r| 1.0 - r).collect();

        let (rows, cols) = (h / PATCH, w / PATCH);
        let mut at: Vec<[usize; 3]> = Vec::new();
        for r in 0..rows {
            at.extend((0..cols).map(|col| [len + 1, r, col]));
        }
        at.resize(padded(rows * cols), [0; 3]);
        let image = rope(c, &at);
        let at: Vec<_> = (0..size.caption).map(|i| [1 + i, 0, 0]).collect();
        let text = rope(c, &at);

        let patches = patchify(x, c.in_channels, h, w);
        let time = time_embedding(t * c.t_scale);
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("patches", &patches),
            ("caption", &states),
            ("caption_real", &real),
            ("caption_pad", &pad),
            ("time", &time),
            ("image_cos", &image.0),
            ("image_sin", &image.1),
            ("text_cos", &text.0),
            ("text_sin", &text.1),
        ];
        let seen: Vec<f32>;
        let seen_text: Vec<f32>;
        if size.masked {
            seen_text = (0..size.caption)
                .map(|i| f32::from(u8::from(i < len)))
                .collect();
            seen = [vec![1.0; padded(rows * cols)], seen_text.clone()].concat();
            inputs.push(("seen_text", &seen_text));
            inputs.push(("seen", &seen));
        }
        let y = run(graph, &inputs, x.len())?;
        Ok(unpatchify(&y, c.in_channels, h, w))
    }

    /// Tensors of the file that are not used, with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| match name {
            "norm_final.weight" => Some("not part of the published model, diffusers drops it too"),
            _ => None,
        })
    }

    fn compile(&self, size: Size) -> Result<CompiledGraph> {
        let (b, out) = self.build(size)?;
        b.compile(self.device, vec![out]).context("transformer")
    }

    fn build(&self, size: Size) -> Result<(Builder<'_>, NodeId)> {
        let c = &self.cfg;
        let half = c.head_dim() / 2;
        let tokens = size.height / PATCH * (size.width / PATCH);
        let (image, text) = (padded(tokens), size.caption);
        let mut b = Builder::new("z_image", &self.ck);

        let time = b.input("time", &[1, TIME_DIM]);
        let time = b.linear(time, "t_embedder.mlp.0", TIME_HIDDEN, true)?;
        let time = b.g.silu(time);
        let cond = b.linear(time, "t_embedder.mlp.2", c.cond_dim(), true)?;

        let patch = c.in_channels * PATCH * PATCH;
        let x = b.input("patches", &[1, tokens, patch]);
        let mut x = b.linear(x, "x_embedder", c.dim, true)?;
        let pad = b.tensor("x_pad_token", &[1, 1, c.dim])?;
        if image > tokens {
            let pad = b.expand(pad, &[1, image - tokens, c.dim]);
            x = b.g.concat_(vec![x, pad], 1);
        }
        let table = |b: &mut Builder, name: &str, len: usize| {
            ["cos", "sin"].map(|f| b.input(&format!("{name}_{f}"), &[len, half]))
        };
        let image_table = table(&mut b, "image", image);
        let text_table = table(&mut b, "text", text);
        let heads = |[cos, sin]: [NodeId; 2]| Heads {
            count: c.n_heads,
            dim: c.head_dim(),
            cos,
            sin,
            style: RopeStyle::GptJ,
        };
        let rot = heads(image_table);
        for i in 0..c.n_refiner_layers {
            let name = format!("noise_refiner.{i}");
            x = self.block(&mut b, x, &name, &rot, &Mask::All, Some(cond))?;
        }

        let cap = b.input("caption", &[1, text, c.cap_feat_dim]);
        let cap = b.rms_norm(cap, "cap_embedder.0.weight", c.norm_eps)?;
        let cap = b.linear(cap, "cap_embedder.1", c.dim, true)?;
        let real = b.input("caption_real", &[1, text, 1]);
        let empty = b.input("caption_pad", &[1, text, 1]);
        let pad = b.tensor("cap_pad_token", &[1, 1, c.dim])?;
        let pad = b.g.mul(empty, pad);
        let cap = b.g.mul(cap, real);
        let mut cap = b.g.add(cap, pad);
        let mask = |b: &mut Builder, name: &str, len: usize| match size.masked {
            true => Mask::Keys(b.input(name, &[1, len])),
            false => Mask::All,
        };
        let seen = mask(&mut b, "seen_text", text);
        let rot = heads(text_table);
        for i in 0..c.n_refiner_layers {
            let name = format!("context_refiner.{i}");
            cap = self.block(&mut b, cap, &name, &rot, &seen, None)?;
        }

        let mut x = b.g.concat_(vec![x, cap], 1);
        let seen = mask(&mut b, "seen", image + text);
        let both = |b: &mut Builder, i: usize| b.g.concat_(vec![image_table[i], text_table[i]], 0);
        let rot = heads([both(&mut b, 0), both(&mut b, 1)]);
        for i in 0..c.n_layers {
            x = self.block(&mut b, x, &format!("layers.{i}"), &rot, &seen, Some(cond))?;
        }

        let x = b.g.narrow_(x, 1, 0, tokens);
        let one = b.values(vec![1.0; c.dim], &[c.dim]);
        let zero = b.values(vec![0.0; c.dim], &[c.dim]);
        let x = b.g.ln(x, one, zero, 1e-6);
        let scale = b.g.silu(cond);
        let scale = b.linear(scale, "final_layer.adaLN_modulation.1", c.dim, true)?;
        let x = scaled(&mut b, x, scale);
        let x = b.linear(x, "final_layer.linear", patch, true)?;
        let x = b.own(x);
        Ok((b, x))
    }

    fn block(
        &self,
        b: &mut Builder,
        x: NodeId,
        name: &str,
        heads: &Heads,
        mask: &Mask,
        cond: Option<NodeId>,
    ) -> Result<NodeId> {
        let c = &self.cfg;
        let (dim, eps) = (c.dim, c.norm_eps);
        // Scale and gate of the attention, scale and gate of the feed-forward layer.
        let parts = match cond {
            Some(cond) => {
                let m = b.linear(cond, &format!("{name}.adaLN_modulation.0"), 4 * dim, true)?;
                Some([0, 1, 2, 3].map(|i| b.g.narrow_(m, 1, i * dim, dim)))
            }
            None => None,
        };
        let gated = |b: &mut Builder, y: NodeId, i: usize| match parts {
            Some(p) => {
                let gate = b.reshape(p[i], &[1, 1, dim]);
                let gate = b.g.tanh(gate);
                b.g.mul(y, gate)
            }
            None => y,
        };

        let a = format!("{name}.attention");
        let mut h = b.rms_norm(x, &format!("{name}.attention_norm1.weight"), eps)?;
        if let Some(p) = parts {
            h = scaled(b, h, p[0]);
        }
        let qkv = if self.ck.has(&format!("{a}.qkv.weight")) {
            let all = b.linear(h, &format!("{a}.qkv"), 3 * dim, false)?;
            [0, 1, 2].map(|i| b.g.narrow_(all, 2, i * dim, dim))
        } else {
            [
                b.linear(h, &format!("{a}.to_q"), dim, false)?,
                b.linear(h, &format!("{a}.to_k"), dim, false)?,
                b.linear(h, &format!("{a}.to_v"), dim, false)?,
            ]
        };
        let norms = [format!("{a}.q_norm.weight"), format!("{a}.k_norm.weight")];
        // The norms of queries and keys have their own epsilon.
        let h = b.attention(qkv, [&norms[0], &norms[1]], 1e-5, heads, mask)?;
        let h = b.linear(h, &format!("{a}.out"), dim, false)?;
        let h = b.rms_norm(h, &format!("{name}.attention_norm2.weight"), eps)?;
        let h = gated(b, h, 1);
        let x = b.g.add(x, h);

        let f = format!("{name}.feed_forward");
        let mut h = b.rms_norm(x, &format!("{name}.ffn_norm1.weight"), eps)?;
        if let Some(p) = parts {
            h = scaled(b, h, p[2]);
        }
        let gate = b.linear(h, &format!("{f}.w1"), c.ff_dim(), false)?;
        let up = b.linear(h, &format!("{f}.w3"), c.ff_dim(), false)?;
        let gate = b.g.silu(gate);
        let h = b.g.mul(gate, up);
        let h = b.linear(h, &format!("{f}.w2"), dim, false)?;
        let h = b.rms_norm(h, &format!("{name}.ffn_norm2.weight"), eps)?;
        let h = gated(b, h, 3);
        Ok(b.g.add(x, h))
    }
}

/// `x · (1 + scale)` for a `[1, dim]` scale.
fn scaled(b: &mut Builder, x: NodeId, scale: NodeId) -> NodeId {
    let dim = b.dims(scale)[1];
    let scale = b.reshape(scale, &[1, 1, dim]);
    let one = b.scalar(1.0);
    let scale = b.g.add(scale, one);
    b.g.mul(x, scale)
}

/// Cosines and sines, `[tokens, head size / 2]`, of three-dimensional positions.
fn rope(c: &TransformerConfig, at: &[[usize; 3]]) -> (Vec<f32>, Vec<f32>) {
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for pos in at {
        for (&p, &d) in pos.iter().zip(&c.axes_dims) {
            for i in 0..d / 2 {
                // As published: the angle in f64, rounded to f32.
                let freq = 1.0 / c.rope_theta.powf((2 * i) as f64 / d as f64);
                let angle = f64::from((p as f64 * freq) as f32);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    (cos, sin)
}

fn time_embedding(t: f32) -> Vec<f32> {
    let half = TIME_DIM / 2;
    let angle = |i: usize| {
        // As published, in f32.
        let exponent = -(10_000f64.ln() as f32) * i as f32 / half as f32;
        f64::from(t * f64::from(exponent).exp() as f32)
    };
    let cos = (0..half).map(|i| angle(i).cos() as f32);
    cos.chain((0..half).map(|i| angle(i).sin() as f32))
        .collect()
}

/// `[C, H, W]` to tokens of 2x2 pixels, the channels of a pixel next to each other.
fn patchify(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    each_patch_value(c, h, w, |i| out.push(x[i]));
    out
}

fn unpatchify(tokens: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; tokens.len()];
    let mut values = tokens.iter();
    each_patch_value(c, h, w, |i| out[i] = values.next().copied().unwrap_or(0.0));
    out
}

/// The place in `[C, H, W]` of every value, in the order of the tokens.
fn each_patch_value(c: usize, h: usize, w: usize, mut f: impl FnMut(usize)) {
    for r in (0..h).step_by(PATCH) {
        for col in (0..w).step_by(PATCH) {
            for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                (0..c).for_each(|ch| f((ch * h + r + dr) * w + col + dc));
            }
        }
    }
}
