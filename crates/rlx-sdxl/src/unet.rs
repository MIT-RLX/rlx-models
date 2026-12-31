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

//! The UNet: residual blocks and transformers over three (refiner: four) sizes, told the time, the
//! text and, through the added embedding, the pooled text and the sizes of the picture.

use anyhow::{Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_runtime::Device;

use crate::config::UnetConfig;
use crate::graph::{Builder, Network};
use crate::text::TOKENS;
use crate::weights::Weights;

/// What the UNet is told besides the noisy image and the time.
#[derive(Clone, Debug, PartialEq)]
pub struct Condition {
    /// `[77, context]`
    pub context: Vec<f32>,
    /// The pooled text, then the embedded sizes.
    pub added: Vec<f32>,
}

/// The UNet for one size of image.
pub struct Unet {
    cfg: UnetConfig,
    size: [usize; 2],
    network: Network,
}

/// diffusers' sinusoidal embedding, in f32 like there: cosines, then sines.
pub fn sinusoid(value: f32, width: usize) -> Vec<f32> {
    let half = width / 2;
    let step = -(10000f64.ln()) as f32;
    let angle = |i: usize| value * f64::from(step * i as f32 / half as f32).exp() as f32;
    let cos = (0..half).map(|i| angle(i).cos());
    cos.chain((0..half).map(|i| angle(i).sin())).collect()
}

struct Net<'a> {
    b: Builder<'a>,
    cfg: &'a UnetConfig,
    /// The embedded time after its activation.
    time: NodeId,
    context: NodeId,
}

impl Net<'_> {
    fn res(&mut self, x: NodeId, name: &str, out: usize) -> Result<NodeId> {
        let (groups, eps) = (self.cfg.groups, self.cfg.eps);
        let b = &mut self.b;
        let h = b.group_norm(x, &format!("{name}.norm1"), groups, eps)?;
        let h = b.g.silu(h);
        let h = b.conv(h, &format!("{name}.conv1"), out, 3, 1, 1)?;
        let t = b.linear(self.time, &format!("{name}.time_emb_proj"), out, true)?;
        let t = b.reshape(t, &[1, out, 1, 1]);
        let h = b.g.add(h, t);
        let h = b.group_norm(h, &format!("{name}.norm2"), groups, eps)?;
        let h = b.g.silu(h);
        let h = b.conv(h, &format!("{name}.conv2"), out, 3, 1, 1)?;
        let skip = if b.chw(x)[0] == out {
            x
        } else {
            b.conv(x, &format!("{name}.conv_shortcut"), out, 1, 1, 0)?
        };
        Ok(b.g.add(skip, h))
    }

    fn attention(&mut self, x: NodeId, from: NodeId, name: &str, heads: usize) -> Result<NodeId> {
        let b = &mut self.b;
        let d = b.dims(x)[2];
        let q = b.linear(x, &format!("{name}.to_q"), d, false)?;
        let k = b.linear(from, &format!("{name}.to_k"), d, false)?;
        let v = b.linear(from, &format!("{name}.to_v"), d, false)?;
        let y = b.attention([q, k, v], heads, MaskKind::None);
        b.linear(y, &format!("{name}.to_out.0"), d, true)
    }

    fn block(&mut self, x: NodeId, name: &str, heads: usize) -> Result<NodeId> {
        let d = self.b.dims(x)[2];
        let y = self.b.layer_norm(x, &format!("{name}.norm1"), 1e-5)?;
        let y = self.attention(y, y, &format!("{name}.attn1"), heads)?;
        let x = self.b.g.add(x, y);
        let y = self.b.layer_norm(x, &format!("{name}.norm2"), 1e-5)?;
        let y = self.attention(y, self.context, &format!("{name}.attn2"), heads)?;
        let x = self.b.g.add(x, y);
        let b = &mut self.b;
        let y = b.layer_norm(x, &format!("{name}.norm3"), 1e-5)?;
        let y = b.linear(y, &format!("{name}.ff.net.0.proj"), 8 * d, true)?;
        let gate = b.g.narrow_(y, 2, 4 * d, 4 * d);
        let gate = b.g.gelu(gate);
        let y = b.g.narrow_(y, 2, 0, 4 * d);
        let y = b.g.mul(y, gate);
        let y = b.linear(y, &format!("{name}.ff.net.2"), d, true)?;
        Ok(b.g.add(x, y))
    }

    fn transformer(&mut self, x: NodeId, name: &str, level: usize) -> Result<NodeId> {
        let size = self.b.chw(x);
        let y = self
            .b
            .group_norm(x, &format!("{name}.norm"), self.cfg.groups, 1e-6)?;
        let y = self.b.tokens(y);
        let mut y = self
            .b
            .linear(y, &format!("{name}.proj_in"), size[0], true)?;
        for i in 0..self.cfg.depth[level] {
            let name = format!("{name}.transformer_blocks.{i}");
            y = self.block(y, &name, self.cfg.heads[level])?;
        }
        let y = self
            .b
            .linear(y, &format!("{name}.proj_out"), size[0], true)?;
        let y = self.b.image(y, size);
        Ok(self.b.g.add(x, y))
    }

    fn whole(&mut self, x: NodeId) -> Result<NodeId> {
        let c = self.cfg;
        let last = c.channels.len() - 1;
        let mut x = self.b.conv(x, "conv_in", c.channels[0], 3, 1, 1)?;
        let mut skips = vec![x];
        for (i, &out) in c.channels.iter().enumerate() {
            let name = format!("down_blocks.{i}");
            for j in 0..c.layers {
                x = self.res(x, &format!("{name}.resnets.{j}"), out)?;
                if c.down_attention[i] {
                    x = self.transformer(x, &format!("{name}.attentions.{j}"), i)?;
                }
                skips.push(x);
            }
            if i < last {
                let name = format!("{name}.downsamplers.0.conv");
                x = self.b.conv(x, &name, out, 3, 2, 1)?;
                skips.push(x);
            }
        }
        x = self.res(x, "mid_block.resnets.0", c.channels[last])?;
        x = self.transformer(x, "mid_block.attentions.0", last)?;
        x = self.res(x, "mid_block.resnets.1", c.channels[last])?;
        for i in 0..=last {
            let (name, level) = (format!("up_blocks.{i}"), last - i);
            let out = c.channels[level];
            for j in 0..=c.layers {
                if let Some(skip) = skips.pop() {
                    x = self.b.g.concat_(vec![x, skip], 1);
                }
                x = self.res(x, &format!("{name}.resnets.{j}"), out)?;
                if c.up_attention[i] {
                    x = self.transformer(x, &format!("{name}.attentions.{j}"), level)?;
                }
            }
            if i < last
                && let Some(&next) = skips.last()
            {
                let [_, h, w] = self.b.chw(next);
                x = self.b.double(x, [h, w]);
                let name = format!("{name}.upsamplers.0.conv");
                x = self.b.conv(x, &name, out, 3, 1, 1)?;
            }
        }
        let x = self.b.group_norm(x, "conv_norm_out", c.groups, c.eps)?;
        let x = self.b.g.silu(x);
        self.b.conv(x, "conv_out", c.latent_channels, 3, 1, 1)
    }
}

/// The graph for latent images of `[h, w]`, and its output.
fn build<'a>(
    cfg: &'a UnetConfig,
    weights: &'a Weights,
    [h, w]: [usize; 2],
    device: Device,
) -> Result<(Builder<'a>, NodeId)> {
    cfg.validate()?;
    ensure!(h > 0 && w > 0, "an empty image");
    let mut b = Builder::new("sdxl_unet", weights, device);
    let x = b.input("latents", &[1, cfg.latent_channels, h, w]);
    let time = b.input("time", &[1, cfg.channels[0]]);
    let added = b.input("added", &[1, cfg.added]);
    let context = b.input("context", &[1, TOKENS, cfg.context]);
    let width = 4 * cfg.channels[0];
    let mut embed = |x, name: &str| -> Result<NodeId> {
        let x = b.linear(x, &format!("{name}.linear_1"), width, true)?;
        let x = b.g.silu(x);
        b.linear(x, &format!("{name}.linear_2"), width, true)
    };
    let time = embed(time, "time_embedding")?;
    let added = embed(added, "add_embedding")?;
    let time = b.g.add(time, added);
    let time = b.g.silu(time);
    let mut net = Net {
        b,
        cfg,
        time,
        context,
    };
    let y = net.whole(x)?;
    let y = net.b.own(y);
    Ok((net.b, y))
}

/// Check the names and shapes of all tensors, and list the modules a LoRA can change.
pub fn check(cfg: &UnetConfig, weights: &Weights) -> Result<Vec<(String, usize)>> {
    let (b, _) = build(cfg, weights, [32, 32], Device::Cpu)?;
    Ok(b.modules())
}

impl Unet {
    /// Load the UNet for latent images of `[h, w]`.
    pub fn load(
        cfg: &UnetConfig,
        weights: &Weights,
        size: [usize; 2],
        device: Device,
    ) -> Result<Self> {
        let (b, y) = build(cfg, weights, size, device)?;
        Ok(Self {
            cfg: cfg.clone(),
            size,
            network: b.compile(vec![y])?,
        })
    }

    /// What the network makes of `[channels, h, w]` at a time of 0 to 999.
    pub fn predict(&mut self, latents: &[f32], time: f32, cond: &Condition) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let [h, w] = self.size;
        ensure!(
            latents.len() == c.latent_channels * h * w
                && cond.context.len() == TOKENS * c.context
                && cond.added.len() == c.added,
            "{} latent values, {} of text and {} added ones for a UNet of {}x{h}x{w}, {TOKENS}x{} \
             and {}",
            latents.len(),
            cond.context.len(),
            cond.added.len(),
            c.latent_channels,
            c.context,
            c.added
        );
        let time = sinusoid(time, c.channels[0]);
        let mut out = self.network.run(&[
            ("latents", latents),
            ("time", &time),
            ("added", &cond.added),
            ("context", &cond.context),
        ])?;
        Ok(out.swap_remove(0))
    }
}
