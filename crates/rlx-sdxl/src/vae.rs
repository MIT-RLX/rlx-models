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

//! The autoencoder between pictures and latent images of an eighth of their size. It runs in f32,
//! in which the original one does not overflow as it does in f16.

use anyhow::{Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_runtime::Device;
use rlx_z_image::Generator;

use crate::config::VaeConfig;
use crate::graph::{Builder, Network};
use crate::weights::Weights;

/// Pixels per latent pixel, in each direction.
pub const SCALE: usize = 8;
const EPS: f32 = 1e-6;

struct Net<'a> {
    b: Builder<'a>,
    cfg: &'a VaeConfig,
}

impl Net<'_> {
    fn res(&mut self, x: NodeId, name: &str, out: usize) -> Result<NodeId> {
        let (b, groups) = (&mut self.b, self.cfg.groups);
        let h = b.group_norm(x, &format!("{name}.norm1"), groups, EPS)?;
        let h = b.g.silu(h);
        let h = b.conv(h, &format!("{name}.conv1"), out, 3, 1, 1)?;
        let h = b.group_norm(h, &format!("{name}.norm2"), groups, EPS)?;
        let h = b.g.silu(h);
        let h = b.conv(h, &format!("{name}.conv2"), out, 3, 1, 1)?;
        let skip = if b.chw(x)[0] == out {
            x
        } else {
            b.conv(x, &format!("{name}.conv_shortcut"), out, 1, 1, 0)?
        };
        Ok(b.g.add(skip, h))
    }

    fn mid(&mut self, x: NodeId, side: &str) -> Result<NodeId> {
        let size = self.b.chw(x);
        let c = size[0];
        let x = self.res(x, &format!("{side}.mid_block.resnets.0"), c)?;
        let name = format!("{side}.mid_block.attentions.0");
        let b = &mut self.b;
        let y = b.group_norm(x, &format!("{name}.group_norm"), self.cfg.groups, EPS)?;
        let y = b.tokens(y);
        let mut project = |l: &str| b.linear(y, &format!("{name}.{l}"), c, true);
        let qkv = [project("to_q")?, project("to_k")?, project("to_v")?];
        let y = b.attention(qkv, 1, MaskKind::None);
        let y = b.linear(y, &format!("{name}.to_out.0"), c, true)?;
        let y = b.image(y, size);
        let x = b.g.add(x, y);
        self.res(x, &format!("{side}.mid_block.resnets.1"), c)
    }

    fn end(&mut self, x: NodeId, side: &str, out: usize) -> Result<NodeId> {
        let b = &mut self.b;
        let name = format!("{side}.conv_norm_out");
        let x = b.group_norm(x, &name, self.cfg.groups, EPS)?;
        let x = b.g.silu(x);
        b.conv(x, &format!("{side}.conv_out"), out, 3, 1, 1)
    }

    fn decoder(&mut self, z: NodeId) -> Result<NodeId> {
        let channels = &self.cfg.channels;
        let last = channels.len() - 1;
        let b = &mut self.b;
        let x = b.conv(z, "post_quant_conv", self.cfg.latent_channels, 1, 1, 0)?;
        let x = b.conv(x, "decoder.conv_in", channels[last], 3, 1, 1)?;
        let mut x = self.mid(x, "decoder")?;
        for (i, &out) in channels.iter().rev().enumerate() {
            let name = format!("decoder.up_blocks.{i}");
            for j in 0..=self.cfg.layers {
                x = self.res(x, &format!("{name}.resnets.{j}"), out)?;
            }
            if i < last {
                let [_, h, w] = self.b.chw(x);
                x = self.b.double(x, [2 * h, 2 * w]);
                let name = format!("{name}.upsamplers.0.conv");
                x = self.b.conv(x, &name, out, 3, 1, 1)?;
            }
        }
        self.end(x, "decoder", 3)
    }

    fn encoder(&mut self, rgb: NodeId) -> Result<NodeId> {
        let channels = &self.cfg.channels;
        let last = channels.len() - 1;
        let mut x = self.b.conv(rgb, "encoder.conv_in", channels[0], 3, 1, 1)?;
        for (i, &out) in channels.iter().enumerate() {
            let name = format!("encoder.down_blocks.{i}");
            for j in 0..self.cfg.layers {
                x = self.res(x, &format!("{name}.resnets.{j}"), out)?;
            }
            if i < last {
                let name = format!("{name}.downsamplers.0.conv");
                x = self.b.pad_end(x);
                x = self.b.conv(x, &name, out, 3, 2, 0)?;
            }
        }
        let x = self.mid(x, "encoder")?;
        let moments = 2 * self.cfg.latent_channels;
        let x = self.end(x, "encoder", moments)?;
        self.b.conv(x, "quant_conv", moments, 1, 1, 0)
    }
}

fn build<'a>(
    cfg: &'a VaeConfig,
    weights: &'a Weights,
    [h, w]: [usize; 2],
    decode: bool,
    device: Device,
) -> Result<(Builder<'a>, NodeId)> {
    let mut b = Builder::new("sdxl_vae", weights, device);
    let x = if decode {
        b.input("x", &[1, cfg.latent_channels, h, w])
    } else {
        b.input("x", &[1, 3, h * SCALE, w * SCALE])
    };
    let mut net = Net { b, cfg };
    let y = if decode {
        net.decoder(x)?
    } else {
        net.encoder(x)?
    };
    let y = net.b.own(y);
    Ok((net.b, y))
}

/// Check the names and shapes of all tensors.
pub fn check(cfg: &VaeConfig, weights: &Weights) -> Result<()> {
    for decode in [true, false] {
        build(cfg, weights, [2, 2], decode, Device::Cpu)?;
    }
    Ok(())
}

/// The decoder for one size of image.
pub struct Decoder {
    network: Network,
    scaling: f32,
    len: usize,
}

impl Decoder {
    /// Load the decoder for latent images of `[h, w]`.
    pub fn load(
        cfg: &VaeConfig,
        weights: &Weights,
        [h, w]: [usize; 2],
        device: Device,
    ) -> Result<Self> {
        ensure!(h > 0 && w > 0, "an empty image");
        let (b, y) = build(cfg, weights, [h, w], true, device)?;
        Ok(Self {
            network: b.compile(vec![y])?,
            scaling: cfg.scaling,
            len: cfg.latent_channels * h * w,
        })
    }

    /// RGB `[3, 8 h, 8 w]` in about -1 to 1 of a latent image as the UNet makes it.
    pub fn decode(&mut self, latents: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            latents.len() == self.len,
            "{} latent values, expected {}",
            latents.len(),
            self.len
        );
        let z: Vec<f32> = latents.iter().map(|v| v / self.scaling).collect();
        Ok(self.network.run(&[("x", &z)])?.swap_remove(0))
    }
}

/// Mean and logarithm of the variance, `[2 · channels, h / 8, w / 8]`, of RGB `[3, h, w]` in
/// -1 to 1.
pub fn encode(
    cfg: &VaeConfig,
    weights: &Weights,
    rgb: &[f32],
    [h, w]: [usize; 2],
    device: Device,
) -> Result<Vec<f32>> {
    ensure!(
        h > 0
            && w > 0
            && h.is_multiple_of(SCALE)
            && w.is_multiple_of(SCALE)
            && rgb.len() == 3 * h * w,
        "a picture of {w}x{h} in {} values",
        rgb.len()
    );
    let (b, y) = build(cfg, weights, [h / SCALE, w / SCALE], false, device)?;
    let mut out = b.compile(vec![y])?.run(&[("x", rgb)])?;
    Ok(out.swap_remove(0))
}

/// A latent image in the UNet's range drawn from what [`encode`] returned.
pub fn sample(cfg: &VaeConfig, moments: &[f32], rng: &mut Generator) -> Vec<f32> {
    let (mean, logvar) = moments.split_at(moments.len() / 2);
    let noise = rng.randn(mean.len());
    let one = |((m, v), n): ((&f32, &f32), f32)| {
        // The limits of diffusers.
        let std = (0.5 * v.clamp(-30.0, 20.0)).exp();
        (m + std * n) * cfg.scaling
    };
    mean.iter().zip(logvar).zip(noise).map(one).collect()
}
