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
//! The autoencoder: 64 channels of 16 x 16 pixels each, for pictures with an opacity channel.
//!
//! It is a video autoencoder reduced to its first frame. A picture goes through a list of small
//! graphs, a residual block each at most, compiled for the run and dropped, so that the full-size
//! activations of one block are in memory at a time.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, PadMode};
use rlx_ir::{DType, NodeId, Op, Shape};
use rlx_runtime::Device;
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::graph::{Builder, run};

use crate::config::{CHANNELS, SCALE, VaeConfig};

/// Latent images of more pixels than this are decoded in tiles.
const WHOLE: usize = 96 * 96;
/// Size of a tile and how much two of them share, in latent pixels.
const TILE: usize = 64;
const SHARED: usize = 16;

/// The layers of one graph.
#[derive(Clone, Debug)]
enum Part {
    DecoderIn,
    EncoderIn,
    Res {
        key: String,
        out: usize,
    },
    /// The end of a level: resampling, and the shortcut from the level's start.
    Up(usize),
    Down(usize),
    DecoderOut,
    EncoderOut,
}

/// An open autoencoder.
pub struct Vae {
    ck: Checkpoint,
    cfg: VaeConfig,
    device: Device,
}

/// The names of the original code, which ComfyUI's file has, to those of diffusers.
fn rename(name: &str) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    let (side, rest) = match parts[..] {
        ["conv1", end] => return format!("quant_conv.{end}"),
        ["conv2", end] => return format!("post_quant_conv.{end}"),
        [side @ ("encoder" | "decoder"), ref rest @ ..] => (side, rest),
        _ => return name.to_string(),
    };
    // The layers of a residual block.
    let block = |rest: &[&str]| match rest {
        ["residual", "0", end] => format!("norm1.{end}"),
        ["residual", "2", end] => format!("conv1.{end}"),
        ["residual", "3", end] => format!("norm2.{end}"),
        ["residual", "6", end] => format!("conv2.{end}"),
        ["shortcut", end] => format!("conv_shortcut.{end}"),
        _ => rest.join("."),
    };
    let out = match rest {
        ["conv1", end] => format!("conv_in.{end}"),
        ["head", "0", end] => format!("norm_out.{end}"),
        ["head", "2", end] => format!("conv_out.{end}"),
        ["middle", "0", rest @ ..] => format!("mid_block.resnets.0.{}", block(rest)),
        ["middle", "1", rest @ ..] => format!("mid_block.attentions.0.{}", rest.join(".")),
        ["middle", "2", rest @ ..] => format!("mid_block.resnets.1.{}", block(rest)),
        [
            all @ ("upsamples" | "downsamples"),
            level,
            "upsamples" | "downsamples",
            n,
            rest @ ..,
        ] => {
            let way = all.trim_end_matches("samples");
            match rest {
                ["resample" | "time_conv", ..] => {
                    format!("{way}_blocks.{level}.{way}sampler.{}", rest.join("."))
                }
                _ => format!("{way}_blocks.{level}.resnets.{n}.{}", block(rest)),
            }
        }
        _ => return name.to_string(),
    };
    format!("{side}.{out}")
}

impl Vae {
    /// Open a directory with `config.json`, or a file next to one; a file without has the
    /// published settings.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &["vae.", "first_stage_model."], rename)?;
        let json = match path.is_dir() {
            true => path.join("config.json"),
            false => path.with_file_name("config.json"),
        };
        let cfg = if json.is_file() {
            VaeConfig::from_file(&json)?
        } else {
            VaeConfig::published()
        };
        ensure!(
            ck.has("decoder.conv_in.weight"),
            "{}: not a Qwen-Image 2.1 autoencoder",
            path.display()
        );
        Ok(Self { ck, cfg, device })
    }

    pub fn config(&self) -> &VaeConfig {
        &self.cfg
    }

    /// Tensors of the file that are not used, with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| match name {
            _ if name.contains(".time_conv.") => Some("between the frames of a video"),
            _ if name.starts_with("encoder.") || name.starts_with("quant_conv.") => {
                Some("only read to edit a picture")
            }
            _ => None,
        })
    }

    /// Pixels `[4, 16 h, 16 w]` in -1 to 1, before clamping, of a normalized latent image
    /// `[tokens, channels]` of `[h, w]` latent pixels.
    /// Above 1536 x 1536 pixels it is decoded in tiles, see [`Self::decode_tiled`].
    pub fn decode(&self, tokens: &[f32], size: [usize; 2]) -> Result<Vec<f32>> {
        if size[0].saturating_mul(size[1]) > WHOLE {
            return self.decode_tiled(tokens, size);
        }
        let [h, w] = size;
        self.through(
            &self.decoder(),
            self.planes(tokens, size)?,
            [self.cfg.z_dim, h, w],
        )
    }

    /// The latent image as the network has it, `[channels, h, w]`.
    fn planes(&self, tokens: &[f32], [h, w]: [usize; 2]) -> Result<Vec<f32>> {
        let c = self.cfg.z_dim;
        ensure!(
            h > 0 && w > 0 && tokens.len() == c * h * w,
            "{} latent values for {c}x{h}x{w}",
            tokens.len()
        );
        let mut z = Vec::with_capacity(tokens.len());
        for ch in 0..c {
            let (mean, std) = (self.cfg.mean[ch], self.cfg.std[ch]);
            z.extend(tokens[ch..].iter().step_by(c).map(|v| v * std + mean));
        }
        Ok(z)
    }

    /// As [`Self::decode`], in tiles of up to 1024 x 1024 pixels that share 256, joined by weights
    /// that fall off towards the shared edges. Close to the whole, and needs less memory.
    pub fn decode_tiled(&self, tokens: &[f32], [h, w]: [usize; 2]) -> Result<Vec<f32>> {
        let c = self.cfg.z_dim;
        let z = self.planes(tokens, [h, w])?;
        let (th, tw) = (h.min(TILE), w.min(TILE));
        let (ph, pw) = (th * SCALE, tw * SCALE);
        let (height, width) = (h * SCALE, w * SCALE);
        let mut out = vec![0f32; CHANNELS * height * width];
        let mut total = vec![0f32; height * width];
        for y0 in starts(h, th) {
            for x0 in starts(w, tw) {
                let mut tile = Vec::with_capacity(c * th * tw);
                for ch in 0..c {
                    for y in y0..y0 + th {
                        tile.extend_from_slice(&z[(ch * h + y) * w + x0..][..tw]);
                    }
                }
                let tile = self.through(&self.decoder(), tile, [c, th, tw])?;
                for y in 0..ph {
                    for x in 0..pw {
                        let k =
                            weight(y, ph, y0 > 0, y0 + th < h) * weight(x, pw, x0 > 0, x0 + tw < w);
                        let at = (y0 * SCALE + y) * width + x0 * SCALE + x;
                        total[at] += k;
                        for ch in 0..CHANNELS {
                            out[ch * height * width + at] += k * tile[(ch * ph + y) * pw + x];
                        }
                    }
                }
            }
        }
        for plane in out.chunks_exact_mut(height * width) {
            plane.iter_mut().zip(&total).for_each(|(v, k)| *v /= k);
        }
        Ok(out)
    }

    /// The normalized latent image, `[tokens, channels]`, of pixels `[4, height, width]` in -1
    /// to 1.
    pub fn encode(&self, pixels: &[f32], [height, width]: [usize; 2]) -> Result<Vec<f32>> {
        ensure!(
            height > 0
                && width > 0
                && height.is_multiple_of(SCALE)
                && width.is_multiple_of(SCALE)
                && pixels.len() == CHANNELS * height * width,
            "{} pixel values for {width}x{height}",
            pixels.len()
        );
        let z = self.through(&self.encoder(), pixels.to_vec(), [CHANNELS, height, width])?;
        let c = self.cfg.z_dim;
        let n = z.len() / c;
        let one = |i: usize, ch: usize| (z[ch * n + i] - self.cfg.mean[ch]) / self.cfg.std[ch];
        Ok((0..n)
            .flat_map(|i| (0..c).map(move |ch| one(i, ch)))
            .collect())
    }

    fn decoder(&self) -> Vec<Part> {
        let c = &self.cfg;
        let mut parts = vec![Part::DecoderIn];
        for (level, &out) in c.decoder_dims()[1..].iter().enumerate() {
            parts.extend((0..=c.num_res_blocks).map(|j| Part::Res {
                key: format!("decoder.up_blocks.{level}.resnets.{j}"),
                out,
            }));
            if level + 1 < c.dim_mult.len() {
                parts.push(Part::Up(level));
            }
        }
        parts.push(Part::DecoderOut);
        parts
    }

    fn encoder(&self) -> Vec<Part> {
        let c = &self.cfg;
        let mut parts = vec![Part::EncoderIn];
        for (level, &out) in c.encoder_dims()[1..].iter().enumerate() {
            parts.extend((0..c.num_res_blocks).map(|j| Part::Res {
                key: format!("encoder.down_blocks.{level}.resnets.{j}"),
                out,
            }));
            parts.push(Part::Down(level));
        }
        parts.push(Part::EncoderOut);
        parts
    }

    fn through(&self, parts: &[Part], x: Vec<f32>, shape: [usize; 3]) -> Result<Vec<f32>> {
        let (mut x, mut shape) = (x, shape);
        // Where the level began.
        let mut from: Option<(Vec<f32>, [usize; 3])> = None;
        for (i, part) in parts.iter().enumerate() {
            if matches!(part, Part::Res { .. }) && from.is_none() {
                // The last level of the decoder has no shortcut.
                let ends = parts[i..]
                    .iter()
                    .any(|p| matches!(p, Part::Up(_) | Part::Down(_)));
                from = ends.then(|| (x.clone(), shape));
            }
            let start = match part {
                Part::Up(_) | Part::Down(_) => from.take(),
                _ => None,
            };
            let mut net = Net {
                b: Builder::new("qwen_image_vae", &self.ck),
                ck: &self.ck,
                cfg: &self.cfg,
            };
            let input =
                |b: &mut Builder, name: &str, [c, h, w]: [usize; 3]| b.input(name, &[1, c, h, w]);
            let node = input(&mut net.b, "x", shape);
            let start_node = start.as_ref().map(|(_, s)| input(&mut net.b, "from", *s));
            let y = net.part(part, node, start_node)?;
            let [_, c, h, w] = net.dims(y);
            shape = [c, h, w];
            let y = net.b.own(y);
            let mut graph = net.b.compile(self.device, vec![y]).context("autoencoder")?;
            let mut inputs = vec![("x", &x[..])];
            if let Some((v, _)) = &start {
                inputs.push(("from", v));
            }
            x = run(&mut graph, &inputs, c * h * w)?;
        }
        Ok(x)
    }
}

/// Where tiles of `size` start so that they cover `all`.
fn starts(all: usize, size: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..)
        .map(|i| i * (size - SHARED.min(size - 1)))
        .take_while(|s| s + size < all)
        .collect();
    out.push(all - size);
    out
}

/// Weight of a tile's pixel `i` of `n`: a ramp over an edge that another tile shares.
fn weight(i: usize, n: usize, before: bool, after: bool) -> f32 {
    let ramp = |d: usize| ((d as f32 + 0.5) / (SHARED * SCALE) as f32).min(1.0);
    let low = if before { ramp(i) } else { 1.0 };
    let high = if after { ramp(n - 1 - i) } else { 1.0 };
    low * high
}

struct Net<'a> {
    b: Builder<'a>,
    ck: &'a Checkpoint,
    cfg: &'a VaeConfig,
}

impl Net<'_> {
    fn dims(&self, x: NodeId) -> [usize; 4] {
        self.b.dims(x).try_into().expect("a [1, C, H, W] tensor")
    }

    /// A tensor whose stored shape may have more or fewer axes of length one, as that of a video
    /// model for one frame has.
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<NodeId> {
        let long = |s: &[usize]| -> Vec<usize> { s.iter().copied().filter(|&d| d > 1).collect() };
        let stored = self.ck.shape(name)?.to_vec();
        ensure!(
            long(&stored) == long(shape),
            "{name} has shape {stored:?}, expected {shape:?}"
        );
        let data = self.ck.floats(name, &stored)?;
        Ok(self.b.values(data, shape))
    }

    fn conv(&mut self, x: NodeId, key: &str, out: usize, k: usize) -> Result<NodeId> {
        self.conv_with(x, key, out, k, 1, k / 2)
    }

    fn conv_with(
        &mut self,
        x: NodeId,
        key: &str,
        out: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<NodeId> {
        let c = self.dims(x)[1];
        let w = self.tensor(&format!("{key}.weight"), &[out, c, k, k])?;
        let bias = self.tensor(&format!("{key}.bias"), &[1, out, 1, 1])?;
        let g = &mut self.b.g;
        let y = g.conv2d(x, w, [k; 2], [stride; 2], [pad; 2], [1; 2], 1);
        Ok(g.add(y, bias))
    }

    /// Each pixel's channels scaled to unit RMS, times a factor of their own.
    fn norm(&mut self, x: NodeId, key: &str) -> Result<NodeId> {
        let c = self.dims(x)[1];
        let gamma = self.tensor(&format!("{key}.gamma"), &[1, c, 1, 1])?;
        // Keeps an all-zero pixel at zero.
        let tiny = self.b.scalar(1e-20);
        let g = &mut self.b.g;
        let sq = g.mul(x, x);
        let m = g.mean(sq, vec![1], true);
        let m = g.add(m, tiny);
        let r = g.sqrt(m);
        let y = g.div(x, r);
        Ok(g.mul(y, gamma))
    }

    fn res(&mut self, x: NodeId, key: &str, out: usize) -> Result<NodeId> {
        let skip = if self.dims(x)[1] == out {
            x
        } else {
            self.conv(x, &format!("{key}.conv_shortcut"), out, 1)?
        };
        let mut h = x;
        for n in 1..=2 {
            h = self.norm(h, &format!("{key}.norm{n}"))?;
            h = self.b.g.silu(h);
            h = self.conv(h, &format!("{key}.conv{n}"), out, 3)?;
        }
        Ok(self.b.g.add(h, skip))
    }

    /// Attention with one head over all pixels.
    fn attention(&mut self, x: NodeId, key: &str) -> Result<NodeId> {
        let [_, c, h, w] = self.dims(x);
        let y = self.norm(x, &format!("{key}.norm"))?;
        let y = self.conv(y, &format!("{key}.to_qkv"), 3 * c, 1)?;
        let y = self.b.reshape(y, &[1, 3 * c, h * w]);
        let y = self.b.g.transpose_(y, vec![0, 2, 1]);
        let [q, k, v] = [0, 1, 2].map(|i| self.b.g.narrow_(y, 2, i * c, c));
        let shape = Shape::new(&[1, h * w, c], DType::F32);
        let y = self
            .b
            .g
            .attention_kind(q, k, v, 1, c, MaskKind::None, shape);
        let y = self.b.g.transpose_(y, vec![0, 2, 1]);
        let y = self.b.reshape(y, &[1, c, h, w]);
        let y = self.conv(y, &format!("{key}.proj"), c, 1)?;
        Ok(self.b.g.add(x, y))
    }

    fn mid(&mut self, x: NodeId, side: &str) -> Result<NodeId> {
        let c = self.dims(x)[1];
        let x = self.res(x, &format!("{side}.mid_block.resnets.0"), c)?;
        let x = self.attention(x, &format!("{side}.mid_block.attentions.0"))?;
        self.res(x, &format!("{side}.mid_block.resnets.1"), c)
    }

    fn tail(&mut self, x: NodeId, side: &str, out: usize) -> Result<NodeId> {
        let x = self.norm(x, &format!("{side}.norm_out"))?;
        let x = self.b.g.silu(x);
        self.conv(x, &format!("{side}.conv_out"), out, 3)
    }

    /// Fold blocks of `fs` x `fs` pixels into channels and average groups of them down to `out`.
    /// With `frames`, an empty frame before the only one is folded in, too.
    fn average_down(&mut self, x: NodeId, out: usize, fs: usize, frames: bool) -> NodeId {
        let [_, c, h, w] = self.dims(x);
        let (h, w) = (h / fs, w / fs);
        let x = self.b.reshape(x, &[c, h, fs, w, fs]);
        let x = self.b.g.transpose_(x, vec![0, 2, 4, 1, 3]);
        let mut x = self.b.reshape(x, &[c, 1, fs * fs, h * w]);
        let mut each = c * fs * fs;
        if frames {
            let pads = vec![[0, 0], [1, 0], [0, 0], [0, 0]];
            x = self.b.g.pad_(x, pads, PadMode::Constant(0.0));
            each *= 2;
        }
        let x = self.b.reshape(x, &[out, each / out, h * w]);
        let x = self.b.g.mean(x, vec![1], false);
        self.b.reshape(x, &[1, out, h, w])
    }

    /// Repeat channels and unfold them into 2 x 2 pixels; with `frames` into two frames as well,
    /// of which the last one stays.
    fn duplicate_up(&mut self, x: NodeId, out: usize, frames: bool) -> NodeId {
        let [_, c, h, w] = self.dims(x);
        let ft = 1 + usize::from(frames);
        let x = self.b.reshape(x, &[c, 1, h * w]);
        let x = self.b.expand(x, &[c, out * ft * 4 / c, h * w]);
        let x = self.b.reshape(x, &[out, ft, 4 * h * w]);
        let x = self.b.g.narrow_(x, 1, ft - 1, 1);
        let x = self.b.reshape(x, &[out, 2, 2, h, w]);
        let x = self.b.g.transpose_(x, vec![0, 3, 1, 4, 2]);
        self.b.reshape(x, &[1, out, 2 * h, 2 * w])
    }

    /// Add `part` after `x`; `from` is where the level began.
    fn part(&mut self, part: &Part, x: NodeId, from: Option<NodeId>) -> Result<NodeId> {
        let cfg = self.cfg;
        let last = cfg.dim_mult.len() - 1;
        let from = from.context("the start of a level");
        match part {
            Part::DecoderIn => {
                let x = self.conv(x, "post_quant_conv", cfg.z_dim, 1)?;
                let x = self.conv(x, "decoder.conv_in", cfg.decoder_dims()[0], 3)?;
                self.mid(x, "decoder")
            }
            Part::EncoderIn => self.conv(x, "encoder.conv_in", cfg.encoder_dims()[0], 3),
            Part::Res { key, out } => self.res(x, key, *out),
            Part::Up(level) => {
                let out = cfg.decoder_dims()[level + 1];
                let [_, c, h, w] = self.dims(x);
                let wide = Shape::new(&[1, c, 2 * h, 2 * w], DType::F32);
                let y = self.b.g.add_node(Op::ResizeNearest2x, vec![x], wide);
                let key = format!("decoder.up_blocks.{level}.upsampler.resample.1");
                let y = self.conv(y, &key, out, 3)?;
                let short = self.duplicate_up(from?, out, cfg.temporal[last - 1 - level]);
                Ok(self.b.g.add(y, short))
            }
            Part::Down(level) => {
                let out = cfg.encoder_dims()[level + 1];
                if *level == last {
                    let short = self.average_down(from?, out, 1, false);
                    return Ok(self.b.g.add(x, short));
                }
                // One row and column of zeros, below and right.
                let pads = vec![[0, 0], [0, 0], [0, 1], [0, 1]];
                let y = self.b.g.pad_(x, pads, PadMode::Constant(0.0));
                let key = format!("encoder.down_blocks.{level}.downsampler.resample.1");
                let y = self.conv_with(y, &key, out, 3, 2, 0)?;
                let short = self.average_down(from?, out, 2, cfg.temporal[*level]);
                Ok(self.b.g.add(y, short))
            }
            Part::DecoderOut => self.tail(x, "decoder", CHANNELS),
            Part::EncoderOut => {
                let x = self.mid(x, "encoder")?;
                let x = self.tail(x, "encoder", 2 * cfg.z_dim)?;
                let x = self.conv(x, "quant_conv", 2 * cfg.z_dim, 1)?;
                Ok(self.b.g.narrow_(x, 1, 0, cfg.z_dim))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pixel is covered, and what neighbours share adds up to one.
    #[test]
    fn tiles_cover_a_picture() {
        for all in [64, 65, 100, 128, 172, 240] {
            let s = starts(all, TILE);
            assert_eq!((s[0], s[s.len() - 1] + TILE), (0, all), "{all}");
            assert!(
                s.windows(2)
                    .all(|p| p[0] < p[1] && p[1] - p[0] <= TILE - SHARED)
            );
        }
        let n = TILE * SCALE;
        for i in 0..SHARED * SCALE {
            let sum = weight(n - SHARED * SCALE + i, n, false, true) + weight(i, n, true, false);
            assert!((sum - 1.0).abs() < 1e-6, "{i}: {sum}");
        }
    }
}
