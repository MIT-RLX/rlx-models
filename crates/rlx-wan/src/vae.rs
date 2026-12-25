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

//! `AutoencoderKLWan`: the causal video autoencoders of Wan 2.1 (16 channels,
//! stride 4 x 8 x 8) and Wan 2.2 (48 channels, stride 4 x 16 x 16).
//!
//! A video is coded in chunks: its first frame alone, then four frames at a
//! time, one latent frame each. Every causal convolution keeps the last two
//! frames of its input for the next chunk, zeros before the first; the graphs
//! take that state as inputs and return it. A chunk goes through a list of small
//! graphs, a residual block each at most, compiled for the run and dropped: the
//! full-size activations and the state of one block are in a graph at a time.

use anyhow::{Context, Result, ensure};
use rlx_ir::HirGraphExt;
use rlx_runtime::Device;

use crate::config::{VAE_TIME_STRIDE, VaeConfig};
use crate::graph::{Builder, Node, run};
use crate::weights::Store;

/// Frames of history a 3-frame causal kernel needs.
const HISTORY: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chunk {
    /// The first frame: no history, no temporal resampling.
    First,
    Later,
}

/// The layers of one graph.
#[derive(Debug, Clone)]
enum Part {
    DecoderIn,
    EncoderIn,
    Res {
        key: String,
        out: usize,
    },
    /// The end of a level: resampling and Wan 2.2's shortcut from its start.
    Up {
        level: usize,
    },
    Down {
        level: usize,
        key: String,
    },
    DecoderOut,
    EncoderOut,
}

struct Net<'a, 'c> {
    b: Builder<'a>,
    cfg: &'c VaeConfig,
    chunk: Chunk,
    /// State inputs so far (later chunks only), in the order the layers run.
    state: usize,
    /// The state each layer leaves for the next chunk, in the same order.
    next: Vec<Node>,
}

impl<'a, 'c> Net<'a, 'c> {
    fn new(name: &str, store: &'a Store, cfg: &'c VaeConfig, chunk: Chunk) -> Self {
        Self {
            b: Builder::new(name, store),
            cfg,
            chunk,
            state: 0,
            next: Vec::new(),
        }
    }

    fn dims(&self, x: Node) -> [usize; 5] {
        self.b.dims(x).try_into().expect("a [1, C, T, H, W] tensor")
    }

    /// Join the last `frames` frames this layer saw with `x`, and keep the last
    /// `frames` of the result for the next chunk.
    fn with_history(&mut self, x: Node, frames: usize) -> Node {
        let [n, c, _, h, w] = self.dims(x);
        let name = format!("s{}", self.state);
        self.state += 1;
        let old = self.b.input(&name, &[n, c, frames, h, w]);
        let mut g = self.b.g();
        let all = g.concat_(vec![old, x], 2);
        let t = g.shape(all).dim(2).unwrap_static();
        let new = g.narrow_(all, 2, t - frames, frames);
        self.next.push(new);
        all
    }

    /// The state a layer leaves after the first frame `x`: `[0, x]`, or two
    /// frames of zeros when it did not run.
    fn start_history(&mut self, x: Node, ran: bool) {
        let zero = self
            .b
            .value(&format!("zero{}", self.next.len()), vec![0.0], &[1; 5]);
        let mut g = self.b.g();
        let zeros = g.mul(x, zero);
        let new = g.concat_(vec![zeros, if ran { x } else { zeros }], 2);
        self.next.push(new);
    }

    /// A convolution whose kernel spans `k[0]` frames, the last one current.
    fn causal(&mut self, x: Node, key: &str, out: usize, k: [usize; 3]) -> Result<Node> {
        let [_, c, t, ..] = self.dims(x);
        let pad = [0, k[1] / 2, k[2] / 2];
        let bias = self.b.weight(&format!("{key}.bias"), &[1, out, 1, 1, 1])?;
        let name = format!("{key}.weight");
        if k[0] == 1 {
            let w = self.b.weight(&name, &[out, c, 1, k[1], k[2]])?;
            return self.b.conv3d(x, w, bias, [1; 3], pad);
        }
        if self.chunk == Chunk::First {
            // One frame after two of zeros: only the kernel's last slice counts.
            debug_assert_eq!(t, 1);
            let v = self.b.store.load(&name)?;
            let area = k[1] * k[2];
            ensure!(
                v.len() == out * c * k[0] * area,
                "`{name}` has {} values",
                v.len()
            );
            let last: Vec<f32> = v
                .chunks(k[0] * area)
                .flat_map(|kernel| &kernel[(k[0] - 1) * area..])
                .copied()
                .collect();
            let w = self.b.value(&name, last, &[out, c, 1, k[1], k[2]]);
            self.start_history(x, true);
            return self.b.conv3d(x, w, bias, [1; 3], pad);
        }
        let w = self.b.weight(&name, &[out, c, k[0], k[1], k[2]])?;
        let x = self.with_history(x, HISTORY);
        self.b.conv3d(x, w, bias, [1; 3], pad)
    }

    /// Each pixel's channels scaled to unit RMS, times `gamma`.
    fn norm(&mut self, x: Node, key: &str) -> Result<Node> {
        let c = self.dims(x)[1];
        let gamma = self.b.weight(key, &[1, c, 1, 1, 1])?;
        // Keeps an all-zero pixel at zero.
        let tiny = self.b.value(&format!("{key}.tiny"), vec![1e-20], &[1; 5]);
        let mut g = self.b.g();
        let sq = g.mul(x, x);
        let m = g.mean(sq, vec![1], true);
        let m = g.add(m, tiny);
        let r = g.sqrt(m);
        let y = g.div(x, r);
        Ok(g.mul(y, gamma))
    }

    fn res(&mut self, x: Node, key: &str, out: usize) -> Result<Node> {
        let c = self.dims(x)[1];
        let skip = if c == out {
            x
        } else {
            self.causal(x, &format!("{key}.conv_shortcut"), out, [1; 3])?
        };
        let mut h = x;
        for n in 1..=2 {
            h = self.norm(h, &format!("{key}.norm{n}.gamma"))?;
            h = self.b.g().silu(h);
            h = self.causal(h, &format!("{key}.conv{n}"), out, [3; 3])?;
        }
        Ok(self.b.g().add(h, skip))
    }

    /// Single-head self-attention over the pixels of each frame.
    fn attention(&mut self, x: Node, key: &str) -> Result<Node> {
        let [_, c, t, h, w] = self.dims(x);
        let y = self.norm(x, &format!("{key}.norm.gamma"))?;
        let y = self.b.reshape(y, &[c, t, h * w]);
        let y = self.b.g().transpose_(y, vec![1, 2, 0]);
        let qkv = self.b.linear(y, &format!("{key}.to_qkv"))?;
        let [q, k, v] = [0, 1, 2].map(|i| self.b.g().narrow_(qkv, 2, i * c, c));
        let y = self.b.attention(q, k, v, 1, c);
        let y = self.b.linear(y, &format!("{key}.proj"))?;
        let y = self.b.g().transpose_(y, vec![2, 0, 1]);
        let y = self.b.reshape(y, &[1, c, t, h, w]);
        Ok(self.b.g().add(x, y))
    }

    fn mid(&mut self, x: Node, side: &str) -> Result<Node> {
        let c = self.dims(x)[1];
        let x = self.res(x, &format!("{side}.mid_block.resnets.0"), c)?;
        let x = self.attention(x, &format!("{side}.mid_block.attentions.0"))?;
        self.res(x, &format!("{side}.mid_block.resnets.1"), c)
    }

    fn tail(&mut self, x: Node, side: &str, out: usize) -> Result<Node> {
        let x = self.norm(x, &format!("{side}.norm_out.gamma"))?;
        let x = self.b.g().silu(x);
        self.causal(x, &format!("{side}.conv_out"), out, [3; 3])
    }

    /// A per-frame 3 x 3 convolution.
    fn frame_conv(
        &mut self,
        x: Node,
        key: &str,
        out: usize,
        stride: usize,
        pad: usize,
    ) -> Result<Node> {
        let c = self.dims(x)[1];
        let w = self
            .b
            .weight(&format!("{key}.weight"), &[out, c, 1, 3, 3])?;
        let bias = self.b.weight(&format!("{key}.bias"), &[1, out, 1, 1, 1])?;
        self.b
            .conv3d(x, w, bias, [1, stride, stride], [0, pad, pad])
    }

    fn upsample(&mut self, mut x: Node, key: &str, out: usize, temporal: bool) -> Result<Node> {
        let [_, c, t, h, w] = self.dims(x);
        if temporal && self.chunk == Chunk::First {
            self.start_history(x, false);
        } else if temporal {
            let y = self.causal(x, &format!("{key}.time_conv"), 2 * c, [3, 1, 1])?;
            // Each frame's channels hold two frames.
            let y = self.b.reshape(y, &[2, c, t, h * w]);
            let y = self.b.g().transpose_(y, vec![1, 2, 0, 3]);
            x = self.b.reshape(y, &[1, c, 2 * t, h, w]);
        }
        let t = self.dims(x)[2];
        let y = self.b.reshape(x, &[1, c * t, h, w]);
        let y = self.b.g().resize_nearest_2x(y);
        let y = self.b.reshape(y, &[1, c, t, 2 * h, 2 * w]);
        self.frame_conv(y, &format!("{key}.resample.1"), out, 1, 1)
    }

    fn downsample(&mut self, x: Node, key: &str, temporal: bool) -> Result<Node> {
        let c = self.dims(x)[1];
        // One row and column of zeros, below and right.
        let pads = vec![[0, 0], [0, 0], [0, 0], [0, 1], [0, 1]];
        let x = self.b.g().pad_(x, pads, rlx_ir::op::PadMode::Constant(0.0));
        let x = self.frame_conv(x, &format!("{key}.resample.1"), c, 2, 0)?;
        if !temporal {
            return Ok(x);
        }
        if self.chunk == Chunk::First {
            self.next.push(x);
            return Ok(x);
        }
        let x = self.with_history(x, 1);
        let key = format!("{key}.time_conv");
        let w = self.b.weight(&format!("{key}.weight"), &[c, c, 3, 1, 1])?;
        let bias = self.b.weight(&format!("{key}.bias"), &[1, c, 1, 1, 1])?;
        self.b.conv3d(x, w, bias, [2, 1, 1], [0; 3])
    }

    /// Wan 2.2's encoder shortcut: fold `ft x fs x fs` pixels into channels and
    /// average groups of them down to `out`.
    fn average_down(&mut self, x: Node, out: usize, ft: usize, fs: usize) -> Node {
        let [_, c, t, h, w] = self.dims(x);
        let pad = (ft - t % ft) % ft;
        let x = if pad > 0 {
            let pads = vec![[0, 0], [0, 0], [pad, 0], [0, 0], [0, 0]];
            self.b.g().pad_(x, pads, rlx_ir::op::PadMode::Constant(0.0))
        } else {
            x
        };
        let (t, h, w) = ((t + pad) / ft, h / fs, w / fs);
        let x = self.b.reshape(x, &[c, t, ft, h, fs, w, fs]);
        let x = self.b.g().transpose_(x, vec![0, 2, 4, 6, 1, 3, 5]);
        let group = c * ft * fs * fs / out;
        let x = self.b.reshape(x, &[out, group, t * h * w]);
        let x = self.b.g().mean(x, vec![1], false);
        self.b.reshape(x, &[1, out, t, h, w])
    }

    /// Wan 2.2's decoder shortcut: repeat channels and unfold them into
    /// `ft x 2 x 2` pixels. The first chunk keeps the last of its `ft` frames.
    fn duplicate_up(&mut self, x: Node, out: usize, ft: usize) -> Node {
        let [_, c, t, h, w] = self.dims(x);
        let repeats = out * ft * 4 / c;
        let x = self.b.reshape(x, &[c, 1, t * h * w]);
        let wide = [c, repeats, t * h * w].map(|d| d as i64).to_vec();
        let x = self.b.g().expand_(x, wide);
        let x = self.b.reshape(x, &[out, ft, 2, 2, t, h, w]);
        let x = self.b.g().transpose_(x, vec![0, 4, 1, 5, 2, 6, 3]);
        let x = self.b.reshape(x, &[1, out, t * ft, 2 * h, 2 * w]);
        if self.chunk == Chunk::First && ft > 1 {
            self.b.g().narrow_(x, 2, ft - 1, t * ft - (ft - 1))
        } else {
            x
        }
    }

    /// Add `part` after `x`; `from` is where the level began (Wan 2.2).
    fn part(&mut self, part: &Part, x: Node, from: Option<Node>) -> Result<Node> {
        let cfg = self.cfg;
        let last = cfg.dim_mult.len() - 1;
        match part {
            Part::DecoderIn => {
                let x = self.causal(x, "post_quant_conv", cfg.z_dim, [1; 3])?;
                let x = self.causal(x, "decoder.conv_in", cfg.decoder_dims()[0], [3; 3])?;
                self.mid(x, "decoder")
            }
            Part::EncoderIn => self.causal(x, "encoder.conv_in", cfg.encoder_dims()[0], [3; 3]),
            Part::Res { key, out } => self.res(x, key, *out),
            Part::Up { level } => {
                let out = cfg.decoder_dims()[level + 1];
                let temporal = cfg.temporal_upsample(*level);
                let to = if cfg.residual { out } else { out / 2 };
                let x = self.upsample(x, &cfg.upsampler(*level), to, temporal)?;
                let Some(from) = from else { return Ok(x) };
                let short = self.duplicate_up(from, out, 1 + temporal as usize);
                Ok(self.b.g().add(x, short))
            }
            Part::Down { level, key } => {
                let more = *level < last;
                let temporal = more && cfg.temporal_downsample[*level];
                let x = if more {
                    self.downsample(x, key, temporal)?
                } else {
                    x
                };
                let Some(from) = from else { return Ok(x) };
                let (ft, fs) = (1 + temporal as usize, 1 + more as usize);
                let short = self.average_down(from, cfg.encoder_dims()[level + 1], ft, fs);
                Ok(self.b.g().add(x, short))
            }
            Part::DecoderOut => self.tail(x, "decoder", cfg.pixel_channels()),
            Part::EncoderOut => {
                let x = self.mid(x, "encoder")?;
                let x = self.tail(x, "encoder", 2 * cfg.z_dim)?;
                let x = self.causal(x, "quant_conv", 2 * cfg.z_dim, [1; 3])?;
                Ok(self.b.g().narrow_(x, 1, 0, cfg.z_dim))
            }
        }
    }
}

fn decoder_parts(cfg: &VaeConfig) -> Vec<Part> {
    let last = cfg.dim_mult.len() - 1;
    let mut parts = vec![Part::DecoderIn];
    for level in 0..=last {
        parts.extend((0..=cfg.num_res_blocks).map(|j| Part::Res {
            key: format!("decoder.up_blocks.{level}.resnets.{j}"),
            out: cfg.decoder_dims()[level + 1],
        }));
        if level < last {
            parts.push(Part::Up { level });
        }
    }
    parts.push(Part::DecoderOut);
    parts
}

fn encoder_parts(cfg: &VaeConfig) -> Vec<Part> {
    let last = cfg.dim_mult.len() - 1;
    let mut parts = vec![Part::EncoderIn];
    // Wan 2.1 numbers its layers through all levels.
    let mut flat = 0;
    let mut next = |level: usize, name: String| {
        flat += 1;
        if cfg.residual {
            format!("encoder.down_blocks.{level}.{name}")
        } else {
            format!("encoder.down_blocks.{}", flat - 1)
        }
    };
    for level in 0..=last {
        parts.extend((0..cfg.num_res_blocks).map(|j| Part::Res {
            key: next(level, format!("resnets.{j}")),
            out: cfg.encoder_dims()[level + 1],
        }));
        if level < last || cfg.residual {
            let key = next(level, "downsampler".into());
            parts.push(Part::Down { level, key });
        }
    }
    parts.push(Part::EncoderOut);
    parts
}

/// A coder between chunks.
struct Coder<'a, 'c> {
    store: &'a Store,
    cfg: &'c VaeConfig,
    device: Device,
    parts: Vec<Part>,
    /// Per part, what its layers keep of the chunks so far.
    state: Vec<Vec<Vec<f32>>>,
    chunk: Chunk,
}

impl Coder<'_, '_> {
    /// Run a chunk `[1, C, T, H, W]`; `more` says that another one follows.
    fn run(&mut self, x: Vec<f32>, shape: [usize; 5], more: bool) -> Result<Vec<f32>> {
        let (mut x, mut shape) = (x, shape);
        let mut from: Option<(Vec<f32>, [usize; 5])> = None;
        for (part, state) in self.parts.iter().zip(&mut self.state) {
            let level_end = matches!(part, Part::Up { .. } | Part::Down { .. });
            if self.cfg.residual && matches!(part, Part::Res { .. }) && from.is_none() {
                from = Some((x.clone(), shape));
            }
            let start = from.take_if(|_| level_end);

            let mut net = Net::new("wan_vae", self.store, self.cfg, self.chunk);
            let node = net.b.input("x", &shape);
            let start_node = start.as_ref().map(|(_, s)| net.b.input("from", s));
            let y = net.part(part, node, start_node)?;
            shape = net.dims(y);
            ensure!(
                state.len() == net.state,
                "{} state tensors for {} layers",
                state.len(),
                net.state
            );
            let mut outputs = vec![y];
            if more {
                outputs.append(&mut net.next);
            }
            let mut graph = net.b.compile(outputs, self.device)?;
            let names: Vec<String> = (0..state.len()).map(|i| format!("s{i}")).collect();
            let mut inputs: Vec<(&str, &[f32])> = vec![("x", &x)];
            if let Some((v, _)) = &start {
                inputs.push(("from", v));
            }
            inputs.extend(names.iter().zip(&*state).map(|(n, s)| (n.as_str(), &s[..])));
            let mut out = run(&mut graph, &inputs)?.into_iter();
            x = out.next().context("no output")?;
            *state = out.collect();
        }
        self.chunk = Chunk::Later;
        Ok(x)
    }
}

/// `[3, T, H, W]` pixels to `[3 p p, T, H / p, W / p]`; a pixel's channel index is
/// `(c, x, y)`.
pub fn fold(x: &[f32], p: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    if p == 1 {
        return x.to_vec();
    }
    let mut out = Vec::with_capacity(x.len());
    for c in 0..3 {
        for dx in 0..p {
            for dy in 0..p {
                for f in 0..t {
                    for y in 0..h / p {
                        let row = ((c * t + f) * h + y * p + dy) * w + dx;
                        out.extend((0..w / p).map(|z| x[row + z * p]));
                    }
                }
            }
        }
    }
    out
}

/// The inverse of [`fold`]; `h` and `w` are the pixel size.
pub fn unfold(x: &[f32], p: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    if p == 1 {
        return x.to_vec();
    }
    let mut out = vec![0.0; x.len()];
    let mut it = x.iter();
    for c in 0..3 {
        for dx in 0..p {
            for dy in 0..p {
                for f in 0..t {
                    for y in 0..h / p {
                        let row = ((c * t + f) * h + y * p + dy) * w + dx;
                        for z in 0..w / p {
                            out[row + z * p] = *it.next().expect("same number of values");
                        }
                    }
                }
            }
        }
    }
    out
}

/// One step of `[C, T, ...]`: frames `at..at + n` of every channel.
fn frames(x: &[f32], channels: usize, total: usize, at: usize, n: usize) -> Vec<f32> {
    let plane = x.len() / (channels * total);
    let mut out = Vec::with_capacity(channels * n * plane);
    for c in 0..channels {
        let from = (c * total + at) * plane;
        out.extend_from_slice(&x[from..from + n * plane]);
    }
    out
}

/// An open autoencoder.
pub struct WanVae<'a> {
    store: &'a Store,
    cfg: VaeConfig,
    device: Device,
}

impl<'a> WanVae<'a> {
    pub fn new(store: &'a Store, cfg: VaeConfig, device: Device) -> Result<Self> {
        store.index().expect(&cfg.tensors())?;
        Ok(Self { store, cfg, device })
    }

    pub fn config(&self) -> &VaeConfig {
        &self.cfg
    }

    /// Decode normalized latents `[z, T, h, w]`. `sink` gets each chunk of
    /// `[3, 1 or 4, H, W]` pixels in -1..1 as it is finished, with its frame
    /// count, so a long video is never held whole.
    pub fn decode(
        &self,
        latents: &[f32],
        t: usize,
        h: usize,
        w: usize,
        mut sink: impl FnMut(&[f32], usize) -> Result<()>,
    ) -> Result<()> {
        let z = self.cfg.z_dim;
        ensure!(
            t > 0 && h > 0 && w > 0 && latents.len() == z * t * h * w,
            "latents have {} values, expected {z} x {t} x {h} x {w}",
            latents.len()
        );
        ensure!(
            latents.iter().all(|v| v.is_finite()),
            "latents are not finite"
        );
        let plane = t * h * w;
        let x: Vec<f32> = latents
            .iter()
            .enumerate()
            .map(|(i, v)| v * self.cfg.latents_std[i / plane] + self.cfg.latents_mean[i / plane])
            .collect();
        let s = self.cfg.spatial_stride();
        let mut coder = self.coder(decoder_parts(&self.cfg));
        for i in 0..t {
            let y = coder.run(frames(&x, z, t, i, 1), [1, z, 1, h, w], i + 1 < t)?;
            let n = if i == 0 { 1 } else { VAE_TIME_STRIDE };
            let mut y = unfold(&y, self.cfg.patch, n, h * s, w * s);
            y.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
            sink(&y, n)?;
        }
        Ok(())
    }

    fn coder(&self, parts: Vec<Part>) -> Coder<'a, '_> {
        Coder {
            store: self.store,
            cfg: &self.cfg,
            device: self.device,
            state: vec![Vec::new(); parts.len()],
            parts,
            chunk: Chunk::First,
        }
    }

    /// Encode `4 n + 1` frames `[3, T, H, W]` in -1..1 to the normalized mean
    /// `[z, n + 1, h, w]`.
    pub fn encode(&self, video: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        ensure!(
            video.len() == 3 * t * h * w,
            "video has {} values, expected 3 x {t} x {h} x {w}",
            video.len()
        );
        self.encode_with(t, h, w, |at, n| Ok(frames(video, 3, t, at, n)))
    }

    /// [`Self::encode`] with the frames `at..at + n` supplied by `source` as
    /// `[3, n, H, W]`.
    pub fn encode_with(
        &self,
        t: usize,
        h: usize,
        w: usize,
        mut source: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let (s, p, z) = (self.cfg.spatial_stride(), self.cfg.patch, self.cfg.z_dim);
        ensure!(
            t % VAE_TIME_STRIDE == 1,
            "{t} frames: expected a multiple of 4, plus 1"
        );
        ensure!(
            h > 0 && w > 0 && h.is_multiple_of(s) && w.is_multiple_of(s),
            "frame size {w}x{h} is not a multiple of {s}"
        );
        let mut parts = Vec::new();
        let mut coder = self.coder(encoder_parts(&self.cfg));
        let mut at = 0;
        while at < t {
            let n = if at == 0 { 1 } else { VAE_TIME_STRIDE };
            let x = source(at, n)?;
            ensure!(x.len() == 3 * n * h * w, "a chunk of the wrong size");
            ensure!(x.iter().all(|v| v.is_finite()), "video is not finite");
            at += n;
            let shape = [1, 3 * p * p, n, h / p, w / p];
            parts.push(coder.run(fold(&x, p, n, h, w), shape, at < t)?);
        }
        let plane = (h / s) * (w / s);
        let mut out = Vec::with_capacity(z * parts.len() * plane);
        for c in 0..z {
            let (m, d) = (self.cfg.latents_mean[c], self.cfg.latents_std[c]);
            for part in &parts {
                out.extend(part[c * plane..][..plane].iter().map(|v| (v - m) / d));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_is_undone() {
        let x: Vec<f32> = (0..3 * 2 * 4 * 6).map(|i| i as f32).collect();
        let y = fold(&x, 2, 2, 4, 6);
        assert_ne!(x, y);
        // Channel 1 holds the pixels one row down, channel 2 those one to the right.
        assert_eq!(y[..2], [0.0, 2.0]);
        assert_eq!((y[12], y[24]), (6.0, 1.0));
        assert_eq!(unfold(&y, 2, 2, 4, 6), x);
        assert_eq!(fold(&x, 1, 2, 4, 6), x);
    }
}
