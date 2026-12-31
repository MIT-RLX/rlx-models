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

//! The two graphs: tokens to durations, and frames to pitch and filter parameters.

use anyhow::{Context, Result, ensure};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{BinaryOp, CmpOp, MaskKind, Op, RopeStyle};
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::Device;

use crate::config::Config;
use crate::dizione::symbols::{SYMBOLS, Tokens, is_spoken_id, is_vowel_id};
use crate::graph::{Graphs, Net, floats};
use crate::weights::{Manifest, Weights};

/// Sizes graphs are compiled for; shorter inputs are padded. The largest is the model's own.
const TOKEN_SIZES: [usize; 7] = [32, 48, 64, 96, 128, 192, 320];
const FRAME_SIZES: [usize; 13] = [
    64, 96, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1536,
];

/// How to speak.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// 0.25 to 4; 2 is twice as fast.
    pub speed: f32,
    /// Added to the logarithm of the pitch: 0.058 is about a semitone.
    pub pitch_shift: f32,
    /// 0 to 3: scales the movement of the pitch around its mean.
    pub pitch_range: f32,
    /// Seed of the noise in the sound.
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            speed: 1.0,
            pitch_shift: 0.0,
            pitch_range: 1.0,
            seed: 0,
        }
    }
}

impl Options {
    pub fn check(&self) -> Result<()> {
        ensure!(
            (0.25..=4.0).contains(&self.speed),
            "speed must be between 0.25 and 4, not {}",
            self.speed
        );
        ensure!(self.pitch_shift.is_finite(), "pitch_shift must be finite");
        ensure!(
            (0.0..=3.0).contains(&self.pitch_range),
            "pitch_range must be between 0 and 3, not {}",
            self.pitch_range
        );
        Ok(())
    }
}

/// What the network says about one utterance.
#[derive(Clone, Debug)]
pub struct Frames {
    /// Frames of each token.
    pub durations: Vec<usize>,
    pub count: usize,
    /// Log pitch relative to the reference, voicing and energy: `[count, 3]`.
    pub prosody: Vec<f32>,
    /// Outputs of the two filter heads, a row a frame.
    pub harmonic: Vec<f32>,
    pub noise: Vec<f32>,
}

pub struct Network {
    config: Config,
    weights: Weights,
    tokens: Graphs,
    frames: Graphs,
    /// Compile for the exact sizes instead of padding (tests).
    pub exact: bool,
}

fn manifest(c: &Config) -> Manifest {
    let d = c.channels;
    let mut out = Manifest::default();
    out.add("tokens.weight", &[SYMBOLS.len(), d]);
    out.add("stress.weight", &[3, d]);
    out.add("voices.weight", &[c.speakers.len(), d]);
    out.add("frame_voices.weight", &[c.speakers.len(), d]);
    for (stack, layers) in [
        ("encoder", c.encoder_layers),
        ("prosody_stack", c.prosody_layers),
        ("acoustic_stack", c.acoustic_layers),
    ] {
        for i in 0..layers {
            let block = format!("{stack}.blocks.{i}");
            out.norm(&format!("{block}.norm1"), d);
            out.linear(&format!("{block}.attention.qkv"), d, 3 * d);
            out.linear(&format!("{block}.attention.out"), d, d);
            out.norm(&format!("{block}.norm2"), d);
            out.conv(&format!("{block}.depthwise"), [d, 1, c.kernel]);
            out.linear(&format!("{block}.expand"), d, c.feedforward);
            out.linear(&format!("{block}.project"), c.feedforward, d);
        }
        out.norm(&format!("{stack}.norm"), d);
    }
    let p = c.predictor_channels;
    out.conv("duration.conv1", [p, d, 3]);
    out.conv("duration.conv2", [p, p, 3]);
    out.norm("duration.norm1", p);
    out.norm("duration.norm2", p);
    out.linear("duration.out", p, 2);
    out.linear("frame_position", 3, d);
    out.linear("prosody_head", d, 3);
    out.linear("prosody_projection", 3, d);
    out.linear("vocoder.harmonic", d, c.harmonic_outputs());
    out.linear("vocoder.noise", d, c.noise_outputs());
    out
}

/// A row of the layers that all three stacks share.
struct Layers<'n, 'w> {
    net: &'n mut Net<'w>,
    config: &'n Config,
    size: usize,
    /// `[1, size]`, 1 for what is not padding.
    mask: HirNodeId,
    /// The same as `[1, size, 1]`.
    keep: HirNodeId,
}

impl<'n, 'w> Layers<'n, 'w> {
    fn new(net: &'n mut Net<'w>, config: &'n Config, size: usize) -> Self {
        let mask = net.input("mask", &[1, size]);
        let keep = net.g().reshape_(mask, vec![1, size as i64, 1]);
        Self {
            net,
            config,
            size,
            mask,
            keep,
        }
    }

    fn masked(&mut self, x: HirNodeId) -> HirNodeId {
        self.net.g().mul(x, self.keep)
    }

    fn attention(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let (d, heads, size) = (self.config.channels, self.config.heads, self.size);
        let width = d / heads;
        let table = |f: fn(f64) -> f64| {
            move || {
                let angle =
                    |t: usize, i: usize| t as f64 * 10000f64.powf(-2.0 * i as f64 / width as f64);
                let rows = (0..size).flat_map(|t| (0..width / 2).map(move |i| (t, i)));
                rows.map(|(t, i)| f(angle(t, i)) as f32).collect()
            }
        };
        let cos = self
            .net
            .constant("@cos", &[size, width / 2], table(f64::cos));
        let sin = self
            .net
            .constant("@sin", &[size, width / 2], table(f64::sin));
        let qkv = self.net.linear(x, &format!("{name}.qkv"));
        let mut g = self.net.g();
        let [q, k, v] = [0, d, 2 * d].map(|at| g.narrow_(qkv, 2, at, d));
        let q = g.rope_styled(q, cos, sin, width, RopeStyle::GptJ);
        let k = g.rope_styled(k, cos, sin, width, RopeStyle::GptJ);
        let op = attention_kind_op(heads, width, None, MaskKind::Custom, None, None);
        let y = g.add_node(op, vec![q, k, v, self.mask], floats(&[1, size, d]));
        self.net.linear(y, &format!("{name}.out"))
    }

    /// A 1-D convolution along the sequence that keeps its length.
    fn conv(&mut self, x: HirNodeId, name: &str, kernel: usize, groups: usize) -> HirNodeId {
        let weight = self.net.weight(&format!("{name}.weight"));
        let bias = self.net.weight(&format!("{name}.bias"));
        let mut g = self.net.g();
        let shape = |g: &HirMut<'_>, id, axis| g.shape(id).dim(axis).unwrap_static();
        let (input, output) = (shape(&g, x, 2), shape(&g, weight, 0));
        let (n, i, o) = (self.size as i64, input as i64, output as i64);
        let weight = g.reshape_(weight, vec![o, i / groups as i64, 1, kernel as i64]);
        let x = g.transpose_(x, vec![0, 2, 1]);
        let x = g.reshape_(x, vec![1, i, 1, n]);
        let shape = floats(&[1, output, 1, self.size]);
        let y = g.conv2d(
            x,
            weight,
            [1, kernel],
            [1, 1],
            [0, kernel / 2],
            groups,
            shape,
        );
        let y = g.reshape_(y, vec![1, o, n]);
        let y = g.transpose_(y, vec![0, 2, 1]);
        g.add(y, bias)
    }

    fn block(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let h = self.net.norm(x, &format!("{name}.norm1"));
        let h = self.attention(h, &format!("{name}.attention"));
        let x = self.net.g().add(x, h);
        let x = self.masked(x);
        let h = self.net.norm(x, &format!("{name}.norm2"));
        // masked before the convolution, so that padding cannot leak back in
        let h = self.masked(h);
        let (kernel, groups) = (self.config.kernel, self.config.channels);
        let h = self.conv(h, &format!("{name}.depthwise"), kernel, groups);
        let h = self.net.linear(h, &format!("{name}.expand"));
        let h = self.net.g().gelu(h);
        let h = self.net.linear(h, &format!("{name}.project"));
        let x = self.net.g().add(x, h);
        self.masked(x)
    }

    fn stack(&mut self, mut x: HirNodeId, name: &str, layers: usize) -> HirNodeId {
        for i in 0..layers {
            x = self.block(x, &format!("{name}.blocks.{i}"));
        }
        let x = self.net.norm(x, &format!("{name}.norm"));
        self.masked(x)
    }

    /// Log frames and the logit of being there at all, for every token.
    fn duration(&mut self, mut x: HirNodeId) -> HirNodeId {
        for i in 1..=2 {
            x = self.masked(x);
            x = self.conv(x, &format!("duration.conv{i}"), 3, 1);
            x = self.net.g().gelu(x);
            x = self.net.norm(x, &format!("duration.norm{i}"));
        }
        self.net.linear(x, "duration.out")
    }
}

fn binary(net: &mut Net<'_>, op: BinaryOp, a: HirNodeId, b: HirNodeId) -> HirNodeId {
    let mut g = net.g();
    let shape = g.shape(a).clone();
    g.add_node(Op::Binary(op), vec![a, b], shape)
}

fn clamp(net: &mut Net<'_>, x: HirNodeId, low: f32, high: f32) -> HirNodeId {
    let (low, high) = (net.number(low), net.number(high));
    let x = binary(net, BinaryOp::Max, x, low);
    binary(net, BinaryOp::Min, x, high)
}

/// 1 where `x` is above zero.
fn positive(net: &mut Net<'_>, x: HirNodeId) -> HirNodeId {
    let zero = net.number(0.0);
    let mut g = net.g();
    let dims = g.shape(x).dims().iter().map(|d| d.unwrap_static());
    let shape = Shape::new(&dims.collect::<Vec<_>>(), DType::Bool);
    let above = g.add_node(Op::Compare(CmpOp::Gt), vec![x, zero], shape);
    g.cast(above, DType::F32)
}

/// ids, stress, voice, mask: the states of the tokens and their durations.
fn token_graph(net: &mut Net<'_>, c: &Config, size: usize) -> Vec<HirNodeId> {
    let (ids, stress) = (net.input("ids", &[size]), net.input("stress", &[size]));
    let voice = net.input("voice", &[1]);
    let tables = ["tokens", "stress", "voices"].map(|n| net.weight(&format!("{n}.weight")));
    let mut g = net.g();
    let x = g.gather_(tables[0], ids, 0);
    let s = g.gather_(tables[1], stress, 0);
    let v = g.gather_(tables[2], voice, 0);
    let x = g.add(x, s);
    let x = g.add(x, v);
    let x = g.reshape_(x, vec![1, size as i64, c.channels as i64]);
    let mut layers = Layers::new(net, c, size);
    let x = layers.masked(x);
    let x = layers.stack(x, "encoder", c.encoder_layers);
    let duration = layers.duration(x);
    vec![x, duration]
}

/// hidden (the state of each frame's token), position, voice, vowel, range, moved, mask: the prosody
/// and the parameters of the two filters.
fn frame_graph(net: &mut Net<'_>, c: &Config, size: usize) -> Vec<HirNodeId> {
    let hidden = net.input("hidden", &[1, size, c.channels]);
    let position = net.input("position", &[1, size, 3]);
    let voice = net.input("voice", &[1]);
    let vowel = net.input("vowel", &[1, size, 1]);
    let range = net.input("range", &[1]);
    // 0 leaves the pitch as it is
    let moved = net.input("moved", &[1]);
    let table = net.weight("frame_voices.weight");
    let voice = net.g().gather_(table, voice, 0);
    let position = net.linear(position, "frame_position");
    let mut g = net.g();
    let x = g.add(hidden, position);
    let x = g.add(x, voice);
    let mut layers = Layers::new(net, c, size);
    let x = layers.masked(x);
    let hidden = layers.stack(x, "prosody_stack", c.prosody_layers);
    let prosody = layers.net.linear(hidden, "prosody_head");
    let prosody = layers.masked(prosody);

    let keep = layers.keep;
    let net = &mut *layers.net;
    let [pitch, voicing, energy] = [0, 1, 2].map(|i| net.g().narrow_(prosody, 2, i, 1));
    // a vowel is voiced: its logit is at least 2
    let two = net.number(2.0);
    let raised = binary(net, BinaryOp::Max, voicing, two);
    let mut g = net.g();
    let step = g.sub(raised, voicing);
    let step = g.mul(step, vowel);
    let voicing = g.add(voicing, step);
    // the movement of the pitch around its voiced mean, scaled
    let voiced = positive(net, voicing);
    let one = net.number(1.0);
    let mut g = net.g();
    let counted = g.mul(voiced, keep);
    let sum = g.mul(pitch, counted);
    let sum = g.sum(sum, vec![1], true);
    let count = g.sum(counted, vec![1], true);
    let count = binary(net, BinaryOp::Max, count, one);
    let mut g = net.g();
    let mean = g.div(sum, count);
    let away = g.sub(pitch, mean);
    let away = g.mul(away, range);
    let wide = g.add(mean, away);
    let wide = g.mul(wide, moved);
    let kept = g.sub(one, moved);
    let pitch = g.mul(pitch, kept);
    let pitch = g.add(pitch, wide);

    let low = clamp(net, pitch, -2.0, 1.5);
    let level = clamp(net, energy, -4.5, 3.0);
    let condition = net.g().concat_(vec![low, voiced, level], 2);
    let condition = net.linear(condition, "prosody_projection");
    let x = net.g().add(hidden, condition);
    let prosody = net.g().concat_(vec![pitch, voicing, energy], 2);
    let x = layers.masked(x);
    let x = layers.stack(x, "acoustic_stack", c.acoustic_layers);
    let harmonic = layers.net.linear(x, "vocoder.harmonic");
    let noise = layers.net.linear(x, "vocoder.noise");
    vec![prosody, harmonic, noise]
}

/// The smallest size that holds `n`.
fn padded(n: usize, sizes: &[usize], most: usize) -> usize {
    let fits = sizes.iter().copied().find(|&s| s >= n);
    fits.unwrap_or(most).min(most).max(n)
}

fn mask(n: usize, size: usize) -> Vec<f32> {
    (0..size).map(|i| (i < n) as u8 as f32).collect()
}

impl Network {
    /// Every tensor of `weights` is read; a missing or an extra one is an error.
    pub fn new(config: Config, weights: Weights, device: Device) -> Result<Self> {
        rlx_core::validate_standard_device("tiny-voca", device)?;
        Ok(Self {
            weights: weights.take(&manifest(&config)).context("tiny-voca")?,
            config,
            tokens: Graphs::new(device),
            frames: Graphs::new(device),
            exact: false,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Durations and filter parameters of one utterance, `None` when it needs more frames than
    /// the model has.
    pub fn run(
        &mut self,
        tokens: &Tokens,
        voice: usize,
        options: &Options,
    ) -> Result<Option<Frames>> {
        options.check()?;
        let c = &self.config;
        let (n, d) = (tokens.len(), c.channels);
        ensure!(voice < c.speakers.len(), "no voice number {voice}");
        ensure!(
            (1..=c.max_tokens).contains(&n) && tokens.stress.len() == n,
            "{n} tokens; an utterance has 1 to {}",
            c.max_tokens
        );
        ensure!(
            tokens.ids.iter().all(|&i| (i as usize) < SYMBOLS.len())
                && tokens.stress.iter().all(|&s| s < 3),
            "a token or a stress outside the inventory"
        );
        let size = match self.exact {
            true => n,
            false => padded(n, &TOKEN_SIZES, c.max_tokens),
        };
        let row = |values: &mut dyn Iterator<Item = f32>| -> Vec<f32> {
            let mut out: Vec<f32> = values.collect();
            out.resize(size, 0.0);
            out
        };
        let ids = row(&mut tokens.ids.iter().map(|&i| i as f32));
        let stress = row(&mut tokens.stress.iter().map(|&s| s as f32));
        let voice = [voice as f32];
        let keep = mask(n, size);
        let inputs = [
            ("ids", &ids[..]),
            ("stress", &stress),
            ("voice", &voice),
            ("mask", &keep),
        ];
        let out = self.tokens.run(size, &inputs, &self.weights, |net| {
            token_graph(net, c, size)
        })?;
        let [hidden, duration] = &out[..] else {
            anyhow::bail!("the token graph returned {} outputs", out.len());
        };
        // a phone is heard for at least a frame; a pause only when its logit says so
        let durations: Vec<usize> = (0..n)
            .map(|i| {
                let (log, there) = (duration[2 * i], duration[2 * i + 1]);
                let frames = log.clamp(0.0, 400f32.ln_1p()).exp_m1() / options.speed;
                let present = is_spoken_id(tokens.ids[i]) || there > 0.0;
                present as usize * (frames.round_ties_even() as usize).max(1)
            })
            .collect();
        let count: usize = durations.iter().sum();
        ensure!(count > 0, "the utterance has no frames");
        if count > c.max_frames {
            return Ok(None);
        }

        let size = match self.exact {
            true => count,
            false => padded(count, &FRAME_SIZES, c.max_frames),
        };
        let mut states = Vec::with_capacity(size * d);
        let (mut position, mut vowel) = (Vec::with_capacity(3 * size), Vec::with_capacity(size));
        for (i, &frames) in durations.iter().enumerate() {
            for k in 0..frames {
                states.extend_from_slice(&hidden[i * d..(i + 1) * d]);
                let part = (k as f32 + 0.5) / frames as f32;
                position.extend([part, 1.0 - part, (frames as f32).ln_1p() / 4.0]);
                vowel.push(is_vowel_id(tokens.ids[i]) as u8 as f32);
            }
        }
        states.resize(size * d, 0.0);
        position.resize(3 * size, 0.0);
        vowel.resize(size, 0.0);
        let keep = mask(count, size);
        let range = [options.pitch_range];
        let moved = [(options.pitch_range != 1.0) as u8 as f32];
        let inputs = [
            ("hidden", &states[..]),
            ("position", &position),
            ("voice", &voice),
            ("vowel", &vowel),
            ("range", &range),
            ("moved", &moved),
            ("mask", &keep),
        ];
        let out = self.frames.run(size, &inputs, &self.weights, |net| {
            frame_graph(net, c, size)
        })?;
        let [prosody, harmonic, noise] = &out[..] else {
            anyhow::bail!("the frame graph returned {} outputs", out.len());
        };
        Ok(Some(Frames {
            durations,
            count,
            prosody: prosody[..3 * count].to_vec(),
            harmonic: harmonic[..c.harmonic_outputs() * count].to_vec(),
            noise: noise[..c.noise_outputs() * count].to_vec(),
        }))
    }
}
