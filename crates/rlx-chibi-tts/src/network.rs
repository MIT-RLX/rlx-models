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
//! The voice: tokens to durations, and frames to pitch and filter parameters.

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::op::{BinaryOp, CmpOp, Op, RopeStyle};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::Device;

use crate::config::Config;
use crate::graph::{Graphs, Net, fitting, mask};
use crate::text::{PITCH_VALUES, SYMBOLS, Tokens, is_edge_id, is_spoken_id, is_vowel_id};
use crate::weights::{Data, Manifest, Weights};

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
    /// Frames of the silence at the two edges.
    pub edges: [usize; 2],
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
    let (d, voices) = (c.channels, c.voices.len());
    let mut out = Manifest::default();
    out.matrix("tokens.weight", [SYMBOLS.len(), d]);
    out.matrix("stress.weight", [PITCH_VALUES, d]);
    out.matrix("voices.weight", [voices, d]);
    out.matrix("frame_voices.weight", [voices, d]);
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
            out.depthwise(&format!("{block}.depthwise"), d, c.kernel);
            out.linear(&format!("{block}.expand"), d, c.feedforward);
            out.linear(&format!("{block}.project"), c.feedforward, d);
        }
        out.norm(&format!("{stack}.norm"), d);
    }
    let p = c.predictor_channels;
    out.convolution("duration.conv1", [p, d, 3]);
    out.convolution("duration.conv2", [p, p, 3]);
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

/// The layers that the three stacks share, on `size` rows of which some are padding.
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

    fn attention(&mut self, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let (d, heads, size) = (self.config.channels, self.config.heads, self.size);
        let width = d / heads;
        let table = |f: fn(f64) -> f64| {
            move || {
                let rate = |i: usize| 10000f64.powf(-2.0 * i as f64 / width as f64);
                let rows = (0..size).flat_map(|t| (0..width / 2).map(move |i| (t, i)));
                let values = rows.map(|(t, i)| f(t as f64 * rate(i)) as f32);
                Ok(Data::F32(values.collect()))
            }
        };
        let shape = [size, width / 2];
        let cos = self.net.param("@cos", &shape, table(f64::cos))?;
        let sin = self.net.param("@sin", &shape, table(f64::sin))?;
        let qkv = self.net.linear(x, &format!("{name}.qkv"))?;
        let mut g = self.net.g();
        let [q, k, v] = [0, d, 2 * d].map(|at| g.narrow_(qkv, 2, at, d));
        let q = g.rope_styled(q, cos, sin, width, RopeStyle::GptJ);
        let k = g.rope_styled(k, cos, sin, width, RopeStyle::GptJ);
        let y = self.net.attention([q, k, v], self.mask, heads);
        self.net.linear(y, &format!("{name}.out"))
    }

    /// Each channel with its own taps: a sum of shifted rows, which is faster on a CPU than a
    /// convolution of one channel a group.
    fn depthwise(&mut self, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let (taps, d, size) = (self.config.kernel, self.config.channels, self.size);
        let weight = self.net.weight(&format!("{name}.weight"))?;
        let mut sum = self.net.weight(&format!("{name}.bias"))?;
        let x = self.net.padded(x, taps / 2)?;
        let mut g = self.net.g();
        for tap in 0..taps {
            let w = g.narrow_(weight, 0, tap, 1);
            let w = g.reshape_(w, vec![d as i64]);
            let row = g.narrow_(x, 1, tap, size);
            let part = g.mul(row, w);
            sum = g.add(part, sum);
        }
        Ok(sum)
    }

    fn block(&mut self, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let h = self.net.norm(x, &format!("{name}.norm1"))?;
        let h = self.attention(h, &format!("{name}.attention"))?;
        let x = self.net.g().add(x, h);
        let x = self.masked(x);
        let h = self.net.norm(x, &format!("{name}.norm2"))?;
        // masked before the convolution, so that padding cannot leak back in
        let h = self.masked(h);
        let h = self.depthwise(h, &format!("{name}.depthwise"))?;
        let h = self.net.linear(h, &format!("{name}.expand"))?;
        let h = self.net.g().gelu(h);
        let h = self.net.linear(h, &format!("{name}.project"))?;
        let x = self.net.g().add(x, h);
        Ok(self.masked(x))
    }

    fn stack(&mut self, mut x: HirNodeId, name: &str, layers: usize) -> Result<HirNodeId> {
        for i in 0..layers {
            x = self.block(x, &format!("{name}.blocks.{i}"))?;
        }
        let x = self.net.norm(x, &format!("{name}.norm"))?;
        Ok(self.masked(x))
    }

    /// Log frames and the logit of being there at all, for every token.
    fn duration(&mut self, mut x: HirNodeId) -> Result<HirNodeId> {
        for i in 1..=2 {
            x = self.masked(x);
            let near = self.net.padded(x, 1)?;
            let size = self.size;
            let mut g = self.net.g();
            let rows = (0..3).map(|tap| g.narrow_(near, 1, tap, size)).collect();
            let near = g.concat_(rows, 2);
            x = self.net.linear(near, &format!("duration.conv{i}"))?;
            x = self.net.g().gelu(x);
            x = self.net.norm(x, &format!("duration.norm{i}"))?;
        }
        self.net.linear(x, "duration.out")
    }
}

fn clamp(net: &mut Net<'_>, x: HirNodeId, low: f32, high: f32) -> Result<HirNodeId> {
    let (low, high) = (net.number(low)?, net.number(high)?);
    let x = binary(net, BinaryOp::Max, x, low);
    Ok(binary(net, BinaryOp::Min, x, high))
}

fn binary(net: &mut Net<'_>, op: BinaryOp, a: HirNodeId, b: HirNodeId) -> HirNodeId {
    let mut g = net.g();
    let shape = g.shape(a).clone();
    g.add_node(Op::Binary(op), vec![a, b], shape)
}

/// 1 where `x` is above zero.
fn positive(net: &mut Net<'_>, x: HirNodeId) -> Result<HirNodeId> {
    let zero = net.number(0.0)?;
    let shape = Shape::new(&net.dims(x), DType::Bool);
    let mut g = net.g();
    let above = g.add_node(Op::Compare(CmpOp::Gt), vec![x, zero], shape);
    Ok(g.cast(above, DType::F32))
}

/// x (the sum of the embeddings), mask: the states of the tokens and their durations.
fn token_graph(net: &mut Net<'_>, c: &Config, size: usize) -> Result<Vec<HirNodeId>> {
    let x = net.input("x", &[1, size, c.channels]);
    let mut layers = Layers::new(net, c, size);
    let x = layers.stack(x, "encoder", c.encoder_layers)?;
    let duration = layers.duration(x)?;
    Ok(vec![x, duration])
}

/// hidden (the state of each frame's token and the voice), position, vowel, range, moved, mask:
/// the prosody and the parameters of the two filters.
fn frame_graph(net: &mut Net<'_>, c: &Config, size: usize) -> Result<Vec<HirNodeId>> {
    let hidden = net.input("hidden", &[1, size, c.channels]);
    let position = net.input("position", &[1, size, 3]);
    let vowel = net.input("vowel", &[1, size, 1]);
    let range = net.input("range", &[1]);
    // 0 leaves the pitch as it is
    let moved = net.input("moved", &[1]);
    let position = net.linear(position, "frame_position")?;
    let x = net.g().add(hidden, position);
    let mut layers = Layers::new(net, c, size);
    let x = layers.masked(x);
    let hidden = layers.stack(x, "prosody_stack", c.prosody_layers)?;
    let prosody = layers.net.linear(hidden, "prosody_head")?;
    let prosody = layers.masked(prosody);

    let keep = layers.keep;
    let net = &mut *layers.net;
    let [pitch, voicing, energy] = [0, 1, 2].map(|i| net.g().narrow_(prosody, 2, i, 1));
    // a vowel is voiced: its logit is at least 2
    let two = net.number(2.0)?;
    let raised = binary(net, BinaryOp::Max, voicing, two);
    let mut g = net.g();
    let step = g.sub(raised, voicing);
    let step = g.mul(step, vowel);
    let voicing = g.add(voicing, step);
    // the movement of the pitch around its voiced mean, scaled
    let voiced = positive(net, voicing)?;
    let one = net.number(1.0)?;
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

    let low = clamp(net, pitch, -2.0, 1.8)?;
    let level = clamp(net, energy, -4.5, 3.0)?;
    let condition = net.g().concat_(vec![low, voiced, level], 2);
    let condition = net.linear(condition, "prosody_projection")?;
    let x = net.g().add(hidden, condition);
    let prosody = net.g().concat_(vec![pitch, voicing, energy], 2);
    let x = layers.masked(x);
    let x = layers.stack(x, "acoustic_stack", c.acoustic_layers)?;
    let harmonic = layers.net.linear(x, "vocoder.harmonic")?;
    let noise = layers.net.linear(x, "vocoder.noise")?;
    Ok(vec![prosody, harmonic, noise])
}

impl Network {
    /// Every tensor of `weights` is read; a missing or an extra one is an error.
    pub fn new(config: Config, weights: Weights, device: Device) -> Result<Self> {
        rlx_core::validate_standard_device("chibi-tts", device)?;
        let layers = config.encoder_layers + config.prosody_layers + config.acoustic_layers;
        weights.check_layers(layers).context("chibi-tts")?;
        Ok(Self {
            weights: weights.take(&manifest(&config)).context("chibi-tts")?,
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
        let (c, weights) = (&self.config, &self.weights);
        let (n, d) = (tokens.len(), c.channels);
        ensure!(voice < c.voices.len(), "no voice number {voice}");
        ensure!(
            (1..=c.max_tokens).contains(&n) && tokens.pitch.len() == n,
            "{n} tokens; an utterance has 1 to {}",
            c.max_tokens
        );
        ensure!(
            tokens.ids.iter().all(|&i| (i as usize) < SYMBOLS.len())
                && tokens.pitch.iter().all(|&p| (p as usize) < PITCH_VALUES),
            "a token or a pitch outside the inventory"
        );
        let size = match self.exact {
            true => n,
            false => fitting(n, c.max_tokens),
        };
        let mut x = vec![0.0; size * d];
        for (i, row) in x.chunks_exact_mut(d).take(n).enumerate() {
            let (id, pitch) = (tokens.ids[i] as usize, tokens.pitch[i] as usize);
            weights.get("tokens.weight").add_row(id, row)?;
            weights.get("stress.weight").add_row(pitch, row)?;
            weights.get("voices.weight").add_row(voice, row)?;
        }
        let keep = mask(n, size);
        let inputs = [("x", &x[..]), ("mask", &keep)];
        let out = self
            .tokens
            .run([size, 0], &inputs, weights, |net| token_graph(net, c, size))?;
        let [hidden, duration] = &out[..] else {
            bail!("the token graph returned {} outputs", out.len());
        };
        // a phoneme is heard for at least a frame; a pause only when its logit says so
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
            false => fitting(count, c.max_frames),
        };
        let mut states = Vec::with_capacity(size * d);
        let (mut position, mut vowel) = (Vec::with_capacity(3 * size), Vec::with_capacity(size));
        for (i, &frames) in durations.iter().enumerate() {
            let mut state = hidden[i * d..(i + 1) * d].to_vec();
            weights
                .get("frame_voices.weight")
                .add_row(voice, &mut state)?;
            for k in 0..frames {
                states.extend_from_slice(&state);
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
            ("vowel", &vowel),
            ("range", &range),
            ("moved", &moved),
            ("mask", &keep),
        ];
        let out = self
            .frames
            .run([size, 0], &inputs, weights, |net| frame_graph(net, c, size))?;
        let [prosody, harmonic, noise] = &out[..] else {
            bail!("the frame graph returned {} outputs", out.len());
        };
        let edge = |i: usize| match is_edge_id(tokens.ids[i]) {
            true => durations[i],
            false => 0,
        };
        Ok(Some(Frames {
            edges: [edge(0), edge(n - 1)],
            count,
            prosody: prosody[..3 * count].to_vec(),
            harmonic: harmonic[..c.harmonic_outputs() * count].to_vec(),
            noise: noise[..c.noise_outputs() * count].to_vec(),
            durations,
        }))
    }
}
