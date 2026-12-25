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

//! The two graphs: phonemes to durations, and frames to pitch and filter parameters.

use anyhow::{Context, Result, ensure};
use rlx_ir::op::{Activation, BinaryOp, MaskKind, Op};
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{HirGraphExt, HirNodeId};
use rlx_runtime::Device;

use crate::config::Config;
use crate::graph::{Graphs, Net, floats};
use crate::onnx::Onnx;
use crate::weights::{Manifest, Weights};

/// Sizes graphs are compiled for; shorter inputs are padded.
const TOKEN_SIZES: [usize; 8] = [32, 48, 64, 96, 128, 192, 256, 512];
const FRAME_SIZES: [usize; 13] = [
    64, 96, 128, 160, 208, 256, 320, 400, 512, 640, 800, 1024, 1536,
];
/// Fixed in the reference: not to be seen in the weights.
const HEADS: usize = 4;
const LAYERS: usize = 6;
const LEAK: f32 = 0.2;
/// Channels of the pulsing noise and of the other filters.
const FILTERS: usize = 8;

/// Recurrent layers in the order of the ONNX graph.
const LSTMS: [&str; 6] = [
    "ts.predictor.text_encoder.lstms.0",
    "ts.predictor.text_encoder.lstms.2",
    "ts.predictor.text_encoder.lstms.4",
    "ts.predictor.lstm",
    "ts.text_encoder.lstm",
    "ts.predictor.shared",
];
/// Fourier bases, windows, harmonic numbers and bin frequencies: computed here instead.
const COMPUTED: [&str; 2] = ["head.", "onnx::Mul_"];

/// Widths of the layers, read off the weights.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    embedding: usize,
    bert: usize,
    feedforward: usize,
    /// Tokens of an utterance, the pads at both ends included.
    pub positions: usize,
    text: usize,
    text_style: usize,
    longest: usize,
    /// Channels of the features the decoder reads.
    acoustic: usize,
    style: usize,
    trunk: usize,
    side: usize,
    lifted: usize,
    head: usize,
    blocks: usize,
    /// Points across frequency of the filters, and of the filter of the bursts.
    pub points: usize,
    pub burst_points: usize,
}

impl Sizes {
    fn read(w: &Weights) -> Result<Self> {
        let of = |name: &str, axis: usize| -> Result<usize> {
            let shape = w.shape(name).with_context(|| format!("no tensor {name}"))?;
            let size = shape.get(axis).copied();
            size.filter(|&s| s > 0)
                .with_context(|| format!("{name}: the shape {shape:?}"))
        };
        let blocks = (0..)
            .take_while(|i| w.shape(&format!("vd.head.blocks.{i}.gamma")).is_some())
            .count();
        let (out, burst) = (of("vd.head.out.bias", 0)?, of("vd.head.out_b.bias", 0)?);
        ensure!(
            out % 2 == 0 && (out / 2 - 1) % FILTERS == 0 && burst % 4 == 0,
            "vd.head: outputs of sizes {out} and {burst}"
        );
        Ok(Self {
            embedding: of("ts.bert.embeddings.word_embeddings.weight", 1)?,
            bert: of("ts.bert.encoder.embedding_hidden_mapping_in.bias", 0)?,
            feedforward: of(&format!("{ALBERT}.ffn.bias"), 0)?,
            positions: of("ts.bert.embeddings.position_embeddings.weight", 0)?,
            text: of("ts.bert_encoder.bias", 0)?,
            text_style: of("ts.style", 1)?,
            longest: of("ts.predictor.duration_proj.linear_layer.bias", 0)?,
            acoustic: of("ts.asr_proj.2.bias", 0)?,
            style: of("vd.style", 1)?,
            trunk: of("vd.encode.conv1.bias", 0)?,
            side: of("vd.asr_res.0.bias", 0)?,
            lifted: of("vd.decode.3.conv1.bias", 0)?,
            head: of("vd.head.inp.bias", 0)?,
            blocks,
            points: (out / 2 - 1) / FILTERS,
            burst_points: burst / 4,
        })
    }

    /// Outputs of the head for a sub-frame, two of which make a pitch frame.
    pub fn outputs(&self) -> usize {
        FILTERS * self.points + 1
    }
}

const ALBERT: &str = "ts.bert.encoder.albert_layer_groups.0.albert_layers.0";

/// The residual blocks: name, channels in and out, width of the style, whether they double the
/// rate.
fn residual_blocks(s: &Sizes) -> Vec<(String, usize, usize, usize, bool)> {
    let mut out = vec![];
    for branch in ["F0", "N"] {
        let name = |i: usize| format!("ts.predictor.{branch}.{i}");
        let (wide, narrow) = (s.text, s.text / 2);
        out.push((name(0), wide, wide, s.text_style, false));
        out.push((name(1), wide, narrow, s.text_style, true));
        out.push((name(2), narrow, narrow, s.text_style, false));
    }
    out.push(("vd.encode".into(), s.acoustic + 2, s.trunk, s.style, false));
    for i in 0..4 {
        let to = if i == 3 { s.lifted } else { s.trunk };
        let from = s.trunk + s.side + 2;
        out.push((format!("vd.decode.{i}"), from, to, s.style, i == 3));
    }
    out
}

fn manifest(c: &Config, s: &Sizes) -> Manifest {
    let mut out = Manifest::default();
    // matrices of linear layers are [in, out] in the ONNX file already
    fn product(out: &mut Manifest, name: &str, from: usize, to: usize) {
        out.add(format!("{name}.weight"), &[from, to]);
        out.add(format!("{name}.bias"), &[to]);
    }
    fn convolution(out: &mut Manifest, name: &str, shape: [usize; 3]) {
        out.windows(name, shape);
        out.add(format!("{name}.bias"), &shape[..1]);
    }
    let voices = c.voices.len();
    out.add("ts.style", &[voices, s.text_style]);
    out.add("vd.style", &[voices, s.style]);
    for (name, rows) in [
        ("word", c.symbols),
        ("position", s.positions),
        ("token_type", 2),
    ] {
        let name = format!("ts.bert.embeddings.{name}_embeddings.weight");
        out.add(name, &[rows, s.embedding]);
    }
    out.norm("ts.bert.embeddings.LayerNorm", s.embedding);
    let mapping = "ts.bert.encoder.embedding_hidden_mapping_in";
    product(&mut out, mapping, s.embedding, s.bert);
    for name in ["query", "key", "value", "dense"] {
        product(
            &mut out,
            &format!("{ALBERT}.attention.{name}"),
            s.bert,
            s.bert,
        );
    }
    out.norm(&format!("{ALBERT}.attention.LayerNorm"), s.bert);
    out.norm(&format!("{ALBERT}.full_layer_layer_norm"), s.bert);
    product(&mut out, &format!("{ALBERT}.ffn"), s.bert, s.feedforward);
    product(
        &mut out,
        &format!("{ALBERT}.ffn_output"),
        s.feedforward,
        s.bert,
    );
    product(&mut out, "ts.bert_encoder", s.bert, s.text);
    for name in LSTMS {
        let input = if name == "ts.text_encoder.lstm" {
            s.text
        } else {
            s.text + s.text_style
        };
        let gates = 4 * (s.text / 2);
        for end in ["", "_reverse"] {
            out.add(format!("{name}.weight_ih_l0{end}"), &[gates, input]);
            out.add(format!("{name}.weight_hh_l0{end}"), &[gates, s.text / 2]);
            out.add(format!("{name}.bias_l0{end}"), &[gates]);
        }
    }
    for i in [1, 3, 5] {
        let name = format!("ts.predictor.text_encoder.lstms.{i}.fc");
        out.linear(&name, s.text_style, 2 * s.text);
    }
    let durations = "ts.predictor.duration_proj.linear_layer";
    product(&mut out, durations, s.text, s.longest);
    out.add("ts.text_encoder.embedding.weight", &[c.symbols, s.text]);
    for i in 0..3 {
        convolution(
            &mut out,
            &format!("ts.text_encoder.cnn.{i}.0"),
            [s.text, s.text, 5],
        );
        out.add(format!("ts.text_encoder.cnn.{i}.1.gamma"), &[s.text]);
        out.add(format!("ts.text_encoder.cnn.{i}.1.beta"), &[s.text]);
    }
    product(&mut out, "ts.asr_proj.0", s.text, s.acoustic);
    product(&mut out, "ts.asr_proj.2", s.acoustic, s.acoustic);
    for (name, from, to, style, up) in residual_blocks(s) {
        convolution(&mut out, &format!("{name}.conv1"), [to, from, 3]);
        convolution(&mut out, &format!("{name}.conv2"), [to, to, 3]);
        for (norm, size) in [("norm1", from), ("norm2", to)] {
            out.norm(&format!("{name}.{norm}.norm"), size);
            out.linear(&format!("{name}.{norm}.fc"), style, 2 * size);
        }
        if from != to {
            out.windows(&format!("{name}.conv1x1"), [to, from, 1]);
        }
        if up {
            out.conv(&format!("{name}.pool"), [from, 1, 3]);
        }
    }
    for name in ["F0", "N"] {
        let projection = format!("ts.predictor.{name}_proj");
        convolution(&mut out, &projection, [1, s.text / 2, 1]);
        out.conv(&format!("vd.{name}_conv"), [1, 1, 3]);
    }
    convolution(&mut out, "vd.asr_res.0", [s.side, s.acoustic, 1]);
    convolution(&mut out, "vd.head.inp", [s.head, s.lifted, 7]);
    out.norm("vd.head.norm0", s.head);
    out.norm("vd.head.norm1", s.head);
    for i in 0..s.blocks {
        let block = format!("vd.head.blocks.{i}");
        out.conv(&format!("{block}.dw"), [s.head, 1, 7]);
        out.norm(&format!("{block}.norm"), s.head);
        product(&mut out, &format!("{block}.pw1"), s.head, 3 * s.head);
        product(&mut out, &format!("{block}.pw2"), 3 * s.head, s.head);
        out.add(format!("{block}.gamma"), &[s.head]);
    }
    product(&mut out, "vd.head.out", s.head, 2 * s.outputs());
    product(&mut out, "vd.head.out_b", s.head, 4 * s.burst_points);
    out
}

/// Positions of a sequence and which of them are real.
#[derive(Clone, Copy)]
struct Track {
    size: usize,
    /// `[1, size, 1]`, 1 for what is not padding.
    mask: HirNodeId,
    /// How many are real, `[1, 1, 1]`.
    count: HirNodeId,
}

fn track(net: &mut Net<'_>, mask: HirNodeId, size: usize) -> Track {
    let mut g = net.g();
    let mask = g.reshape_(mask, vec![1, size as i64, 1]);
    let count = g.sum(mask, vec![1], true);
    Track { size, mask, count }
}

/// Size and channels of `[1, size, channels]`.
fn sides(net: &mut Net<'_>, x: HirNodeId) -> [usize; 2] {
    let g = net.g();
    [1, 2].map(|axis| g.shape(x).dim(axis).unwrap_static())
}

/// The rows of `a` and `b` in turn.
fn interleaved(net: &mut Net<'_>, a: HirNodeId, b: HirNodeId) -> HirNodeId {
    let [size, channels] = sides(net, a).map(|n| n as i64);
    let mut g = net.g();
    let pair = [a, b].map(|x| g.reshape_(x, vec![1, size, 1, channels]));
    let y = g.concat_(pair.to_vec(), 2);
    g.reshape_(y, vec![1, 2 * size, channels])
}

/// The larger of `x` and 0.2 `x`.
fn leaky(net: &mut Net<'_>, x: HirNodeId) -> HirNodeId {
    let leak = net.number(LEAK);
    let mut g = net.g();
    let low = g.mul(x, leak);
    let shape = g.shape(x).clone();
    g.add_node(Op::Binary(BinaryOp::Max), vec![x, low], shape)
}

/// A convolution of `[1, size, channels]` that keeps the size: a product with each window as a
/// row.
fn conv(net: &mut Net<'_>, x: HirNodeId, name: &str) -> HirNodeId {
    let weight = net.weight(&format!("{name}.weight"));
    let bias = (!name.ends_with("conv1x1")).then(|| net.weight(&format!("{name}.bias")));
    let [size, channels] = sides(net, x);
    let width = net.g().shape(weight).dim(0).unwrap_static() / channels;
    let mut windows = x;
    if width > 1 {
        let edge = net.constant(
            &format!("@edge {width} {channels}"),
            &[1, width / 2, channels],
            || vec![0.0; width / 2 * channels],
        );
        let mut g = net.g();
        let wide = g.concat_(vec![edge, x, edge], 1);
        let shifted = (0..width).map(|i| g.narrow_(wide, 1, i, size)).collect();
        windows = g.concat_(shifted, 2);
    }
    let mut g = net.g();
    let y = g.mm(windows, weight);
    match bias {
        Some(bias) => g.add(y, bias),
        None => y,
    }
}

/// A convolution of `[1, size, channels]` a channel at a time, that divides the size by
/// `stride`.
fn channelwise(net: &mut Net<'_>, x: HirNodeId, name: &str, stride: usize) -> HirNodeId {
    let weight = net.weight(&format!("{name}.weight"));
    let bias = net.weight(&format!("{name}.bias"));
    let [size, channels] = sides(net, x);
    let mut g = net.g();
    let width = g.shape(weight).dim(2).unwrap_static();
    let x = g.transpose_(x, vec![0, 2, 1]);
    let x = g.reshape_(x, vec![1, channels as i64, 1, size as i64]);
    let weight = g.reshape_(weight, vec![channels as i64, 1, 1, width as i64]);
    let size = size / stride;
    let y = g.conv2d(
        x,
        weight,
        [1, width],
        [1, stride],
        [0, width / 2],
        channels,
        floats(&[1, channels, 1, size]),
    );
    let y = g.reshape_(y, vec![1, channels as i64, size as i64]);
    let y = g.transpose_(y, vec![0, 2, 1]);
    g.add(y, bias)
}

/// A bidirectional LSTM over `[1, size, input]`. `order` lists the real positions backwards and
/// then the padding, so that both directions start at a real one.
fn lstm(net: &mut Net<'_>, x: HirNodeId, name: &str, order: HirNodeId) -> HirNodeId {
    let mut sides = vec![];
    for end in ["", "_reverse"] {
        let [w, r, b] = ["weight_ih", "weight_hh", "bias"]
            .map(|part| net.weight(&format!("{name}.{part}_l0{end}")));
        let mut g = net.g();
        let hidden = g.shape(r).dim(1).unwrap_static();
        let size = g.shape(x).dim(1).unwrap_static();
        let turned = !end.is_empty();
        let x = if turned { g.gather_(x, order, 1) } else { x };
        let op = Op::Lstm {
            hidden_size: hidden,
            num_layers: 1,
            bidirectional: false,
            carry: false,
        };
        let y = g.add_node(op, vec![x, w, r, b], floats(&[1, size, hidden]));
        sides.push(if turned { g.gather_(y, order, 1) } else { y });
    }
    net.g().concat_(sides, 2)
}

/// Scale and shift a style asks for: `1 + gamma` and `beta`, each `[1, size]`.
fn modulation(net: &mut Net<'_>, style: HirNodeId, name: &str) -> [HirNodeId; 2] {
    let h = net.linear(style, name);
    let one = net.number(1.0);
    let mut g = net.g();
    let size = g.shape(h).dim(1).unwrap_static() / 2;
    let gamma = g.narrow_(h, 1, 0, size);
    let beta = g.narrow_(h, 1, size, size);
    [g.add(gamma, one), beta]
}

/// Instance norm over the real rows, scaled and shifted by the style; then the leaky ReLU,
/// with the padding back at zero for the convolution that follows.
fn styled(net: &mut Net<'_>, x: HirNodeId, name: &str, style: HirNodeId, t: Track) -> HirNodeId {
    let w = net.weight(&format!("{name}.norm.weight"));
    let b = net.weight(&format!("{name}.norm.bias"));
    let [scale, shift] = modulation(net, style, &format!("{name}.fc"));
    let eps = net.number(1e-5);
    let mut g = net.g();
    let mean = g.sum(x, vec![1], true);
    let mean = g.div(mean, t.count);
    let away = g.sub(x, mean);
    let away = g.mul(away, t.mask);
    let square = g.mul(away, away);
    let variance = g.sum(square, vec![1], true);
    let variance = g.div(variance, t.count);
    let variance = g.add(variance, eps);
    let deviation = g.sqrt(variance);
    // both scales and both shifts in one
    let gain = g.mul(scale, w);
    let offset = g.mul(scale, b);
    let offset = g.add(offset, shift);
    let channels = g.shape(gain).dim(1).unwrap_static() as i64;
    let [gain, offset] = [gain, offset].map(|v| g.reshape_(v, vec![1, 1, channels]));
    let gain = g.div(gain, deviation);
    let y = g.mul(away, gain);
    let y = g.add(y, offset);
    let y = leaky(net, y);
    net.g().mul(y, t.mask)
}

/// Kokoro's residual block. `to` is the track of its output, twice as long as `from` when the
/// block doubles the rate. Padding is zero on the way in and out.
fn residual(
    net: &mut Net<'_>,
    x: HirNodeId,
    name: &str,
    style: HirNodeId,
    from: Track,
    to: Track,
) -> HirNodeId {
    let mut h = styled(net, x, &format!("{name}.norm1"), style, from);
    let mut side = x;
    if to.size != from.size {
        h = lifted(net, h, &format!("{name}.pool"));
        h = net.g().mul(h, to.mask);
        side = interleaved(net, x, x);
    }
    let h = conv(net, h, &format!("{name}.conv1"));
    let h = net.g().mul(h, to.mask);
    let h = styled(net, h, &format!("{name}.norm2"), style, to);
    let h = conv(net, h, &format!("{name}.conv2"));
    if sides(net, side) != sides(net, h) {
        side = conv(net, side, &format!("{name}.conv1x1"));
    }
    let half = net.number(std::f32::consts::FRAC_1_SQRT_2);
    let mut g = net.g();
    let y = g.add(side, h);
    let y = g.mul(y, half);
    g.mul(y, to.mask)
}

/// The transposed convolution that doubles the rate: of width 3, stride 2, a channel at a time.
fn lifted(net: &mut Net<'_>, x: HirNodeId, name: &str) -> HirNodeId {
    let weight = net.weight(&format!("{name}.weight"));
    let bias = net.weight(&format!("{name}.bias"));
    let zero = net.number(0.0);
    let [size, channels] = sides(net, x);
    let mut g = net.g();
    let taps = [0, 1, 2].map(|i| {
        let tap = g.narrow_(weight, 2, i, 1);
        g.reshape_(tap, vec![1, 1, channels as i64])
    });
    let even = g.mul(x, taps[1]);
    let after = g.mul(x, taps[2]);
    let last = g.narrow_(x, 1, 0, 1);
    let last = g.mul(last, zero);
    let next = g.narrow_(x, 1, 1, size - 1);
    let next = g.concat_(vec![next, last], 1);
    let next = g.mul(next, taps[0]);
    let odd = g.add(after, next);
    let y = interleaved(net, even, odd);
    net.g().add(y, bias)
}

/// ids, position, order, voice, mask: the features of the tokens for pitch and for sound, and
/// their durations.
fn token_graph(net: &mut Net<'_>, s: &Sizes, size: usize) -> Vec<HirNodeId> {
    let ids = net.input("ids", &[size]);
    let position = net.input("position", &[size]);
    let order = net.input("order", &[size]);
    let voice = net.input("voice", &[1]);
    let mask = net.input("mask", &[1, size]);
    let t = track(net, mask, size);
    let table = net.weight("ts.style");
    let style = net.g().gather_(table, voice, 0);

    // ALBERT: the same layer six times
    let [words, positions, types] = ["word", "position", "token_type"]
        .map(|n| net.weight(&format!("ts.bert.embeddings.{n}_embeddings.weight")));
    let mut g = net.g();
    let x = g.gather_(words, ids, 0);
    let kind = g.narrow_(types, 0, 0, 1);
    let x = g.add(x, kind);
    let place = g.gather_(positions, position, 0);
    let x = g.add(x, place);
    let x = g.reshape_(x, vec![1, size as i64, s.embedding as i64]);
    let x = net.norm(x, "ts.bert.embeddings.LayerNorm", 1e-12);
    let mut x = net.linear(x, "ts.bert.encoder.embedding_hidden_mapping_in");
    for _ in 0..LAYERS {
        let [q, k, v] =
            ["query", "key", "value"].map(|n| net.linear(x, &format!("{ALBERT}.attention.{n}")));
        let op = attention_kind_op(HEADS, s.bert / HEADS, None, MaskKind::Custom, None, None);
        let shape = floats(&[1, size, s.bert]);
        let h = net.g().add_node(op, vec![q, k, v, mask], shape);
        let h = net.linear(h, &format!("{ALBERT}.attention.dense"));
        let h = net.g().add(x, h);
        let h = net.norm(h, &format!("{ALBERT}.attention.LayerNorm"), 1e-12);
        let y = net.linear(h, &format!("{ALBERT}.ffn"));
        let y = net.g().gelu_approx(y);
        let y = net.linear(y, &format!("{ALBERT}.ffn_output"));
        let y = net.g().add(y, h);
        x = net.norm(y, &format!("{ALBERT}.full_layer_layer_norm"), 1e-12);
    }

    // durations, with the style beside every token
    let x = net.linear(x, "ts.bert_encoder");
    let ones = net.constant("@ones", &[1, size, 1], || vec![1.0; size]);
    let mut g = net.g();
    let wide = g.reshape_(style, vec![1, 1, s.text_style as i64]);
    let wide = g.mul(ones, wide);
    let mut x = g.concat_(vec![x, wide], 2);
    let unit = net.constant("@unit", &[s.text], || vec![1.0; s.text]);
    let none = net.constant("@none", &[s.text], || vec![0.0; s.text]);
    for i in [0, 2, 4] {
        let name = format!("ts.predictor.text_encoder.lstms.{i}");
        let h = lstm(net, x, &name, order);
        let name = format!("ts.predictor.text_encoder.lstms.{}.fc", i + 1);
        let [scale, shift] = modulation(net, style, &name);
        let mut g = net.g();
        let h = g.ln(h, unit, none, 1e-5);
        let h = g.mul(h, scale);
        let h = g.add(h, shift);
        x = g.concat_(vec![h, wide], 2);
    }
    let h = lstm(net, x, "ts.predictor.lstm", order);
    let h = net.linear(h, "ts.predictor.duration_proj.linear_layer");
    let mut g = net.g();
    let h = g.activation(Activation::Sigmoid, h, floats(&[1, size, s.longest]));
    let durations = g.sum(h, vec![2], false);

    // what is said, for the decoder
    let table = net.weight("ts.text_encoder.embedding.weight");
    let mut g = net.g();
    let h = g.gather_(table, ids, 0);
    let mut h = g.reshape_(h, vec![1, size as i64, s.text as i64]);
    for i in 0..3 {
        h = net.g().mul(h, t.mask);
        h = conv(net, h, &format!("ts.text_encoder.cnn.{i}.0"));
        let [gamma, beta] =
            ["gamma", "beta"].map(|n| net.weight(&format!("ts.text_encoder.cnn.{i}.1.{n}")));
        h = net.g().ln(h, gamma, beta, 1e-5);
        h = leaky(net, h);
    }
    let h = lstm(net, h, "ts.text_encoder.lstm", order);
    let h = net.linear(h, "ts.asr_proj.0");
    let h = net.g().gelu(h);
    let said = net.linear(h, "ts.asr_proj.2");
    vec![x, durations, said]
}

/// spoken and said (the features of each frame's token), order, voice, mask: the pitch and the
/// outputs of the head, at twice the rate.
fn frame_graph(net: &mut Net<'_>, s: &Sizes, size: usize) -> Vec<HirNodeId> {
    let spoken = net.input("spoken", &[1, size, s.text + s.text_style]);
    let said = net.input("said", &[1, size, s.acoustic]);
    let order = net.input("order", &[size]);
    let voice = net.input("voice", &[1]);
    let mask = net.input("mask", &[1, size]);
    let once = track(net, mask, size);
    let mask = interleaved(net, once.mask, once.mask);
    let twice = track(net, mask, 2 * size);
    let [text_style, style] = ["ts.style", "vd.style"].map(|name| {
        let table = net.weight(name);
        net.g().gather_(table, voice, 0)
    });

    let h = lstm(net, spoken, "ts.predictor.shared", order);
    let h = net.g().mul(h, once.mask);
    let curves = ["F0", "N"].map(|branch| {
        let mut x = h;
        for (i, (from, to)) in [(once, once), (once, twice), (twice, twice)]
            .into_iter()
            .enumerate()
        {
            let name = format!("ts.predictor.{branch}.{i}");
            x = residual(net, x, &name, text_style, from, to);
        }
        let x = conv(net, x, &format!("ts.predictor.{branch}_proj"));
        net.g().mul(x, twice.mask)
    });
    let pitch = net.g().reshape_(curves[0], vec![2 * size as i64]);

    let [f0, energy] = [(curves[0], "vd.F0_conv"), (curves[1], "vd.N_conv")].map(|(x, name)| {
        let x = channelwise(net, x, name, 2);
        net.g().mul(x, once.mask)
    });
    let x = net.g().concat_(vec![said, f0, energy], 2);
    let mut x = residual(net, x, "vd.encode", style, once, once);
    let side = conv(net, said, "vd.asr_res.0");
    let side = net.g().mul(side, once.mask);
    for i in 0..4 {
        x = net.g().concat_(vec![x, side, f0, energy], 2);
        let to = if i == 3 { twice } else { once };
        x = residual(net, x, &format!("vd.decode.{i}"), style, once, to);
    }

    let x = conv(net, x, "vd.head.inp");
    let mut x = net.norm(x, "vd.head.norm0", 1e-5);
    for i in 0..s.blocks {
        let block = format!("vd.head.blocks.{i}");
        let h = net.g().mul(x, twice.mask);
        let h = channelwise(net, h, &format!("{block}.dw"), 1);
        let h = net.norm(h, &format!("{block}.norm"), 1e-5);
        let h = net.linear(h, &format!("{block}.pw1"));
        let h = net.g().gelu(h);
        let h = net.linear(h, &format!("{block}.pw2"));
        let gamma = net.weight(&format!("{block}.gamma"));
        let mut g = net.g();
        let h = g.mul(h, gamma);
        x = g.add(x, h);
    }
    let x = net.norm(x, "vd.head.norm1", 1e-5);
    let filters = net.linear(x, "vd.head.out");
    let bursts = net.linear(x, "vd.head.out_b");
    vec![pitch, filters, bursts]
}

/// What the network says about one utterance.
#[derive(Clone, Debug)]
pub struct Frames {
    /// Frames of 600 samples of each token, the pads at both ends included.
    pub durations: Vec<usize>,
    /// Pitch in hertz, a value for every 300 samples; 10 or less is unvoiced.
    pub pitch: Vec<f32>,
    /// Filters of every 150 samples: gains and phases at points across frequency, then the shift
    /// of the pulses.
    pub filters: Vec<f32>,
    /// Gains of the bursts for every 75 samples.
    pub bursts: Vec<f32>,
}

pub struct Network {
    sizes: Sizes,
    weights: Weights,
    tokens: Graphs,
    frames: Graphs,
    /// Compile for the exact sizes instead of padding (tests).
    pub exact: bool,
}

fn padded(count: usize, sizes: &[usize]) -> usize {
    let last = sizes[sizes.len() - 1];
    let fits = sizes.iter().copied().find(|&s| s >= count);
    fits.unwrap_or_else(|| count.next_multiple_of(last))
}

/// The real positions backwards, then the padding.
fn backwards(count: usize, size: usize) -> Vec<f32> {
    let order = (0..count).rev().chain(count..size);
    order.map(|i| i as f32).collect()
}

fn mask(count: usize, size: usize) -> Vec<f32> {
    (0..size).map(|i| (i < count) as u8 as f32).collect()
}

impl Network {
    pub fn new(config: &Config, onnx: &[u8], device: Device) -> Result<Self> {
        let weights = Onnx::read(onnx)?.weights(&LSTMS, &COMPUTED)?;
        let sizes = Sizes::read(&weights)?;
        ensure!(
            sizes.bert % HEADS == 0 && sizes.text % 2 == 0,
            "layers of width {} and {} do not divide",
            sizes.bert,
            sizes.text
        );
        Ok(Self {
            sizes,
            weights: weights.take(&manifest(config, &sizes))?,
            tokens: Graphs::new(device),
            frames: Graphs::new(device),
            exact: false,
        })
    }

    pub fn sizes(&self) -> &Sizes {
        &self.sizes
    }

    /// `ids` with a pad at each end; `speed` 2 is twice as fast.
    pub fn run(&mut self, ids: &[usize], voice: usize, speed: f32) -> Result<Frames> {
        let s = self.sizes;
        let n = ids.len();
        ensure!(
            n > 0 && n <= s.positions,
            "{n} tokens do not fit the {} of the model",
            s.positions
        );
        let size = if self.exact {
            n
        } else {
            padded(n, &TOKEN_SIZES).min(s.positions)
        };
        let row =
            |f: &dyn Fn(usize) -> usize| -> Vec<f32> { (0..size).map(|i| f(i) as f32).collect() };
        let tokens = row(&|i| ids.get(i).copied().unwrap_or(0));
        let position = row(&|i| i);
        let order = backwards(n, size);
        let voice = [voice as f32];
        let keep = mask(n, size);
        let inputs = [
            ("ids", &tokens[..]),
            ("position", &position),
            ("order", &order),
            ("voice", &voice),
            ("mask", &keep),
        ];
        let out = self.tokens.run(size, &inputs, &self.weights, |net| {
            token_graph(net, &s, size)
        })?;
        let [spoken, lengths, said] = &out[..] else {
            anyhow::bail!("the token graph returned {} outputs", out.len());
        };
        let durations: Vec<usize> = lengths[..n]
            .iter()
            .map(|d| (d / speed).round_ties_even().max(1.0) as usize)
            .collect();
        let count: usize = durations.iter().sum();
        let size = if self.exact {
            count
        } else {
            padded(count, &FRAME_SIZES)
        };
        let spread = |table: &[f32], width: usize| {
            let mut out = Vec::with_capacity(size * width);
            for (row, &times) in table.chunks_exact(width).zip(&durations) {
                for _ in 0..times {
                    out.extend_from_slice(row);
                }
            }
            out.resize(size * width, 0.0);
            out
        };
        let spoken = spread(spoken, s.text + s.text_style);
        let said = spread(said, s.acoustic);
        let order = backwards(count, size);
        let keep = mask(count, size);
        let inputs = [
            ("spoken", &spoken[..]),
            ("said", &said),
            ("order", &order),
            ("voice", &voice),
            ("mask", &keep),
        ];
        let out = self.frames.run(size, &inputs, &self.weights, |net| {
            frame_graph(net, &s, size)
        })?;
        let [pitch, filters, bursts] = &out[..] else {
            anyhow::bail!("the frame graph returned {} outputs", out.len());
        };
        Ok(Frames {
            durations,
            pitch: pitch[..2 * count].to_vec(),
            filters: filters[..4 * count * s.outputs()].to_vec(),
            bursts: bursts[..8 * count * s.burst_points].to_vec(),
        })
    }
}
