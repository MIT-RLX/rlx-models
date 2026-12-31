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

//! Kirinki-110M: a FastConformer encoder, a one-layer LSTM over the tokens written so far, and
//! a joint network that gives each token with how many frames to go on (TDT).

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::hir::{HirGraphExt, HirNodeId as Id};

use crate::graph::{Build, Held, Lin, Net, Table, Target, norm, release};
use crate::mel::{BANDS, Mel, WINDOW};
use crate::weights::Tensors;

/// Mel frames to an encoder frame.
pub(crate) const STEP: usize = 8;
/// Samples to an encoder frame: 80 ms.
pub(crate) const FRAME: usize = 1280;
/// Encoder frames of a whole window.
pub(crate) const MAX_FRAMES: usize = (WINDOW / 160 + 1).div_ceil(STEP);
/// Lengths the encoder is compiled for, in its frames: up to 2, 4, 8 and 15 s. In a browser each
/// has its own copy of the weights, and unpacking them takes as long as 5 s of audio, so there
/// are two: 6 and 15 s.
const LENGTHS: &[usize] = if cfg!(target_family = "wasm") {
    &[76, MAX_FRAMES]
} else {
    &[26, 51, 101, MAX_FRAMES]
};
/// Durations a token can have, `0..DURATIONS`.
const DURATIONS: usize = 5;
/// Tokens on one frame before the search moves on.
const MAX_SYMBOLS: usize = 10;
const EPS: f32 = 1e-5;
/// Added to the score of a key that is not there, as NeMo does.
const GONE: f32 = -10_000.0;

/// A recognised piece and when: its encoder frame and the frame the search went on from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Token {
    pub id: usize,
    pub frame: usize,
    pub end: usize,
}

/// What the encoder makes of a window: rows for the CTC head and rows for the joint.
pub(crate) struct Encoded {
    pub frames: usize,
    pub rows: Vec<f32>,
    joint: Vec<f32>,
}

struct Layer {
    norms: [[Table; 2]; 5],
    ff1: [Lin; 2],
    ff2: [Lin; 2],
    /// Query, key, value and output.
    att: [Lin; 4],
    /// Added to the queries of contents and of positions, heads × 1 × width.
    bias: [Table; 2],
    /// Heads × width × lags, from the longest forward lag to the longest back.
    positions: Table,
    gate: Lin,
    dw: [Table; 2],
    out: Lin,
}

struct Encoder {
    convs: Vec<[Table; 2]>,
    embed: Lin,
    layers: Vec<Layer>,
    joint: Lin,
}

/// Weight and bias of a convolution, both with four axes.
fn conv(t: &mut Tensors, name: &str, dims: [usize; 4]) -> Result<[Table; 2]> {
    let w = format!("{name}_weight");
    let want: usize = dims.iter().product();
    let have = t.dims(&w)?.to_vec();
    ensure!(
        have.iter()
            .filter(|&&d| d != 1)
            .eq(dims.iter().filter(|&&d| d != 1))
            && have.iter().product::<usize>() == want,
        "tensor {w} is {have:?}, expected {dims:?}"
    );
    Ok([
        Table::new(w.clone(), &dims, t.take(&w, &have)?),
        Table::new(
            format!("{name}_bias"),
            &[1, dims[0], 1, 1],
            t.take(&format!("{name}_bias"), &[dims[0]])?,
        ),
    ])
}

impl Layer {
    fn load(t: &mut Tensors, i: usize, d: usize) -> Result<Layer> {
        let p = format!("layers_{i}");
        let [ff, _] = t.matrix(&format!("{p}_feed_forward1_linear1_weight"))?;
        let [h, w] = t.matrix(&format!("{p}_self_attn_pos_bias_u"))?;
        ensure!(h * w == d, "{h} heads of {w} for a width of {d}");
        let feed = |t: &mut Tensors, n: usize| -> Result<[Lin; 2]> {
            let name = format!("{p}_feed_forward{n}_linear");
            Ok([
                Lin::load(t, &format!("{name}1"), ff, d)?,
                Lin::load(t, &format!("{name}2"), d, ff)?,
            ])
        };
        let (ff1, ff2) = (feed(t, 1)?, feed(t, 2)?);
        let lin = |t: &mut Tensors, s: &str, n, k| Lin::load(t, &format!("{p}_{s}"), n, k);
        let att = [
            lin(t, "self_attn_linear_q", d, d)?,
            lin(t, "self_attn_linear_k", d, d)?,
            lin(t, "self_attn_linear_v", d, d)?,
            lin(t, "self_attn_linear_out", d, d)?,
        ];
        let gate = lin(t, "conv_pointwise_conv1", 2 * d, d)?;
        let out = lin(t, "conv_pointwise_conv2", d, d)?;
        let bias = |t: &mut Tensors, s: &str| -> Result<Table> {
            let name = format!("{p}_self_attn_pos_bias_{s}");
            let v = t.take(&name, &[h, w])?;
            Ok(Table::new(name, &[h, 1, w], v))
        };
        let bias = [bias(t, "u")?, bias(t, "v")?];
        let mut n = |s: &str| norm(t, &format!("{p}_norm_{s}"), d);
        let norms = [
            n("feed_forward1")?,
            n("self_att")?,
            n("conv")?,
            n("feed_forward2")?,
            n("out")?,
        ];
        let dw = format!("{p}_conv_dw_weight");
        let k = *t.dims(&dw)?.last().context("no kernel")?;
        ensure!(k % 2 == 1, "tensor {dw}: a kernel of {k}");
        Ok(Layer {
            norms,
            ff1,
            ff2,
            att,
            bias,
            positions: Table::load(t, &format!("{p}_positions"), &[h, w, 2 * MAX_FRAMES - 1])?,
            gate,
            dw: conv(t, &format!("{p}_conv_dw"), [d, 1, 1, k])?,
            out,
        })
    }

    /// `x`: frames × width. `keys` is added to the scores, `on` zeroes frames past the end.
    fn build(&self, b: &mut Build, mut x: Id, keys: Id, on: Id) -> Id {
        let [t, d] = b.dims(x)[..] else {
            unreachable!("two axes")
        };
        let half = |b: &mut Build, x: Id, n: &[Table; 2], ff: &[Lin; 2]| {
            let y = b.norm(x, n, EPS);
            let y = b.lin(y, &ff[0]);
            let y = b.g().silu(y);
            let y = b.lin(y, &ff[1]);
            let y = b.times(y, 0.5);
            b.g().add(x, y)
        };
        x = half(b, x, &self.norms[0], &self.ff1);

        let h = self.positions.dims[0];
        let y = b.norm(x, &self.norms[1], EPS);
        let [q, k, v] = [0, 1, 2].map(|i| {
            let z = b.lin(y, &self.att[i]);
            b.heads(z, h)
        });
        let [u, w] = [0, 1].map(|i| {
            let c = b.table(&self.bias[i]);
            b.g().add(q, c)
        });
        let k = b.swap(k, &[0, 2, 1]);
        let content = b.g().mm(u, k);
        let table = b.table(&self.positions);
        let lags = 2 * t - 1;
        let table = b.part(table, 2, MAX_FRAMES - t, lags);
        let place = b.g().mm(w, table);
        // query i reads key j at lag t − 1 − i + j: one step less a row moves each row by one
        let place = b.shape(place, &[h, t * lags]);
        let place = b.part(place, 1, t - 1, t * (lags - 1));
        let place = b.shape(place, &[h, t, lags - 1]);
        let place = b.part(place, 2, 0, t);
        let s = b.g().add(content, place);
        let s = b.times(s, ((d / h) as f32).sqrt().recip());
        let s = b.g().add(s, keys);
        let y = b.attend(s, v);
        let y = b.lin(y, &self.att[3]);
        x = b.g().add(x, y);

        let y = b.norm(x, &self.norms[2], EPS);
        let y = b.lin(y, &self.gate);
        let gate = b.part(y, 1, d, d);
        let gate = b.sigmoid(gate);
        let y = b.part(y, 1, 0, d);
        let y = b.g().mul(y, gate);
        let y = b.g().mul(y, on);
        let y = b.swap(y, &[1, 0]);
        let y = b.shape(y, &[1, d, 1, t]);
        // An empty row above and below: the CPU backend would turn a single row into a column
        // and go through that one element at a time.
        let pad = self.dw[0].dims[3] / 2;
        let y = b.conv(y, &self.dw, 1, [1, pad]);
        let y = b.part(y, 2, 1, 1);
        let y = b.shape(y, &[d, t]);
        let y = b.swap(y, &[1, 0]);
        let y = b.g().silu(y);
        let y = b.lin(y, &self.out);
        x = b.g().add(x, y);

        x = half(b, x, &self.norms[3], &self.ff2);
        b.norm(x, &self.norms[4], EPS)
    }

    fn release(&mut self, held: &Held) {
        let lins = self.ff1.iter_mut().chain(&mut self.ff2);
        let lins = lins
            .chain(&mut self.att)
            .chain([&mut self.gate, &mut self.out]);
        let tables = self.norms.iter_mut().flatten().chain(&mut self.bias);
        release(
            held,
            lins,
            tables.chain(&mut self.dw).chain([&mut self.positions]),
        );
    }
}

impl Encoder {
    fn load(t: &mut Tensors) -> Result<Encoder> {
        let c = *t
            .dims("pre_encode_conv_0_weight")?
            .first()
            .context("no channels")?;
        let deep = [c, 1, 3, 3];
        let point = [c, c, 1, 1];
        let convs = [(0, deep), (2, deep), (3, point), (5, deep), (6, point)]
            .map(|(i, dims)| conv(t, &format!("pre_encode_conv_{i}"), dims));
        let [d, _] = t.matrix("pre_encode_out_weight")?;
        let embed = Lin::load(t, "pre_encode_out", d, c * BANDS / STEP)?;
        let mut layers = vec![];
        while t.has(&format!("layers_{}_norm_out_weight", layers.len())) {
            layers.push(Layer::load(t, layers.len(), d)?);
        }
        ensure!(!layers.is_empty(), "an encoder without layers");
        let [j, _] = t.matrix("joint_enc_weight")?;
        Ok(Encoder {
            convs: convs.into_iter().collect::<Result<_>>()?,
            embed,
            layers,
            joint: Lin::load(t, "joint_enc", j, d)?,
        })
    }

    /// For up to `t` frames. Inputs: features, 8 t × bands; which frames count at half, quarter
    /// and full reduction, as ones and zeros, and the last also as an addend to the scores.
    fn build(&self, t: usize, to: &Target) -> Result<Net> {
        let mut b = Build::new("kirinki_encoder");
        let x = b.input("mel", &[1, 1, STEP * t, BANDS]);
        let half = b.input("on2", &[1, 1, 4 * t, 1]);
        let quarter = b.input("on4", &[1, 1, 2 * t, 1]);
        let on = b.input("on8", &[t, 1]);
        let keys = b.input("keys", &[1, 1, t]);
        let x = b.conv(x, &self.convs[0], 2, [1, 1]);
        let x = b.g().relu(x);
        let x = b.g().mul(x, half);
        let x = b.conv(x, &self.convs[1], 2, [1, 1]);
        let x = b.conv(x, &self.convs[2], 1, [0, 0]);
        let x = b.g().relu(x);
        let x = b.g().mul(x, quarter);
        let x = b.conv(x, &self.convs[3], 2, [1, 1]);
        let x = b.conv(x, &self.convs[4], 1, [0, 0]);
        let x = b.g().relu(x);
        let x = b.swap(x, &[0, 2, 1, 3]);
        let x = b.shape(x, &[t, self.embed.k]);
        let mut x = b.lin(x, &self.embed);
        for l in &self.layers {
            x = l.build(&mut b, x, keys, on);
        }
        let j = b.lin(x, &self.joint);
        b.finish(vec![x, j], to)
    }

    fn release(&mut self, held: &Held) {
        let lins = [&mut self.embed, &mut self.joint];
        release(held, lins, self.convs.iter_mut().flatten());
        self.layers.iter_mut().for_each(|l| l.release(held));
    }
}

/// The length whose graph takes this many frames.
pub(crate) fn bucket(frames: usize) -> usize {
    let fits = LENGTHS.iter().find(|&&l| l >= frames);
    *fits.unwrap_or(&MAX_FRAMES)
}

pub(crate) struct Model {
    mel: Mel,
    encoder: Encoder,
    encoders: BTreeMap<usize, Net>,
    /// Token embeddings; the last row, for the start, is that of the blank.
    embed: Vec<f32>,
    /// Width of the LSTM and of its input.
    hidden: usize,
    lstm: Net,
    joint: Net,
    blank: usize,
    ctc: Option<Net>,
    to: Target,
}

impl Model {
    pub fn load(mut t: Tensors, pieces: usize, to: Target) -> Result<Model> {
        let encoder = Encoder::load(&mut t)?;
        let [rows, width] = t.matrix("embed")?;
        ensure!(
            rows == pieces + 1,
            "{rows} embeddings for {pieces} token pieces and a blank"
        );
        let embed = t.take("embed", &[rows, width])?;
        let [gates, _] = t.matrix("lstm_ih")?;
        let h = gates / 4;
        ensure!(gates == 4 * h && h > 0, "an LSTM of {gates} gates");
        let (ih, hh) = (
            t.take("lstm_ih", &[gates, width])?,
            t.take("lstm_hh", &[gates, h])?,
        );
        let bias = t.take("lstm_b", &[gates])?;
        let ih = Lin::new(t.pack, "lstm_ih", gates, width, &ih, Some(bias));
        let hh = Lin::new(t.pack, "lstm_hh", gates, h, &hh, None);
        let j = encoder.joint.n;
        let pred = Lin::load(&mut t, "joint_pred", j, h)?;
        let out = Lin::load(&mut t, "joint_joint_net_2", rows + DURATIONS, j)?;
        let lstm = lstm(&ih, &hh, &pred, &to)?;
        let joint = joint(&out, &to)?;
        let ctc = if t.has("ctc_weight") {
            let ctc = Lin::load(&mut t, "ctc", rows, encoder.embed.n)?;
            let mut b = Build::new("kirinki_ctc");
            let x = b.input("rows", &[MAX_FRAMES, ctc.k]);
            let y = b.lin(x, &ctc);
            Some(b.finish(vec![y], &to)?)
        } else {
            None
        };
        t.done()?;
        let mut encoder = encoder;
        let mut encoders = BTreeMap::new();
        if cfg!(target_family = "wasm") {
            // nothing is shared, so the values themselves can go once all graphs have theirs
            for &t in LENGTHS {
                encoders.insert(t, encoder.build(t, &to)?);
            }
            encoder.release(&Held::All);
        }
        Ok(Model {
            mel: Mel::new(),
            encoder,
            encoders,
            embed,
            hidden: h,
            lstm,
            joint,
            blank: pieces,
            ctc,
            to,
        })
    }

    pub fn mel(&self, x: &[f32]) -> Vec<f32> {
        self.mel.features(x)
    }

    /// At most a window of samples.
    pub fn encode(&mut self, x: &[f32]) -> Result<Encoded> {
        let mel = self.mel(x);
        self.encode_mel(&mel)
    }

    pub fn encode_mel(&mut self, mel: &[f32]) -> Result<Encoded> {
        let n = mel.len() / BANDS;
        let frames = n.div_ceil(STEP);
        ensure!(
            n > 0 && frames <= MAX_FRAMES,
            "{n} feature frames for a window of {}",
            MAX_FRAMES * STEP
        );
        self.encode_in(mel, bucket(frames))
    }

    /// In the graph for `t` frames.
    pub fn encode_in(&mut self, mel: &[f32], t: usize) -> Result<Encoded> {
        let n = mel.len() / BANDS;
        let frames = n.div_ceil(STEP);
        if !self.encoders.contains_key(&t) {
            let net = self.encoder.build(t, &self.to)?;
            self.encoder.release(&net.shared);
            self.encoders.insert(t, net);
        }
        let net = self.encoders.get_mut(&t).expect("just made");
        let mut all = mel.to_vec();
        all.resize(t * STEP * BANDS, 0.0);
        let on = |by: usize| -> Vec<f32> {
            let count = n.div_ceil(by);
            (0..t * STEP / by)
                .map(|i| f32::from(u8::from(i < count)))
                .collect()
        };
        let last = on(STEP);
        let keys: Vec<f32> = last.iter().map(|v| (1.0 - v) * GONE).collect();
        let mut out = net.run(&[
            ("mel", &all),
            ("on2", &on(2)),
            ("on4", &on(4)),
            ("on8", &last),
            ("keys", &keys),
        ])?;
        let mut joint = out.swap_remove(1);
        let mut rows = out.swap_remove(0);
        rows.truncate(frames * rows.len() / t);
        joint.truncate(frames * joint.len() / t);
        ensure!(
            joint.iter().all(|v| v.is_finite()),
            "the encoder's output is not finite"
        );
        Ok(Encoded {
            frames,
            rows,
            joint,
        })
    }

    /// Greedy TDT search as the authors' script does it: the state after the start is dropped,
    /// so the first token meets a fresh LSTM.
    pub fn search(&mut self, e: &Encoded) -> Result<Vec<Token>> {
        let zeros = vec![0.0; self.hidden];
        let mut pred = self.predict(self.blank, &zeros, &zeros)?.swap_remove(0);
        let mut state = [zeros.clone(), zeros];
        let mut out = Vec::new();
        let (mut t, mut here) = (0, 0);
        let width = e.joint.len() / e.frames.max(1);
        while t < e.frames {
            let enc = &e.joint[t * width..][..width];
            let y = self
                .joint
                .run(&[("enc", enc), ("dec", &pred)])?
                .swap_remove(0);
            let (tokens, durations) = y.split_at(self.blank + 1);
            let (id, go) = (best(tokens), best(durations));
            let from = t;
            if id == self.blank {
                t += go.max(1);
                here = 0;
                continue;
            }
            let p = self.predict(id, &state[0], &state[1])?;
            let [y, h, c] = p.try_into().expect("three outputs");
            (pred, state) = (y, [h, c]);
            if go > 0 {
                t += go;
                here = 0;
            } else {
                here += 1;
                if here >= MAX_SYMBOLS {
                    t += 1;
                    here = 0;
                }
            }
            out.push(Token {
                id,
                frame: from,
                end: (from + go).min(e.frames),
            });
        }
        Ok(out)
    }

    /// The prediction network's row for the joint after `id`, and its new state.
    pub fn predict(&mut self, id: usize, h: &[f32], c: &[f32]) -> Result<Vec<Vec<f32>>> {
        let d = self.embed.len() / (self.blank + 1);
        let x = &self.embed[id * d..][..d];
        self.lstm.run(&[("x", x), ("h", h), ("c", c)])
    }

    /// Scores of the CTC head, frames × (pieces and blank).
    pub fn ctc(&mut self, e: &Encoded) -> Result<Vec<f32>> {
        let Some(net) = &mut self.ctc else {
            bail!("kirinki: only the .nemo checkpoint has the CTC head");
        };
        let mut x = e.rows.clone();
        x.resize(x.len() / e.frames * MAX_FRAMES, 0.0);
        let mut y = net.run(&[("rows", &x)])?.swap_remove(0);
        y.truncate(e.frames * (self.blank + 1));
        Ok(y)
    }

    /// Greedy CTC: the best of each frame, repeats and blanks dropped.
    pub fn ctc_search(&mut self, e: &Encoded) -> Result<Vec<Token>> {
        let y = self.ctc(e)?;
        let mut out: Vec<Token> = Vec::new();
        let mut last = self.blank;
        for (frame, row) in y.chunks_exact(self.blank + 1).enumerate() {
            let id = best(row);
            if id != self.blank && id != last {
                let end = frame + 1;
                out.push(Token { id, frame, end });
            } else if id == last && id != self.blank {
                out.last_mut().expect("it is there").end = frame + 1;
            }
            last = id;
        }
        Ok(out)
    }
}

/// Index of the first largest value.
pub(crate) fn best(v: &[f32]) -> usize {
    let mut k = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[k] {
            k = i;
        }
    }
    k
}

/// One step. Outputs: the row for the joint, then the LSTM's new states.
fn lstm(ih: &Lin, hh: &Lin, pred: &Lin, to: &Target) -> Result<Net> {
    let mut b = Build::new("kirinki_prediction");
    let n = hh.k;
    let x = b.input("x", &[1, ih.k]);
    let (h, c) = (b.input("h", &[1, n]), b.input("c", &[1, n]));
    let g = b.lin(x, ih);
    let r = b.lin(h, hh);
    let g = b.g().add(g, r);
    let [i, f, z, o] = [0, 1, 2, 3].map(|k| b.part(g, 1, k * n, n));
    let [i, f, o] = [i, f, o].map(|x| b.sigmoid(x));
    let z = b.g().tanh(z);
    let c = b.g().mul(c, f);
    let z = b.g().mul(z, i);
    let c = b.g().add(c, z);
    let h = b.g().tanh(c);
    let h = b.g().mul(h, o);
    let y = b.lin(h, pred);
    b.finish(vec![y, h, c], to)
}

/// Scores of the tokens, the blank and the durations from a row of each side.
fn joint(out: &Lin, to: &Target) -> Result<Net> {
    let mut b = Build::new("kirinki_joint");
    let (e, d) = (b.input("enc", &[1, out.k]), b.input("dec", &[1, out.k]));
    let x = b.g().add(e, d);
    let x = b.g().relu(x);
    let y = b.lin(x, out);
    b.finish(vec![y], to)
}
