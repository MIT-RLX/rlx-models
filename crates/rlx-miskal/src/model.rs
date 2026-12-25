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

//! The loaded model: features, graphs compiled as they are first needed, and calls into them
//! for any number of rows.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;

use crate::config::Config;
use crate::container::Weights;
use crate::mel::Mel;
use crate::net::{Encoder, GONE, Lm, Net, Outputs, Target, Transducer};

/// Encoder frames of the compiled graphs; a sound takes the first it fits in.
const FRAMES: [usize; 14] = [
    32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512,
];
/// Encoder graphs kept, those used last.
const KEPT: usize = 2;
/// Rows of the joint network's graphs.
const JOINTS: [usize; 3] = [8, 16, 32];
/// Rows of the prediction network's graph.
const PREDS: usize = 8;
/// Hypotheses of the language model's graphs. Not 1: a single row could take a route that
/// rounds its activations.
const STEPS: [usize; 2] = [2, 8];
/// Tokens before the current one in the language model's graphs, besides its whole window.
const PASTS: [usize; 2] = [24, 80];

static MODELS: AtomicU64 = AtomicU64::new(0);

/// The language model built into the transducer, and the one beside it.
pub(crate) const INNER: usize = 0;
pub(crate) const OUTER: usize = 1;

/// What the encoder gives for a sound of `t` frames.
pub(crate) struct Encoded {
    pub t: usize,
    /// t × joint.
    pub joint: Vec<f32>,
    /// t × (vocabulary + blank), the CTC head's scores.
    pub ctc: Vec<f32>,
}

/// A step of the language model: the token, and the rows that earlier steps gave, oldest first.
pub(crate) struct Step<'a> {
    pub token: u32,
    /// Its position in the text.
    pub at: usize,
    pub past: Vec<&'a [f32]>,
}

pub(crate) struct Model {
    pub cfg: Config,
    mel: Mel,
    encoder: Encoder,
    transducer: Transducer,
    pub lms: [Option<Lm>; 2],
    /// Weight of the built-in language model.
    pub beta: f32,
    to: Target,
    /// By frames and loops, the one used last at the end.
    encoders: Vec<((usize, usize), Net)>,
    joints: BTreeMap<usize, Net>,
    pred: Option<Net>,
    steps: BTreeMap<(usize, usize, usize), Net>,
}

/// Which networks multiply with [`crate::ints`], and not with rlx's own kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Ints {
    Never,
    /// Those that run a few rows at a time, for which rlx packs the weights anew each time.
    /// Only measured, and so only used, on x86-64.
    Few,
    /// All of them: in browsers, without wide vectors or threads.
    Always,
}

impl Ints {
    pub fn best(device: Device) -> Ints {
        match device {
            Device::Cpu if cfg!(target_family = "wasm") => Ints::Always,
            Device::Cpu if cfg!(target_arch = "x86_64") => Ints::Few,
            _ => Ints::Never,
        }
    }
}

/// The smallest of `sizes` that holds `n`, or the largest.
fn fit(sizes: &[usize], n: usize) -> usize {
    let last = sizes[sizes.len() - 1];
    sizes.iter().copied().find(|&s| s >= n).unwrap_or(last)
}

impl Model {
    pub fn new(file: &[u8], lm: Option<&[u8]>, device: Device, ints: Ints) -> Result<Model> {
        if ints != Ints::Never {
            crate::ints::register();
        }
        let few = ints != Ints::Never;
        let mut w = Weights::open(file)?;
        w.ints = ints == Ints::Always;
        let cfg = Config::parse(&w.config)?;
        let encoder = Encoder::load(&mut w, &cfg)?;
        w.ints = few;
        let transducer = Transducer::load(&mut w, &cfg)?;
        let mut beta = 0.0;
        let inner = match (cfg.factorized, w.lm.take()) {
            (true, Some(mut l)) => {
                l.ints = few;
                beta = w.floats("lm_beta", &[])?[0];
                let l = Lm::load(*l, cfg.vocab, "inner");
                Some(l.context("built-in language model")?)
            }
            (false, None) => None,
            (true, None) => anyhow::bail!("config: factorized_lm without a language model"),
            (false, Some(_)) => anyhow::bail!("a language model without config: factorized_lm"),
        };
        w.finish()?;
        let outer = match lm {
            Some(b) => {
                let l = Weights::open(b).and_then(|mut w| {
                    w.ints = few;
                    Lm::load(w, cfg.vocab, "outer")
                });
                Some(l.context("language model")?)
            }
            None => None,
        };
        let scope = format!("miskal-{}", MODELS.fetch_add(1, Ordering::Relaxed));
        Ok(Model {
            mel: Mel::new(&cfg),
            encoder,
            transducer,
            lms: [inner, outer],
            beta,
            to: Target { device, scope },
            encoders: vec![],
            joints: BTreeMap::new(),
            pred: None,
            steps: BTreeMap::new(),
            cfg,
        })
    }

    /// Scores of each class: the vocabulary and the blank.
    pub fn classes(&self) -> usize {
        self.cfg.vocab + 1
    }

    /// The longest sound a graph takes, in samples.
    pub fn longest(&self) -> usize {
        (FRAMES[FRAMES.len() - 1] << self.cfg.halvings) * self.cfg.hop - 1
    }

    pub fn encode(&mut self, pcm: &[f32], loops: usize) -> Result<Encoded> {
        let (t, mut out) = self.run_encoder(pcm, loops, Outputs::Scores, &FRAMES)?;
        let ctc = out.swap_remove(1);
        let joint = out.swap_remove(0);
        Ok(Encoded { t, joint, ctc })
    }

    /// Frames of the sound, and the graph's outputs cut to them.
    pub fn run_encoder(
        &mut self,
        pcm: &[f32],
        loops: usize,
        what: Outputs,
        sizes: &[usize],
    ) -> Result<(usize, Vec<Vec<f32>>)> {
        ensure!(!pcm.is_empty(), "no samples");
        let rows = self.mel.frames(pcm.len());
        let t = rows.div_ceil(1 << self.cfg.halvings);
        let size = fit(sizes, t);
        ensure!(t <= size, "{t} frames, at most {size} at a time");
        let mut mel = self.mel.run(pcm);
        mel.resize((size << self.cfg.halvings) * self.cfg.mels, 0.0);
        let build = || self.encoder.build(&self.cfg, size, loops, what, &self.to);
        let mut own;
        let net = if what == Outputs::Scores {
            let key = (size, loops);
            match self.encoders.iter().position(|e| e.0 == key) {
                Some(i) => self.encoders[i..].rotate_left(1),
                None => {
                    let net = build()?;
                    if self.encoders.len() == KEPT {
                        self.encoders.remove(0);
                    }
                    self.encoders.push((key, net));
                }
            }
            &mut self.encoders.last_mut().expect("just put there").1
        } else {
            own = build()?;
            &mut own
        };
        let mask = |on: f32, off: f32| -> Vec<f32> {
            (0..size).map(|i| if i < t { on } else { off }).collect()
        };
        let mut out = net.run(&[
            ("mel", &mel),
            ("on", &mask(1.0, 0.0)),
            ("gone", &mask(0.0, GONE)),
        ]);
        for v in &mut out {
            v.truncate(v.len() / size * t);
        }
        Ok((t, out))
    }

    /// The prediction network's output for pairs of last tokens.
    pub fn predict(&mut self, last: &[[u32; 2]]) -> Result<Vec<Vec<f32>>> {
        let net = match &mut self.pred {
            Some(n) => n,
            none => none.insert(self.transducer.pred(&self.cfg, PREDS, &self.to)?),
        };
        let mut out = vec![];
        for some in last.chunks(PREDS) {
            let mut ids: Vec<f32> = some.iter().flatten().map(|&i| i as f32).collect();
            ids.resize(2 * PREDS, 0.0);
            let y = net.run(&[("ids", &ids)]).swap_remove(0);
            let rows = y.chunks(self.cfg.joint).take(some.len());
            out.extend(rows.map(<[f32]>::to_vec));
        }
        Ok(out)
    }

    /// The joint network's scores for pairs of rows, one row after the other.
    pub fn join(&mut self, cells: &[(&[f32], &[f32])]) -> Result<Vec<f32>> {
        let (j, v) = (self.cfg.joint, self.classes());
        let mut out = Vec::with_capacity(cells.len() * v);
        let mut rest = cells;
        while !rest.is_empty() {
            let size = fit(&JOINTS, rest.len());
            let some;
            (some, rest) = rest.split_at(rest.len().min(size));
            let (mut x, mut y) = (vec![0.0; size * j], vec![0.0; size * j]);
            for (i, (a, b)) in some.iter().enumerate() {
                x[i * j..][..j].copy_from_slice(a);
                y[i * j..][..j].copy_from_slice(b);
            }
            let net = match self.joints.entry(size) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => e.insert(self.transducer.joint(&self.cfg, size, &self.to)?),
            };
            let r = net.run(&[("enc", &x), ("pred", &y)]);
            out.extend_from_slice(&r[0][..some.len() * v]);
        }
        Ok(out)
    }

    /// Steps of language model `which`: for each the scores of the next token, and its row of
    /// keys and values.
    pub fn step(&mut self, which: usize, steps: &[Step]) -> Result<Vec<[Vec<f32>; 2]>> {
        let lm = self.lms[which].as_ref().context("no language model")?;
        let (lanes, width) = lm.lanes();
        let (v, whole) = (self.cfg.vocab + 1, lm.window - 1);
        let mut sizes = PASTS.map(|p| p.min(whole)).to_vec();
        sizes.push(whole);
        let mut out = vec![];
        for some in steps.chunks(STEPS[STEPS.len() - 1]) {
            let n = fit(&STEPS, some.len());
            let longest = some.iter().map(|s| s.past.len()).max().unwrap_or(0);
            let past = fit(&sizes, longest);
            let mut ids = vec![0.0; n];
            let mut keys = vec![0.0; lanes * n * past * width];
            let mut gone = vec![GONE; n * (past + 1)];
            for (i, s) in some.iter().enumerate() {
                ids[i] = s.token as f32;
                for (p, row) in s.past.iter().enumerate() {
                    for (l, x) in row.chunks(width).enumerate() {
                        keys[((l * n + i) * past + p) * width..][..width].copy_from_slice(x);
                    }
                    gone[i * (past + 1) + p] = 0.0;
                }
            }
            for i in 0..n {
                gone[i * (past + 1) + past] = 0.0;
            }
            let at = (0..n).map(|i| some.get(i).map_or(0, |s| s.at.min(whole)));
            let [cos, sin] = lm.angles(at);
            let net = match self.steps.entry((which, n, past)) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => e.insert(lm.build(n, past, &self.to)?),
            };
            let r = net.run(&[
                ("ids", &ids),
                ("cos", &cos),
                ("sin", &sin),
                ("past", &keys),
                ("gone", &gone),
            ]);
            for i in 0..some.len() {
                let row = (0..lanes).flat_map(|l| &r[1][(l * n + i) * width..][..width]);
                out.push([r[0][i * v..][..v].to_vec(), row.copied().collect()]);
            }
        }
        Ok(out)
    }
}

/// Turns a row of scores into log-probabilities; returns what it took off.
pub(crate) fn normalize(x: &mut [f32]) {
    let z = log_sum(x);
    x.iter_mut().for_each(|x| *x -= z);
}

/// ln Σ eˣ.
pub(crate) fn log_sum(x: &[f32]) -> f32 {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // what is this far below the largest does not change the sum
    let near = x.iter().map(|x| x - m).filter(|&d| d > -30.0);
    m + near.map(|d| f64::from(d.exp())).sum::<f64>().ln() as f32
}
