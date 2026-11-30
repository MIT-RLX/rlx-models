// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! NMFP weights, read from the released TensorFlow checkpoint and laid out
//! for the NCHW graph in [`crate::model`].
//!
//! The architecture is read off the checkpoint rather than restated: the
//! number of conv blocks, every channel count, and each convolution's stride
//! (TensorFlow `SAME` gives `ceil(in / stride)`, and the per-element
//! LayerNorm parameters record every block's output size).
//!
//! | TF object path (`model/…/.ATTRIBUTES/VARIABLE_VALUE`) | TF shape | graph param | graph shape |
//! |---|---|---|---|
//! | `front_conv/layer_with_weights-i/conv2d_1x3/kernel` | `[1,3,Ci,Co]` | `front.i.conv1x3.weight` | `[Co,Ci,1,3]` |
//! | `front_conv/layer_with_weights-i/conv2d_3x1/kernel` | `[3,1,Ci,Co]` | `front.i.conv3x1.weight` | `[Co,Ci,3,1]` |
//! | `…/conv2d_{1x3,3x1}/bias` | `[Co]` | `front.i.conv{1x3,3x1}.bias` | `[Co]` |
//! | `…/BN_{1x3,3x1}/{gamma,beta}` | `[F,T,C]` | `front.i.norm{1x3,3x1}.{gamma,beta}` | `[C,F,T]` |
//! | `div_enc/split_fc_layers/q/layer_with_weights-0/kernel` | `[S,U]` | `div_enc.fc1.weight` | `[Q,S,U]` |
//! | `…/layer_with_weights-0/bias` | `[U]` | `div_enc.fc1.bias` | `[Q,U]` |
//! | `div_enc/BN/q/{gamma,beta}` | `[U]` | `div_enc.norm.{gamma,beta}` | `[Q,U]` |
//! | `…/layer_with_weights-2/kernel` | `[U,1]` | `div_enc.fc2.weight` | `[Q,U]` |
//! | `…/layer_with_weights-2/bias` | `[1]` | `div_enc.fc2.bias` | `[Q]` |
//!
//! Every `model/` tensor must be consumed; the optimizer slots, `save_counter`
//! and the object graph are skipped.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

use crate::config::NmfpConfig;
use crate::tf_bundle::TfBundle;

const SUFFIX: &str = "/.ATTRIBUTES/VARIABLE_VALUE";

/// One `ConvLayer`: a `1×3` conv (along time), ELU, LayerNorm over
/// `(F, T, C)`, a `3×1` conv (along frequency), ELU, LayerNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvBlock {
    pub c_in: usize,
    pub c_out: usize,
    /// Input `(F, T)`.
    pub in_hw: [usize; 2],
    /// `(F, T)` stride of the `1×3` and the `3×1` conv.
    pub stride_1x3: [usize; 2],
    pub stride_3x1: [usize; 2],
    /// Output `(F, T)` of each conv.
    pub out_1x3: [usize; 2],
    pub out_3x1: [usize; 2],
}

/// The network's sizes, as read from a checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arch {
    /// Mel bands × STFT frames of the input.
    pub input_hw: [usize; 2],
    pub blocks: Vec<ConvBlock>,
    /// Divide-and-encode: `q` slices of `slice` features, hidden width `unit`.
    pub q: usize,
    pub slice: usize,
    pub unit: usize,
}

impl Arch {
    /// Fingerprint dimension.
    pub fn emb_dim(&self) -> usize {
        self.q
    }

    /// Features entering the divide-and-encode head (the flattened last block).
    pub fn flat_dim(&self) -> usize {
        let b = self.blocks.last().expect("no conv blocks");
        b.c_out * b.out_3x1[0] * b.out_3x1[1]
    }
}

/// `ceil(in / s)` — the output size of a TF `SAME` convolution.
pub fn same_out(input: usize, stride: usize) -> usize {
    input.div_ceil(stride)
}

/// TF `SAME` padding `(before, after)`: the total goes mostly after.
pub fn same_pad(input: usize, k: usize, stride: usize) -> [usize; 2] {
    let out = same_out(input, stride);
    let total = ((out - 1) * stride + k).saturating_sub(input);
    [total / 2, total - total / 2]
}

/// The stride that takes `input` to `output` under `SAME` (1 or 2; any
/// stride gives 1 from 1, so that case reports 1).
fn stride_for(input: usize, output: usize, what: &str) -> Result<usize> {
    if output == input {
        return Ok(1);
    }
    (2..=input)
        .find(|&s| same_out(input, s) == output)
        .with_context(|| format!("{what}: no SAME stride takes {input} to {output}"))
}

/// Graph parameters by name, with their shapes, and the architecture.
#[derive(Debug, Clone)]
pub struct Weights {
    pub arch: Arch,
    pub tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>,
}

/// Where the `config.yaml` and checkpoint of a released model live.
pub fn config_path(dir: &Path) -> PathBuf {
    dir.join("config.yaml")
}

impl Arch {
    /// The architecture a checkpoint describes, from tensor shapes alone (no
    /// tensor data is read), for a model fed `config`'s mel-spectrogram.
    /// Fails unless every `model/` tensor in the checkpoint has a place.
    pub fn from_bundle(bundle: &TfBundle, config: &NmfpConfig) -> Result<Self> {
        let shape = |name: &str| -> Option<Vec<usize>> {
            bundle.entries.get(&tf_name(name)).map(|e| e.shape.clone())
        };
        let need = |name: &str| -> Result<Vec<usize>> {
            shape(name).with_context(|| format!("checkpoint has no {}", tf_name(name)))
        };

        let input_hw = [config.n_mels, config.n_frames()];
        let mut blocks = Vec::new();
        let mut hw = input_hw;
        let mut c_in = 1;
        while shape(&conv_name(blocks.len(), "1x3", "kernel")).is_some() {
            let i = blocks.len();
            let in_hw = hw;
            let mut convs = [(0, [0; 2], [0; 2]); 2];
            let mut c = c_in;
            for (j, (kind, k)) in [("1x3", [1, 3]), ("3x1", [3, 1])].into_iter().enumerate() {
                let ws = need(&conv_name(i, kind, "kernel"))?;
                ensure!(
                    ws.len() == 4 && ws[..3] == [k[0], k[1], c],
                    "block {i} conv {kind}: kernel {ws:?}, want [{}, {}, {c}, C]",
                    k[0],
                    k[1]
                );
                let co = ws[3];
                let bs = need(&conv_name(i, kind, "bias"))?;
                ensure!(bs == [co], "block {i} conv {kind}: bias {bs:?}");
                let gs = need(&norm_name(i, kind, "gamma"))?;
                let be = need(&norm_name(i, kind, "beta"))?;
                ensure!(
                    gs.len() == 3 && gs[2] == co && gs == be,
                    "block {i} norm {kind}: gamma {gs:?}, beta {be:?}"
                );
                let out = [gs[0], gs[1]];
                let stride = [
                    stride_for(hw[0], out[0], &format!("block {i} conv {kind} F"))?,
                    stride_for(hw[1], out[1], &format!("block {i} conv {kind} T"))?,
                ];
                convs[j] = (co, stride, out);
                hw = out;
                c = co;
            }
            ensure!(convs[0].0 == convs[1].0, "block {i}: channel counts differ");
            blocks.push(ConvBlock {
                c_in,
                c_out: c,
                in_hw,
                stride_1x3: convs[0].1,
                stride_3x1: convs[1].1,
                out_1x3: convs[0].2,
                out_3x1: convs[1].2,
            });
            c_in = c;
        }
        ensure!(
            !blocks.is_empty(),
            "no model/front_conv/layer_with_weights-* tensors"
        );

        let flat = c_in * hw[0] * hw[1];
        let mut q = 0;
        while shape(&fc_name(q, 0, "kernel")).is_some() {
            q += 1;
        }
        ensure!(q > 0, "no model/div_enc/split_fc_layers/*");
        ensure!(
            q == config.emb_dim,
            "{q} divide-and-encode slices, config EMB_SZ is {}",
            config.emb_dim
        );
        ensure!(
            flat.is_multiple_of(q),
            "{flat} features do not split into {q} slices"
        );
        let slice = flat / q;
        let unit = need(&fc_name(0, 0, "kernel"))?
            .get(1)
            .copied()
            .context("div_enc fc1 kernel is not 2-D")?;
        let arch = Self {
            input_hw,
            blocks,
            q,
            slice,
            unit,
        };
        for (name, want) in arch.tf_tensors() {
            let got = need(&name)?;
            ensure!(got == want, "{}: {got:?}, want {want:?}", tf_name(&name));
        }
        let claimed: BTreeSet<String> = arch.tf_tensors().map(|(n, _)| tf_name(&n)).collect();
        let unclaimed: Vec<&String> = bundle
            .entries
            .keys()
            .filter(|k| k.starts_with("model/") && !claimed.contains(*k))
            .collect();
        if !unclaimed.is_empty() {
            bail!(
                "{} model tensors the graph has no place for, e.g. {}",
                unclaimed.len(),
                unclaimed[0]
            );
        }
        Ok(arch)
    }

    /// Every checkpoint tensor the model reads (path under `model/`, without
    /// the attribute suffix) and its TF shape.
    pub fn tf_tensors(&self) -> impl Iterator<Item = (String, Vec<usize>)> + '_ {
        let convs = self.blocks.iter().enumerate().flat_map(|(i, b)| {
            [
                ("1x3", [1, 3], b.c_in, b.out_1x3),
                ("3x1", [3, 1], b.c_out, b.out_3x1),
            ]
            .into_iter()
            .flat_map(move |(kind, k, ci, out)| {
                let co = b.c_out;
                [
                    (conv_name(i, kind, "kernel"), vec![k[0], k[1], ci, co]),
                    (conv_name(i, kind, "bias"), vec![co]),
                    (norm_name(i, kind, "gamma"), vec![out[0], out[1], co]),
                    (norm_name(i, kind, "beta"), vec![out[0], out[1], co]),
                ]
            })
        });
        let (s, u) = (self.slice, self.unit);
        let heads = (0..self.q).flat_map(move |q| {
            [
                (fc_name(q, 0, "kernel"), vec![s, u]),
                (fc_name(q, 0, "bias"), vec![u]),
                (format!("div_enc/BN/{q}/gamma"), vec![u]),
                (format!("div_enc/BN/{q}/beta"), vec![u]),
                (fc_name(q, 2, "kernel"), vec![u, 1]),
                (fc_name(q, 2, "bias"), vec![1]),
            ]
        });
        convs.chain(heads)
    }
}

fn tf_name(name: &str) -> String {
    format!("model/{name}{SUFFIX}")
}

fn conv_name(i: usize, kind: &str, var: &str) -> String {
    format!("front_conv/layer_with_weights-{i}/conv2d_{kind}/{var}")
}

fn norm_name(i: usize, kind: &str, var: &str) -> String {
    format!("front_conv/layer_with_weights-{i}/BN_{kind}/{var}")
}

/// Keras numbers only the layers that own weights: Dense (0), Dense (2) —
/// the LayerNorm between them is saved once, under `div_enc/BN/q`.
fn fc_name(q: usize, layer: usize, var: &str) -> String {
    format!("div_enc/split_fc_layers/{q}/layer_with_weights-{layer}/{var}")
}

impl Weights {
    /// Read a checkpoint (directory, prefix or `.index` path) for a model
    /// whose input is `config`'s mel-spectrogram.
    pub fn load(path: &Path, config: &NmfpConfig) -> Result<Self> {
        let bundle = TfBundle::open(path)?;
        Self::from_bundle(&bundle, config)
            .with_context(|| format!("checkpoint {}", bundle.prefix.display()))
    }

    pub fn from_bundle(bundle: &TfBundle, config: &NmfpConfig) -> Result<Self> {
        let arch = Arch::from_bundle(bundle, config)?;
        let read = |name: &str| -> Result<Vec<f32>> { Ok(bundle.read_f32(&tf_name(name))?.0) };
        let mut tensors = BTreeMap::new();
        for (i, b) in arch.blocks.iter().enumerate() {
            let p = format!("front.{i}");
            for (kind, [kh, kw], ci, [h, w]) in [
                ("1x3", [1, 3], b.c_in, b.out_1x3),
                ("3x1", [3, 1], b.c_out, b.out_3x1),
            ] {
                let co = b.c_out;
                // HWIO → OIHW.
                let hwio = read(&conv_name(i, kind, "kernel"))?;
                let mut oihw = vec![0f32; hwio.len()];
                for y in 0..kh {
                    for x in 0..kw {
                        for c in 0..ci {
                            for o in 0..co {
                                oihw[((o * ci + c) * kh + y) * kw + x] =
                                    hwio[((y * kw + x) * ci + c) * co + o];
                            }
                        }
                    }
                }
                tensors.insert(
                    format!("{p}.conv{kind}.weight"),
                    (oihw, vec![co, ci, kh, kw]),
                );
                tensors.insert(
                    format!("{p}.conv{kind}.bias"),
                    (read(&conv_name(i, kind, "bias"))?, vec![co]),
                );
                for var in ["gamma", "beta"] {
                    let v = read(&norm_name(i, kind, var))?;
                    tensors.insert(
                        format!("{p}.norm{kind}.{var}"),
                        (hwc_to_chw(&v, h, w, co), vec![co, h, w]),
                    );
                }
            }
        }
        let (q, s, u) = (arch.q, arch.slice, arch.unit);
        let mut heads: [Vec<f32>; 6] = Default::default();
        for i in 0..q {
            for (k, name) in [
                fc_name(i, 0, "kernel"),
                fc_name(i, 0, "bias"),
                format!("div_enc/BN/{i}/gamma"),
                format!("div_enc/BN/{i}/beta"),
                fc_name(i, 2, "kernel"),
                fc_name(i, 2, "bias"),
            ]
            .iter()
            .enumerate()
            {
                heads[k].extend(read(name)?);
            }
        }
        let [w1, b1, gamma, beta, w2, b2] = heads;
        tensors.insert("div_enc.fc1.weight".into(), (w1, vec![q, s, u]));
        tensors.insert("div_enc.fc1.bias".into(), (b1, vec![q, u]));
        tensors.insert("div_enc.norm.gamma".into(), (gamma, vec![q, u]));
        tensors.insert("div_enc.norm.beta".into(), (beta, vec![q, u]));
        tensors.insert("div_enc.fc2.weight".into(), (w2, vec![q, u]));
        tensors.insert("div_enc.fc2.bias".into(), (b2, vec![q]));
        Ok(Self { arch, tensors })
    }
}

fn hwc_to_chw(v: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0f32; v.len()];
    for y in 0..h {
        for x in 0..w {
            for ch in 0..c {
                out[(ch * h + y) * w + x] = v[(y * w + x) * c + ch];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_padding_matches_tensorflow() {
        // TF: pad_total = max((ceil(in/s) - 1)·s + k - in, 0), before = total / 2.
        assert_eq!(same_pad(256, 3, 2), [0, 1]);
        assert_eq!(same_pad(33, 3, 2), [1, 1]);
        assert_eq!(same_pad(2, 3, 2), [0, 1]);
        assert_eq!(same_pad(3, 3, 2), [1, 1]);
        assert_eq!(same_pad(17, 3, 1), [1, 1]);
        assert_eq!(same_pad(1, 3, 1), [1, 1]);
        assert_eq!(same_pad(17, 1, 1), [0, 0]);
    }

    #[test]
    fn strides_from_sizes() {
        assert_eq!(stride_for(33, 17, "").unwrap(), 2);
        assert_eq!(stride_for(16, 16, "").unwrap(), 1);
        assert_eq!(stride_for(2, 1, "").unwrap(), 2);
        assert!(stride_for(8, 5, "").is_err());
    }
}
