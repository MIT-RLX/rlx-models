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

//! torchvision's GoogLeNet (Inception v1) as an RLX graph, cut at the deepest
//! layer an objective reads.
//!
//! # What is ported
//!
//! The eval-mode trunk of `torchvision.models.googlenet` with the checkpoint's
//! own module names (`conv1`, `inception4c.branch2.1`, …). The auxiliary heads
//! and the classifier never feed a DeepDream objective, so they are not built.
//!
//! - **BatchNorm is folded** into each convolution on load (`eps = 1e-3`):
//!   `w' = w·γ/√(σ²+ε)`, `b' = β − μ·γ/√(σ²+ε)`. The graph is conv + bias + ReLU.
//! - **The input transform is baked in.** The released weights expect
//!   `transform_input=True`, which turns an ImageNet-normalized image back into
//!   `2x − 1`; the graph takes `x ∈ [0, 1]` and applies `2x − 1` itself.
//! - **Branch 3 is a 3×3**, not the paper's 5×5 — torchvision's known deviation,
//!   which the checkpoint was trained with. Kernel sizes come from the weight
//!   shapes, so either variant loads.
//! - **`ceil_mode` max pools** are an explicit bottom/right zero pad followed by
//!   an unpadded pool. Zero is exact here, not an approximation of `−∞`: every
//!   pool in the trunk reads a ReLU output (or a concat of them), so no window
//!   can have a maximum below zero.

use crate::backbone::{Backbone, Built, INPUT, Objective, deepest_layer, objective_loss};
use crate::source::{self, MapTensors, RangeSafetensors, Tensors};
use anyhow::{Context, Result, bail, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{PadMode, ReduceOp};
use rlx_ir::{DType, Graph, NodeId, Shape};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

/// BatchNorm epsilon of every `BasicConv2d` in torchvision's GoogLeNet.
pub const BN_EPS: f32 = 1e-3;

/// Every layer an objective can name, in forward order.
pub const LAYERS: [&str; 12] = [
    "conv1",
    "conv2",
    "conv3",
    "inception3a",
    "inception3b",
    "inception4a",
    "inception4b",
    "inception4c",
    "inception4d",
    "inception4e",
    "inception5a",
    "inception5b",
];

/// The inception modules, and whether a ceil-mode max pool precedes each.
const INCEPTION: [(&str, Option<Pool>); 9] = [
    ("inception3a", Some(Pool::K3S2)),
    ("inception3b", None),
    ("inception4a", Some(Pool::K3S2)),
    ("inception4b", None),
    ("inception4c", None),
    ("inception4d", None),
    ("inception4e", None),
    ("inception5a", Some(Pool::K2S2)),
    ("inception5b", None),
];

/// The four convolutions of one inception module, in concat order. The pool
/// branch (`branch4`) starts with the 3×3/1 max pool at module index `0`.
const BRANCHES: [&[&str]; 4] = [
    &["branch1"],
    &["branch2.0", "branch2.1"],
    &["branch3.0", "branch3.1"],
    &["branch4.1"],
];

#[derive(Clone, Copy, Debug)]
enum Pool {
    K3S2,
    K2S2,
}

impl Pool {
    fn kernel_stride(self) -> (usize, usize) {
        match self {
            Pool::K3S2 => (3, 2),
            Pool::K2S2 => (2, 2),
        }
    }
}

/// One convolution with its BatchNorm folded in.
#[derive(Clone, Debug)]
pub struct FoldedConv {
    /// `[c_out, c_in, k, k]`, row-major.
    pub weight: Vec<f32>,
    pub shape: [usize; 4],
    /// `[c_out]`.
    pub bias: Vec<f32>,
}

/// The GoogLeNet trunk's weights, keyed by module (`"inception4c.branch2.1"`).
#[derive(Clone, Debug)]
pub struct GoogLeNet {
    convs: HashMap<String, FoldedConv>,
}

/// Every module name the trunk reads, in forward order.
fn module_names() -> Vec<String> {
    let mut out: Vec<String> = ["conv1", "conv2", "conv3"].map(String::from).to_vec();
    for (block, _) in INCEPTION {
        for branch in BRANCHES {
            for conv in branch {
                out.push(format!("{block}.{conv}"));
            }
        }
    }
    out
}

impl GoogLeNet {
    /// Open torchvision's `googlenet-1378be20.pth`, or the same weights as
    /// `.safetensors` (e.g. Hugging Face `lucid-dl/googlenet`,
    /// `IMAGENET1K_V1/model.safetensors`) — any state dict with torchvision's
    /// module names.
    ///
    /// Tensors are read from the file one module at a time and folded as they
    /// come, so the peak is the folded network (26 MB) — not the file, plus
    /// every tensor decoded, plus the fold's output. (torchvision's `.pth` is
    /// a legacy pre-1.6 torch file, which `rlx-torch-ckpt` decodes whole: the
    /// safetensors copy loads in a third of the memory.)
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_source(source::open_file(path)?.as_mut())
            .with_context(|| path.display().to_string())
    }

    /// [`Self::open`] on the file's bytes (a browser `fetch`, an upload); the
    /// format is detected.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        if source::is_safetensors(&bytes) {
            return Self::from_source(&mut source::BytesSafetensors::new(&bytes)?);
        }
        let model = rlx_torch_ckpt::PtModel::from_bytes(bytes)
            .context("reading the bytes as a torch checkpoint")?;
        Self::from_source(&mut source::TorchTensors(model))
    }

    /// Load safetensors through a byte-range reader, `read(offset, len)`.
    pub fn from_safetensors_ranges(
        read: impl FnMut(u64, usize) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        Self::from_source(&mut RangeSafetensors::new(read)?)
    }

    /// Fold a state dict (`name → (values, shape)`) into conv + bias pairs.
    pub fn from_state_dict(tensors: &HashMap<String, (Vec<f32>, Vec<usize>)>) -> Result<Self> {
        Self::from_source(&mut MapTensors(tensors))
    }

    /// Build from a tensor source, folding each module as soon as its five
    /// tensors are in: only one module's raw tensors are alive at a time.
    pub fn from_source(src: &mut dyn Tensors) -> Result<Self> {
        let mut get = |name: &str| src.get(name);
        let mut convs = HashMap::new();
        for module in module_names() {
            let (mut weight, ws) = get(&format!("{module}.conv.weight"))?;
            ensure!(
                ws.len() == 4 && ws[2] == ws[3] && ws[2] % 2 == 1,
                "{module}.conv.weight: expected a square odd kernel [o, i, k, k], got {ws:?}"
            );
            let shape = [ws[0], ws[1], ws[2], ws[3]];
            let mut bn = |leaf: &str| -> Result<Vec<f32>> {
                let (v, s) = get(&format!("{module}.bn.{leaf}"))?;
                ensure!(
                    s.as_slice() == [shape[0]],
                    "{module}.bn.{leaf}: expected [{}], got {s:?}",
                    shape[0]
                );
                Ok(v)
            };
            let (gamma, beta, mean, var) = (
                bn("weight")?,
                bn("bias")?,
                bn("running_mean")?,
                bn("running_var")?,
            );
            let per_out = shape[1] * shape[2] * shape[3];
            let mut bias = vec![0.0; shape[0]];
            for o in 0..shape[0] {
                let scale = gamma[o] / (var[o] + BN_EPS).sqrt();
                for v in &mut weight[o * per_out..(o + 1) * per_out] {
                    *v *= scale;
                }
                bias[o] = beta[o] - mean[o] * scale;
            }
            convs.insert(
                module,
                FoldedConv {
                    weight,
                    shape,
                    bias,
                },
            );
        }
        Ok(Self { convs })
    }

    /// A deterministic random state dict with GoogLeNet's topology and every
    /// width divided by `divisor` — the trunk without the 52 MB download, for
    /// tests of shapes and gradients (not of numerics against torchvision).
    pub fn synthetic_state_dict(
        divisor: usize,
        seed: u64,
    ) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
        // (ch1x1, ch3x3red, ch3x3, ch5x5red, ch5x5, pool_proj) per module.
        const WIDTHS: [[usize; 6]; 9] = [
            [64, 96, 128, 16, 32, 32],
            [128, 128, 192, 32, 96, 64],
            [192, 96, 208, 16, 48, 64],
            [160, 112, 224, 24, 64, 64],
            [128, 128, 256, 24, 64, 64],
            [112, 144, 288, 32, 64, 64],
            [256, 160, 320, 32, 128, 128],
            [256, 160, 320, 32, 128, 128],
            [384, 192, 384, 48, 128, 128],
        ];
        let d = |c: usize| (c / divisor.max(1)).max(2);
        let mut state = seed.max(1);
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / (1u64 << 31) as f32
        };
        let mut out = HashMap::new();
        let mut add = |name: &str, o: usize, i: usize, k: usize, next: &mut dyn FnMut() -> f32| {
            // He-style scale so activations stay O(1) through the whole stack.
            let std = (2.0 / (i * k * k) as f32).sqrt() * 1.7;
            let w = (0..o * i * k * k).map(|_| (next() - 0.5) * std).collect();
            out.insert(format!("{name}.conv.weight"), (w, vec![o, i, k, k]));
            let col = |lo: f32, hi: f32, next: &mut dyn FnMut() -> f32| {
                (0..o)
                    .map(|_| lo + (hi - lo) * next())
                    .collect::<Vec<f32>>()
            };
            out.insert(format!("{name}.bn.weight"), (col(0.8, 1.2, next), vec![o]));
            out.insert(format!("{name}.bn.bias"), (col(-0.05, 0.1, next), vec![o]));
            out.insert(
                format!("{name}.bn.running_mean"),
                (col(-0.05, 0.05, next), vec![o]),
            );
            out.insert(
                format!("{name}.bn.running_var"),
                (col(0.8, 1.2, next), vec![o]),
            );
        };
        add("conv1", d(64), 3, 7, &mut next);
        add("conv2", d(64), d(64), 1, &mut next);
        add("conv3", d(192), d(64), 3, &mut next);
        let mut c_in = d(192);
        for ((block, _), w) in INCEPTION.iter().zip(WIDTHS) {
            let [a, br, b, cr, c, p] = w.map(d);
            add(&format!("{block}.branch1"), a, c_in, 1, &mut next);
            add(&format!("{block}.branch2.0"), br, c_in, 1, &mut next);
            add(&format!("{block}.branch2.1"), b, br, 3, &mut next);
            add(&format!("{block}.branch3.0"), cr, c_in, 1, &mut next);
            add(&format!("{block}.branch3.1"), c, cr, 3, &mut next);
            add(&format!("{block}.branch4.1"), p, c_in, 1, &mut next);
            c_in = a + b + c + p;
        }
        out
    }
}

impl Backbone for GoogLeNet {
    fn family(&self) -> &'static str {
        "googlenet"
    }

    fn layers(&self) -> Vec<String> {
        LAYERS.iter().map(|l| l.to_string()).collect()
    }

    fn default_objective(&self) -> String {
        "inception4c".into()
    }

    /// Output channels of `layer`.
    fn channels(&self, layer: &str) -> Result<usize> {
        if let Some(c) = self.convs.get(layer) {
            return Ok(c.shape[0]);
        }
        ensure!(LAYERS.contains(&layer), "unknown layer {layer:?}");
        Ok(BRANCHES
            .iter()
            .map(|b| self.convs[&format!("{layer}.{}", b[b.len() - 1])].shape[0])
            .sum())
    }

    /// Build the trunk for an `h × w` image, up to the deepest layer
    /// `objectives` reads, with output 0 = `Σ weight · mean(act²)`.
    fn build(&self, h: usize, w: usize, objectives: &[Objective]) -> Result<Built<'_>> {
        ensure!(h >= 8 && w >= 8, "image {h}x{w} is too small for GoogLeNet");
        let deepest = deepest_layer(self, objectives)?;

        let mut net = Net {
            g: Graph::new("googlenet_dream"),
            convs: &self.convs,
            params: Vec::new(),
        };
        let x = net.g.input(INPUT, Shape::new(&[1, 3, h, w], DType::F32));
        // transform_input: the weights expect 2x − 1 for x in [0, 1].
        let two = net.g.constant(2.0, DType::F32);
        let one = net.g.constant(1.0, DType::F32);
        let x = net.g.mul(x, two);
        let mut x = net.g.sub(x, one);

        let mut taps: HashMap<&str, NodeId> = HashMap::new();
        for (i, layer) in LAYERS.iter().enumerate().take(deepest + 1) {
            x = match *layer {
                "conv1" => net.conv(x, "conv1", 2)?,
                "conv2" => {
                    let p = net.max_pool_ceil(x, Pool::K3S2);
                    net.conv(p, "conv2", 1)?
                }
                "conv3" => net.conv(x, "conv3", 1)?,
                block => {
                    let pool = INCEPTION[i - 3].1;
                    let input = match pool {
                        Some(p) => net.max_pool_ceil(x, p),
                        None => x,
                    };
                    net.inception(input, block)?
                }
            };
            taps.insert(layer, x);
        }

        let loss = objective_loss(&mut net.g, objectives, 1, |_, o| taps[o.layer.as_str()]);
        net.g.set_outputs(vec![loss]);
        Ok(Built {
            graph: net.g,
            params: net.params,
        })
    }
}

struct Net<'a> {
    g: Graph,
    convs: &'a HashMap<String, FoldedConv>,
    params: Vec<(String, Cow<'a, [f32]>)>,
}

impl<'a> Net<'a> {
    fn dims(&self, x: NodeId) -> [usize; 4] {
        let s = self.g.shape(x);
        let d: Vec<usize> = (0..4).map(|i| s.dim(i).unwrap_static()).collect();
        [d[0], d[1], d[2], d[3]]
    }

    /// Conv (BN folded) + bias + ReLU, `same` padding.
    fn conv(&mut self, x: NodeId, module: &str, stride: usize) -> Result<NodeId> {
        let conv: &'a FoldedConv = self
            .convs
            .get(module)
            .with_context(|| format!("no weights for {module}"))?;
        let [o, i, k, _] = conv.shape;
        let c = self.dims(x)[1];
        if c != i {
            bail!("{module} expects {i} input channels, the trunk carries {c}");
        }
        let w_name = format!("{module}.weight");
        let b_name = format!("{module}.bias");
        let w = self.g.param(&w_name, Shape::new(&conv.shape, DType::F32));
        let b = self.g.param(&b_name, Shape::new(&[1, o, 1, 1], DType::F32));
        self.params.push((w_name, Cow::Borrowed(&conv.weight)));
        self.params.push((b_name, Cow::Borrowed(&conv.bias)));
        let pad = k / 2;
        let y = self
            .g
            .conv2d(x, w, [k, k], [stride, stride], [pad, pad], [1, 1], 1);
        let y = self.g.add(y, b);
        Ok(self.g.relu(y))
    }

    /// PyTorch `MaxPool2d(k, s, ceil_mode=True)` on a non-negative input.
    fn max_pool_ceil(&mut self, x: NodeId, pool: Pool) -> NodeId {
        let (k, s) = pool.kernel_stride();
        let [_, _, h, w] = self.dims(x);
        let extra = |n: usize| {
            let out = (n.saturating_sub(k)).div_ceil(s) + 1;
            ((out - 1) * s + k).saturating_sub(n)
        };
        let (ph, pw) = (extra(h), extra(w));
        let x = if ph > 0 || pw > 0 {
            self.g.pad_(
                x,
                vec![[0, 0], [0, 0], [0, ph], [0, pw]],
                PadMode::Constant(0.0),
            )
        } else {
            x
        };
        self.g.pool2d(x, ReduceOp::Max, [k, k], [s, s], [0, 0])
    }

    fn inception(&mut self, x: NodeId, block: &str) -> Result<NodeId> {
        let mut outs = Vec::with_capacity(BRANCHES.len());
        for (bi, branch) in BRANCHES.iter().enumerate() {
            let mut y = x;
            if bi == 3 {
                // MaxPool2d(3, 1, padding=1, ceil_mode=True): same size; the
                // zero border is exact on post-ReLU input (see module docs).
                y = self.g.pad_(
                    y,
                    vec![[0, 0], [0, 0], [1, 1], [1, 1]],
                    PadMode::Constant(0.0),
                );
                y = self.g.pool2d(y, ReduceOp::Max, [3, 3], [1, 1], [0, 0]);
            }
            for conv in *branch {
                y = self.conv(y, &format!("{block}.{conv}"), 1)?;
            }
            outs.push(y);
        }
        Ok(self.g.concat_(outs, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objective_parsing() {
        assert_eq!(
            Objective::parse("inception4c").unwrap(),
            Objective::layer("inception4c")
        );
        assert_eq!(
            Objective::parse("inception4d:97").unwrap(),
            Objective::channel("inception4d", 97)
        );
        let o = Objective::parse("conv3*0.5").unwrap();
        assert_eq!((o.layer.as_str(), o.weight), ("conv3", 0.5));
        let net = GoogLeNet::from_state_dict(&GoogLeNet::synthetic_state_dict(16, 7)).unwrap();
        assert!(net.build(64, 64, &[Objective::layer("mixed4c")]).is_err());
        assert_eq!(
            Objective::parse_list("conv2, inception3a:1").unwrap().len(),
            2
        );
    }

    #[test]
    fn synthetic_trunk_builds_to_every_layer() {
        let net = GoogLeNet::from_state_dict(&GoogLeNet::synthetic_state_dict(16, 7)).unwrap();
        for layer in LAYERS {
            let built = net.build(67, 45, &[Objective::layer(layer)]).unwrap();
            assert_eq!(built.graph.outputs.len(), 1, "{layer}");
        }
        assert!(
            net.build(64, 64, &[Objective::channel("inception5b", 10_000)])
                .is_err()
        );
    }

    #[test]
    fn ceil_pool_padding_matches_pytorch_sizes() {
        // PyTorch: out = ceil((n − k) / s) + 1 for ceil_mode, padding 0.
        let net = GoogLeNet::from_state_dict(&GoogLeNet::synthetic_state_dict(16, 1)).unwrap();
        let mut n = Net {
            g: Graph::new("t"),
            convs: &net.convs,
            params: vec![],
        };
        for (len, pool, want) in [
            (112, Pool::K3S2, 56),
            (57, Pool::K3S2, 28),
            (14, Pool::K2S2, 7),
            (7, Pool::K2S2, 4),
        ] {
            let x =
                n.g.input(format!("x{len}"), Shape::new(&[1, 1, len, len], DType::F32));
            let y = n.max_pool_ceil(x, pool);
            assert_eq!(n.dims(y)[2], want, "len {len}");
        }
    }
}
