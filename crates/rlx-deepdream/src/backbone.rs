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

//! What DeepDream needs from a network, and how one is loaded.
//!
//! A [`Backbone`] builds, for an `h × w` image, a graph from the `image`
//! input (NCHW, `[0, 1]`) to `Σ weight · mean(act²)` over the
//! [`Objective`]s' layers. Normalization and patch embedding live in that
//! graph, so `rlx_autodiff` reaches the pixels.
//!
//! [`load`] / [`load_from`] detect the family from the tensor names:
//!
//! | Family | Tensors | Layers |
//! |---|---|---|
//! | GoogLeNet (torchvision) | `inception3a.branch1.conv.weight` | `conv1` … `inception5b` |
//! | DINOv2 (± registers) | `embeddings.patch_embeddings.projection.weight` + `layer_scale1` | `block0` … |
//! | DINOv3 ViT | `embeddings.patch_embeddings.weight` + `layer.0.attention.q_proj` | `block0` … |
//! | SigLIP / SigLIP 2 (fixed res) | `vision_model.embeddings.patch_embedding.weight` | `block0` … |
//! | CLIP vision | `vision_model.embeddings.class_embedding` | `block0` … |
//! | ViT / DINO v1 | `[vit.]embeddings.patch_embeddings.projection.weight` | `block0` … |

use crate::googlenet::GoogLeNet;
use crate::source::{self, Tensors};
use crate::vit::Vit;
use anyhow::{Context, Result, bail, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId};
use std::borrow::Cow;
use std::path::Path;
use std::rc::Rc;

/// Name of the image input: NCHW `[1, 3, h, w]`, values in `[0, 1]`.
pub const INPUT: &str = "image";

/// A built graph and the parameter blobs it refers to: borrowed from the
/// backbone where they are its weights, owned where they depend on the
/// shape (interpolated position embeddings, RoPE tables).
pub struct Built<'a> {
    pub graph: Graph,
    /// `(param name, values)` for every `Op::Param` in [`Self::graph`].
    pub params: Vec<(String, Cow<'a, [f32]>)>,
}

/// A network DeepDream can ascend through.
pub trait Backbone {
    /// `"googlenet"`, `"dinov2"`, `"dinov3"`, `"siglip"`, `"clip"`, `"vit"`.
    fn family(&self) -> &'static str;
    /// Every layer an objective can name, in forward order.
    fn layers(&self) -> Vec<String>;
    /// Channels of `layer` (the range of `layer:channel`).
    fn channels(&self, layer: &str) -> Result<usize>;
    /// A good first objective for this network.
    fn default_objective(&self) -> String;
    /// Image sides must be multiples of this (a ViT's patch; 1 for a CNN).
    /// [`crate::Dreamer`] pads to it.
    fn multiple(&self) -> usize {
        1
    }
    /// The graph for an `h × w` image (`h`, `w` multiples of
    /// [`Self::multiple`]), output 0 = the objective.
    fn build(&self, h: usize, w: usize, objectives: &[Objective]) -> Result<Built<'_>>;
}

/// What to maximize: the mean squared activation of a layer, or of one of its
/// channels, scaled by `weight`.
#[derive(Clone, Debug, PartialEq)]
pub struct Objective {
    pub layer: String,
    pub channel: Option<usize>,
    pub weight: f32,
}

impl Objective {
    pub fn layer(layer: &str) -> Self {
        Self {
            layer: layer.to_string(),
            channel: None,
            weight: 1.0,
        }
    }

    pub fn channel(layer: &str, channel: usize) -> Self {
        Self {
            channel: Some(channel),
            ..Self::layer(layer)
        }
    }

    /// Parse `layer`, `layer:channel`, optionally followed by `*weight`
    /// (`inception4c`, `inception4d:97`, `block9*0.5`). Layer names are
    /// checked by the backbone, when the graph is built.
    pub fn parse(spec: &str) -> Result<Self> {
        let (head, weight) = match spec.split_once('*') {
            Some((h, w)) => (
                h,
                w.trim()
                    .parse::<f32>()
                    .with_context(|| format!("bad weight in objective {spec:?}"))?,
            ),
            None => (spec, 1.0),
        };
        let (layer, channel) = match head.split_once(':') {
            Some((l, c)) => (
                l.trim(),
                Some(
                    c.trim()
                        .parse::<usize>()
                        .with_context(|| format!("bad channel in objective {spec:?}"))?,
                ),
            ),
            None => (head.trim(), None),
        };
        ensure!(!layer.is_empty(), "empty layer in objective {spec:?}");
        Ok(Self {
            layer: layer.to_string(),
            channel,
            weight,
        })
    }

    /// Parse a comma-separated list of [`Self::parse`] specs.
    pub fn parse_list(specs: &str) -> Result<Vec<Self>> {
        let out = specs
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(Self::parse)
            .collect::<Result<Vec<_>>>()?;
        ensure!(!out.is_empty(), "no objectives in {specs:?}");
        Ok(out)
    }
}

/// Index of the deepest layer `objectives` read, after checking every layer
/// and channel against `net`.
pub(crate) fn deepest_layer(net: &dyn Backbone, objectives: &[Objective]) -> Result<usize> {
    ensure!(!objectives.is_empty(), "no objectives");
    let layers = net.layers();
    let mut deepest = 0;
    for o in objectives {
        let i = layers.iter().position(|l| *l == o.layer).with_context(|| {
            format!(
                "{} has no layer {:?} — expected one of {}",
                net.family(),
                o.layer,
                layers.join(", ")
            )
        })?;
        if let Some(c) = o.channel {
            let n = net.channels(&o.layer)?;
            ensure!(c < n, "{} has {n} channels, asked for channel {c}", o.layer);
        }
        deepest = deepest.max(i);
    }
    Ok(deepest)
}

/// `Σ weight · mean(act²)`; `act(objective)` picks the tensor, `channel_axis`
/// is where `layer:channel` narrows.
pub(crate) fn objective_loss(
    g: &mut Graph,
    objectives: &[Objective],
    channel_axis: usize,
    mut act: impl FnMut(&mut Graph, &Objective) -> NodeId,
) -> NodeId {
    let mut loss: Option<NodeId> = None;
    for o in objectives {
        let mut a = act(g, o);
        if let Some(c) = o.channel {
            a = g.narrow_(a, channel_axis, c, 1);
        }
        let rank = g.shape(a).rank();
        let sq = g.mul(a, a);
        let mut term = g.mean(sq, (0..rank).collect(), false);
        if o.weight != 1.0 {
            let wt = g.constant(o.weight as f64, DType::F32);
            term = g.mul(term, wt);
        }
        loss = Some(match loss {
            Some(l) => g.add(l, term),
            None => term,
        });
    }
    loss.expect("objectives is non-empty")
}

/// Load any supported backbone from `path`: a weights file (`.safetensors`,
/// `.pth`, `.bin`) or a directory holding one (Hugging Face layout:
/// `model.safetensors` + `config.json` + `preprocessor_config.json`). The
/// two JSON files are read from beside the weights when present.
pub fn load(path: impl AsRef<Path>) -> Result<Rc<dyn Backbone>> {
    let path = path.as_ref();
    let (weights, dir) = if path.is_dir() {
        let w = ["model.safetensors", "pytorch_model.bin"]
            .iter()
            .map(|f| path.join(f))
            .find(|p| p.is_file())
            .with_context(|| {
                format!(
                    "{}: no model.safetensors or pytorch_model.bin",
                    path.display()
                )
            })?;
        (w, path.to_path_buf())
    } else {
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        (path.to_path_buf(), dir)
    };
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
    let mut tensors = source::open_file(&weights)?;
    load_from(
        tensors.as_mut(),
        read("config.json").as_deref(),
        read("preprocessor_config.json").as_deref(),
    )
    .with_context(|| weights.display().to_string())
}

/// [`load`] from an open tensor source and the optional HF JSON files.
pub fn load_from(
    tensors: &mut dyn Tensors,
    config: Option<&str>,
    preprocessor: Option<&str>,
) -> Result<Rc<dyn Backbone>> {
    if tensors.has("inception3a.branch1.conv.weight") {
        return Ok(Rc::new(GoogLeNet::from_source(tensors)?));
    }
    match Vit::detect(tensors) {
        Some(family) => Ok(Rc::new(Vit::load(tensors, family, config, preprocessor)?)),
        None => {
            let mut names = tensors.names();
            names.sort();
            names.truncate(8);
            bail!(
                "unrecognized checkpoint (first tensors: {}) — supported: torchvision GoogLeNet, \
                 DINOv2, DINOv3, SigLIP / SigLIP 2, CLIP vision, ViT / DINO v1 (Hugging Face names)",
                names.join(", ")
            )
        }
    }
}

/// [`load_from`] on a whole file held in memory (either format).
pub fn load_bytes(
    bytes: Vec<u8>,
    config: Option<&str>,
    preprocessor: Option<&str>,
) -> Result<Rc<dyn Backbone>> {
    if source::is_safetensors(&bytes) {
        let mut st = source::BytesSafetensors::new(&bytes)?;
        return load_from(&mut st, config, preprocessor);
    }
    let model = rlx_torch_ckpt::PtModel::from_bytes(bytes)
        .context("reading the bytes as a torch checkpoint")?;
    load_from(&mut source::TorchTensors(model), config, preprocessor)
}
