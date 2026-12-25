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

//! `config.json` → [`ClassifierConfig`]: architecture, labels, preprocessing.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::path::Path;

use crate::preprocess::Preprocess;

/// Whose tensor names the checkpoint uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    HuggingFace,
    Timm,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VitConfig {
    pub layout: Layout,
    /// Height and width of the input; the position table fixes it.
    pub image: [usize; 2],
    pub patch: [usize; 2],
    pub width: usize,
    pub depth: usize,
    pub heads: usize,
    pub mlp: usize,
    pub eps: f32,
    pub qkv_bias: bool,
    /// Width of the tanh pooler of a `ViTModel`.
    pub pooler: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResNetConfig {
    pub layout: Layout,
    /// Channels of the 7x7 stem.
    pub stem: usize,
    /// Output channels and block count of each stage.
    pub stages: Vec<(usize, usize)>,
    /// 1x1-3x3-1x1 blocks (inner width a quarter of the output) instead of 3x3-3x3.
    pub bottleneck: bool,
    /// Bottlenecks stride in the first 1x1 instead of the 3x3.
    pub stride_in_1x1: bool,
    pub first_stage_stride: usize,
}

/// Block type of an EfficientNetV2 stage, by timm's names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    /// `cn`: one 3x3 convolution with a skip.
    Conv,
    /// `er`: Fused-MBConv, 3x3 expansion then 1x1 projection.
    FusedMbConv,
    /// `ir`: MBConv, 1x1 expansion, 3x3 depthwise, squeeze-excite, 1x1 projection.
    MbConv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage {
    pub block: Block,
    pub repeats: usize,
    /// Of the first block.
    pub stride: usize,
    pub expand: usize,
    pub channels: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EfficientNetConfig {
    pub stem: usize,
    pub stages: Vec<Stage>,
    /// Channels of the last 1x1 convolution, the feature width.
    pub head: usize,
    pub bn_eps: f64,
    /// TensorFlow 'same' padding: the odd pixel goes to the bottom right.
    pub same_padding: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Arch {
    Vit(VitConfig),
    ResNet(ResNetConfig),
    EfficientNet(EfficientNetConfig),
}

/// How logits become scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scores {
    Softmax,
    /// Independent labels (`problem_type` `multi_label_classification`, or one label).
    Sigmoid,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClassifierConfig {
    pub arch: Arch,
    /// Height and width of the network's input.
    pub input: [usize; 2],
    /// 0: a feature extractor without a classifier.
    pub num_classes: usize,
    pub labels: Option<Vec<String>>,
    pub scores: Scores,
    pub preprocess: Preprocess,
}

fn usize_of(v: &Value, key: &str) -> Result<Option<usize>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => Ok(Some(
            x.as_u64()
                .with_context(|| format!("{key}: expected an integer, got {x}"))?
                as usize,
        )),
    }
}

fn str_of<'a>(v: &'a Value, key: &str) -> Result<Option<&'a str>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => {
            Ok(Some(x.as_str().with_context(|| {
                format!("{key}: expected a string, got {x}")
            })?))
        }
    }
}

fn bool_of(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(x) => x
            .as_bool()
            .with_context(|| format!("{key}: expected true or false, got {x}")),
    }
}

fn list_of(v: &Value, key: &str) -> Result<Option<Vec<usize>>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_array()
            .and_then(|a| a.iter().map(|n| Some(n.as_u64()? as usize)).collect())
            .map(Some)
            .with_context(|| format!("{key}: expected a list of integers, got {x}")),
    }
}

/// An integer or a [height, width] pair.
fn pair_of(v: &Value, key: &str, default: usize) -> Result<[usize; 2]> {
    if v.get(key).is_some_and(Value::is_array) {
        let l = list_of(v, key)?.unwrap_or_default();
        return l
            .try_into()
            .map_err(|l| anyhow::anyhow!("{key}: expected [height, width], got {l:?}"));
    }
    let n = usize_of(v, key)?.unwrap_or(default);
    Ok([n, n])
}

fn read_json(path: &Path) -> Result<Value> {
    let text = rlx_core::weight_map::read_file_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

impl ClassifierConfig {
    /// Read `config.json` and, for Hugging Face models, `preprocessor_config.json`.
    /// `test_size` picks timm's `test_input_size` / `test_crop_pct`.
    pub fn from_dir(dir: &Path, test_size: bool) -> Result<Self> {
        let config = read_json(&dir.join("config.json"))?;
        let pre = dir.join("preprocessor_config.json");
        let pre = if pre.exists() {
            Some(read_json(&pre)?)
        } else {
            None
        };
        Self::from_json(&config, pre.as_ref(), test_size)
    }

    pub fn from_json(
        config: &Value,
        preprocessor: Option<&Value>,
        test_size: bool,
    ) -> Result<Self> {
        let c = match (
            str_of(config, "architecture")?,
            str_of(config, "model_type")?,
        ) {
            (Some(name), _) => Self::timm(name, config, test_size)?,
            (None, Some(model_type)) => {
                ensure!(!test_size, "only timm configs have a test size");
                let pre = preprocessor
                    .context("a Hugging Face model needs its preprocessor_config.json")?;
                Self::hugging_face(model_type, config, pre)?
            }
            _ => bail!("config.json has neither model_type nor timm's architecture"),
        };
        c.validate()?;
        Ok(c)
    }

    fn hugging_face(model_type: &str, c: &Value, pre: &Value) -> Result<Self> {
        let class = match c.get("architectures").and_then(Value::as_array) {
            Some(a) if a.len() == 1 => a[0].as_str().unwrap_or_default().to_string(),
            other => bail!("architectures: expected one class name, got {other:?}"),
        };
        let head = match (model_type, class.as_str()) {
            ("vit", "ViTForImageClassification") | ("resnet", "ResNetForImageClassification") => {
                true
            }
            ("vit", "ViTModel") | ("resnet", "ResNetModel") => false,
            _ => bail!("model_type {model_type:?} with class {class:?} is not supported"),
        };
        ensure!(
            usize_of(c, "num_channels")?.unwrap_or(3) == 3,
            "only RGB models are supported"
        );
        let act = |default: &str, want: &str| -> Result<()> {
            let a = str_of(c, "hidden_act")?.unwrap_or(default);
            ensure!(
                a == want,
                "hidden_act {a:?} is not supported, only {want:?}"
            );
            Ok(())
        };
        let preprocess = Preprocess::hugging_face(model_type, pre)?;
        let (arch, input) = if model_type == "vit" {
            act("gelu", "gelu")?;
            let width = usize_of(c, "hidden_size")?.unwrap_or(768);
            let pooler_act = str_of(c, "pooler_act")?.unwrap_or("tanh");
            ensure!(pooler_act == "tanh", "pooler_act {pooler_act:?}");
            let eps = c.get("layer_norm_eps").map_or(Some(1e-12), Value::as_f64);
            let image = pair_of(c, "image_size", 224)?;
            let v = VitConfig {
                layout: Layout::HuggingFace,
                image,
                patch: pair_of(c, "patch_size", 16)?,
                width,
                depth: usize_of(c, "num_hidden_layers")?.unwrap_or(12),
                heads: usize_of(c, "num_attention_heads")?.unwrap_or(12),
                mlp: usize_of(c, "intermediate_size")?.unwrap_or(3072),
                eps: eps.context("layer_norm_eps is not a number")? as f32,
                qkv_bias: bool_of(c, "qkv_bias", true)?,
                pooler: if head {
                    None
                } else {
                    Some(usize_of(c, "pooler_output_size")?.unwrap_or(width))
                },
            };
            (Arch::Vit(v), image)
        } else {
            act("relu", "relu")?;
            let channels =
                list_of(c, "hidden_sizes")?.unwrap_or_else(|| vec![256, 512, 1024, 2048]);
            let depths = list_of(c, "depths")?.unwrap_or_else(|| vec![3, 4, 6, 3]);
            ensure!(
                channels.len() == depths.len(),
                "hidden_sizes {channels:?} and depths {depths:?} differ in length"
            );
            let bottleneck = match str_of(c, "layer_type")?.unwrap_or("bottleneck") {
                "bottleneck" => true,
                "basic" => false,
                other => bail!("layer_type {other:?} is not supported"),
            };
            let r = ResNetConfig {
                layout: Layout::HuggingFace,
                stem: usize_of(c, "embedding_size")?.unwrap_or(64),
                stages: channels.into_iter().zip(depths).collect(),
                bottleneck,
                stride_in_1x1: bool_of(c, "downsample_in_bottleneck", false)?,
                first_stage_stride: 1 + usize::from(bool_of(
                    c,
                    "downsample_in_first_stage",
                    false,
                )?),
            };
            (Arch::ResNet(r), preprocess.output_size()?)
        };
        let labels = id2label(c)?;
        let num_classes = match (head, &labels) {
            (false, _) => 0,
            (true, Some(l)) => l.len(),
            // PreTrainedConfig's default
            (true, None) => usize_of(c, "num_labels")?.unwrap_or(2),
        };
        let scores = match str_of(c, "problem_type")? {
            Some("multi_label_classification") => Scores::Sigmoid,
            None | Some("single_label_classification") if num_classes == 1 => Scores::Sigmoid,
            None | Some("single_label_classification") => Scores::Softmax,
            Some(other) => bail!("problem_type {other:?} is not supported"),
        };
        Ok(Self {
            arch,
            input,
            num_classes,
            labels: labels.filter(|_| head),
            scores,
            preprocess,
        })
    }

    fn timm(name: &str, c: &Value, test_size: bool) -> Result<Self> {
        ensure!(
            c.get("model_args")
                .is_none_or(|a| a.is_null() || a.as_object().is_some_and(|o| o.is_empty())),
            "model_args {} change the architecture and are not supported",
            c["model_args"]
        );
        let p = c.get("pretrained_cfg").context("no pretrained_cfg")?;
        let preprocess = Preprocess::timm(p, test_size)?;
        let input = preprocess.output_size()?;
        let arch = if let Some(v) = timm_vit(name) {
            Arch::Vit(v)
        } else if let Some(r) = timm_resnet(name) {
            Arch::ResNet(r)
        } else if let Some(e) = timm_efficientnetv2(name) {
            Arch::EfficientNet(e)
        } else {
            bail!("timm architecture {name:?} is not supported");
        };
        let pool = match arch {
            Arch::Vit(_) => "token",
            _ => "avg",
        };
        let got = str_of(c, "global_pool")?.unwrap_or(pool);
        ensure!(got == pool, "global_pool {got:?} of {name}, only {pool:?}");
        let num_classes = match usize_of(c, "num_classes")? {
            Some(n) => n,
            None => usize_of(p, "num_classes")?.context("no num_classes")?,
        };
        let labels = timm_labels(c, p)?;
        if let Some(l) = &labels {
            ensure!(
                l.len() == num_classes,
                "{} label names for {num_classes} classes",
                l.len()
            );
        }
        Ok(Self {
            arch,
            input,
            num_classes,
            labels,
            scores: Scores::Softmax,
            preprocess,
        })
    }

    pub fn validate(&self) -> Result<()> {
        let out = self.preprocess.output_size()?;
        ensure!(
            out == self.input,
            "preprocessing makes {out:?} images, the network takes {:?}",
            self.input
        );
        match &self.arch {
            Arch::Vit(v) => {
                ensure!(
                    self.input == v.image,
                    "a ViT for {:?} images cannot run on {:?}: its position table is fixed",
                    v.image,
                    self.input
                );
                ensure!(
                    v.heads > 0 && v.width.is_multiple_of(v.heads),
                    "width {} is not divisible by {} heads",
                    v.width,
                    v.heads
                );
                ensure!(
                    (0..2).all(|i| v.patch[i] > 0 && v.image[i] >= v.patch[i]),
                    "image {:?} / patch {:?}",
                    v.image,
                    v.patch
                );
            }
            Arch::ResNet(r) => ensure!(
                r.stages.iter().all(|s| s.1 > 0 && s.0 >= 4) && !r.stages.is_empty(),
                "stages (channels, blocks) {:?}",
                r.stages
            ),
            Arch::EfficientNet(_) => {}
        }
        ensure!(self.input.iter().all(|&n| n > 0), "input {:?}", self.input);
        Ok(())
    }

    /// Width of the penultimate features.
    pub fn feature_dim(&self) -> usize {
        match &self.arch {
            Arch::Vit(v) => v.width,
            Arch::ResNet(r) => r.stages.last().map_or(0, |s| s.0),
            Arch::EfficientNet(e) => e.head,
        }
    }

    pub fn label(&self, class: usize) -> String {
        match self.labels.as_ref().and_then(|l| l.get(class)) {
            Some(l) => l.clone(),
            None => format!("class {class}"),
        }
    }
}

fn id2label(c: &Value) -> Result<Option<Vec<String>>> {
    let Some(m) = c.get("id2label").filter(|m| !m.is_null()) else {
        return Ok(None);
    };
    let m = m.as_object().context("id2label is not a map")?;
    let mut out = vec![None; m.len()];
    for (k, v) in m {
        let slot = k.parse::<usize>().ok().and_then(|i| out.get_mut(i));
        *slot.with_context(|| format!("id2label: key {k:?} of {} labels", m.len()))? =
            Some(v.as_str().context("id2label: not a string")?.to_string());
    }
    let out: Option<Vec<String>> = out.into_iter().collect();
    Ok(Some(out.context("id2label: missing ids")?))
}

/// `label_names` (a list), replaced by `label_descriptions` (a list, or a map from
/// name) where given.
fn timm_labels(c: &Value, p: &Value) -> Result<Option<Vec<String>>> {
    let get = |k: &str| {
        [c, p]
            .iter()
            .find_map(|v| v.get(k).filter(|x| !x.is_null()))
    };
    let Some(names) = get("label_names") else {
        return Ok(None);
    };
    let strings = |v: &Value, what: &str| -> Result<Vec<String>> {
        v.as_array()
            .and_then(|a| a.iter().map(|s| Some(s.as_str()?.to_string())).collect())
            .with_context(|| format!("{what} is not a list of strings"))
    };
    let names = strings(names, "label_names")?;
    match get("label_descriptions") {
        None => Ok(Some(names)),
        Some(Value::Object(m)) => Ok(Some(
            names
                .into_iter()
                .map(|n| m.get(&n).and_then(Value::as_str).map_or(n, str::to_string))
                .collect(),
        )),
        Some(d) => {
            let d = strings(d, "label_descriptions")?;
            ensure!(
                d.len() == names.len(),
                "label_descriptions and label_names differ in length"
            );
            Ok(Some(d))
        }
    }
}

/// `vit_{tiny,small,base,large}_patch<p>_<size>`.
pub fn timm_vit(name: &str) -> Option<VitConfig> {
    let (size, rest) = name.strip_prefix("vit_")?.split_once("_patch")?;
    let (patch, image) = rest.split_once('_')?;
    let (patch, image) = (patch.parse().ok()?, image.parse().ok()?);
    let (width, depth, heads) = match size {
        "tiny" => (192, 12, 3),
        "small" => (384, 12, 6),
        "base" => (768, 12, 12),
        "large" => (1024, 24, 16),
        _ => return None,
    };
    Some(VitConfig {
        layout: Layout::Timm,
        image: [image, image],
        patch: [patch, patch],
        width,
        depth,
        heads,
        mlp: 4 * width,
        eps: 1e-6,
        qkv_bias: true,
        pooler: None,
    })
}

/// Plain ResNets: 7x7 stem, stride in the 3x3, strided 1x1 shortcuts.
pub fn timm_resnet(name: &str) -> Option<ResNetConfig> {
    let (bottleneck, depths) = match name {
        "resnet18" => (false, [2, 2, 2, 2]),
        "resnet34" => (false, [3, 4, 6, 3]),
        "resnet26" => (true, [2, 2, 2, 2]),
        "resnet50" => (true, [3, 4, 6, 3]),
        "resnet101" => (true, [3, 4, 23, 3]),
        "resnet152" => (true, [3, 8, 36, 3]),
        _ => return None,
    };
    let x = if bottleneck { 4 } else { 1 };
    Some(ResNetConfig {
        layout: Layout::Timm,
        stem: 64,
        stages: [64, 128, 256, 512]
            .iter()
            .map(|c| c * x)
            .zip(depths)
            .collect(),
        bottleneck,
        stride_in_1x1: false,
        first_stage_stride: 1,
    })
}

/// `efficientnetv2_{s,m,l,xl}`, their `tf_` forms, and `efficientnetv2_rw_s`.
pub fn timm_efficientnetv2(name: &str) -> Option<EfficientNetConfig> {
    use Block::{Conv, FusedMbConv as Fused, MbConv as Mb};
    let (tf, size) = match name.strip_prefix("tf_efficientnetv2_") {
        Some(s) => (true, s),
        None => (false, name.strip_prefix("efficientnetv2_")?),
    };
    // block, repeats, stride, expansion, channels
    let (stem, table): (_, &[(Block, usize, usize, usize, usize)]) = match (size, tf) {
        ("s", _) => (
            24,
            &[
                (Conv, 2, 1, 1, 24),
                (Fused, 4, 2, 4, 48),
                (Fused, 4, 2, 4, 64),
                (Mb, 6, 2, 4, 128),
                (Mb, 9, 1, 6, 160),
                (Mb, 15, 2, 6, 256),
            ],
        ),
        ("rw_s", false) => (
            24,
            &[
                (Fused, 2, 1, 1, 24),
                (Fused, 4, 2, 4, 48),
                (Fused, 4, 2, 4, 64),
                (Mb, 6, 2, 4, 128),
                (Mb, 9, 1, 6, 160),
                (Mb, 15, 2, 6, 272),
            ],
        ),
        ("m", _) => (
            24,
            &[
                (Conv, 3, 1, 1, 24),
                (Fused, 5, 2, 4, 48),
                (Fused, 5, 2, 4, 80),
                (Mb, 7, 2, 4, 160),
                (Mb, 14, 1, 6, 176),
                (Mb, 18, 2, 6, 304),
                (Mb, 5, 1, 6, 512),
            ],
        ),
        ("l", _) => (
            32,
            &[
                (Conv, 4, 1, 1, 32),
                (Fused, 7, 2, 4, 64),
                (Fused, 7, 2, 4, 96),
                (Mb, 10, 2, 4, 192),
                (Mb, 19, 1, 6, 224),
                (Mb, 25, 2, 6, 384),
                (Mb, 7, 1, 6, 640),
            ],
        ),
        ("xl", _) => (
            32,
            &[
                (Conv, 4, 1, 1, 32),
                (Fused, 8, 2, 4, 64),
                (Fused, 8, 2, 4, 96),
                (Mb, 16, 2, 4, 192),
                (Mb, 24, 1, 6, 256),
                (Mb, 32, 2, 6, 512),
                (Mb, 8, 1, 6, 640),
            ],
        ),
        _ => return None,
    };
    Some(EfficientNetConfig {
        stem,
        stages: table
            .iter()
            .map(|&(block, repeats, stride, expand, channels)| Stage {
                block,
                repeats,
                stride,
                expand,
                channels,
            })
            .collect(),
        head: if size == "rw_s" { 1792 } else { 1280 },
        bn_eps: if tf { 1e-3 } else { 1e-5 },
        same_padding: tf,
    })
}
