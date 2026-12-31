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

//! What `config.json` says about the network. An option the graph does not have is an
//! error.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};

/// The last activation of the depth head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthKind {
    /// ReLU: larger is nearer, on a scale that changes from image to image.
    Relative,
    /// Sigmoid times `max_depth`: metres, larger is farther.
    Metric,
}

/// How a pyramid level is resized from the patch grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reassemble {
    /// Transposed convolution, kernel = stride = this.
    Up(usize),
    Same,
    /// 3x3 convolution with this stride.
    Down(usize),
}

impl Reassemble {
    /// Side of the level for a side of the patch grid.
    pub fn side(self, n: usize) -> usize {
        match self {
            Self::Up(f) => n * f,
            Self::Same => n,
            Self::Down(s) => (n - 1) / s + 1,
        }
    }
}

/// The DINOv2 encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Backbone {
    pub width: usize,
    pub depth: usize,
    pub heads: usize,
    /// Hidden width of the MLP, or of each SwiGLU half.
    pub mlp: usize,
    pub swiglu: bool,
    pub qkv_bias: bool,
    pub eps: f32,
    pub patch: usize,
    /// Patches per side of the stored position table.
    pub grid: usize,
    /// Hidden states the neck reads, ascending; 0 is the embedding output.
    pub taps: Vec<usize>,
    /// Apply the final layer norm to every tap.
    pub tap_norm: bool,
}

/// A `DepthAnythingForDepthEstimation` checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthAnythingConfig {
    pub backbone: Backbone,
    /// Channels and resize of each pyramid level, one per tap.
    pub neck: Vec<(usize, Reassemble)>,
    pub fusion: usize,
    /// Fusion block (0 is the coarsest) the head reads.
    pub head_in: usize,
    pub head: usize,
    pub kind: DepthKind,
    /// Multiplies the head's output, for relative models too.
    pub max_depth: f32,
}

/// Typed reads that name the key in their errors. Absent and null are the default.
struct Fields<'a>(&'a Map<String, Value>);

impl<'a> Fields<'a> {
    fn of(v: &'a Value) -> Result<Self> {
        Ok(Self(v.as_object().context("expected a JSON object")?))
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    fn read<T>(
        &self,
        key: &str,
        default: T,
        what: &str,
        f: impl Fn(&'a Value) -> Option<T>,
    ) -> Result<T> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => f(v).with_context(|| format!("{key}: expected {what}, got {v}")),
        }
    }

    fn count(&self, key: &str, default: usize) -> Result<usize> {
        self.read(key, default, "a positive integer", positive)
    }

    fn flag(&self, key: &str, default: bool) -> Result<bool> {
        self.read(key, default, "true or false", Value::as_bool)
    }

    fn num(&self, key: &str, default: f64) -> Result<f64> {
        self.read(key, default, "a number", Value::as_f64)
    }

    fn text(&self, key: &str, default: &'a str) -> Result<&'a str> {
        self.read(key, default, "a string", Value::as_str)
    }

    /// An integer, or two equal ones.
    fn square(&self, key: &str, default: usize) -> Result<usize> {
        self.read(key, default, "one length or two equal ones", |v| {
            match v.as_array() {
                None => positive(v),
                Some(a) => match &a[..] {
                    [h, w] if h == w => positive(h),
                    _ => None,
                },
            }
        })
    }
}

fn positive(v: &Value) -> Option<usize> {
    v.as_u64().filter(|&n| n > 0).map(|n| n as usize)
}

fn list<T>(v: &Value, f: impl Fn(&Value) -> Option<T>) -> Option<Vec<T>> {
    v.as_array()?.iter().map(f).collect()
}

fn backbone(v: &Value) -> Result<Backbone> {
    let f = Fields::of(v)?;
    let kind = f.text("model_type", "dinov2")?;
    ensure!(
        kind == "dinov2",
        "backbone model_type {kind:?} is not supported, only \"dinov2\""
    );
    let act = f.text("hidden_act", "gelu")?;
    ensure!(act == "gelu", "hidden_act {act:?} is not supported");
    let channels = f.count("num_channels", 3)?;
    ensure!(channels == 3, "num_channels {channels} is not supported");
    ensure!(
        !f.flag("reshape_hidden_states", true)?,
        "backbone_config.reshape_hidden_states must be false: the neck reads tokens"
    );
    let (width, heads) = (
        f.count("hidden_size", 768)?,
        f.count("num_attention_heads", 12)?,
    );
    ensure!(
        width.is_multiple_of(heads),
        "hidden_size {width} is not a multiple of num_attention_heads {heads}"
    );
    let depth = f.count("num_hidden_layers", 12)?;
    let (image, patch) = (f.square("image_size", 224)?, f.square("patch_size", 14)?);
    ensure!(
        image >= patch,
        "image_size {image} is below patch_size {patch}"
    );
    let ratio = f.num("mlp_ratio", 4.0)?;
    let swiglu = f.flag("use_swiglu_ffn", false)?;
    let mut mlp = (width as f64 * ratio) as usize;
    if swiglu {
        mlp = ((mlp as f64 * 2.0 / 3.0) as usize).div_ceil(8) * 8;
    }
    ensure!(mlp > 0, "mlp_ratio {ratio} is not supported");
    Ok(Backbone {
        width,
        depth,
        heads,
        mlp,
        swiglu,
        qkv_bias: f.flag("qkv_bias", true)?,
        eps: f.num("layer_norm_eps", 1e-6)? as f32,
        patch,
        grid: image / patch,
        taps: taps(&f, depth)?,
        tap_norm: f.flag("apply_layernorm", true)?,
    })
}

/// `out_features` and `out_indices`, which must agree when both are given.
fn taps(f: &Fields<'_>, depth: usize) -> Result<Vec<usize>> {
    let names = f.read("out_features", None, "a list of stage names", |v| {
        list(v, |s| match s.as_str()? {
            "stem" => Some(0),
            s => s.strip_prefix("stage")?.parse().ok().filter(|&n| n > 0),
        })
        .map(Some)
    })?;
    let indices = f.read("out_indices", None, "a list of integers", |v| {
        list(v, |i| {
            let i = i.as_i64()?;
            // negative ones count from the last hidden state
            usize::try_from(if i < 0 { i + depth as i64 + 1 } else { i }).ok()
        })
        .map(Some)
    })?;
    let taps = match (names, indices) {
        (Some(a), Some(b)) => {
            ensure!(a == b, "out_features {a:?} and out_indices {b:?} disagree");
            a
        }
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => vec![depth],
    };
    ensure!(
        taps.is_sorted_by(|a, b| a < b) && taps.last().is_some_and(|&t| t <= depth),
        "backbone outputs {taps:?} are not ascending within {depth} layers"
    );
    Ok(taps)
}

impl DepthAnythingConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(Into::into)
            .and_then(|v| Self::from_json(&v))
            .with_context(|| format!("in {}", path.display()))
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let f = Fields::of(v)?;
        let kind = f.text("model_type", "")?;
        ensure!(
            kind == "depth_anything",
            "model_type {kind:?} is not \"depth_anything\""
        );
        for key in ["backbone", "backbone_kwargs"] {
            if let Some(b) = f.get(key).filter(|b| **b != json!({})) {
                bail!("{key} {b} is not supported, only backbone_config");
            }
        }
        for key in ["use_timm_backbone", "use_pretrained_backbone"] {
            ensure!(!f.flag(key, false)?, "{key} is not supported");
        }
        // transformers' own default, used when the file has no backbone_config
        let small = json!({
            "image_size": 518, "hidden_size": 384, "num_attention_heads": 6,
            "out_indices": [9, 10, 11, 12], "reshape_hidden_states": false,
        });
        let backbone =
            backbone(f.get("backbone_config").unwrap_or(&small)).context("backbone_config")?;
        let patch = f.square("patch_size", 14)?;
        ensure!(
            patch == backbone.patch,
            "patch_size {patch} differs from the backbone's {}",
            backbone.patch
        );
        let width = f.count("reassemble_hidden_size", 384)?;
        ensure!(
            width == backbone.width,
            "reassemble_hidden_size {width} differs from the backbone's {}",
            backbone.width
        );
        let channels = f.read(
            "neck_hidden_sizes",
            vec![48, 96, 192, 384],
            "a list of positive integers",
            |v| list(v, positive),
        )?;
        let factors = f.read(
            "reassemble_factors",
            vec![
                Reassemble::Up(4),
                Reassemble::Up(2),
                Reassemble::Same,
                Reassemble::Down(2),
            ],
            "a list of whole numbers and fractions of 1",
            |v| list(v, reassemble),
        )?;
        let n = backbone.taps.len();
        ensure!(
            channels.len() == n && factors.len() == n,
            "{n} backbone outputs, {} neck_hidden_sizes and {} reassemble_factors",
            channels.len(),
            factors.len()
        );
        let head_in = f.read("head_in_index", n - 1, "a fusion block", |v| {
            let i = v.as_i64()?;
            let i = usize::try_from(if i < 0 { i + n as i64 } else { i }).ok()?;
            (i < n).then_some(i)
        })?;
        let fusion = f.count("fusion_hidden_size", 64)?;
        ensure!(fusion >= 2, "fusion_hidden_size {fusion} is too small");
        let kind = match f.text("depth_estimation_type", "relative")? {
            "relative" => DepthKind::Relative,
            "metric" => DepthKind::Metric,
            other => bail!("depth_estimation_type {other:?} is not supported"),
        };
        let max_depth = f.num("max_depth", 1.0)? as f32;
        ensure!(
            max_depth.is_finite() && max_depth > 0.0,
            "max_depth {max_depth} is not a positive number"
        );
        Ok(Self {
            backbone,
            neck: channels.into_iter().zip(factors).collect(),
            fusion,
            head_in,
            head: f.count("head_hidden_size", 32)?,
            kind,
            max_depth,
        })
    }
}

fn reassemble(v: &Value) -> Option<Reassemble> {
    let f = v.as_f64()?;
    if f == 1.0 {
        Some(Reassemble::Same)
    } else if f > 1.0 {
        (f.fract() == 0.0).then_some(Reassemble::Up(f as usize))
    } else {
        // the reference truncates 1 / factor
        (f > 0.0).then(|| Reassemble::Down((1.0 / f) as usize))
    }
}
