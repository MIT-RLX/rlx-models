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

//! Model configuration, from the `config.json` of the published repositories or from GGUF
//! metadata. Options the graphs do not implement are errors.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::{Map, Value};

/// How a decoder layer attends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attention {
    /// Sees only the last `window` positions.
    pub sliding: bool,
    /// Uses rotary positions; without them the layer sees no positions at all.
    pub rotary: bool,
}

/// The language model.
#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: Vec<Attention>,
    pub window: usize,
    pub theta: f64,
    pub eps: f32,
    /// Epsilon of the norms after attention and after the feed-forward network.
    pub post_eps: f32,
    /// Factor of the normed queries.
    pub query_scale: f32,
    pub logit_scale: f32,
    /// Logits are `cap · tanh(x / cap)`.
    pub logit_cap: f32,
    pub max_positions: usize,
}

/// The perception encoder and its projector.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    /// Per layer, whether it attends to the whole picture instead of one window.
    pub full: Vec<bool>,
    pub patch: usize,
    /// Side of the learned position grid, and of a window, in patches.
    pub grid: usize,
    pub eps: f32,
    pub theta: f64,
    /// Whether patch (row, column) reads the position grid at (row, column), as in 1.5. In 1.0
    /// the k-th patch of an H x W picture reads the k-th place of a W x H one.
    pub row_column: bool,
    /// Side of the blocks of patches averaged in videos: 2 in 1.5, 1 in 1.0.
    pub video_pool: usize,
    pub projector: usize,
    /// Width of the language model.
    pub out: usize,
    /// Epsilon of the norm of the projected patches.
    pub out_eps: f32,
}

/// Frames in one patch.
pub const FRAMES: usize = 2;
/// Side of the blocks of patches that make one token.
pub const MERGE: usize = 2;

impl VisionConfig {
    /// Values in one patch: two frames of RGB.
    pub fn patch_len(&self) -> usize {
        FRAMES * 3 * self.patch * self.patch
    }
}

/// Fields of a JSON object, with its place in the file for messages.
struct Fields<'a> {
    place: &'static str,
    map: &'a Map<String, Value>,
}

impl<'a> Fields<'a> {
    fn new(json: &'a Value, place: &'static str) -> Result<Self> {
        let map = json.as_object();
        let map = map.with_context(|| format!("config: {place} is not an object"))?;
        Ok(Self { place, map })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key).filter(|v| !v.is_null())
    }

    fn need(&self, key: &str) -> Result<&'a Value> {
        self.get(key)
            .with_context(|| format!("config: {} has no {key}", self.place))
    }

    fn size(&self, key: &str) -> Result<usize> {
        let n = self
            .need(key)?
            .as_u64()
            .filter(|n| (1..1 << 31).contains(n));
        let n = n.with_context(|| format!("config: {}.{key} is not a size", self.place))?;
        Ok(n as usize)
    }

    fn number(&self, key: &str) -> Result<f64> {
        let n = self.need(key)?.as_f64().filter(|n| n.is_finite());
        n.with_context(|| format!("config: {}.{key} is not a number", self.place))
    }

    fn expect(&self, key: &str, wanted: &Value) -> Result<()> {
        let same = |v: &Value| v == wanted || (v.is_number() && v.as_f64() == wanted.as_f64());
        match self.get(key) {
            Some(v) if !same(v) => bail!(
                "config: {}.{key} = {v} is not supported, only {wanted}",
                self.place
            ),
            _ => Ok(()),
        }
    }

    /// The rotary base; only the plain rotary embedding is implemented.
    fn theta(&self, kinds: &[&str]) -> Result<f64> {
        let rope = Fields::new(self.need("rope_parameters")?, "rope_parameters")?;
        if let Some(kind) = rope.get("rope_type") {
            ensure!(
                kind.as_str().is_some_and(|k| kinds.contains(&k)),
                "config: rope_type {kind} is not supported"
            );
        }
        for key in rope.map.keys() {
            ensure!(
                ["rope_type", "rope_theta"].contains(&key.as_str()),
                "config: rope_parameters.{key} is not supported"
            );
        }
        positive(rope.number("rope_theta")?, "rope_theta")
    }

    fn names(&self, key: &str, len: usize, yes: &str, no: &str) -> Result<Option<Vec<bool>>> {
        let Some(list) = self.get(key) else {
            return Ok(None);
        };
        let list = list.as_array().filter(|l| l.len() == len);
        let list =
            list.with_context(|| format!("config: {}.{key} is not a list of {len}", self.place))?;
        let one = |v: &Value| match v.as_str() {
            Some(s) if s == yes => Ok(true),
            Some(s) if s == no => Ok(false),
            _ => bail!(
                "config: {}.{key} has {v}, expected {yes} or {no}",
                self.place
            ),
        };
        Ok(Some(list.iter().map(one).collect::<Result<_>>()?))
    }
}

fn positive(x: f64, what: &str) -> Result<f64> {
    ensure!(x.is_finite() && x > 0.0, "config: {what} is {x}");
    Ok(x)
}

/// The two parts of a `config.json`.
pub fn from_json(json: &Value) -> Result<(TextConfig, VisionConfig)> {
    let top = Fields::new(json, "the file")?;
    let kind = top.need("model_type")?;
    ensure!(
        kind == "muse_glimmer",
        "config: model_type is {kind}, expected \"muse_glimmer\""
    );
    let text = text_from_json(top.need("text_config")?)?;
    let v = Fields::new(top.need("vision_config")?, "vision_config")?;
    v.expect("patch_temporal", &FRAMES.into())?;
    v.expect("merge_size", &MERGE.into())?;
    v.expect("hidden_act", &"gelu".into())?;
    top.expect("projector_hidden_act", &"gelu".into())?;
    let layers = v.size("num_hidden_layers")?;
    let full = v.names("layer_types", layers, "full_attention", "window_attention")?;
    let ratio = match v.get("video_compression_ratio") {
        Some(_) => v.size("video_compression_ratio")?,
        None => 1,
    };
    let pool = ratio.isqrt();
    ensure!(
        pool * pool == ratio,
        "config: video_compression_ratio {ratio} is not a square"
    );
    let row_column = match v.get("use_ij_pos_encoding") {
        None => false,
        Some(b) => b
            .as_bool()
            .context("config: use_ij_pos_encoding is not a bool")?,
    };
    let grid = v.size("pos_emb_height")?;
    v.expect("pos_emb_width", &grid.into())?;
    let vision = VisionConfig {
        hidden: v.size("hidden_size")?,
        ffn: v.size("intermediate_size")?,
        heads: v.size("num_attention_heads")?,
        full: full.unwrap_or_else(|| default_full(layers)),
        patch: v.size("patch_size")?,
        grid,
        eps: positive(v.number("layer_norm_eps")?, "layer_norm_eps")? as f32,
        theta: v.theta(&["default", "axial"])?,
        row_column,
        video_pool: pool,
        projector: top.size("projector_hidden_size")?,
        out: text.hidden,
        out_eps: text.eps,
    };
    let merged = vision.hidden * MERGE * MERGE;
    top.expect("out_hidden_size", &merged.into())?;
    vision.check()?;
    Ok((text, vision))
}

fn default_full(layers: usize) -> Vec<bool> {
    (1..=layers).map(|i| i % 4 == 0 || i == layers).collect()
}

fn text_from_json(json: &Value) -> Result<TextConfig> {
    let t = Fields::new(json, "text_config")?;
    t.expect("hidden_activation", &"silu".into())?;
    t.expect("attention_bias", &false.into())?;
    t.expect("tie_word_embeddings", &false.into())?;
    let count = t.size("num_hidden_layers")?;
    let theta = t.theta(&["default"])?;
    // Without lists, every fourth layer counted from the last is global and has no positions.
    let sliding = t
        .names("layer_types", count, "sliding_attention", "full_attention")?
        .unwrap_or_else(|| (0..count).map(|i| (count - 1 - i) % 4 != 0).collect());
    let rotary = match t.get("layer_rope_theta") {
        None => (0..count).map(|i| (count - 1 - i) % 4 != 0).collect(),
        Some(list) => {
            let list = list.as_array().filter(|l| l.len() == count);
            let list = list.context("config: layer_rope_theta is not one value for each layer")?;
            let one = |v: &Value| match v.as_f64() {
                Some(0.0) => Ok(false),
                Some(x) if x == theta => Ok(true),
                _ => bail!("config: layer_rope_theta has {v}, expected 0 or {theta}"),
            };
            list.iter().map(one).collect::<Result<Vec<bool>>>()?
        }
    };
    let layers = sliding.into_iter().zip(rotary);
    let config = TextConfig {
        vocab: t.size("vocab_size")?,
        hidden: t.size("hidden_size")?,
        ffn: t.size("intermediate_size")?,
        heads: t.size("num_attention_heads")?,
        kv_heads: t.size("num_key_value_heads")?,
        head_dim: t.size("head_dim")?,
        layers: layers
            .map(|(sliding, rotary)| Attention { sliding, rotary })
            .collect(),
        window: t.size("sliding_window")?,
        theta,
        eps: positive(t.number("rms_norm_eps")?, "rms_norm_eps")? as f32,
        post_eps: positive(t.number("post_norm_eps")?, "post_norm_eps")? as f32,
        query_scale: positive(t.number("qk_scale_factor")?, "qk_scale_factor")? as f32,
        logit_scale: positive(t.number("output_multiplier")?, "output_multiplier")? as f32,
        logit_cap: positive(
            t.number("final_logit_softcapping")?,
            "final_logit_softcapping",
        )? as f32,
        max_positions: t.size("max_position_embeddings")?,
    };
    config.check()?;
    Ok(config)
}

/// GGUF metadata under one prefix.
struct Meta<'a> {
    file: &'a GgufFile,
    prefix: &'static str,
}

impl<'a> Meta<'a> {
    fn get(&self, key: &str) -> Option<&'a MetaValue> {
        self.file.metadata.get(&format!("{}.{key}", self.prefix))
    }

    fn size(&self, key: &str) -> Result<usize> {
        let n = self.get(key).and_then(MetaValue::as_u32).filter(|&n| n > 0);
        let n = n.with_context(|| format!("GGUF: no size {}.{key}", self.prefix))?;
        Ok(n as usize)
    }

    fn number(&self, key: &str) -> Result<f64> {
        let x = match self.get(key) {
            Some(MetaValue::F32(x)) => f64::from(*x),
            Some(MetaValue::F64(x)) => *x,
            _ => bail!("GGUF: no number {}.{key}", self.prefix),
        };
        positive(x, key)
    }
}

pub(crate) fn architecture(file: &GgufFile) -> &str {
    let name = file.metadata.get("general.architecture");
    name.and_then(MetaValue::as_str).unwrap_or("")
}

impl TextConfig {
    /// From the language model's GGUF file.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let arch = architecture(file);
        ensure!(
            arch == "muse-glimmer",
            "GGUF: architecture {arch:?}, expected \"muse-glimmer\""
        );
        let m = Meta {
            file,
            prefix: "muse-glimmer",
        };
        let count = m.size("block_count")?;
        let sliding: Vec<bool> = match m.get("attention.sliding_window_pattern") {
            Some(MetaValue::Array(flags)) => {
                let one = |f: &MetaValue| match f {
                    MetaValue::Bool(b) => Some(*b),
                    _ => None,
                };
                let flags: Option<Vec<bool>> = flags.iter().map(one).collect();
                flags
                    .filter(|f| f.len() == count)
                    .context("GGUF: sliding_window_pattern is not one flag for each layer")?
            }
            other => {
                // Older files hold the period, whose last layer is global.
                let period = match other {
                    None => 4,
                    Some(v) => v.as_u32().context("GGUF: sliding_window_pattern")? as usize,
                };
                ensure!(period > 1, "GGUF: sliding_window_pattern {period}");
                (0..count).map(|i| i % period < period - 1).collect()
            }
        };
        let theta = m.number("rope.freq_base")?;
        if m.get("rope.freq_base_swa").is_some() {
            let swa = m.number("rope.freq_base_swa")?;
            ensure!(
                swa == theta,
                "GGUF: rope.freq_base_swa {swa} is not {theta}"
            );
        }
        let head_dim = m.size("attention.key_length")?;
        for key in ["attention.value_length", "rope.dimension_count"] {
            if m.get(key).is_some() {
                let n = m.size(key)?;
                ensure!(
                    n == head_dim,
                    "GGUF: {key} {n} is not key_length {head_dim}"
                );
            }
        }
        if let Some(kind) = m.get("rope.scaling.type") {
            ensure!(
                kind.as_str() == Some("none"),
                "GGUF: rope.scaling.type {kind:?} is not supported"
            );
        }
        // GGUF lists the innermost dimension first.
        let vocab = file.tensors.get("token_embd.weight");
        let vocab = vocab.and_then(|t| t.shape.get(1).copied());
        let config = Self {
            vocab: vocab.context("GGUF: no matrix token_embd.weight")?,
            hidden: m.size("embedding_length")?,
            ffn: m.size("feed_forward_length")?,
            heads: m.size("attention.head_count")?,
            kv_heads: m.size("attention.head_count_kv")?,
            head_dim,
            layers: sliding
                .into_iter()
                .map(|sliding| Attention {
                    sliding,
                    rotary: sliding,
                })
                .collect(),
            window: m.size("attention.sliding_window")?,
            theta,
            eps: m.number("attention.layer_norm_rms_epsilon")? as f32,
            // Not in the file; a constant of llama.cpp as well.
            post_eps: 1e-8,
            // The file has it in attn_q_norm.
            query_scale: 1.0,
            logit_scale: m.number("logit_scale")? as f32,
            logit_cap: m.number("final_logit_softcapping")? as f32,
            max_positions: m.size("context_length")?,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        ensure!(
            self.heads.is_multiple_of(self.kv_heads),
            "config: {} heads do not divide among {} key heads",
            self.heads,
            self.kv_heads
        );
        ensure!(
            self.head_dim.is_multiple_of(2),
            "config: head_dim {} is odd",
            self.head_dim
        );
        Ok(())
    }
}

impl VisionConfig {
    /// From an mmproj GGUF file.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let arch = architecture(file);
        ensure!(
            arch == "clip",
            "GGUF: architecture {arch:?} is not that of an mmproj file"
        );
        let m = Meta {
            file,
            prefix: "clip.vision",
        };
        let kind = m.get("projector_type");
        let kind = kind.or_else(|| file.metadata.get("clip.projector_type"));
        let new = match kind.and_then(MetaValue::as_str) {
            Some("muse-glimmer") => false,
            Some("muse-glimmer-1.5") => true,
            other => bail!("GGUF: projector_type {other:?} is not one of Muse Glimmer"),
        };
        let merge = m.size("spatial_merge_size")?;
        ensure!(merge == MERGE, "GGUF: spatial_merge_size {merge}");
        for key in ["image_mean", "image_std"] {
            let plain = match m.get(key) {
                None => true,
                Some(MetaValue::Array(a)) => a
                    .iter()
                    .all(|x| matches!(x, MetaValue::F32(x) if *x == 0.5)),
                Some(_) => false,
            };
            ensure!(plain, "GGUF: {key} is not 0.5");
        }
        let shape = |name: &str| {
            let t = file.tensors.get(name);
            let t = t.filter(|t| t.shape.len() == 2);
            t.with_context(|| format!("GGUF: no matrix {name}"))
        };
        let places = shape("v.position_embd.weight")?.shape[1];
        let grid = places.isqrt();
        ensure!(
            grid * grid == places,
            "GGUF: {places} positions, not a square"
        );
        let vision = Self {
            hidden: m.size("embedding_length")?,
            ffn: m.size("feed_forward_length")?,
            heads: m.size("attention.head_count")?,
            full: default_full(m.size("block_count")?),
            patch: m.size("patch_size")?,
            grid,
            eps: m.number("attention.layer_norm_epsilon")? as f32,
            // The next two are not in the file.
            theta: 10_000.0,
            row_column: new,
            video_pool: if new { 2 } else { 1 },
            projector: shape("mm.0.weight")?.shape[1],
            out: m.size("projection_dim")?,
            out_eps: 1e-5,
        };
        vision.check()?;
        Ok(vision)
    }

    fn check(&self) -> Result<()> {
        ensure!(
            self.hidden.is_multiple_of(4 * self.heads),
            "config: vision width {} with {} heads has no two-axis rotary embedding",
            self.hidden,
            self.heads
        );
        Ok(())
    }
}

/// How pictures and videos are cut, from `processor_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// Most tokens for one picture.
    pub image_tokens: usize,
    /// Most tokens for one pair of frames.
    pub frame_tokens: usize,
    /// Most frames taken from a video.
    pub frames: usize,
    /// Frames taken from each second.
    pub fps: f64,
}

impl Limits {
    /// The published values of 1.5 and 1.0.
    pub fn for_model(vision: &VisionConfig) -> Self {
        let new = vision.video_pool > 1;
        Self {
            image_tokens: 4096,
            frame_tokens: if new { 256 } else { 144 },
            frames: if new { 600 } else { 96 },
            fps: 2.0,
        }
    }

    pub fn from_json(json: &Value, vision: &VisionConfig) -> Result<Self> {
        let top = Fields::new(json, "the file")?;
        let image = Fields::new(top.need("image_processor")?, "image_processor")?;
        let video = Fields::new(top.need("video_processor")?, "video_processor")?;
        let half: Value = vec![0.5; 3].into();
        for f in [&image, &video] {
            for key in ["do_resize", "do_rescale", "do_normalize"] {
                f.expect(key, &true.into())?;
            }
            f.expect("image_mean", &half)?;
            f.expect("image_std", &half)?;
            f.expect("resample", &1.into())?;
            f.expect("patch_size", &vision.patch.into())?;
            f.expect("merge_size", &MERGE.into())?;
            f.expect("temporal_patch_size", &FRAMES.into())?;
        }
        let ratio = vision.video_pool * vision.video_pool;
        video.expect("video_compression_ratio", &ratio.into())?;
        Ok(Self {
            image_tokens: image.size("max_image_tokens")?,
            frame_tokens: video.size("max_video_frame_tokens")?,
            frames: video.size("num_frames")?,
            fps: positive(video.number("fps")?, "fps")?,
        })
    }
}

/// Read a JSON file.
pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path);
    let text = text.with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))
}
