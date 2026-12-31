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

//! `config.json`: the parts the network needs, checked.

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

/// The feed-forward activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gelu {
    Erf,
    Tanh,
}

/// The norm that ends each time embedder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeNorm {
    /// `x / sqrt(mean(x²) + eps)`: Phonon.
    Rms,
    /// `x / sqrt(var(x) + eps)`, centred and unbiased: Pocket TTS.
    RmsVar,
}

/// How the flow head turns noise into a latent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowType {
    /// `lsd_decode_steps` steps, each conditioned on its start and end time.
    Lsd,
    /// One pass; its output is the latent.
    Drifting,
    /// One pass; its output is added to the noise.
    Pointwise,
}

#[derive(Debug, Clone)]
pub struct FlowLm {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    /// Width of the queries and of the attention output.
    pub attn_dim: usize,
    pub num_layers: usize,
    pub ff_dim: usize,
    pub max_period: f32,
    /// Text tokens; the embedding table has one row more.
    pub n_bins: usize,
    pub flow_dim: usize,
    pub flow_depth: usize,
    pub ldim: usize,
    /// Width of `z_proj`'s output, when the model has one.
    pub z_dim: Option<usize>,
    pub gelu: Gelu,
    pub time_norm: TimeNorm,
    pub flow_type: FlowType,
}

impl FlowLm {
    pub fn head_dim(&self) -> usize {
        self.attn_dim / self.num_heads
    }
    pub fn kv_dim(&self) -> usize {
        self.head_dim() * self.num_kv_heads
    }
    /// Width of what the flow and end-of-speech heads read.
    pub fn cond_dim(&self) -> usize {
        self.z_dim.unwrap_or(self.d_model)
    }
}

/// The Mimi decoder.
#[derive(Debug, Clone)]
pub struct Mimi {
    pub sample_rate: usize,
    pub frame_rate: f64,
    /// Width of the upsampler and the transformer's input.
    pub dimension: usize,
    /// Width of the SEANet decoder's input.
    pub decoder_dimension: usize,
    pub n_filters: usize,
    pub n_residual_layers: usize,
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub last_kernel_size: usize,
    pub residual_kernel_size: usize,
    pub dilation_base: usize,
    pub compress: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub context: usize,
    pub max_period: f32,
    pub ff_dim: usize,
    pub gelu: Gelu,
    /// Transformer positions per latent frame.
    pub steps_per_frame: usize,
}

impl Mimi {
    /// Samples per latent frame.
    pub fn frame_size(&self) -> usize {
        self.steps_per_frame * self.ratios.iter().product::<usize>()
    }
}

/// A condition added to every audio position.
#[derive(Debug, Clone)]
pub enum Conditioner {
    /// A table with one row per possible value.
    Lut {
        name: String,
        n_bins: usize,
        dim: usize,
        /// Row of the value used: speech by one speaker.
        row: usize,
    },
    /// A number through a sinusoidal embedding.
    Continuous {
        name: String,
        dim: usize,
        max_period: f32,
        /// The value used, already scaled.
        position: f32,
    },
}

#[derive(Debug, Clone)]
pub struct Config {
    pub flow_lm: FlowLm,
    pub mimi: Mimi,
    pub lsd_decode_steps: usize,
    pub eos_threshold: f32,
    pub conditioners: Vec<Conditioner>,
    /// Width of the stored voice latents.
    pub voice_dim: usize,
    /// The `sig@epoch` of the voice files made for this model; empty when not given.
    pub voice_exts: Vec<String>,
    pub languages: Vec<String>,
}

fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|v| !v.is_null())
}

fn size(v: &Value, key: &str) -> Result<usize> {
    let n = opt_size(v, key)?.ok_or_else(|| anyhow!("config: {key} is missing"))?;
    if n == 0 {
        bail!("config: {key} is 0");
    }
    Ok(n)
}

fn opt_size(v: &Value, key: &str) -> Result<Option<usize>> {
    field(v, key)
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| anyhow!("config: {key} is {x}, expected a whole number"))
        })
        .transpose()
}

fn real(v: &Value, key: &str) -> Result<f64> {
    field(v, key)
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow!("config: {key} is missing or not a number"))
}

fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    field(v, key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("config: {key} is missing or not a string"))
}

fn strings(v: &Value, key: &str) -> Vec<String> {
    let list = v.get(key).and_then(Value::as_array);
    list.into_iter()
        .flatten()
        .filter_map(|s| s.as_str().map(str::to_string))
        .collect()
}

fn gelu(v: &Value, default: Gelu) -> Result<Gelu> {
    match field(v, "gelu").map(|g| g.as_str().unwrap_or("?")) {
        None => Ok(default),
        Some("erf") => Ok(Gelu::Erf),
        Some("tanh") => Ok(Gelu::Tanh),
        Some(other) => bail!("config: gelu {other:?} is not supported (erf, tanh)"),
    }
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(json).context("config.json")?;
        for (key, what) in [
            ("prefix_sinks", "prefix sink tokens"),
            ("voices", "voices built into the checkpoint"),
        ] {
            let set = field(&v, key).is_some_and(|x| {
                x.as_array().is_none_or(|a| !a.is_empty())
                    && x.as_object().is_none_or(|o| !o.is_empty())
            });
            if set {
                bail!("config: {key} ({what}) is not supported");
            }
        }
        if opt_size(&v, "audio_delay")?.unwrap_or(0) != 0 {
            bail!("config: audio_delay (a speech-to-speech model) is not supported");
        }
        // Without a `model_id` the reference takes the checkpoint for a Pocket TTS one.
        let default_gelu = if field(&v, "model_id").is_some() {
            Gelu::Erf
        } else {
            Gelu::Tanh
        };
        let flow_lm = flow_lm(&v["flow_lm"], default_gelu).context("flow_lm")?;
        let mimi_cfg = mimi(&v["mimi"], default_gelu).context("mimi")?;
        if size(&v["mimi"], "quantizer_dimension")? != flow_lm.ldim {
            bail!("config: mimi.quantizer_dimension is not flow_lm.ldim");
        }
        let speaker = field(&v, "speaker_mimi").map_or(&v["mimi"], |s| &s["mimi"]);
        let voice_dim = match opt_size(speaker, "inner_dim")? {
            Some(n) => n,
            None => size(speaker, "dimension")?,
        };
        let sum = field(&v, "fuser").map(|f| strings(f, "sum"));
        if let Some(f) = field(&v, "fuser") {
            let prepend = strings(f, "prepend");
            if f.get("prepend").is_some() && !prepend.iter().any(|p| p == "speaker_wavs") {
                bail!("config: the model takes no voice prompt, which is not supported");
            }
        }
        let mut conditioners = Vec::new();
        for c in v["conditioners"].as_array().into_iter().flatten() {
            let c = conditioner(c)?;
            let (Conditioner::Lut { name, .. } | Conditioner::Continuous { name, .. }) = &c;
            if sum.as_ref().is_some_and(|s| !s.contains(name)) {
                bail!("config: conditioner {name:?} is not in fuser.sum, the only place supported");
            }
            conditioners.push(c);
        }
        let lsd_decode_steps = size(&v, "lsd_decode_steps")?;
        Ok(Self {
            flow_lm,
            mimi: mimi_cfg,
            lsd_decode_steps,
            eos_threshold: real(&v, "eos_threshold")? as f32,
            conditioners,
            voice_dim,
            voice_exts: strings(&v, "embeddings_ext"),
            languages: strings(&v, "languages"),
        })
    }
}

fn flow_lm(v: &Value, default_gelu: Gelu) -> Result<FlowLm> {
    let d_model = size(v, "d_model")?;
    let num_heads = size(v, "num_heads")?;
    let out = FlowLm {
        d_model,
        num_heads,
        num_kv_heads: opt_size(v, "num_kv_heads")?.unwrap_or(num_heads),
        attn_dim: opt_size(v, "attn_dim")?.unwrap_or(d_model),
        num_layers: size(v, "num_layers")?,
        ff_dim: size(v, "dim_feedforward")?,
        max_period: real(v, "max_period")? as f32,
        n_bins: size(v, "n_bins")?,
        flow_dim: size(v, "flow_dim")?,
        flow_depth: size(v, "flow_depth")?,
        ldim: size(v, "ldim")?,
        z_dim: opt_size(v, "z_dim")?,
        gelu: gelu(v, default_gelu)?,
        time_norm: match field(v, "time_rms_norm").map(|x| x.as_str().unwrap_or("?")) {
            None | Some("rms_var") => TimeNorm::RmsVar,
            Some("rms") => TimeNorm::Rms,
            Some(other) => bail!("config: time_rms_norm {other:?} is not supported"),
        },
        flow_type: match field(v, "flow_type").map(|x| x.as_str().unwrap_or("?")) {
            None | Some("lsd") => FlowType::Lsd,
            Some("drifting") => FlowType::Drifting,
            Some("pointwise") => FlowType::Pointwise,
            Some(other) => bail!("config: flow_type {other:?} is not supported"),
        },
    };
    let lut = size(v, "lut_dim")?;
    if lut != d_model {
        bail!("config: lut_dim {lut} is not d_model {d_model}, which is not supported");
    }
    if out.num_kv_heads == 0
        || !out.attn_dim.is_multiple_of(num_heads)
        || !num_heads.is_multiple_of(out.num_kv_heads)
        || !out.head_dim().is_multiple_of(2)
    {
        bail!(
            "config: {num_heads} heads and {} key/value heads do not fit a width of {}",
            out.num_kv_heads,
            out.attn_dim
        );
    }
    Ok(out)
}

fn mimi(v: &Value, default_gelu: Gelu) -> Result<Mimi> {
    let ratios: Vec<usize> = v["ratios"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|r| r.as_u64().unwrap_or(0) as usize)
        .collect();
    if ratios.is_empty() || ratios.contains(&0) {
        bail!("config: ratios is {}", v["ratios"]);
    }
    if size(v, "channels")? != 1 {
        bail!("config: only a mono codec is supported");
    }
    let sample_rate = size(v, "sample_rate")?;
    let frame_rate = real(v, "frame_rate")?;
    let hop: usize = ratios.iter().product();
    let steps = sample_rate as f64 / hop as f64 / frame_rate;
    if frame_rate <= 0.0 || steps.fract() != 0.0 || steps < 2.0 {
        bail!("config: {sample_rate} Hz, ratios {ratios:?} and {frame_rate} frames/s do not fit");
    }
    let dimension = size(v, "dimension")?;
    if size(v, "quantizer_output_dimension")? != dimension {
        bail!("config: quantizer_output_dimension is not dimension");
    }
    let d_model = size(v, "transformer_d_model")?;
    let num_heads = size(v, "transformer_num_heads")?;
    if !d_model.is_multiple_of(2 * num_heads) {
        bail!("config: {num_heads} codec heads do not fit a width of {d_model}");
    }
    let out = Mimi {
        sample_rate,
        frame_rate,
        dimension,
        decoder_dimension: opt_size(v, "decoder_dimension")?.unwrap_or(dimension),
        n_filters: size(v, "n_filters")?,
        n_residual_layers: size(v, "n_residual_layers")?,
        ratios,
        kernel_size: size(v, "kernel_size")?,
        last_kernel_size: size(v, "last_kernel_size")?,
        residual_kernel_size: size(v, "residual_kernel_size")?,
        dilation_base: size(v, "dilation_base")?,
        compress: size(v, "compress")?,
        d_model,
        num_heads,
        num_layers: size(v, "transformer_num_layers")?,
        context: size(v, "transformer_context")?,
        max_period: real(v, "transformer_max_period")? as f32,
        ff_dim: size(v, "transformer_dim_feedforward")?,
        gelu: gelu(v, default_gelu)?,
        steps_per_frame: steps as usize,
    };
    if out.compress > out.n_filters || out.context < 2 {
        bail!(
            "config: compress {} or context {}",
            out.compress,
            out.context
        );
    }
    Ok(out)
}

/// The value used when none is asked for, as in the reference runtime.
fn default_value(name: &str) -> Option<&'static str> {
    match name {
        "num_speakers" => Some("1"),
        "duration_delta" | "padding_bonus" => Some("0.0"),
        _ => None,
    }
}

fn conditioner(v: &Value) -> Result<Conditioner> {
    let name = text(v, "name")?.to_string();
    let value = default_value(&name)
        .ok_or_else(|| anyhow!("config: conditioner {name:?} has no default value"))?;
    match text(v, "type")? {
        "lut" => {
            let l = &v["lut"];
            if text(l, "tokenizer")? != "noop" {
                bail!("config: conditioner {name:?} needs a tokenizer, which is not supported");
            }
            let values = strings(l, "possible_values");
            let row = values
                .iter()
                .position(|x| x == value)
                .ok_or_else(|| anyhow!("config: {name:?} takes {values:?}, not {value:?}"))?;
            Ok(Conditioner::Lut {
                name,
                n_bins: size(l, "n_bins")?,
                dim: size(l, "dim")?,
                row,
            })
        }
        "continuous" => {
            let c = &v["continuous"];
            let dim = size(c, "dim")?;
            if dim < 4 || !dim.is_multiple_of(2) {
                bail!("config: conditioner {name:?} has dim {dim}");
            }
            let value: f32 = value.parse()?;
            Ok(Conditioner::Continuous {
                name,
                dim,
                max_period: match field(c, "max_period") {
                    Some(_) => real(c, "max_period")? as f32,
                    None => 10_000.0,
                },
                position: real(c, "scale_factor")? as f32 * value,
            })
        }
        other => bail!("config: conditioner type {other:?} is not supported"),
    }
}
