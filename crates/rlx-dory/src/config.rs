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

//! Architecture of a checkpoint, from `config.json` or the metadata of a GGUF file.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::Value;

/// The loop count of Dory 1.0 is not a property of its weights; llama.cpp takes up to 4.
const DORY1_MAX_LOOPS: usize = 4;

/// Which attention caches the recurrent block keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCache {
    /// One for every loop.
    PerLoop,
    /// One for all loops: earlier tokens are seen as the last loop left them.
    LastLoop,
}

impl std::str::FromStr for KvCache {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "per_loop" => Ok(Self::PerLoop),
            "last_loop" => Ok(Self::LastLoop),
            _ => bail!("KV cache mode {s:?}, expected per_loop or last_loop"),
        }
    }
}

/// What a layer does between its norm and its residual sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// Gated delta product linear attention.
    Linear,
    /// Attention over all earlier tokens or, with `window`, the last ones. `rope` is the index
    /// into the rotary bases; Dory 2.0 has no positions.
    Attention {
        window: bool,
        rope: usize,
    },
    Mlp,
}

/// Dimensions of the gated delta product and the loop conditioning of Dory 2.0.
#[derive(Clone, Debug, PartialEq)]
pub struct Dory2 {
    pub value_heads: usize,
    pub value_dim: usize,
    pub key_heads: usize,
    pub key_dim: usize,
    pub conv_kernel: usize,
    /// Delta-rule updates per token.
    pub householder: usize,
    pub cond_hidden: usize,
    pub cond_max_loops: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
}

/// Constants of the normalized transformer Dory 1.0.
#[derive(Clone, Debug, PartialEq)]
pub struct Dory1 {
    pub window: usize,
    /// Rotary bases: of the profile 1, then of the profile 2.
    pub rope_theta: [f64; 2],
    pub init_std: f64,
    pub alpha_init: f64,
    pub gate_init: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Family {
    Dory1(Dory1),
    Dory2(Dory2),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub eps: f32,
    pub context: usize,
    pub layers: Vec<Mixer>,
    /// Number of input, recurrent and output layers.
    pub blocks: [usize; 3],
    /// Loops of a request that does not say.
    pub loops: usize,
    pub max_loops: usize,
    pub kv_cache: KvCache,
    pub tied: bool,
    /// Tokens that end a text.
    pub eos: Vec<u32>,
    pub family: Family,
}

fn token_ids(v: Option<&Value>) -> Vec<u32> {
    let one = |v: &Value| v.as_u64().and_then(|v| u32::try_from(v).ok());
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(one).collect(),
        Some(v) => one(v).into_iter().collect(),
        None => Vec::new(),
    }
}

/// Access to the fields of a `config.json`.
struct Json(Value);

impl Json {
    fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    fn size_or(&self, key: &str, default: Option<usize>) -> Result<usize> {
        match self.get(key) {
            Some(v) => v
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .with_context(|| format!("{key} is {v}, expected a count")),
            None => default.with_context(|| format!("no {key}")),
        }
    }

    fn size(&self, key: &str) -> Result<usize> {
        self.size_or(key, None)
    }

    fn number(&self, key: &str) -> Result<f64> {
        let v = self.get(key).with_context(|| format!("no {key}"))?;
        v.as_f64()
            .with_context(|| format!("{key} is {v}, expected a number"))
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// An option that only has one supported value.
    fn only(&self, key: &str, want: &Value) -> Result<()> {
        match self.get(key) {
            Some(v) if v != want => bail!("{key} is {v}, only {want} is supported"),
            _ => Ok(()),
        }
    }

    fn kv_cache(&self) -> Result<KvCache> {
        self.text("recurrent_kv_cache_mode")
            .unwrap_or("per_loop")
            .parse()
    }
}

/// The metadata and tensor list of a GGUF file, read in larger pieces than the reader asks for.
pub(crate) fn gguf_header(path: &Path) -> Result<GgufFile> {
    let context = || format!("reading {}", path.display());
    let file = File::open(path).with_context(context)?;
    GgufFile::header_from_reader(&mut BufReader::new(file)).with_context(context)
}

impl Config {
    /// Read the configuration of a directory with `config.json`, or of a GGUF file.
    pub fn open(path: &Path) -> Result<Self> {
        if !path.is_dir() {
            if path.extension().is_some_and(|e| e == "safetensors") {
                bail!(
                    "{}: give the directory with config.json, or a .gguf file",
                    path.display()
                );
            }
            return Self::from_gguf(&gguf_header(path)?)
                .with_context(|| path.display().to_string());
        }
        let read = |name: &str| -> Result<Value> {
            let file = path.join(name);
            let context = || format!("reading {}", file.display());
            let text = std::fs::read_to_string(&file).with_context(context)?;
            serde_json::from_str(&text).with_context(context)
        };
        let mut cfg = Self::from_json(read("config.json")?)
            .with_context(|| path.join("config.json").display().to_string())?;
        if path.join("generation_config.json").is_file() {
            let ids = token_ids(read("generation_config.json")?.get("eos_token_id"));
            if !ids.is_empty() {
                cfg.eos = ids;
            }
        }
        Ok(cfg)
    }

    pub fn from_json(json: Value) -> Result<Self> {
        let c = Json(json);
        let cfg = match c.text("model_type") {
            Some("dory2") => Self::dory2_json(&c),
            Some("dory") => Self::dory1_json(&c),
            other => bail!("model_type {other:?}, expected dory2 or dory"),
        }?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn dory2_json(c: &Json) -> Result<Self> {
        c.only("hidden_act", &"relu2".into())?;
        if c.get("per_tensor_quantization").is_some() {
            bail!("per_tensor_quantization (packed NVFP4 or MXFP8 matrices) is not supported");
        }
        let types = c.get("layer_types").and_then(Value::as_array);
        let layers = types.context("no layer_types")?.iter().map(|t| {
            Ok(match t.as_str() {
                Some("linear_attention") => Mixer::Linear,
                Some("full_attention") => Mixer::Attention {
                    window: false,
                    rope: 0,
                },
                Some("mlp") => Mixer::Mlp,
                _ => bail!("layer type {t}"),
            })
        });
        let loops = c.size("n_recurrent_loops")?;
        Ok(Self {
            vocab: c.size("vocab_size")?,
            hidden: c.size("hidden_size")?,
            heads: c.size("num_attention_heads")?,
            kv_heads: c.size("num_key_value_heads")?,
            head_dim: c.size("head_dim")?,
            ff: c.size("intermediate_size")?,
            eps: c.number("rms_norm_eps")? as f32,
            context: c.size_or("max_position_embeddings", Some(262_144))?,
            layers: layers.collect::<Result<_>>()?,
            blocks: [
                c.size("n_input_layers")?,
                c.size("n_recurrent_layers")?,
                c.size("n_output_layers")?,
            ],
            loops,
            max_loops: loops,
            kv_cache: c.kv_cache()?,
            tied: c.get("tie_word_embeddings") == Some(&Value::Bool(true)),
            eos: token_ids(c.get("eos_token_id")),
            family: Family::Dory2(Dory2 {
                value_heads: c.size("linear_num_value_heads")?,
                value_dim: c.size("linear_value_head_dim")?,
                key_heads: c.size("linear_num_key_heads")?,
                key_dim: c.size("linear_key_head_dim")?,
                conv_kernel: c.size("linear_conv_kernel_dim")?,
                householder: c.size("linear_num_householder")?,
                cond_hidden: c.size("loop_conditioning_hidden_size")?,
                cond_max_loops: c.size("loop_conditioning_max_loops")?,
                adapter_rank: c.size("loop_adapter_rank")?,
                input_mixing: c.get("loop_input_mixing") != Some(&Value::Bool(false)),
            }),
        })
    }

    fn dory1_json(c: &Json) -> Result<Self> {
        c.only("hidden_act", &"silu".into())?;
        for key in ["attention_bias", "mlp_bias", "tie_word_embeddings"] {
            c.only(key, &false.into())?;
        }
        let types = c.get("layer_types").and_then(Value::as_array);
        let layers = types.context("no layer_types")?.iter().map(|t| {
            Ok(match t.as_str() {
                Some("full_attention") => Mixer::Attention {
                    window: false,
                    rope: 0,
                },
                Some("sliding_attention") => Mixer::Attention {
                    window: true,
                    rope: 1,
                },
                Some("mlp") => Mixer::Mlp,
                _ => bail!("layer type {t}"),
            })
        });
        let mut rope_theta = [10_000_000.0, 10_000.0];
        if let Some(rope) = c.get("rope_parameters") {
            for (theta, kind) in rope_theta
                .iter_mut()
                .zip(["full_attention", "sliding_attention"])
            {
                let r = Json(
                    rope.get(kind)
                        .cloned()
                        .with_context(|| format!("no {kind} in rope_parameters"))?,
                );
                r.only("rope_type", &"default".into())?;
                r.only("partial_rotary_factor", &1.0.into())?;
                *theta = r.number("rope_theta")?;
            }
        }
        let hidden = c.size("hidden_size")?;
        let gate = "attention_output_gate_logit_scale_init";
        let gate_init = match c.get(gate) {
            Some(_) => c.number(gate)?,
            None => (hidden as f64).sqrt(),
        };
        let loops = c.size("n_recurrent_loops")?;
        Ok(Self {
            vocab: c.size("vocab_size")?,
            hidden,
            heads: c.size("num_attention_heads")?,
            kv_heads: c.size("num_key_value_heads")?,
            head_dim: c.size("head_dim")?,
            ff: c.size("intermediate_size")?,
            eps: 1e-6,
            context: c.size("max_position_embeddings")?,
            layers: layers.collect::<Result<_>>()?,
            blocks: [
                c.size("n_input_layers")?,
                c.size("n_recurrent_layers")?,
                c.size("n_output_layers")?,
            ],
            loops,
            max_loops: loops.max(DORY1_MAX_LOOPS),
            kv_cache: c.kv_cache()?,
            tied: false,
            eos: token_ids(c.get("eos_token_id")),
            family: Family::Dory1(Dory1 {
                window: c.size("sliding_window")?,
                rope_theta,
                init_std: c.number("initializer_range")?,
                alpha_init: c.number("ngpt_alpha_init")?,
                gate_init,
            }),
        })
    }

    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let arch = f
            .metadata
            .get("general.architecture")
            .and_then(MetaValue::as_str);
        let arch = arch.context("no general.architecture")?;
        ensure!(
            matches!(arch, "dory" | "dory2"),
            "architecture {arch:?}, expected dory2 or dory"
        );
        let get = |key: &str| {
            let name = format!("{arch}.{key}");
            f.metadata.get(&name).with_context(|| format!("no {name}"))
        };
        let size = |key: &str| -> Result<usize> {
            let v = get(key)?.as_u32();
            Ok(v.with_context(|| format!("{arch}.{key} is not a count"))? as usize)
        };
        let number = |key: &str| match get(key)? {
            MetaValue::F32(v) => Ok(f64::from(*v)),
            MetaValue::F64(v) => Ok(*v),
            v => bail!("{arch}.{key} is {v:?}, expected a number"),
        };
        let v2 = arch == "dory2";
        let pattern = get("layer_pattern")?.as_str().context("layer_pattern")?;
        let profile: Option<Vec<usize>> = if v2 {
            None
        } else {
            let p = get("rope.profile")?.as_array().context("rope.profile")?;
            Some(
                p.iter()
                    .map(|v| v.as_u32().map_or(0, |v| v as usize))
                    .collect(),
            )
        };
        let mut layers = Vec::new();
        for (i, c) in pattern.chars().enumerate() {
            let rope = match profile.as_ref().map(|p| p.get(i)) {
                None => 0,
                Some(Some(p @ 1..=2)) => p - 1,
                Some(_) => bail!("dory.rope.profile has no base for layer {i}"),
            };
            layers.push(match c {
                'M' if v2 => Mixer::Linear,
                'S' if !v2 => Mixer::Attention { window: true, rope },
                '*' => Mixer::Attention {
                    window: false,
                    rope,
                },
                '-' => Mixer::Mlp,
                _ => bail!("{arch}.layer_pattern has {c:?}"),
            });
        }
        ensure!(
            layers.len() == size("block_count")?,
            "{arch}.layer_pattern has {} layers",
            layers.len()
        );
        let mode = match f.metadata.get(&format!("{arch}.recurrent_kv_cache_mode")) {
            Some(v) => v.as_str().context("recurrent_kv_cache_mode")?.parse()?,
            None => KvCache::PerLoop,
        };
        let loops = size("num_loops")?;
        let tokens = f
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetaValue::as_array);
        let embed = f.tensors.get("token_embd.weight");
        // Outermost first in the reader's shapes; the vocabulary is the longer side if both differ.
        let vocab = match (tokens, embed) {
            (Some(t), _) => t.len(),
            (None, Some(e)) => e.n_elements() / size("embedding_length")?.max(1),
            _ => bail!("no token_embd.weight"),
        };
        // The metadata has one end token, where the published generation_config.json has both of
        // the names below.
        let id = |key: &str| f.metadata.get(key).and_then(MetaValue::as_u32);
        let mut eos: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]
            .into_iter()
            .filter_map(id)
            .collect();
        for (i, t) in tokens.into_iter().flatten().enumerate() {
            if matches!(t.as_str(), Some("</s>" | "<|im_end|>")) {
                eos.push(i as u32);
            }
        }
        eos.sort_unstable();
        eos.dedup();
        let head_dim = size("attention.key_length")?;
        ensure!(
            size("attention.value_length")? == head_dim,
            "attention with keys and values of different sizes"
        );
        let family = if v2 {
            let (value_heads, inner) = (size("ssm.time_step_rank")?, size("ssm.inner_size")?);
            ensure!(
                value_heads > 0 && inner.is_multiple_of(value_heads),
                "{inner} values for {value_heads} heads"
            );
            let mixing = match get("loop_input_mixing") {
                Ok(MetaValue::Bool(b)) => *b,
                Ok(v) => bail!("dory2.loop_input_mixing is {v:?}"),
                Err(_) => true,
            };
            Family::Dory2(Dory2 {
                value_heads,
                value_dim: inner / value_heads,
                key_heads: size("ssm.group_count")?,
                key_dim: size("ssm.state_size")?,
                conv_kernel: size("ssm.conv_kernel")?,
                householder: size("ssm.householder_count")?,
                cond_hidden: size("loop_conditioning.hidden_size")?,
                cond_max_loops: size("loop_conditioning.max_loops")?,
                adapter_rank: size("loop_adapter_rank")?,
                input_mixing: mixing,
            })
        } else {
            ensure!(
                size("rope.dimension_count")? == head_dim,
                "rotary positions on part of a head"
            );
            Family::Dory1(Dory1 {
                window: size("attention.sliding_window")?,
                rope_theta: [number("rope.freq_base")?, number("rope.freq_base_2")?],
                init_std: number("init_std")?,
                alpha_init: number("alpha_init")?,
                gate_init: number("gate_init")?,
            })
        };
        let cfg = Self {
            vocab,
            hidden: size("embedding_length")?,
            heads: size("attention.head_count")?,
            kv_heads: size("attention.head_count_kv")?,
            head_dim,
            ff: size("feed_forward_length")?,
            eps: if v2 {
                number("attention.layer_norm_rms_epsilon")? as f32
            } else {
                1e-6
            },
            context: size("context_length")?,
            layers,
            blocks: [
                size("input_layer_count")?,
                size("recurrent_layer_count")?,
                size("output_layer_count")?,
            ],
            loops,
            max_loops: if v2 {
                loops
            } else {
                loops.max(DORY1_MAX_LOOPS)
            },
            kv_cache: mode,
            tied: v2 && !f.tensors.contains_key("output.weight"),
            eos,
            family,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let mut sizes = vec![
            ("vocab_size", self.vocab),
            ("hidden_size", self.hidden),
            ("num_attention_heads", self.heads),
            ("num_key_value_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("intermediate_size", self.ff),
            ("max_position_embeddings", self.context),
            ("n_input_layers", self.blocks[0]),
            ("n_recurrent_layers", self.blocks[1]),
            ("n_output_layers", self.blocks[2]),
            ("n_recurrent_loops", self.loops),
        ];
        match &self.family {
            Family::Dory2(d) => sizes.extend([
                ("linear_num_value_heads", d.value_heads),
                ("linear_value_head_dim", d.value_dim),
                ("linear_num_key_heads", d.key_heads),
                ("linear_key_head_dim", d.key_dim),
                ("linear_num_householder", d.householder),
                ("loop_conditioning_hidden_size", d.cond_hidden),
                ("loop_conditioning_max_loops", d.cond_max_loops),
            ]),
            Family::Dory1(d) => sizes.push(("sliding_window", d.window)),
        }
        // The upper limit keeps products of sizes from a broken file in range.
        for (name, v) in sizes {
            ensure!((1..=1 << 24).contains(&v), "{name} is {v}");
        }
        let total: usize = self.blocks.iter().sum();
        ensure!(
            total == self.layers.len(),
            "input, recurrent and output layers are {total}, but there are {} layers",
            self.layers.len()
        );
        ensure!(self.loops <= 64, "n_recurrent_loops is {}", self.loops);
        ensure!(
            self.heads.is_multiple_of(self.kv_heads),
            "{} attention heads for {} key and value heads",
            self.heads,
            self.kv_heads
        );
        ensure!(
            self.eps > 0.0 && self.eps.is_finite(),
            "rms_norm_eps is {}",
            self.eps
        );
        match &self.family {
            Family::Dory2(d) => {
                ensure!(
                    d.value_heads.is_multiple_of(d.key_heads),
                    "{} value heads for {} key heads",
                    d.value_heads,
                    d.key_heads
                );
                ensure!(
                    (2..=4).contains(&d.conv_kernel),
                    "linear_conv_kernel_dim is {}",
                    d.conv_kernel
                );
                ensure!(
                    d.cond_hidden.is_multiple_of(2),
                    "loop_conditioning_hidden_size is odd"
                );
                // The largest state the CPU backend takes.
                ensure!(
                    d.key_dim.max(d.value_dim) <= 128,
                    "linear attention heads above 128"
                );
                ensure!(
                    d.householder <= 64,
                    "linear_num_householder is {}",
                    d.householder
                );
            }
            Family::Dory1(d) => {
                ensure!(self.head_dim.is_multiple_of(2), "head_dim is odd");
                for v in [
                    d.init_std,
                    d.alpha_init,
                    d.gate_init,
                    d.rope_theta[0],
                    d.rope_theta[1],
                ] {
                    ensure!(v > 0.0 && v.is_finite(), "a scale or rotary base is {v}");
                }
            }
        }
        Ok(())
    }

    /// The layers of the input, recurrent or output block.
    pub fn block(&self, i: usize) -> std::ops::Range<usize> {
        let start: usize = self.blocks[..i].iter().sum();
        start..start + self.blocks[i]
    }
}
