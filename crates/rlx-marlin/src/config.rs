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

//! `model_type: dory2` configuration and the tensors it implies.

use anyhow::{Result, anyhow, bail};

/// What one layer mixes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated delta product (`linear_attention`).
    Gdp,
    /// Causal grouped-query attention without positional embedding.
    Attention,
    /// Squared-ReLU MLP.
    Mlp,
}

/// The fields of a Dory 2.0 `config.json` the graph reads.
#[derive(Clone, Debug)]
pub struct Dory2Config {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: Vec<LayerKind>,
    /// Layers `[0, n_input)` run once, the next `n_recurrent` run every loop,
    /// the rest run once.
    pub n_input: usize,
    pub n_recurrent: usize,
    /// Loops the release runs by default (Marlin-4B-Dory is evaluated at 2).
    pub loops: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub gdp_value_heads: usize,
    pub gdp_value_dim: usize,
    pub gdp_key_heads: usize,
    pub gdp_key_dim: usize,
    pub conv_kernel: usize,
    /// Delta-rule updates per token.
    pub householder: usize,
    pub cond_dim: usize,
    pub max_loops: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
    pub eps: f32,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

impl Dory2Config {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        if v["model_type"].as_str() != Some("dory2") {
            bail!("dory2: model_type is {}", v["model_type"]);
        }
        let n = |k: &str| {
            v[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("dory2: config has no {k}"))
        };
        if v["hidden_act"].as_str() != Some("relu2") {
            bail!("dory2: hidden_act {} (only relu2)", v["hidden_act"]);
        }
        if v["tie_word_embeddings"].as_bool() == Some(true) {
            bail!("dory2: the release has an untied head; tied embeddings are not wired");
        }
        if let Some(mode) = v["recurrent_kv_cache_mode"].as_str()
            && mode != "per_loop"
        {
            bail!("dory2: recurrent_kv_cache_mode {mode} (only per_loop)");
        }
        let layers = v["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("dory2: config has no layer_types"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("linear_attention") => Ok(LayerKind::Gdp),
                Some("full_attention") => Ok(LayerKind::Attention),
                Some("mlp") => Ok(LayerKind::Mlp),
                _ => Err(anyhow!("dory2: layer type {t}")),
            })
            .collect::<Result<Vec<_>>>()?;
        let c = Self {
            vocab: n("vocab_size")?,
            hidden: n("hidden_size")?,
            intermediate: n("intermediate_size")?,
            n_input: n("n_input_layers")?,
            n_recurrent: n("n_recurrent_layers")?,
            loops: n("n_recurrent_loops")?,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            head_dim: n("head_dim")?,
            gdp_value_heads: n("linear_num_value_heads")?,
            gdp_value_dim: n("linear_value_head_dim")?,
            gdp_key_heads: n("linear_num_key_heads")?,
            gdp_key_dim: n("linear_key_head_dim")?,
            conv_kernel: n("linear_conv_kernel_dim")?,
            householder: n("linear_num_householder")?,
            cond_dim: n("loop_conditioning_hidden_size")?,
            max_loops: n("loop_conditioning_max_loops")?,
            adapter_rank: n("loop_adapter_rank")?,
            input_mixing: v["loop_input_mixing"].as_bool().unwrap_or(true),
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            bos: v["bos_token_id"].as_u64().map(|x| x as u32),
            eos: ids(&v["eos_token_id"]),
            layers,
        };
        let (total, n_output) = (n("num_hidden_layers")?, n("n_output_layers")?);
        if c.layers.len() != total || c.n_input + c.n_recurrent + n_output != total {
            bail!(
                "dory2: {} layer types, {} + {} + {n_output} layers, expected {total}",
                c.layers.len(),
                c.n_input,
                c.n_recurrent
            );
        }
        if c.n_recurrent == 0 || c.loops == 0 || c.max_loops == 0 || c.householder == 0 {
            bail!("dory2: loop, recurrent-layer and householder counts must be positive");
        }
        if !c.heads.is_multiple_of(c.kv_heads) || !c.gdp_value_heads.is_multiple_of(c.gdp_key_heads)
        {
            bail!("dory2: heads must group evenly over the key heads");
        }
        if c.gdp_value_dim > c.gdp_key_dim {
            bail!(
                "dory2: value heads wider ({}) than key heads ({}) are not wired",
                c.gdp_value_dim,
                c.gdp_key_dim
            );
        }
        if c.conv_kernel < 2 || !c.cond_dim.is_multiple_of(2) {
            bail!("dory2: conv kernel must be >= 2 and the conditioning size even");
        }
        Ok(c)
    }

    /// Width of the GDP output (all value heads).
    pub fn value_width(&self) -> usize {
        self.gdp_value_heads * self.gdp_value_dim
    }

    /// Width of one GDP key copy (all key heads).
    pub fn key_width(&self) -> usize {
        self.gdp_key_heads * self.gdp_key_dim
    }

    /// Channels of the GDP convolution: `m` values, `m` keys, the query.
    pub fn conv_width(&self) -> usize {
        self.householder * self.value_width() + (self.householder + 1) * self.key_width()
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Layer executions in one forward of `loops` loops.
    pub fn executions(&self, loops: usize) -> usize {
        self.layers.len() + (loops - 1) * self.n_recurrent
    }
}

/// Token ids of a config field that is a number, a list or null.
pub(crate) fn ids(v: &serde_json::Value) -> Vec<u32> {
    match v {
        serde_json::Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_u64())
            .map(|x| x as u32)
            .collect(),
        x => x.as_u64().map(|x| x as u32).into_iter().collect(),
    }
}

/// Every tensor of a checkpoint with configuration `c`, with its shape.
pub fn expected_tensors(c: &Dory2Config) -> Vec<(String, Vec<usize>)> {
    let (h, cd) = (c.hidden, c.cond_dim);
    let m = c.householder;
    let mut out: Vec<(String, Vec<usize>)> = vec![
        ("lm_head.weight".into(), vec![c.vocab, h]),
        ("model.embed_tokens.weight".into(), vec![c.vocab, h]),
        ("model.norm_f.weight".into(), vec![h]),
        (
            "model.loop_conditioner.mlp.0.weight".into(),
            vec![cd, 2 * cd],
        ),
        ("model.loop_conditioner.mlp.0.bias".into(), vec![cd]),
        ("model.loop_conditioner.mlp.2.weight".into(), vec![cd, cd]),
        ("model.loop_conditioner.mlp.2.bias".into(), vec![cd]),
        ("model.loop_seam.entry_norm.weight".into(), vec![h]),
        ("model.state_update.proj.weight".into(), vec![h, h]),
        ("model.state_update.proj.bias".into(), vec![h]),
        ("model.state_update.base_alpha_raw".into(), vec![h]),
    ];
    let head = |out: &mut Vec<(String, Vec<usize>)>, name: String, n: usize| {
        out.push((format!("{name}.weight"), vec![n, cd]));
        out.push((format!("{name}.bias"), vec![n]));
    };
    for s in ["entry_gamma", "entry_beta", "exit_gate"] {
        head(&mut out, format!("model.loop_seam.{s}"), h);
    }
    if c.input_mixing {
        head(&mut out, "model.loop_seam.input_mix".into(), h);
    }
    for (i, kind) in c.layers.iter().enumerate() {
        let p = format!("model.layers.{i}.");
        out.push((format!("{p}norm.weight"), vec![h]));
        let x = format!("{p}mixer.");
        match kind {
            LayerKind::Gdp => {
                let (vw, kw, vh) = (c.value_width(), c.key_width(), c.gdp_value_heads);
                for (name, rows) in [
                    ("z_proj", vw),
                    ("v_proj", m * vw),
                    ("k_proj", m * kw),
                    ("q_proj", kw),
                    ("b_proj", m * vh),
                    ("a_proj", vh),
                ] {
                    out.push((format!("{x}{name}.weight"), vec![rows, h]));
                }
                out.extend([
                    (
                        format!("{x}conv1d.weight"),
                        vec![c.conv_width(), 1, c.conv_kernel],
                    ),
                    (format!("{x}A_log"), vec![vh]),
                    (format!("{x}dt_bias"), vec![vh]),
                    (format!("{x}norm.weight"), vec![vw]),
                    (format!("{x}out_proj.weight"), vec![h, vw]),
                ]);
            }
            LayerKind::Attention => {
                let (qw, kv) = (c.heads * c.head_dim, c.kv_width());
                out.extend([
                    (format!("{x}q_proj.weight"), vec![qw, h]),
                    (format!("{x}k_proj.weight"), vec![kv, h]),
                    (format!("{x}v_proj.weight"), vec![kv, h]),
                    (format!("{x}o_proj.weight"), vec![h, qw]),
                ]);
            }
            LayerKind::Mlp => out.extend([
                (format!("{x}up_proj.weight"), vec![c.intermediate, h]),
                (format!("{x}down_proj.weight"), vec![h, c.intermediate]),
            ]),
        }
        if i >= c.n_input {
            let l = format!("{p}loop_conditioning.");
            for s in ["gamma_head", "beta_head", "gate_head"] {
                head(&mut out, format!("{l}{s}"), h);
            }
            if c.adapter_rank > 0 {
                head(&mut out, format!("{l}adapter_gate"), c.adapter_rank);
                out.push((format!("{l}down_proj.weight"), vec![c.adapter_rank, h]));
                out.push((format!("{l}up_proj.weight"), vec![h, c.adapter_rank]));
            }
        }
    }
    out
}
