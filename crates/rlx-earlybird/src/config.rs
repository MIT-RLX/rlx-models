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

//! `config.json` of a `moonshine_streaming` checkpoint.

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::Value;

/// Causal conv kernel and stride of the front end (fixed by the architecture).
pub(crate) const CONV_K: usize = 5;
pub(crate) const CONV_STRIDE: usize = 2;
/// 5 ms feature frames per encoder frame.
pub(crate) const FRAMES_PER_TOKEN: usize = CONV_STRIDE * CONV_STRIDE;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub enc_hidden: usize,
    pub enc_layers: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_ff: usize,
    /// Per encoder layer: frames a query sees back (itself included) and ahead.
    pub windows: Vec<(usize, usize)>,
    /// Samples per feature frame (80, 5 ms).
    pub frame_len: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub vocab: usize,
    pub max_positions: usize,
    pub rope_theta: f32,
    /// Leading dimensions of each head that rotate.
    pub n_rot: usize,
    pub bos: u32,
    pub eos: u32,
}

impl Config {
    pub fn from_json(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        let e = &v["encoder_config"];
        let num = |v: &Value, k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("earlybird: config.json has no {k}"))
        };
        let want = |v: &Value, k: &str, ok: &[&str]| -> Result<()> {
            match v[k].as_str() {
                Some(s) if ok.contains(&s) => Ok(()),
                _ => bail!("earlybird: {k} is {}, supported: {ok:?}", v[k]),
            }
        };
        want(&v, "model_type", &["moonshine_streaming"])?;
        want(&v, "hidden_act", &["silu"])?;
        want(e, "hidden_act", &["gelu"])?;
        for (w, side) in [(&v, "decoder"), (e, "encoder")] {
            ensure!(
                w["attention_bias"].as_bool() != Some(true),
                "earlybird: {side} attention_bias is not supported"
            );
            ensure!(
                num(w, "num_key_value_heads")? == num(w, "num_attention_heads")?,
                "earlybird: grouped-query {side} attention is not supported"
            );
        }
        ensure!(
            v["pad_head_dim_to_multiple_of"].is_null(),
            "earlybird: pad_head_dim_to_multiple_of is not supported"
        );
        let rope = &v["rope_parameters"];
        want(rope, "rope_type", &["default"])?;
        let head_dim = num(&v, "head_dim")?;
        let rot = rope["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let n_rot = (head_dim as f64 * rot) as usize;
        ensure!(
            n_rot > 0 && n_rot <= head_dim && n_rot.is_multiple_of(2),
            "earlybird: partial_rotary_factor {rot} gives {n_rot} of {head_dim} dimensions"
        );
        let windows = e["sliding_windows"]
            .as_array()
            .ok_or_else(|| anyhow!("earlybird: config.json has no sliding_windows"))?
            .iter()
            .map(|w| match (w[0].as_u64(), w[1].as_u64()) {
                (Some(b), Some(a)) if b > 0 => Ok((b as usize, (a as usize).saturating_sub(1))),
                _ => bail!("earlybird: bad sliding window {w}"),
            })
            .collect::<Result<Vec<_>>>()?;
        let samples = e["sample_rate"].as_f64().unwrap_or(16_000.0)
            * e["frame_ms"].as_f64().unwrap_or(5.0)
            / 1000.0;
        let id = |k: &str, default: u64| v[k].as_u64().unwrap_or(default) as u32;
        let cfg = Self {
            enc_hidden: num(e, "hidden_size")?,
            enc_layers: num(e, "num_hidden_layers")?,
            enc_heads: num(e, "num_attention_heads")?,
            enc_head_dim: num(e, "head_dim")?,
            enc_ff: num(e, "intermediate_size")?,
            windows,
            frame_len: samples.round() as usize,
            hidden: num(&v, "hidden_size")?,
            layers: num(&v, "num_hidden_layers")?,
            heads: num(&v, "num_attention_heads")?,
            head_dim,
            ff: num(&v, "intermediate_size")?,
            vocab: num(&v, "vocab_size")?,
            max_positions: num(&v, "max_position_embeddings")?,
            rope_theta: rope["rope_theta"].as_f64().unwrap_or(10_000.0) as f32,
            n_rot,
            bos: id("decoder_start_token_id", 1),
            eos: id("eos_token_id", 2),
        };
        ensure!(
            cfg.windows.len() == cfg.enc_layers && cfg.enc_layers > 0 && cfg.layers > 0,
            "earlybird: {} sliding windows for {} encoder layers",
            cfg.windows.len(),
            cfg.enc_layers
        );
        ensure!(
            cfg.frame_len > 0 && 1280usize.is_multiple_of(cfg.frame_len * FRAMES_PER_TOKEN),
            "earlybird: frames of {} samples do not divide an 80 ms step",
            cfg.frame_len
        );
        // Far above any real model: a damaged file must not decide what is allocated.
        let sizes = [
            ("num_hidden_layers", cfg.layers.max(cfg.enc_layers), 1 << 6),
            ("num_attention_heads", cfg.heads.max(cfg.enc_heads), 1 << 8),
            ("head_dim", cfg.head_dim.max(cfg.enc_head_dim), 1 << 12),
            ("hidden_size", cfg.hidden.max(cfg.enc_hidden), 1 << 14),
            ("intermediate_size", cfg.ff.max(cfg.enc_ff), 1 << 16),
            ("vocab_size", cfg.vocab, 1 << 20),
            ("max_position_embeddings", cfg.max_positions, 1 << 16),
        ];
        let windows = cfg.windows.iter().flat_map(|&(b, a)| [b, a]);
        for (name, n, max) in sizes
            .into_iter()
            .chain(windows.map(|n| ("sliding_windows", n, 1 << 16)))
        {
            ensure!(n <= max, "earlybird: {name} is {n}, at most {max} expected");
        }
        ensure!(
            (cfg.bos as usize) < cfg.vocab && (cfg.eos as usize) < cfg.vocab,
            "earlybird: special token ids outside the vocabulary"
        );
        Ok(cfg)
    }
}
