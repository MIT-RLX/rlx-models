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

//! `config.json` of the tokenizer and of the model.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};

/// The candle fields the networks see: open, high, low, close, volume, amount.
pub const FEATURES: usize = 6;

/// Context of a model that is not one of the published sizes.
const DEFAULT_CONTEXT: usize = 512;

/// Kronos-Tokenizer-2k or Kronos-Tokenizer-base.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_dim: usize,
    /// One more than the encoder has blocks: the published code counts so.
    pub n_enc_layers: usize,
    pub n_dec_layers: usize,
    /// Bits of the coarse token s1 and of the fine token s2.
    pub s1_bits: usize,
    pub s2_bits: usize,
    /// Of the training loss only; it tells the two published tokenizers apart.
    pub group_size: usize,
}

/// Kronos-mini, Kronos-small or Kronos-base.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_dim: usize,
    pub n_layers: usize,
    pub s1_bits: usize,
    pub s2_bits: usize,
    /// Trained time tables; otherwise the checkpoint holds sinusoidal ones.
    pub learn_te: bool,
}

/// The fields of a config, each of which must be taken.
struct Fields(Map<String, Value>);

impl Fields {
    fn parse(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text).context("parsing config.json")?;
        match v {
            Value::Object(m) => Ok(Self(m)),
            _ => anyhow::bail!("config.json is not an object"),
        }
    }

    fn take(&mut self, key: &str) -> Result<Value> {
        let v = self.0.remove(key);
        v.with_context(|| format!("config: {key} is missing"))
    }

    fn size(&mut self, key: &str, most: usize) -> Result<usize> {
        let v = self.take(key)?;
        let n = v.as_u64().and_then(|n| usize::try_from(n).ok());
        n.filter(|n| (1..=most).contains(n))
            .with_context(|| format!("config: {key} is {v}, expected 1 to {most}"))
    }

    /// Numbers that only training uses.
    fn training_only(&mut self, keys: &[&str]) -> Result<()> {
        for key in keys {
            let v = self.take(key)?;
            ensure!(v.is_number(), "config: {key} is {v}, expected a number");
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        let rest: Vec<_> = self.0.keys().collect();
        ensure!(rest.is_empty(), "config: unsupported options {rest:?}");
        Ok(())
    }
}

fn check_heads(d_model: usize, heads: usize) -> Result<()> {
    ensure!(
        d_model.is_multiple_of(2 * heads),
        "config: d_model {d_model} over {heads} heads leaves no even head width"
    );
    Ok(())
}

fn check_bits(s1: usize, s2: usize) -> Result<()> {
    ensure!(
        s1 == s2,
        "config: s1_bits {s1} and s2_bits {s2} differ; the published decoder splits the code in halves"
    );
    Ok(())
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

impl TokenizerConfig {
    pub fn from_json(text: &str) -> Result<Self> {
        let mut f = Fields::parse(text)?;
        let d_in = f.size("d_in", 1024)?;
        ensure!(
            d_in == FEATURES,
            "config: d_in is {d_in}; candles have {FEATURES} fields"
        );
        let c = Self {
            d_model: f.size("d_model", 1 << 16)?,
            n_heads: f.size("n_heads", 1 << 10)?,
            ff_dim: f.size("ff_dim", 1 << 18)?,
            n_enc_layers: f.size("n_enc_layers", 1 << 10)?,
            n_dec_layers: f.size("n_dec_layers", 1 << 10)?,
            s1_bits: f.size("s1_bits", 16)?,
            s2_bits: f.size("s2_bits", 16)?,
            group_size: f.size("group_size", 32)?,
        };
        f.training_only(&["beta", "gamma0", "gamma", "zeta"])?;
        f.training_only(&["ffn_dropout_p", "attn_dropout_p", "resid_dropout_p"])?;
        f.finish()?;
        check_heads(c.d_model, c.n_heads)?;
        check_bits(c.s1_bits, c.s2_bits)?;
        ensure!(
            c.code_bits().is_multiple_of(c.group_size),
            "config: group_size {} does not divide the {} bits of the code",
            c.group_size,
            c.code_bits()
        );
        Ok(c)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_json(&read(path)?).with_context(|| format!("in {}", path.display()))
    }

    /// Bits of a whole code.
    pub fn code_bits(&self) -> usize {
        self.s1_bits + self.s2_bits
    }
}

impl ModelConfig {
    pub fn from_json(text: &str) -> Result<Self> {
        let mut f = Fields::parse(text)?;
        let learn_te = f.take("learn_te")?;
        let c = Self {
            d_model: f.size("d_model", 1 << 16)?,
            n_heads: f.size("n_heads", 1 << 10)?,
            ff_dim: f.size("ff_dim", 1 << 18)?,
            n_layers: f.size("n_layers", 1 << 10)?,
            s1_bits: f.size("s1_bits", 16)?,
            s2_bits: f.size("s2_bits", 16)?,
            learn_te: learn_te
                .as_bool()
                .with_context(|| format!("config: learn_te is {learn_te}"))?,
        };
        f.training_only(&["ffn_dropout_p", "attn_dropout_p", "resid_dropout_p"])?;
        f.training_only(&["token_dropout_p"])?;
        f.finish()?;
        check_heads(c.d_model, c.n_heads)?;
        check_heads(c.d_model, crate::graph::SECOND_HEADS)?;
        check_bits(c.s1_bits, c.s2_bits)?;
        Ok(c)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_json(&read(path)?).with_context(|| format!("in {}", path.display()))
    }

    /// Codes of one level: `2^s1_bits`, and as many of s2.
    pub fn vocab(&self) -> usize {
        1 << self.s1_bits
    }

    /// The published size this is, with the context it was trained for and the
    /// `group_size` of its tokenizer. The checkpoints do not say either.
    fn published(&self) -> Option<(&'static str, usize, usize)> {
        match (self.d_model, self.n_layers) {
            (256, 4) => Some(("Kronos-mini", 2048, 5)),
            (512, 8) => Some(("Kronos-small", 512, 4)),
            (832, 12) => Some(("Kronos-base", 512, 4)),
            _ => None,
        }
    }

    /// Candles the model looks back on: 2048 for Kronos-mini, 512 for the others.
    pub fn context(&self) -> usize {
        self.published().map_or(DEFAULT_CONTEXT, |p| p.1)
    }

    /// Each published size speaks the codes of one tokenizer only, and the two have the
    /// same shapes.
    pub fn check_tokenizer(&self, t: &TokenizerConfig) -> Result<()> {
        ensure!(
            (self.s1_bits, self.s2_bits) == (t.s1_bits, t.s2_bits),
            "the model has codes of {}+{} bits, the tokenizer of {}+{}",
            self.s1_bits,
            self.s2_bits,
            t.s1_bits,
            t.s2_bits
        );
        if let Some((name, _, group)) = self.published() {
            let wanted = if group == 5 { "2k" } else { "base" };
            ensure!(
                t.group_size == group,
                "{name} belongs with Kronos-Tokenizer-{wanted}, and this is the other tokenizer"
            );
        }
        Ok(())
    }
}
