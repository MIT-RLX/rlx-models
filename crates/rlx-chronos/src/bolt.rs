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

//! Chronos-Bolt: instance norm → patches → T5 encoder → one decoder token →
//! `[quantiles, prediction_length]`.
//!
//! ```text
//!   [value | observed] patches [B, N, 2p] → residual MLP → append [REG]    [B, S, D]
//!   encoder layer:  x += self_attention(norm x);  x += ffn(norm x)
//!   decoder token:  y += o(v(norm y));  y += cross_attention(norm y, x);  y += ffn(norm y)
//!   residual MLP(norm y) → quantiles, in the scale of the instance norm
//! ```

use std::path::Path;

use anyhow::{Result, bail, ensure};
use rlx_core::weight_map::WeightMap;
use rlx_ir::HirGraphExt;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{BoltConfig, ChronosConfig};
use crate::net::{Builder, Graphs, MAX_ROWS, Manifest, Mask, Weights, read_weights};
use crate::quantiles::sorted_quantile;
use crate::series::{Between, Forecast, LocScale, check_series, context_bucket, tail};

/// Score added to keys that must not be read.
const MASKED: f32 = -1e9;

/// `(rows, context patches)`.
type Dims = (usize, usize);

/// A Chronos-Bolt checkpoint on one device.
pub struct ChronosBolt {
    cfg: BoltConfig,
    weights: Weights,
    graphs: Graphs<Dims>,
    /// Round context patches up so that few shapes are compiled (default true). The
    /// forecast is the same up to float rounding.
    pub bucketing: bool,
}

impl ChronosBolt {
    /// A folder with `config.json` and `model.safetensors`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        match ChronosConfig::from_file(dir.join("config.json"))? {
            ChronosConfig::Bolt(c) => Self::from_weights(c, &mut read_weights(dir)?, device),
            ChronosConfig::V2(_) => bail!("{} is a Chronos-2 checkpoint", dir.display()),
        }
    }

    /// From tensors in memory (consumed).
    pub fn from_weights(cfg: BoltConfig, w: &mut WeightMap, device: Device) -> Result<Self> {
        let graphs = Graphs::new(device)?;
        // copies of shared.weight, and a head of plain T5 the reference ignores too
        let ignored = [
            "encoder.embed_tokens.weight",
            "decoder.embed_tokens.weight",
            "lm_head.weight",
        ];
        let weights = Weights::take(w, &manifest(&cfg), &unused_tensors(&cfg), &ignored)?;
        Ok(Self {
            cfg,
            weights,
            graphs,
            bucketing: true,
        })
    }

    pub fn config(&self) -> &BoltConfig {
        &self.cfg
    }

    pub fn device(&self) -> Device {
        self.graphs.device
    }

    /// Forecast each series `horizon` steps ahead, independently of the others. NaN marks
    /// a missing value.
    ///
    /// Beyond `prediction_length` steps every quantile path is appended to the context and
    /// forecast in turn, and the quantiles of all paths' quantiles are kept, as the
    /// reference does.
    pub fn predict<S: AsRef<[f32]>>(
        &mut self,
        series: &[S],
        horizon: usize,
    ) -> Result<Vec<Forecast>> {
        ensure!(horizon > 0, "horizon is 0");
        for (i, s) in series.iter().enumerate() {
            check_series(s.as_ref(), &format!("series {i}"))?;
        }
        let (nq, block) = (self.cfg.core.quantiles.len(), self.cfg.prediction_length);
        let keep = self.cfg.core.context_length;
        let rows: Vec<&[f32]> = series.iter().map(|s| tail(s.as_ref(), keep)).collect();
        // [series][quantile * block + step]
        let mut blocks = self.forward(&rows)?;
        let mut out: Vec<Vec<Vec<f32>>> = blocks
            .iter()
            .map(|b| b.chunks_exact(block).map(<[f32]>::to_vec).collect())
            .collect();
        let mut paths: Vec<Vec<f32>> = vec![];
        if horizon > block {
            paths = rows
                .iter()
                .flat_map(|r| std::iter::repeat_n(r.to_vec(), nq))
                .collect();
        }
        let mut done = block;
        while done < horizon {
            for (i, p) in paths.iter_mut().enumerate() {
                let q = i % nq;
                p.extend_from_slice(&blocks[i / nq][q * block..(q + 1) * block]);
                p.drain(..p.len().saturating_sub(keep));
            }
            let rows: Vec<&[f32]> = paths.iter().map(Vec::as_slice).collect();
            let samples = self.forward(&rows)?;
            for (s, b) in blocks.iter_mut().enumerate() {
                for t in 0..block {
                    let mut v: Vec<f32> = samples[s * nq..(s + 1) * nq]
                        .iter()
                        .flat_map(|p| (0..nq).map(move |q| p[q * block + t]))
                        .collect();
                    v.sort_by(f32::total_cmp);
                    for (q, &level) in self.cfg.core.quantiles.iter().enumerate() {
                        b[q * block + t] = sorted_quantile(&v, level);
                    }
                }
                for (o, b) in out[s].iter_mut().zip(b.chunks_exact(block)) {
                    o.extend_from_slice(b);
                }
            }
            done += block;
        }
        Ok(out
            .into_iter()
            .map(|q| Forecast {
                levels: self.cfg.core.quantiles.clone(),
                horizon,
                values: q.iter().flat_map(|v| &v[..horizon]).copied().collect(),
                between: Between::Sorted,
            })
            .collect())
    }

    /// One pass: `[quantiles, prediction_length]` per row, in the units of the row.
    fn forward(&mut self, rows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(MAX_ROWS) {
            out.extend(self.forward_chunk(chunk)?);
        }
        Ok(out)
    }

    fn forward_chunk(&mut self, rows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let p = self.cfg.core.patch_size;
        let longest = rows.iter().map(|r| r.len()).max().unwrap_or(1);
        let mut n = longest.div_ceil(p);
        if self.bucketing {
            n = context_bucket(n, self.cfg.core.max_context_patches());
        }
        let b = rows.len();
        let s = n + usize::from(self.cfg.use_reg_token);
        let mut patches = vec![0f32; b * n * 2 * p];
        let mut keys = vec![0f32; b * s];
        let mut norms = Vec::with_capacity(b);
        for (i, row) in rows.iter().enumerate() {
            let norm = LocScale::of(row);
            let patches = &mut patches[i * n * 2 * p..][..n * 2 * p];
            let keys = &mut keys[i * s..][..s];
            // right-aligned: missing steps on the left are padding
            for (t, &v) in row.iter().enumerate().filter(|(_, v)| !v.is_nan()) {
                let at = n * p - row.len() + t;
                let patch = at / p * 2 * p + at % p;
                patches[patch] = norm.normalize(v, false);
                patches[patch + p] = 1.0;
                keys[at / p] = 1.0;
            }
            keys[n..].fill(1.0);
            ensure!(
                keys.contains(&1.0),
                "a series without observations needs a model with a [REG] token"
            );
            norms.push(norm);
        }
        let bias: Vec<f32> = keys
            .iter()
            .map(|&k| if k > 0.0 { 0.0 } else { MASKED })
            .collect();
        let (cfg, weights) = (&self.cfg, &self.weights);
        let y = self.graphs.run(
            (b, n),
            &[("patches", &patches), ("keys", &keys), ("key_bias", &bias)],
            |device| build(cfg, weights, (b, n), device),
        )?;
        let per = cfg.core.quantiles.len() * cfg.prediction_length;
        ensure!(y.len() == b * per, "{} outputs for {b} rows", y.len());
        Ok(y.chunks_exact(per)
            .zip(norms)
            .map(|(y, norm)| y.iter().map(|&v| norm.restore(v, false)).collect())
            .collect())
    }
}

fn manifest(c: &BoltConfig) -> Manifest {
    let (d, ff) = (c.core.d_model, c.core.d_ff);
    let mut m = Manifest::default();
    m.add("shared.weight", &[1 + usize::from(c.use_reg_token), d]);
    m.residual_block("input_patch_embedding", 2 * c.core.patch_size, ff, d);
    let out = c.core.quantiles.len() * c.prediction_length;
    m.residual_block("output_patch_embedding", d, ff, out);
    for (stack, layers) in [
        ("encoder", c.core.num_layers),
        ("decoder", c.num_decoder_layers),
    ] {
        m.add(format!("{stack}.final_layer_norm.weight"), &[d]);
        let buckets = c.relative_attention_num_buckets;
        m.add(
            format!("{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
            &[buckets, c.core.num_heads],
        );
        for i in 0..layers {
            let key = format!("{stack}.block.{i}.layer");
            let mut sub = 0;
            m.attention(&format!("{key}.0.SelfAttention"), &c.core);
            if stack == "decoder" {
                sub = 1;
                m.attention(&format!("{key}.1.EncDecAttention"), &c.core);
            }
            m.mlp(&format!("{key}.{}.DenseReluDense", sub + 1), &c.core);
            for j in 0..=sub + 1 {
                m.add(format!("{key}.{j}.layer_norm.weight"), &[d]);
            }
        }
    }
    m
}

/// Tensors that are checked but not used: the decoder runs on a single token, so its
/// self-attention has one key, whose softmax is 1 for any query, key and position bias.
pub fn unused_tensors(c: &BoltConfig) -> Vec<String> {
    let mut v =
        vec!["decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight".to_string()];
    for i in 0..c.num_decoder_layers {
        for p in ["q", "k"] {
            v.push(format!(
                "decoder.block.{i}.layer.0.SelfAttention.{p}.weight"
            ));
        }
    }
    v
}

/// T5's bucket of the offset `key - query`, for attention in both directions.
fn relative_position_bucket(offset: i64, buckets: usize, max_distance: usize) -> usize {
    let half = buckets / 2;
    let exact = half / 2;
    let n = offset.unsigned_abs() as usize;
    let b = if n < exact {
        n
    } else {
        let far = (n as f32 / exact as f32).ln()
            / ((max_distance as f64 / exact as f64).ln() as f32)
            * (half - exact) as f32;
        (exact + far as usize).min(half - 1)
    };
    if offset > 0 { half + b } else { b }
}

/// `[1, heads, s, s]` from the `[buckets, heads]` table.
fn position_bias(c: &BoltConfig, table: &[f32], s: usize) -> Vec<f32> {
    let heads = c.core.num_heads;
    let mut out = vec![0f32; heads * s * s];
    for q in 0..s {
        for k in 0..s {
            let row = relative_position_bucket(
                k as i64 - q as i64,
                c.relative_attention_num_buckets,
                c.relative_attention_max_distance,
            );
            for h in 0..heads {
                out[(h * s + q) * s + k] = table[row * heads + h];
            }
        }
    }
    out
}

fn build(c: &BoltConfig, weights: &Weights, dims: Dims, device: Device) -> Result<CompiledGraph> {
    let (b, n) = dims;
    let (d, p, heads) = (c.core.d_model, c.core.patch_size, c.core.num_heads);
    let s = n + usize::from(c.use_reg_token);
    let mut g = Builder::new("chronos_bolt", &c.core, weights);
    let patches = g.input("patches", &[b, n, 2 * p]);
    let keys = g.input("keys", &[b, s]);
    let key_bias = g.input("key_bias", &[b, 1, 1, s]);

    let mut x = g.residual_block(patches, "input_patch_embedding");
    let special = weights.data("shared.weight");
    if c.use_reg_token {
        let reg = g.constant("reg_token", special[d..2 * d].to_vec(), &[1, 1, d]);
        let reg = g.g().expand_(reg, vec![b as i64, 1, d as i64]);
        x = g.g().concat_(vec![x, reg], 1);
    }
    let table = "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight";
    let bias = position_bias(c, weights.data(table), s);
    let bias = g.constant("position_bias", bias, &[1, heads, s, s]);
    let bias = g.g().add(bias, key_bias);
    for i in 0..c.core.num_layers {
        let key = format!("encoder.block.{i}.layer");
        let h = g.norm(x, &format!("{key}.0.layer_norm"));
        let name = format!("{key}.0.SelfAttention");
        let h = g.attention(h, h, &name, Mask::Bias(bias), None);
        x = g.g().add(x, h);
        x = g.feed_forward(
            x,
            &format!("{key}.1.layer_norm"),
            &format!("{key}.1.DenseReluDense"),
        );
    }
    let x = g.norm(x, "encoder.final_layer_norm");

    let start = c.decoder_start_token_id * d;
    let start = g.constant(
        "decoder_start",
        special[start..start + d].to_vec(),
        &[1, 1, d],
    );
    let mut y = g.g().expand_(start, vec![b as i64, 1, d as i64]);
    for i in 0..c.num_decoder_layers {
        let key = format!("decoder.block.{i}.layer");
        let h = g.norm(y, &format!("{key}.0.layer_norm"));
        let h = g.attention_to_self(h, &format!("{key}.0.SelfAttention"));
        y = g.g().add(y, h);
        let h = g.norm(y, &format!("{key}.1.layer_norm"));
        let name = format!("{key}.1.EncDecAttention");
        let h = g.attention(h, x, &name, Mask::Keys(keys), None);
        y = g.g().add(y, h);
        y = g.feed_forward(
            y,
            &format!("{key}.2.layer_norm"),
            &format!("{key}.2.DenseReluDense"),
        );
    }
    let y = g.norm(y, "decoder.final_layer_norm");
    let y = g.residual_block(y, "output_patch_embedding");
    g.compile(y, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_match_t5() {
        // transformers' _relative_position_bucket(bidirectional=True, 32, 128)
        let want = [
            (0, 0),
            (1, 17),
            (-1, 1),
            (7, 23),
            (8, 24),
            (-8, 8),
            (15, 25),
            (16, 26),
            (-16, 10),
            (100, 31),
            (-127, 15),
            (300, 31),
        ];
        for (offset, b) in want {
            assert_eq!(relative_position_bucket(offset, 32, 128), b, "{offset}");
        }
    }
}
