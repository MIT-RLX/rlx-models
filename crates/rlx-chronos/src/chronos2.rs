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

//! Chronos-2: an encoder over context and future patches whose layers attend along time
//! and across the series of a group.
//!
//! ```text
//!   [time | value | observed] patches: N of the context, [REG], M of the future    [B, S, D]
//!   layer:  x += time_attention(norm x)      over S, with RoPE
//!           x += group_attention(norm x)     over the series of a group, per patch
//!           x += ffn(norm x)
//!   residual MLP(norm x[last M]) → quantiles, in the scale of the instance norm
//! ```
//!
//! The reference attends over the whole batch and masks other groups. Here a batch is
//! `[groups, slots]` with unused slots masked, so attention only ever covers one group.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::weight_map::WeightMap;
use rlx_ir::HirGraphExt;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Chronos2Config, ChronosConfig};
use crate::net::{Builder, Graphs, MAX_ROWS, Manifest, Mask, Weights, read_weights};
use crate::quantiles::{level_index, level_mass, weighted_quantiles};
use crate::series::{Between, Forecast, LocScale, check_series, context_bucket, tail};

/// Levels whose paths are followed beyond the trained horizon.
const ROLLOUT_LEVELS: [f64; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

/// Series forecast together. All are aligned at their last step; NaN marks a missing value.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Task {
    /// Series to forecast.
    pub targets: Vec<Vec<f32>>,
    /// Series known only up to now.
    pub past_covariates: Vec<Vec<f32>>,
    /// Series also known over the horizon.
    pub known_covariates: Vec<KnownCovariate>,
}

/// A covariate with its values over the horizon.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KnownCovariate {
    pub past: Vec<f32>,
    /// One value per step of the horizon.
    pub future: Vec<f32>,
}

impl Task {
    pub fn univariate(target: impl Into<Vec<f32>>) -> Self {
        Self::multivariate(vec![target.into()])
    }

    pub fn multivariate(targets: Vec<Vec<f32>>) -> Self {
        Self {
            targets,
            ..Self::default()
        }
    }

    fn check(&self, horizon: usize) -> Result<()> {
        ensure!(!self.targets.is_empty(), "no target");
        let len = self.targets[0].len();
        let known = self.known_covariates.iter().map(|k| &k.past);
        for (what, x) in (self.targets.iter().map(|x| ("a target", x)))
            .chain(self.past_covariates.iter().map(|x| ("a past covariate", x)))
            .chain(known.map(|x| ("a known covariate", x)))
        {
            check_series(x, what)?;
            ensure!(
                x.len() == len,
                "{what} has {} steps, the first target {len}",
                x.len()
            );
        }
        for k in &self.known_covariates {
            check_series(&k.future, "the future of a known covariate")?;
            ensure!(
                k.future.len() == horizon,
                "a known covariate has {} future steps, the horizon is {horizon}",
                k.future.len()
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct PredictOptions {
    /// Use at most this many past steps (default and upper limit: the model's
    /// `context_length`).
    pub context_length: Option<usize>,
    /// Let all tasks of the call inform each other, as one group.
    pub cross_learning: bool,
}

/// One series of a group: its past, and its future where known (NaN elsewhere).
#[derive(Clone)]
struct Row {
    past: Vec<f32>,
    future: Vec<f32>,
}

/// Rows that attend to each other.
type Group = Vec<Row>;

#[derive(Clone, Copy, PartialEq)]
struct Dims {
    groups: usize,
    slots: usize,
    context: usize,
    future: usize,
}

/// A Chronos-2 checkpoint on one device.
pub struct Chronos2 {
    cfg: Chronos2Config,
    weights: Weights,
    graphs: Graphs<Dims>,
    /// Round context patches up so that few shapes are compiled (default true). The
    /// forecast is the same up to float rounding.
    pub bucketing: bool,
}

impl Chronos2 {
    /// A folder with `config.json` and `model.safetensors`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        match ChronosConfig::from_file(dir.join("config.json"))? {
            ChronosConfig::V2(c) => Self::from_weights(c, &mut read_weights(dir)?, device),
            ChronosConfig::Bolt(_) => bail!("{} is a Chronos-Bolt checkpoint", dir.display()),
        }
    }

    /// From tensors in memory (consumed).
    pub fn from_weights(cfg: Chronos2Config, w: &mut WeightMap, device: Device) -> Result<Self> {
        Ok(Self {
            graphs: Graphs::new(device)?,
            weights: Weights::take(w, &manifest(&cfg), &[], &[])?,
            cfg,
            bucketing: true,
        })
    }

    pub fn config(&self) -> &Chronos2Config {
        &self.cfg
    }

    pub fn device(&self) -> Device {
        self.graphs.device
    }

    /// Forecast the targets of each task `horizon` steps ahead: one [`Forecast`] per
    /// target, in order.
    ///
    /// Beyond `max_output_patches` patches the 0.1 … 0.9 quantile paths are appended to the
    /// context and forecast in turn, and the quantiles of the weighted mixture are kept,
    /// as the reference does.
    pub fn predict(
        &mut self,
        tasks: &[Task],
        horizon: usize,
        opts: &PredictOptions,
    ) -> Result<Vec<Vec<Forecast>>> {
        ensure!(horizon > 0, "horizon is 0");
        ensure!(opts.context_length != Some(0), "context_length is 0");
        let model_context = self.cfg.core.context_length;
        let keep = opts.context_length.unwrap_or(model_context);
        let keep = keep.min(model_context);
        let mut groups: Vec<Group> = vec![];
        for (i, task) in tasks.iter().enumerate() {
            task.check(horizon).with_context(|| format!("task {i}"))?;
            let unknown = || vec![f32::NAN; horizon];
            let past = task.targets.iter().chain(&task.past_covariates);
            let mut group: Group = past
                .map(|x| Row {
                    past: tail(x, keep).to_vec(),
                    future: unknown(),
                })
                .collect();
            group.extend(task.known_covariates.iter().map(|k| Row {
                past: tail(&k.past, keep).to_vec(),
                future: k.future.clone(),
            }));
            groups.push(group);
        }
        let sizes: Vec<usize> = groups.iter().map(Vec::len).collect();
        if opts.cross_learning && !groups.is_empty() {
            groups = vec![groups.into_iter().flatten().collect()];
        }

        // [row][quantile][step], rows of all groups in order
        let mut rows = self.predict_groups(groups, horizon)?.into_iter();
        let mut out = Vec::with_capacity(tasks.len());
        for (task, size) in tasks.iter().zip(sizes) {
            let all: Vec<Vec<Vec<f32>>> = rows.by_ref().take(size).collect();
            let targets = all.into_iter().take(task.targets.len());
            out.push(
                targets
                    .map(|q| Forecast {
                        levels: self.cfg.core.quantiles.clone(),
                        horizon,
                        values: q.iter().flat_map(|v| &v[..horizon]).copied().collect(),
                        between: Between::Linear,
                    })
                    .collect(),
            );
        }
        Ok(out)
    }

    /// Quantile paths `[row][quantile][>= horizon]`.
    fn predict_groups(&mut self, groups: Vec<Group>, horizon: usize) -> Result<Vec<Vec<Vec<f32>>>> {
        let (p, max) = (self.cfg.core.patch_size, self.cfg.max_output_patches);
        let levels = self.cfg.core.quantiles.clone();
        let patches = |left: usize| left.div_ceil(p).min(max);
        let mut last = self.forward(&groups, patches(horizon))?;
        let mut out = last.clone();
        let mut done = patches(horizon) * p;
        if done >= horizon {
            return Ok(out);
        }

        let followed: Vec<usize> = ROLLOUT_LEVELS
            .iter()
            .map(|&l| {
                level_index(&levels, l)
                    .with_context(|| format!("a long horizon needs the {l} quantile"))
            })
            .collect::<Result<_>>()?;
        let keep = self.cfg.core.context_length;
        ensure!(
            max * p <= keep,
            "rolling out {} steps at a time needs a longer context than {keep}",
            max * p
        );
        let np = followed.len();
        let (outer, inner) = (level_mass(&ROLLOUT_LEVELS), level_mass(&levels));
        // group g becomes groups g * np .. (g + 1) * np, one per path
        let mut paths: Vec<Group> = groups
            .into_iter()
            .flat_map(|g| std::iter::repeat_n(g, np))
            .collect();
        while done < horizon {
            let mut first = 0; // row of the group in `last`
            for (g, path) in paths.iter_mut().enumerate() {
                let q = followed[g % np];
                for (i, row) in path.iter_mut().enumerate() {
                    let step = &last[first + i][q];
                    // known future values replace the forecast ones
                    let known: Vec<f32> = row.future.drain(..step.len()).collect();
                    let next = step.iter().zip(known);
                    row.past
                        .extend(next.map(|(&y, k)| if k.is_nan() { y } else { k }));
                    row.past.drain(..row.past.len().saturating_sub(keep));
                }
                if g % np == np - 1 {
                    first += path.len();
                }
            }
            let m = patches(horizon - done);
            let samples = self.forward(&paths, m)?;
            let mut at = 0; // row of the group's first path in `samples`
            let mut row = 0;
            for path in paths.chunks_exact(np) {
                let size = path[0].len();
                for i in 0..size {
                    let mut next = vec![Vec::with_capacity(m * p); levels.len()];
                    for t in 0..m * p {
                        let mut mix: Vec<(f32, f32)> = (0..np)
                            .flat_map(|a| {
                                let y = &samples[at + a * size + i];
                                let w = outer[a];
                                y.iter().zip(&inner).map(move |(y, v)| (y[t], w * v))
                            })
                            .collect();
                        let q = weighted_quantiles(&mut mix, &levels);
                        next.iter_mut().zip(q).for_each(|(n, v)| n.push(v));
                    }
                    for (o, n) in out[row].iter_mut().zip(&next) {
                        o.extend_from_slice(n);
                    }
                    last[row] = next;
                    row += 1;
                }
                at += np * size;
            }
            done += m * p;
        }
        Ok(out)
    }

    /// One pass over `m` future patches: `[quantile][m * patch]` for every row of every
    /// group, in the units of the row.
    fn forward(&mut self, groups: &[Group], m: usize) -> Result<Vec<Vec<Vec<f32>>>> {
        let mut out = vec![];
        let mut start = 0;
        while start < groups.len() {
            let (mut end, mut slots) = (start, 0);
            while end < groups.len() {
                let s = slots.max(groups[end].len());
                if end > start && s * (end + 1 - start) > MAX_ROWS {
                    break;
                }
                slots = s;
                end += 1;
            }
            self.forward_chunk(&groups[start..end], slots, m, &mut out)?;
            start = end;
        }
        Ok(out)
    }

    fn forward_chunk(
        &mut self,
        groups: &[Group],
        slots: usize,
        m: usize,
        out: &mut Vec<Vec<Vec<f32>>>,
    ) -> Result<()> {
        let (p, arcsinh) = (self.cfg.core.patch_size, self.cfg.use_arcsinh);
        let longest = groups.iter().flatten().map(|r| r.past.len()).max();
        let mut n = longest.unwrap_or(1).div_ceil(p);
        if self.bucketing {
            n = context_bucket(n, self.cfg.core.max_context_patches());
        }
        let dims = Dims {
            groups: groups.len(),
            slots,
            context: n,
            future: m,
        };
        let (b, s) = (dims.groups * slots, n + 1 + m);
        let width = 3 * p;
        let mut patches = vec![0f32; b * (n + m) * width];
        // time index of every step, 0 at the first future one
        for (i, patch) in patches.chunks_exact_mut(width).enumerate() {
            let first = (i % (n + m)) as f32 * p as f32 - (n * p) as f32;
            for (t, v) in patch[..p].iter_mut().enumerate() {
                *v = (first + t as f32) / self.cfg.time_encoding_scale as f32;
            }
        }
        let mut time_keys = vec![0f32; b * s];
        for keys in time_keys.chunks_exact_mut(s) {
            keys[n..].fill(1.0);
        }
        // [group, patch, slot]
        let mut group_keys = vec![0f32; b * s];
        let mut norms = vec![];
        for (g, group) in groups.iter().enumerate() {
            for (slot, row) in group.iter().enumerate() {
                let r = g * slots + slot;
                let norm = LocScale::of(&row.past);
                let patches = &mut patches[r * (n + m) * width..][..(n + m) * width];
                let keys = &mut time_keys[r * s..][..s];
                let mut put = |at: usize, v: f32| {
                    let i = at / p * width + p + at % p;
                    patches[i] = norm.normalize(v, arcsinh);
                    patches[i + p] = 1.0;
                };
                let seen = |x: &(usize, &f32)| !x.1.is_nan();
                for (t, &v) in row.past.iter().enumerate().filter(seen) {
                    let at = n * p - row.past.len() + t;
                    put(at, v);
                    keys[at / p] = 1.0;
                }
                for (t, &v) in row.future.iter().take(m * p).enumerate().filter(seen) {
                    put(n * p + t, v);
                }
                for (t, &k) in keys.iter().enumerate() {
                    group_keys[(g * s + t) * slots + slot] = k;
                }
                norms.push((r, norm));
            }
        }
        // A patch no series of the group observed is read by nothing, but its attention
        // still needs a key to stay finite.
        for keys in group_keys.chunks_exact_mut(slots) {
            if !keys.contains(&1.0) {
                keys[0] = 1.0;
            }
        }
        let mut inputs: Vec<(&str, &[f32])> = vec![("patches", &patches), ("keys", &time_keys)];
        if slots > 1 {
            inputs.push(("group_keys", &group_keys));
        }
        let (cfg, weights) = (&self.cfg, &self.weights);
        let y = self
            .graphs
            .run(dims, &inputs, |d| build(cfg, weights, dims, d))?;
        let nq = cfg.core.quantiles.len();
        ensure!(
            y.len() == b * m * nq * p,
            "{} outputs for {b} rows",
            y.len()
        );
        // [row, patch, quantile, step]
        for (r, norm) in norms {
            let y = &y[r * m * nq * p..][..m * nq * p];
            let level = |q: usize| {
                (0..m * p)
                    .map(|t| norm.restore(y[(t / p * nq + q) * p + t % p], arcsinh))
                    .collect()
            };
            out.push((0..nq).map(level).collect());
        }
        Ok(())
    }
}

fn manifest(c: &Chronos2Config) -> Manifest {
    let (d, ff, p) = (c.core.d_model, c.core.d_ff, c.core.patch_size);
    let mut m = Manifest::default();
    m.add("shared.weight", &[2, d]);
    m.residual_block("input_patch_embedding", 3 * p, ff, d);
    m.residual_block("output_patch_embedding", d, ff, c.core.quantiles.len() * p);
    m.add("encoder.final_layer_norm.weight", &[d]);
    for i in 0..c.core.num_layers {
        let key = format!("encoder.block.{i}.layer");
        m.attention(&format!("{key}.0.self_attention"), &c.core);
        m.attention(&format!("{key}.1.self_attention"), &c.core);
        m.mlp(&format!("{key}.2.mlp"), &c.core);
        for j in 0..3 {
            m.add(format!("{key}.{j}.layer_norm.weight"), &[d]);
        }
    }
    m
}

/// `[s, d_kv / 2]` cos and sin of RoPE at positions `0..s`.
fn rope_tables(c: &Chronos2Config, s: usize) -> (Vec<f32>, Vec<f32>) {
    let d = c.core.d_kv;
    (0..s)
        .flat_map(|t| (0..d / 2).map(move |i| (t, i)))
        .map(|(t, i)| {
            let freq = 1.0 / c.rope_theta.powf((2 * i) as f32 / d as f32);
            let a = t as f32 * freq;
            (a.cos(), a.sin())
        })
        .unzip()
}

fn build(
    c: &Chronos2Config,
    weights: &Weights,
    dims: Dims,
    device: Device,
) -> Result<CompiledGraph> {
    let Dims {
        groups,
        slots,
        context: n,
        future: m,
    } = dims;
    let (b, s) = (groups * slots, n + 1 + m);
    let (d, half) = (c.core.d_model, c.core.d_kv / 2);
    let int = |v: &[usize]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
    let mut g = Builder::new("chronos2", &c.core, weights);
    let patches = g.input("patches", &[b, n + m, 3 * c.core.patch_size]);
    let keys = g.input("keys", &[b, s]);
    let group_keys = (slots > 1).then(|| g.input("group_keys", &[groups * s, slots]));

    let x = g.residual_block(patches, "input_patch_embedding");
    let reg = weights.data("shared.weight")[d..].to_vec();
    let reg = g.constant("reg_token", reg, &[1, 1, d]);
    let reg = g.g().expand_(reg, int(&[b, 1, d]));
    let past = g.g().narrow_(x, 1, 0, n);
    let future = g.g().narrow_(x, 1, n, m);
    let mut x = g.g().concat_(vec![past, reg, future], 1);

    let (cos, sin) = rope_tables(c, s);
    let cos = g.constant("rope_cos", cos, &[s, half]);
    let sin = g.constant("rope_sin", sin, &[s, half]);
    for i in 0..c.core.num_layers {
        let key = format!("encoder.block.{i}.layer");
        let h = g.norm(x, &format!("{key}.0.layer_norm"));
        let name = format!("{key}.0.self_attention");
        let h = g.attention(h, h, &name, Mask::Keys(keys), Some((cos, sin)));
        x = g.g().add(x, h);

        let h = g.norm(x, &format!("{key}.1.layer_norm"));
        let name = format!("{key}.1.self_attention");
        let h = match group_keys {
            None => g.attention_to_self(h, &name),
            Some(keys) => {
                let h = g.g().reshape_(h, int(&[groups, slots, s, d]));
                let h = g.g().transpose_(h, vec![0, 2, 1, 3]);
                let h = g.g().reshape_(h, int(&[groups * s, slots, d]));
                let h = g.attention(h, h, &name, Mask::Keys(keys), None);
                let h = g.g().reshape_(h, int(&[groups, s, slots, d]));
                let h = g.g().transpose_(h, vec![0, 2, 1, 3]);
                g.g().reshape_(h, int(&[b, s, d]))
            }
        };
        x = g.g().add(x, h);
        x = g.feed_forward(x, &format!("{key}.2.layer_norm"), &format!("{key}.2.mlp"));
    }
    let y = g.g().narrow_(x, 1, n + 1, m);
    let y = g.norm(y, "encoder.final_layer_norm");
    let y = g.residual_block(y, "output_patch_embedding");
    g.compile(y, device)
}
