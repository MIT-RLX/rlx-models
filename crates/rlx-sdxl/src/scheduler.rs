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

//! Noise schedules and solvers, as the schedulers of diffusers: Euler, Euler ancestral,
//! DPM-Solver++ 2M and the one of latent consistency models.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_z_image::Generator;
use serde_json::{Map, Value};

use crate::config::get;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Euler,
    EulerAncestral,
    /// DPM-Solver++ 2M, midpoint.
    DpmPlusPlus,
    /// For LCM and its LoRAs.
    Lcm,
}

/// Which of the training's timesteps are used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spacing {
    Linspace,
    Leading,
    Trailing,
}

/// What the UNet predicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prediction {
    Noise,
    Velocity,
    Image,
}

/// The settings of a `scheduler_config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerConfig {
    pub solver: Solver,
    pub spacing: Spacing,
    pub prediction: Prediction,
    /// Karras' noise levels, for Euler and DPM-Solver++.
    pub karras: bool,
    /// Start from pure noise.
    pub zero_snr: bool,
    pub steps_offset: usize,
    /// Timesteps of the training.
    pub train_steps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    /// The square roots of the betas are evenly spaced, not the betas.
    pub scaled_betas: bool,
    /// End at the lowest noise of the training, not at none.
    pub end_at_min: bool,
    pub solver_order: usize,
    pub lower_order_final: bool,
    pub euler_at_final: bool,
    /// Steps LCM was distilled from.
    pub original_steps: usize,
    pub timestep_scaling: f32,
}

impl SchedulerConfig {
    /// Of Stable Diffusion XL.
    pub fn published() -> Self {
        Self {
            solver: Solver::Euler,
            spacing: Spacing::Leading,
            prediction: Prediction::Noise,
            karras: false,
            zero_snr: false,
            steps_offset: 1,
            train_steps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            scaled_betas: true,
            end_at_min: false,
            solver_order: 2,
            lower_order_final: true,
            euler_at_final: false,
            original_steps: 50,
            timestep_scaling: 10.0,
        }
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let context = || format!("reading {}", path.display());
        let text = std::fs::read_to_string(path).with_context(context)?;
        // The default of DPM-Solver++ as Python writes it, which is not JSON.
        let text = text.replace("-Infinity", "null");
        let j = serde_json::from_str(&text).with_context(context)?;
        Self::from_json(&j).with_context(|| path.display().to_string())
    }

    pub fn from_json(j: &Map<String, Value>) -> Result<Self> {
        let text = |key: &str| get(j, key).and_then(Value::as_str);
        let on = |key: &str, default: bool| get(j, key).map_or(default, |v| v == true);
        let number = |key: &str, default: f64| match get(j, key) {
            None => Ok(default),
            Some(v) => v
                .as_f64()
                .with_context(|| format!("{key} {v} is not a number")),
        };
        let count = |key: &str, default: usize| match get(j, key) {
            None => Ok(default),
            Some(v) => {
                let n = v.as_u64().filter(|&n| n <= 1_000_000);
                n.map(|n| n as usize)
                    .with_context(|| format!("{key} {v} is not a count"))
            }
        };
        for key in [
            "_class_name",
            "algorithm_type",
            "beta_schedule",
            "final_sigmas_type",
            "interpolation_type",
            "prediction_type",
            "solver_type",
            "timestep_spacing",
            "timestep_type",
        ] {
            if let Some(v) = get(j, key) {
                ensure!(v.is_string(), "{key} {v} is not a name");
            }
        }
        for key in [
            "clip_sample",
            "euler_at_final",
            "lower_order_final",
            "rescale_betas_zero_snr",
            "thresholding",
            "use_beta_sigmas",
            "use_dynamic_shifting",
            "use_exponential_sigmas",
            "use_flow_sigmas",
            "use_karras_sigmas",
            "use_lu_lambdas",
        ] {
            if let Some(v) = get(j, key) {
                ensure!(v.is_boolean(), "{key} {v} is neither true nor false");
            }
        }
        let solver = match text("_class_name") {
            Some("EulerDiscreteScheduler") => Solver::Euler,
            Some("EulerAncestralDiscreteScheduler") => Solver::EulerAncestral,
            Some("DPMSolverMultistepScheduler") => Solver::DpmPlusPlus,
            Some("LCMScheduler") => Solver::Lcm,
            other => bail!(
                "scheduler {other:?} is not supported (EulerDiscreteScheduler, \
                 EulerAncestralDiscreteScheduler, DPMSolverMultistepScheduler and LCMScheduler are)"
            ),
        };
        for key in [
            "use_exponential_sigmas",
            "use_beta_sigmas",
            "use_lu_lambdas",
            "use_flow_sigmas",
            "use_dynamic_shifting",
            "thresholding",
        ] {
            ensure!(!on(key, false), "{key} is not supported");
        }
        // The other schedulers do not read it.
        ensure!(
            solver != Solver::Lcm || !on("clip_sample", false),
            "clip_sample is not supported"
        );
        for key in ["trained_betas", "sigma_min", "sigma_max", "variance_type"] {
            ensure!(get(j, key).is_none(), "{key} is not supported");
        }
        for (key, value) in [
            ("algorithm_type", "dpmsolver++"),
            ("solver_type", "midpoint"),
            ("interpolation_type", "linear"),
            ("timestep_type", "discrete"),
        ] {
            let v = text(key).unwrap_or(value);
            ensure!(v == value, "{key} {v} is not supported, only {value}");
        }
        let lcm = solver == Solver::Lcm;
        let betas = if lcm { "scaled_linear" } else { "linear" };
        let c = Self {
            solver,
            spacing: match text("timestep_spacing").unwrap_or("linspace") {
                "linspace" => Spacing::Linspace,
                "leading" => Spacing::Leading,
                "trailing" => Spacing::Trailing,
                other => bail!("timestep_spacing {other} is not supported"),
            },
            prediction: match text("prediction_type").unwrap_or("epsilon") {
                "epsilon" => Prediction::Noise,
                "v_prediction" => Prediction::Velocity,
                "sample" => Prediction::Image,
                other => bail!("prediction_type {other} is not supported"),
            },
            karras: on("use_karras_sigmas", false),
            zero_snr: on("rescale_betas_zero_snr", false),
            steps_offset: count("steps_offset", 0)?,
            train_steps: count("num_train_timesteps", 1000)?,
            beta_start: number("beta_start", if lcm { 0.00085 } else { 0.0001 })?,
            beta_end: number("beta_end", if lcm { 0.012 } else { 0.02 })?,
            scaled_betas: match text("beta_schedule").unwrap_or(betas) {
                "scaled_linear" => true,
                "linear" => false,
                other => bail!("beta_schedule {other} is not supported"),
            },
            end_at_min: match text("final_sigmas_type").unwrap_or("zero") {
                "zero" => false,
                "sigma_min" => true,
                other => bail!("final_sigmas_type {other} is not supported"),
            },
            solver_order: count("solver_order", 2)?,
            lower_order_final: on("lower_order_final", true),
            euler_at_final: on("euler_at_final", false),
            original_steps: count("original_inference_steps", 50)?,
            timestep_scaling: number("timestep_scaling", 10.0)? as f32,
        };
        c.validate()?;
        // From a limit above the noise of the last timestep on, diffusers leaves timesteps out.
        let clip = number("lambda_min_clipped", f64::NEG_INFINITY)?;
        let last = f64::from(c.alphas_cumprod()[c.train_steps - 1]);
        ensure!(
            solver != Solver::DpmPlusPlus || clip <= 0.5 * (last / (1.0 - last)).ln(),
            "lambda_min_clipped {clip} is not supported"
        );
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.train_steps >= 2 && self.steps_offset < self.train_steps,
            "{} training steps with offset {}",
            self.train_steps,
            self.steps_offset
        );
        ensure!(
            0.0 < self.beta_start && self.beta_start <= self.beta_end && self.beta_end < 1.0,
            "betas from {} to {}",
            self.beta_start,
            self.beta_end
        );
        ensure!(
            (1..=2).contains(&self.solver_order),
            "solver_order {}: only 1 and 2 are supported",
            self.solver_order
        );
        ensure!(
            self.solver != Solver::EulerAncestral || self.prediction != Prediction::Image,
            "Euler ancestral does not work with a model that predicts the image"
        );
        Ok(())
    }

    /// The share of the picture in the signal at each timestep of the training.
    fn alphas_cumprod(&self) -> Vec<f32> {
        let n = self.train_steps;
        let root = |b: f64| if self.scaled_betas { b.sqrt() } else { b } as f32;
        let (start, end) = (root(self.beta_start), root(self.beta_end));
        let step = (end - start) / (n - 1) as f32;
        let beta = |i: usize| {
            // torch.linspace counts from both ends.
            let b = if i < n / 2 {
                start + step * i as f32
            } else {
                end - step * (n - 1 - i) as f32
            };
            if self.scaled_betas { b * b } else { b }
        };
        let product = |betas: &[f32]| -> Vec<f32> {
            let mut p = 1.0f64;
            let one = |b: &f32| {
                p *= f64::from(1.0 - b);
                p as f32
            };
            betas.iter().map(one).collect()
        };
        let betas: Vec<f32> = (0..n).map(beta).collect();
        let all = product(&betas);
        if !self.zero_snr {
            return all;
        }
        // Algorithm 1 of arXiv 2305.08891.
        let mut roots: Vec<f32> = all.iter().map(|a| a.sqrt()).collect();
        let (first, last) = (roots[0], roots[n - 1]);
        for r in &mut roots {
            *r = (*r - last) * (first / (first - last));
        }
        let bar: Vec<f32> = roots.iter().map(|r| r * r).collect();
        let betas: Vec<f32> = (0..n)
            .map(|i| 1.0 - if i == 0 { bar[0] } else { bar[i] / bar[i - 1] })
            .collect();
        let mut all = product(&betas);
        // Not quite 0, so that the noise level is finite.
        all[n - 1] = 2f32.powi(-24);
        all
    }
}

/// A schedule for some number of steps, and what the solver remembers between them.
pub struct Schedule {
    cfg: SchedulerConfig,
    alphas_cumprod: Vec<f32>,
    pub timesteps: Vec<f32>,
    /// Noise level of each step, and of the end.
    sigmas: Vec<f32>,
    /// What the step before made of the picture (DPM-Solver++).
    before: Option<Vec<f32>>,
}

/// `numpy.interp` on the numbers of a table.
fn interp(table: &[f32], t: f64) -> f64 {
    let last = table.len() - 1;
    let t = t.clamp(0.0, last as f64);
    let i = (t.floor() as usize).min(last - 1);
    let (a, b) = (f64::from(table[i]), f64::from(table[i + 1]));
    a + (b - a) * (t - i as f64)
}

/// `n` noise levels between two, by Karras et al. (2022).
fn karras(max: f64, min: f64, n: usize) -> Vec<f64> {
    const RHO: f64 = 7.0;
    let (max, min) = (max.powf(1.0 / RHO), min.powf(1.0 / RHO));
    let ramp = |i: usize| i as f64 / (n - 1).max(1) as f64;
    (0..n)
        .map(|i| (max + ramp(i) * (min - max)).powf(RHO))
        .collect()
}

/// The timestep of a noise level.
fn timestep(sigma: f64, logs: &[f32]) -> f64 {
    let s = sigma.max(1e-10).ln();
    let low = logs.iter().rposition(|&l| s >= f64::from(l)).unwrap_or(0);
    let low = low.min(logs.len() - 2);
    let (a, b) = (f64::from(logs[low]), f64::from(logs[low + 1]));
    let w = ((a - s) / (a - b)).clamp(0.0, 1.0);
    (1.0 - w) * low as f64 + w * (low + 1) as f64
}

/// The parts of picture and noise for a noise level, where their squares add up to one.
fn parts(sigma: f32) -> (f32, f32) {
    let alpha = 1.0 / (sigma * sigma + 1.0).sqrt();
    (alpha, sigma * alpha)
}

impl Schedule {
    pub fn new(cfg: &SchedulerConfig, steps: usize) -> Result<Self> {
        cfg.validate()?;
        let train = cfg.train_steps;
        ensure!(
            (1..=train).contains(&steps),
            "{steps} steps, expected 1 to {train}"
        );
        let alphas_cumprod = cfg.alphas_cumprod();
        let mut out = Self {
            cfg: cfg.clone(),
            alphas_cumprod,
            timesteps: Vec::new(),
            sigmas: Vec::new(),
            before: None,
        };
        if cfg.solver == Solver::Lcm {
            out.lcm(steps)?;
            return Ok(out);
        }
        let dpm = cfg.solver == Solver::DpmPlusPlus;
        // DPM-Solver++ divides the training into one step more and leaves the last out.
        let more = usize::from(dpm);
        let mut times: Vec<f64> = match cfg.spacing {
            Spacing::Linspace => {
                let n = (steps + more - 1).max(1) as f64;
                let at = |i: usize| (train - 1) as f64 / n * i as f64;
                let all = (more..steps + more).rev();
                all.map(|i| {
                    if dpm {
                        at(i).round_ties_even()
                    } else {
                        at(i) as f32 as f64
                    }
                })
                .collect()
            }
            Spacing::Leading => {
                let ratio = train / (steps + more);
                let all = (more..steps + more).rev();
                all.map(|i| (i * ratio + cfg.steps_offset) as f64).collect()
            }
            Spacing::Trailing => {
                let ratio = train as f64 / steps as f64;
                let at = |i: usize| (train as f64 - i as f64 * ratio).round_ties_even() - 1.0;
                (0..steps).map(at).collect()
            }
        };
        let table: Vec<f32> = out
            .alphas_cumprod
            .iter()
            .map(|a| ((1.0 - a) / a).sqrt())
            .collect();
        let mut sigmas: Vec<f64> = times.iter().map(|&t| interp(&table, t)).collect();
        if cfg.karras && cfg.solver != Solver::EulerAncestral {
            let (max, min) = if dpm {
                (f64::from(table[train - 1]), f64::from(table[0]))
            } else {
                (sigmas[0], sigmas[steps - 1])
            };
            sigmas = karras(max, min, steps);
            let logs: Vec<f32> = table.iter().map(|s| s.ln()).collect();
            times = sigmas.iter().map(|&s| timestep(s, &logs)).collect();
            if dpm {
                times.iter_mut().for_each(|t| *t = t.round_ties_even());
            }
        }
        out.timesteps = times.iter().map(|&t| t as f32).collect();
        out.sigmas = sigmas.iter().map(|&s| s as f32).collect();
        let end = cfg.end_at_min && cfg.solver != Solver::EulerAncestral;
        out.sigmas.push(if end { table[0] } else { 0.0 });
        Ok(out)
    }

    fn lcm(&mut self, steps: usize) -> Result<()> {
        let original = self.cfg.original_steps;
        ensure!(
            original <= self.cfg.train_steps && steps <= original,
            "{steps} steps of a model distilled from {original}"
        );
        let k = self.cfg.train_steps / original;
        let at = |i: usize| (original - original * i / steps) * k - 1;
        self.timesteps = (0..steps).map(|i| at(i) as f32).collect();
        Ok(())
    }

    /// Steps in all.
    pub fn len(&self) -> usize {
        self.timesteps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timesteps.is_empty()
    }

    /// Factor of the noise a picture starts from.
    pub fn start(&self) -> f32 {
        if !matches!(self.cfg.solver, Solver::Euler | Solver::EulerAncestral) {
            return 1.0;
        }
        let max = self.sigmas.iter().copied().fold(0.0, f32::max);
        match self.cfg.spacing {
            Spacing::Leading => (max * max + 1.0).sqrt(),
            _ => max,
        }
    }

    /// A picture with the noise of step `i`.
    pub fn add_noise(&self, picture: &[f32], noise: &[f32], i: usize) -> Vec<f32> {
        let (a, b) = match self.cfg.solver {
            Solver::Euler | Solver::EulerAncestral => (1.0, self.sigmas[i]),
            Solver::DpmPlusPlus => parts(self.sigmas[i]),
            Solver::Lcm => self.lcm_parts(i),
        };
        let both = picture.iter().zip(noise);
        both.map(|(x, n)| a * x + b * n).collect()
    }

    fn lcm_parts(&self, i: usize) -> (f32, f32) {
        let a = self.alphas_cumprod[self.timesteps[i] as usize];
        (a.sqrt(), (1.0 - a).sqrt())
    }

    /// The input of the UNet at step `i`.
    pub fn scale(&self, x: &[f32], i: usize) -> Vec<f32> {
        match self.cfg.solver {
            Solver::Euler | Solver::EulerAncestral => {
                let s = self.sigmas[i];
                let k = (s * s + 1.0).sqrt();
                x.iter().map(|v| v / k).collect()
            }
            _ => x.to_vec(),
        }
    }

    /// The first step at or after `share` (0 to 1) of the way through the training's timesteps.
    pub fn step_at(&self, share: f64) -> usize {
        let train = self.cfg.train_steps as f64;
        let cutoff = (train - share * train).round_ties_even() as f32;
        self.timesteps.iter().filter(|&&t| t >= cutoff).count()
    }

    /// Forget the picture before.
    pub fn reset(&mut self) {
        self.before = None;
    }

    /// From `x` at step `i` and what the UNet made of it to the next `x`.
    pub fn step(&mut self, x: &[f32], out: &[f32], i: usize, rng: &mut Generator) -> Vec<f32> {
        let both = x.iter().zip(out);
        match self.cfg.solver {
            Solver::Euler | Solver::EulerAncestral => {
                let (s, next) = (self.sigmas[i], self.sigmas[i + 1]);
                let ancestral = self.cfg.solver == Solver::EulerAncestral;
                let up = if ancestral {
                    (next * next * (s * s - next * next) / (s * s)).sqrt()
                } else {
                    0.0
                };
                let down = if ancestral {
                    (next * next - up * up).sqrt()
                } else {
                    next
                };
                let root = (s * s + 1.0).sqrt();
                let picture = |x: f32, e: f32| match self.cfg.prediction {
                    Prediction::Noise => x - s * e,
                    Prediction::Velocity => e * (-s / root) + x / (s * s + 1.0),
                    Prediction::Image => e,
                };
                let one = |(&x, &e)| x + (x - picture(x, e)) / s * (down - s);
                let mut y: Vec<f32> = both.map(one).collect();
                if ancestral {
                    let noise = rng.randn(y.len());
                    y.iter_mut().zip(noise).for_each(|(y, n)| *y += n * up);
                }
                y
            }
            Solver::DpmPlusPlus => self.dpm(x, out, i),
            Solver::Lcm => {
                let (a, b) = self.lcm_parts(i);
                let t = self.timesteps[i] * self.cfg.timestep_scaling;
                let (skip, keep) = (0.25 / (t * t + 0.25), t / (t * t + 0.25).sqrt());
                let picture = |x: f32, e: f32| match self.cfg.prediction {
                    Prediction::Noise => (x - b * e) / a,
                    Prediction::Velocity => a * x - b * e,
                    Prediction::Image => e,
                };
                let one = |(&x, &e)| keep * picture(x, e) + skip * x;
                let y: Vec<f32> = both.map(one).collect();
                if i + 1 == self.len() {
                    return y;
                }
                let noise = rng.randn(y.len());
                self.add_noise(&y, &noise, i + 1)
            }
        }
    }

    fn dpm(&mut self, x: &[f32], out: &[f32], i: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (alpha, sigma) = parts(self.sigmas[i]);
        let picture = |(&x, &e): (&f32, &f32)| match c.prediction {
            Prediction::Noise => (x - sigma * e) / alpha,
            Prediction::Velocity => alpha * x - sigma * e,
            Prediction::Image => e,
        };
        let now: Vec<f32> = x.iter().zip(out).map(picture).collect();
        let lambda = |(a, s): (f32, f32)| a.ln() - s.ln();
        let next = parts(self.sigmas[i + 1]);
        let h = lambda(next) - lambda((alpha, sigma));
        let (keep, add) = (next.1 / sigma, next.0 * ((-h).exp() - 1.0));
        let n = self.len();
        let first_order = c.solver_order == 1
            || (i + 1 == n
                && (c.euler_at_final || (c.lower_order_final && n < 15) || !c.end_at_min));
        let y = match &self.before {
            Some(before) if !first_order => {
                let r = (lambda((alpha, sigma)) - lambda(parts(self.sigmas[i - 1]))) / h;
                let k = 1.0 / r;
                let all = x.iter().zip(&now).zip(before);
                all.map(|((x, m), b)| keep * x - add * m - 0.5 * add * (k * (m - b)))
                    .collect()
            }
            _ => {
                let all = x.iter().zip(&now);
                all.map(|(x, m)| keep * x - add * m).collect()
            }
        };
        self.before = Some(now);
        y
    }
}
