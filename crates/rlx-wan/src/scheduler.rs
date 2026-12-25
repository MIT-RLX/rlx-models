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

//! Flow-matching samplers: UniPC (what the published pipelines use) and Euler.
//!
//! Both follow diffusers (`UniPCMultistepScheduler` with flow sigmas, order 2,
//! `bh2`; `FlowMatchEulerDiscreteScheduler`). The transformer predicts the
//! velocity `noise - sample`; `sigma` runs from 1 to 0.

use anyhow::{Result, bail, ensure};

const TRAIN_STEPS: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Solver {
    #[default]
    UniPc,
    Euler,
}

impl std::str::FromStr for Solver {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "unipc" => Self::UniPc,
            "euler" => Self::Euler,
            _ => bail!("scheduler `{s}`: expected unipc or euler"),
        })
    }
}

/// One sampling run.
pub struct Scheduler {
    solver: Solver,
    /// `steps + 1` noise levels, the last 0.
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    step: usize,
    /// Sample predictions of the last two steps, newest first.
    history: Vec<Vec<f32>>,
    /// The corrected sample the last prediction started from, and its order.
    last: Option<(Vec<f32>, usize)>,
}

fn shift(sigma: f64, s: f64) -> f64 {
    s * sigma / (1.0 + (s - 1.0) * sigma)
}

/// `n` evenly spaced values from `a` to `b`.
fn linspace(a: f64, b: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = if n > 1 { (b - a) / (n - 1) as f64 } else { 0.0 };
    (0..n).map(move |i| a + i as f64 * step)
}

impl Scheduler {
    pub fn new(solver: Solver, steps: usize, flow_shift: f32) -> Result<Self> {
        ensure!(
            (1..=1000).contains(&steps),
            "{steps} steps: expected 1 to 1000"
        );
        ensure!(
            flow_shift.is_finite() && flow_shift > 0.0,
            "shift {flow_shift} must be positive"
        );
        let s = flow_shift as f64;
        let (mut sigmas, timesteps): (Vec<f32>, Vec<f32>) = match solver {
            Solver::UniPc => linspace(1.0, 1.0 / TRAIN_STEPS, steps + 1)
                .take(steps)
                .enumerate()
                .map(|(i, x)| {
                    let mut x = shift(x, s);
                    // log(1 - sigma) must stay finite.
                    if i == 0 && (x - 1.0).abs() < 1e-6 {
                        x -= 1e-6;
                    }
                    (x as f32, (x * TRAIN_STEPS).trunc() as f32)
                })
                .unzip(),
            Solver::Euler => {
                // The end point is shifted when the schedule is made and again here.
                let low = shift(1.0 / TRAIN_STEPS, s);
                linspace(TRAIN_STEPS, low * TRAIN_STEPS, steps)
                    .map(|t| {
                        let x = shift(t / TRAIN_STEPS, s) as f32;
                        (x, x * TRAIN_STEPS as f32)
                    })
                    .unzip()
            }
        };
        sigmas.push(0.0);
        Ok(Self {
            solver,
            sigmas,
            timesteps,
            step: 0,
            history: Vec::new(),
            last: None,
        })
    }

    /// The timestep of every step, in 0..1000.
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// Move `sample` one step along `velocity`.
    pub fn step(&mut self, velocity: &[f32], sample: &mut Vec<f32>) -> Result<()> {
        ensure!(self.step < self.timesteps.len(), "the schedule is finished");
        ensure!(
            velocity.len() == sample.len(),
            "velocity has {} values, the sample {}",
            velocity.len(),
            sample.len()
        );
        match self.solver {
            Solver::Euler => {
                let dt = self.sigmas[self.step + 1] - self.sigmas[self.step];
                for (x, v) in sample.iter_mut().zip(velocity) {
                    *x += dt * v;
                }
            }
            Solver::UniPc => self.unipc(velocity, sample),
        }
        self.step += 1;
        Ok(())
    }

    /// Log signal-to-noise ratio at level `i`.
    fn lambda(&self, i: usize) -> f64 {
        let s = self.sigmas[i] as f64;
        (1.0 - s).ln() - s.ln()
    }

    fn unipc(&mut self, velocity: &[f32], sample: &mut Vec<f32>) {
        let i = self.step;
        let sigma = self.sigmas[i];
        let x0: Vec<f32> = sample
            .iter()
            .zip(velocity)
            .map(|(x, v)| x - sigma * v)
            .collect();

        // Corrector: redo the last step now that its end point was evaluated.
        if let Some((start, order)) = self.last.take() {
            let h = self.lambda(i) - self.lambda(i - 1);
            let (phi, b) = bh2(h);
            let alpha = 1.0 - sigma as f64;
            let ratio = sigma as f64 / self.sigmas[i - 1] as f64;
            let m0 = &self.history[0];
            // Weights of (older - m0) and (x0 - m0).
            let (old, new) = if order == 1 {
                (0.0, 0.5)
            } else {
                let rk = (self.lambda(i - 2) - self.lambda(i - 1)) / h;
                // Solve [1 1; rk 1] rho = b.
                let old = (b[0] - b[1]) / (1.0 - rk);
                (old / rk, b[0] - old)
            };
            let base = 1.0 + old + new;
            let older = self.history.get(1);
            for (n, x) in sample.iter_mut().enumerate() {
                let m = m0[n] as f64;
                let mut mix = new * x0[n] as f64 + (1.0 - base) * m;
                if let (Some(o), true) = (older, order == 2) {
                    mix += old * o[n] as f64;
                }
                *x = (ratio * start[n] as f64 - alpha * phi * (m + mix)) as f32;
            }
        }

        self.history.insert(0, x0);
        self.history.truncate(2);
        // First and last steps are first order.
        let order = 2
            .min(self.timesteps.len() - i)
            .min(self.history.len())
            .min(i + 1);
        let start = std::mem::take(sample);

        let m0 = &self.history[0];
        let next = self.sigmas[i + 1] as f64;
        *sample = if next == 0.0 {
            m0.clone()
        } else {
            let h = self.lambda(i + 1) - self.lambda(i);
            let (phi, _) = bh2(h);
            let alpha = 1.0 - next;
            let ratio = next / sigma as f64;
            let half = if order == 2 {
                0.5 / ((self.lambda(i - 1) - self.lambda(i)) / h)
            } else {
                0.0
            };
            let older = self.history.get(1).unwrap_or(m0);
            start
                .iter()
                .zip(m0)
                .zip(older)
                .map(|((x, m), o)| {
                    let (x, m, o) = (*x as f64, *m as f64, *o as f64);
                    (ratio * x - alpha * phi * (m + half * (o - m))) as f32
                })
                .collect()
        };
        self.last = Some((start, order));
    }
}

/// `B(h) = e^-h - 1` and the two right-hand sides of the UniC system.
fn bh2(h: f64) -> (f64, [f64; 2]) {
    let hh = -h;
    let phi1 = hh.exp_m1();
    let phi2 = phi1 / hh - 1.0;
    let phi3 = phi2 / hh - 0.5;
    (phi1, [phi2 / phi1, phi3 * 2.0 / phi1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the exact velocity of a straight path every solver lands on it.
    #[test]
    fn a_constant_velocity_is_integrated_exactly() {
        for solver in [Solver::UniPc, Solver::Euler] {
            let mut s = Scheduler::new(solver, 7, 5.0).unwrap();
            let (noise, target) = (0.8f32, -0.3f32);
            let first = s.sigmas()[0];
            let mut x = vec![first * noise + (1.0 - first) * target];
            for _ in 0..7 {
                s.step(&[noise - target], &mut x).unwrap();
            }
            assert!((x[0] - target).abs() < 1e-5, "{solver:?}: {}", x[0]);
            assert!(s.step(&[0.0], &mut x).is_err());
        }
    }

    #[test]
    fn bad_settings_are_errors() {
        assert!(Scheduler::new(Solver::UniPc, 0, 3.0).is_err());
        assert!(Scheduler::new(Solver::UniPc, 10, 0.0).is_err());
        assert!(Scheduler::new(Solver::Euler, 10, f32::NAN).is_err());
        assert!("ddim".parse::<Solver>().is_err());
        let mut s = Scheduler::new(Solver::Euler, 2, 3.0).unwrap();
        assert!(s.step(&[0.0], &mut vec![0.0; 2]).is_err());
    }
}
