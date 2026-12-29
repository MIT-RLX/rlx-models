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

//! `FlowUniPCMultistepScheduler` as the pipeline configures it: flow
//! prediction, `predict_x0`, solver order 2, `bh2`, lower-order final step,
//! final sigma 0, corrector on.
//!
//! Scalars follow the reference's dtypes: the schedule is built in f64 and
//! stored as f32; the per-step coefficients are f32 tensor arithmetic; the
//! timesteps handed to the model are truncated to integers.

/// Scheduler state for one block's denoising run.
#[derive(Debug, Clone)]
pub struct UniPc {
    /// `num_inference_steps + 1` sigmas, the last one 0.
    pub sigmas: Vec<f32>,
    /// Integer timesteps (as the model sees them).
    pub timesteps: Vec<f32>,
    step_index: usize,
    model_outputs: [Option<Vec<f32>>; 2],
    lower_order_nums: usize,
    this_order: usize,
    last_sample: Option<Vec<f32>>,
}

const TRAIN_STEPS: usize = 1000;

impl UniPc {
    /// `set_timesteps(steps, shift)` on a scheduler created with `shift=1`.
    pub fn new(steps: usize, shift: f64) -> Self {
        assert!(steps >= 1 && shift > 0.0);
        // __init__: alphas = linspace(1, 1/T, T)[::-1]; sigmas = 1 − alphas, as f32.
        let n = TRAIN_STEPS;
        let base: Vec<f32> = (0..n)
            .map(|i| (1.0 - linspace(1.0, 1.0 / n as f64, n, n - 1 - i)) as f32)
            .collect();
        let (sigma_max, sigma_min) = (base[0] as f64, base[n - 1] as f64);
        let mut sigmas = Vec::with_capacity(steps + 1);
        let mut timesteps = Vec::with_capacity(steps);
        for i in 0..steps {
            // np.linspace(sigma_max, sigma_min, steps + 1)[:-1]
            let s = linspace(sigma_max, sigma_min, steps + 1, i);
            let s = shift * s / (1.0 + (shift - 1.0) * s);
            timesteps.push((s * TRAIN_STEPS as f64).trunc() as f32);
            sigmas.push(s as f32);
        }
        sigmas.push(0.0);
        Self {
            sigmas,
            timesteps,
            step_index: 0,
            model_outputs: [None, None],
            lower_order_nums: 0,
            this_order: 0,
            last_sample: None,
        }
    }

    /// One `step(flow, t, sample)`; returns the next sample.
    pub fn step(&mut self, model_output: &[f32], sample: &[f32]) -> Vec<f32> {
        let k = self.step_index;
        let use_corrector = k > 0 && self.last_sample.is_some();
        // convert_model_output: x0 = sample − σ_k · v.
        let sig = self.sigmas[k];
        let x0: Vec<f32> = sample
            .iter()
            .zip(model_output)
            .map(|(s, v)| s - sig * v)
            .collect();
        let corrected;
        let sample = if use_corrector {
            corrected = self.uni_c(&x0, self.last_sample.as_ref().unwrap(), sample);
            &corrected[..]
        } else {
            sample
        };
        self.model_outputs[0] = self.model_outputs[1].take();
        self.model_outputs[1] = Some(x0);
        let steps = self.timesteps.len();
        let this_order = 2.min(steps - k);
        self.this_order = this_order.min(self.lower_order_nums + 1);
        self.last_sample = Some(sample.to_vec());
        let prev = self.uni_p(sample);
        if self.lower_order_nums < 2 {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
        prev
    }

    fn lambda(sigma: f32) -> f32 {
        let (alpha, sigma) = (1.0 - sigma, sigma);
        alpha.ln() - sigma.ln()
    }

    /// `(h_phi_1, B_h, b[0..order])` for `hh = −h`.
    fn coeffs(h: f32, order: usize) -> (f32, f32, Vec<f32>) {
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let mut factorial = 1.0f32;
        let b_h = hh.exp_m1();
        let mut b = Vec::with_capacity(order);
        for i in 1..=order {
            b.push(h_phi_k * factorial / b_h);
            factorial *= (i + 1) as f32;
            h_phi_k = h_phi_k / hh - 1.0 / factorial;
        }
        (h_phi_1, b_h, b)
    }

    fn uni_p(&self, x: &[f32]) -> Vec<f32> {
        let k = self.step_index;
        let order = self.this_order;
        let m0 = self.model_outputs[1].as_ref().unwrap();
        let (sigma_t, sigma_s0) = (self.sigmas[k + 1], self.sigmas[k]);
        let (alpha_t, lambda_t) = (1.0 - sigma_t, Self::lambda(sigma_t));
        let lambda_s0 = Self::lambda(sigma_s0);
        let h = lambda_t - lambda_s0;
        let (h_phi_1, b_h, _b) = Self::coeffs(h, order);
        let ratio = sigma_t / sigma_s0;
        let am = alpha_t * h_phi_1;
        if order == 2 {
            let m1 = self.model_outputs[0].as_ref().unwrap();
            let rk = (Self::lambda(self.sigmas[k - 1]) - lambda_s0) / h;
            // rhos_p = [0.5]; pred_res = 0.5 · (m1 − m0) / rk.
            let ab = alpha_t * b_h;
            x.iter()
                .zip(m0)
                .zip(m1)
                .map(|((&x, &m0), &m1)| {
                    let x_t_ = ratio * x - am * m0;
                    let d1 = (m1 - m0) / rk;
                    x_t_ - ab * (0.5 * d1)
                })
                .collect()
        } else {
            x.iter()
                .zip(m0)
                .map(|(&x, &m0)| ratio * x - am * m0)
                .collect()
        }
    }

    fn uni_c(&self, model_t: &[f32], last: &[f32], this: &[f32]) -> Vec<f32> {
        let k = self.step_index;
        let order = self.this_order;
        let m0 = self.model_outputs[1].as_ref().unwrap();
        let (sigma_t, sigma_s0) = (self.sigmas[k], self.sigmas[k - 1]);
        let (alpha_t, lambda_t) = (1.0 - sigma_t, Self::lambda(sigma_t));
        let lambda_s0 = Self::lambda(sigma_s0);
        let h = lambda_t - lambda_s0;
        let (h_phi_1, b_h, b) = Self::coeffs(h, order);
        let ratio = sigma_t / sigma_s0;
        let am = alpha_t * h_phi_1;
        let ab = alpha_t * b_h;
        if order == 1 {
            // rhos_c = [0.5]
            last.iter()
                .zip(m0)
                .zip(model_t)
                .map(|((&x, &m0), &mt)| ratio * x - am * m0 - ab * (0.5 * (mt - m0)))
                .collect()
        } else {
            let m1 = self.model_outputs[0].as_ref().unwrap();
            let rk = (Self::lambda(self.sigmas[k - 2]) - lambda_s0) / h;
            // R = [[1, 1], [rk, 1]], solve R ρ = b (LU with partial pivoting, f32).
            let (r0, r1) = solve2([[1.0, 1.0], [rk, 1.0]], [b[0], b[1]]);
            let _ = this;
            last.iter()
                .zip(m0)
                .zip(m1)
                .zip(model_t)
                .map(|(((&x, &m0), &m1), &mt)| {
                    let x_t_ = ratio * x - am * m0;
                    let corr = r0 * ((m1 - m0) / rk);
                    x_t_ - ab * (corr + r1 * (mt - m0))
                })
                .collect()
        }
    }
}

fn linspace(a: f64, b: f64, n: usize, i: usize) -> f64 {
    // numpy: start + i·step, with the last point pinned to `stop`.
    if i == n - 1 {
        return b;
    }
    let step = (b - a) / (n - 1) as f64;
    a + i as f64 * step
}

/// `torch.linalg.solve` for 2×2 in f32 (LAPACK `sgesv`: partial pivoting).
fn solve2(m: [[f32; 2]; 2], b: [f32; 2]) -> (f32, f32) {
    let (mut a, mut b) = (m, b);
    if a[1][0].abs() > a[0][0].abs() {
        a.swap(0, 1);
        b.swap(0, 1);
    }
    let l = a[1][0] / a[0][0];
    let u11 = a[1][1] - l * a[0][1];
    let y1 = b[1] - l * b[0];
    let x1 = y1 / u11;
    let x0 = (b[0] - a[0][1] * x1) / a[0][0];
    (x0, x1)
}
