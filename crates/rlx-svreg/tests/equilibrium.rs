//! Appendix A.5 in closed form: for one scalar mode `s_{t+1} = φ s_t + ε_t`
//! with one-step residual `δ = q / v`, a linear encoder `z = w s` trained under
//! SVReg weight `λ` settles at latent standard deviation
//!
//! - `c = λ / (λ + δ)` **without** stop-gradient — the prediction loss
//!   `δ c²` pulls the latent below the floor until the floor's push balances it;
//! - `c ≥ 1` **with** stop-gradient — the encoder gradient of the prediction
//!   loss vanishes at the fitted predictor, so only the floor acts.
//!
//! This checks that gradients do (and do not) reach the target branch.

use rlx_svreg::{Net, Objective, Rng, TrainOptions, Trajectory, WorldModelConfig, train};

const PHI: f64 = 0.8;

/// A long stationary AR(1) trajectory with unit variance.
fn ar1(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let q = 1.0 - PHI * PHI; // v = q / (1 − φ²) = 1
    let mut s = rng.normal();
    (0..len)
        .map(|_| {
            let out = s as f32;
            s = PHI * s + q.sqrt() * rng.normal();
            out
        })
        .collect()
}

fn latent_std(objective: Objective, lambda_seed: u64) -> f64 {
    let obs = ar1(20_000, 11);
    let traj = Trajectory {
        obs: obs.clone(),
        act: Vec::new(),
        obs_dim: 1,
        act_dim: 0,
    };
    let cfg = WorldModelConfig {
        obs_dim: 1,
        act_dim: 0,
        latent: 1,
        encoder: Net::Linear,
        predictor: Net::Linear,
        objective,
        head: None,
        history: 1,
        anchor: 0,
        anchor_residual: false,
        hard_whiten: false,
    };
    let opts = TrainOptions {
        steps: 3000,
        batch: 512,
        window: 2,
        encoder_lr: 3e-3,
        predictor_lr: 1e-2,
        seed: lambda_seed,
        ..TrainOptions::default()
    };
    let trained = train(&cfg, &[traj], &opts).unwrap();
    let w = f64::from(trained.model.param("enc_w").unwrap()[0]);
    let n = obs.len() as f64;
    let mean = obs.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
    let sd = (obs
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    w.abs() * sd
}

#[test]
fn no_stop_gradient_settles_below_the_floor() {
    let delta = 1.0 - PHI * PHI;
    for lambda in [0.5f32, 2.0] {
        let c = latent_std(Objective::svreg(lambda), 1);
        let want = f64::from(lambda) / (f64::from(lambda) + delta);
        eprintln!("λ = {lambda}: latent std {c:.4}, endpoint λ/(λ+δ) = {want:.4}");
        assert!(
            (c - want).abs() < 0.03,
            "λ = {lambda}: latent std {c:.4}, Proposition A.2 endpoint {want:.4}"
        );
    }
}

#[test]
fn stop_gradient_stays_at_the_floor() {
    let c = latent_std(Objective::sg_svreg(0.5), 1);
    eprintln!("SG + SVReg (λ = 0.5): latent std {c:.4}");
    assert!(
        c > 0.97,
        "SG latent std {c:.4} fell below the floor; the target branch is leaking gradient"
    );
}
