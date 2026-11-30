//! Section 4 / Figure 3: recover a rotating 2-D state from 32 noisy linear
//! observations. Prints the held-out probe R² of the circle state per
//! objective, frequency `ω` and trajectory length `T`, next to the ceiling of
//! a ridge readout on the raw observations.
//!
//! ```text
//! cargo run -p rlx-svreg --release --example circle -- \
//!     [--len 250,1000] [--omega 0.05,0.3,1] [--seeds 3] [--latent 4] [--steps 2000]
//! ```

use anyhow::Result;
use rlx_svreg::metrics::{Rows, ridge_r2};
use rlx_svreg::{CircleWorld, Net, Objective, Rng, TrainOptions, WorldModelConfig, train};

fn list<T: std::str::FromStr>(s: &str) -> Vec<T> {
    s.split(',').filter_map(|v| v.trim().parse().ok()).collect()
}

/// `mean±sd` (population s.d.) of `xs`.
fn mean_sd(xs: &[f64]) -> String {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let sd = (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
    format!("{m:.3}±{sd:.3}")
}

fn main() -> Result<()> {
    let mut lens = vec![250usize, 1000];
    let mut omegas = vec![0.05f64, 0.3, 1.0];
    let (mut seeds, mut latent, mut steps) = (3u64, 4usize, 2000usize);
    let mut lambda = 10f32;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < args.len() {
        let v = &args[i + 1];
        match args[i].as_str() {
            "--len" => lens = list(v),
            "--omega" => omegas = list(v),
            "--seeds" => seeds = v.parse()?,
            "--latent" => latent = v.parse()?,
            "--steps" => steps = v.parse()?,
            "--lambda" => lambda = v.parse()?,
            other => anyhow::bail!("unknown option {other}"),
        }
        i += 2;
    }

    let mut slow_c1 = Objective::slow_svreg(lambda, 1);
    slow_c1.gated_residual = Some(1.0);
    let objectives = [
        ("SG", Objective::sg()),
        ("SG + SVReg", Objective::sg_svreg(lambda)),
        ("SVReg", Objective::svreg(lambda)),
        ("Slow SVReg c0=0.1", Objective::slow_svreg(lambda, 1)),
        ("Slow SVReg c0=1", slow_c1),
    ];

    println!(
        "held-out probe R² of the circle state (mean±sd over {seeds} seeds, latent {latent}, λ = {lambda})"
    );
    for &len in &lens {
        for &omega in &omegas {
            let mut row = format!("T={len:<5} ω={omega:<5}");
            let mut ceiling = 0.0;
            let mut scores = vec![Vec::new(); objectives.len()];
            for seed in 0..seeds {
                let world = CircleWorld::new(omega, 100 + seed);
                let mut rng = Rng::new(seed);
                let train_ep = world.episode(len, &mut rng);
                let (fit, eval) = (world.episode(500, &mut rng), world.episode(500, &mut rng));
                ceiling += ridge_r2(
                    Rows::new(&fit.traj.obs, 32),
                    Rows::new(&fit.states, 2),
                    Rows::new(&eval.traj.obs, 32),
                    Rows::new(&eval.states, 2),
                    1.0,
                );
                for (k, (_, obj)) in objectives.iter().enumerate() {
                    let cfg = WorldModelConfig {
                        obs_dim: 32,
                        act_dim: 0,
                        latent,
                        encoder: Net::Linear,
                        predictor: Net::Linear,
                        objective: *obj,
                        head: None,
                        history: 1,
                        anchor: 0,
                        anchor_residual: false,
                        hard_whiten: false,
                    };
                    let opts = TrainOptions {
                        steps,
                        batch: 32,
                        window: 4,
                        encoder_lr: 1e-3,
                        predictor_lr: 1e-3,
                        seed,
                        ..TrainOptions::default()
                    };
                    let m = train(&cfg, std::slice::from_ref(&train_ep.traj), &opts)?.model;
                    let (zf, ze) = (m.encode(&fit.traj.obs), m.encode(&eval.traj.obs));
                    scores[k].push(ridge_r2(
                        Rows::new(&zf, latent),
                        Rows::new(&fit.states, 2),
                        Rows::new(&ze, latent),
                        Rows::new(&eval.states, 2),
                        1.0,
                    ));
                }
            }
            let n = seeds as f64;
            row.push_str(&format!("  ceiling {:.3}", ceiling / n));
            for (k, (name, _)) in objectives.iter().enumerate() {
                row.push_str(&format!("  {name} {}", mean_sd(&scores[k])));
            }
            println!("{row}");
        }
    }
    Ok(())
}
