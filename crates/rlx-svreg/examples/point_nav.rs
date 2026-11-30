//! Goal reaching with CEM in latent space. A point agent in the unit box is
//! seen through noisy place-cell features; each objective trains an MLP
//! encoder + MLP predictor on one random exploration trajectory, then plans
//! from start to goal observations. Reports planning success, position
//! readout R², latent/position distance correlation, jaggedness of a straight
//! scripted route and the participation ratio.
//!
//! ```text
//! cargo run -p rlx-svreg --release --example point_nav -- \
//!     [--episodes 20] [--seeds 1] [--steps 3000] [--frames 20000] [--latent 16] [--lambda 10] [--device cpu]
//! ```

use anyhow::{Result, bail};
use rlx_svreg::metrics::{
    Rows, distance_rank_correlation, jaggedness, participation_ratio, ridge_r2,
};
use rlx_svreg::{
    Cem, CemOptions, Net, Objective, PointNav, Rng, TrainOptions, WorldModelConfig, train,
};
use rlx_tensor::Device;

fn main() -> Result<()> {
    let (mut episodes, mut steps, mut frames, mut latent) =
        (20usize, 3000usize, 20_000usize, 16usize);
    let mut lambda = 10f32;
    let mut seeds = 1u64;
    let mut device = Device::Cpu;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < args.len() {
        let v = &args[i + 1];
        match args[i].as_str() {
            "--episodes" => episodes = v.parse()?,
            "--steps" => steps = v.parse()?,
            "--frames" => frames = v.parse()?,
            "--latent" => latent = v.parse()?,
            "--lambda" => lambda = v.parse()?,
            "--seeds" => seeds = v.parse()?,
            "--device" => {
                device = match v.as_str() {
                    "cpu" => Device::Cpu,
                    "metal" => Device::Metal,
                    "mlx" => Device::Mlx,
                    "cuda" => Device::Cuda,
                    other => bail!("unknown device {other}"),
                }
            }
            other => bail!("unknown option {other}"),
        }
        i += 2;
    }

    let world = PointNav::new(64, 3);
    let mut rng = Rng::new(0);
    let data = world.episode(frames, 5, &mut rng);
    let (fit, eval) = (
        world.episode(3000, 5, &mut rng),
        world.episode(3000, 5, &mut rng),
    );
    // A straight scripted route across the box at constant speed.
    let route: Vec<f32> = (0..60)
        .flat_map(|t| {
            let x = -0.9 + 1.8 * t as f64 / 59.0;
            world.observe([x, 0.5 * x], &mut rng)
        })
        .collect();

    let slow_channels = (latent / 8).max(1);
    let objectives = [
        ("SG", Objective::sg()),
        ("SG + straightening", Objective::sg_straightening(1.0)),
        ("SG + SVReg", Objective::sg_svreg(lambda)),
        ("VICReg", Objective::vicreg(1.0)),
        ("SVReg", Objective::svreg(lambda)),
        ("Slow SVReg", Objective::slow_svreg(lambda, slow_channels)),
    ];
    let cem = CemOptions {
        samples: 128,
        elites: 16,
        iters: 8,
        horizon: 8,
        ..CemOptions::default()
    };

    println!("{seeds} training seed(s), {episodes} planning episodes each; mean ± s.d. over seeds");
    println!(
        "{:<20} {:>13} {:>13} {:>13} {:>11} {:>11}",
        "objective", "success %", "pos R²", "dist ρ", "jag", "eff dim"
    );
    for (name, objective) in objectives {
        let cfg = WorldModelConfig {
            obs_dim: world.obs_dim(),
            act_dim: 2,
            latent,
            encoder: Net::Mlp { hidden: 128 },
            predictor: Net::Mlp { hidden: 128 },
            objective,
            head: None,
            history: 1,
            anchor: 0,
            anchor_residual: false,
            hard_whiten: false,
        };
        // [success, R², ρ, jag, eff dim] per seed.
        let mut rows: Vec<[f64; 5]> = Vec::new();
        for seed in 1..=seeds {
            let opts = TrainOptions {
                steps,
                batch: 32,
                window: 4,
                encoder_lr: 5e-4,
                predictor_lr: 5e-4,
                seed,
                device,
                ..TrainOptions::default()
            };
            let model = train(&cfg, std::slice::from_ref(&data.traj), &opts)?.model;

            let (zf, ze) = (model.encode(&fit.traj.obs), model.encode(&eval.traj.obs));
            let r2 = ridge_r2(
                Rows::new(&zf, latent),
                Rows::new(&fit.states, 2),
                Rows::new(&ze, latent),
                Rows::new(&eval.states, 2),
                1.0,
            );
            let rho = distance_rank_correlation(
                Rows::new(&ze, latent),
                Rows::new(&eval.states, 2),
                20_000,
                &mut Rng::new(9),
            );
            let jag = jaggedness(Rows::new(&model.encode(&route), latent), 9);
            let pr = participation_ratio(Rows::new(&ze, latent));

            // Same start/goal pairs for every objective and seed.
            let planner = Cem::new(&model, cem);
            let mut prng = Rng::new(42);
            let mut success = 0;
            for _ in 0..episodes {
                let (mut p, goal) = loop {
                    let a = [prng.range(-0.9, 0.9), prng.range(-0.9, 0.9)];
                    let b = [prng.range(-0.9, 0.9), prng.range(-0.9, 0.9)];
                    if ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() > 1.0 {
                        break (a, b);
                    }
                };
                let zg = model.encode(&world.observe(goal, &mut prng));
                for _ in 0..60 {
                    let z = model.encode(&world.observe(p, &mut prng));
                    let plan = planner.plan(&z, &zg, &mut prng);
                    p = world.advance(p, [f64::from(plan[0]), f64::from(plan[1])]);
                    if ((p[0] - goal[0]).powi(2) + (p[1] - goal[1]).powi(2)).sqrt() < 0.1 {
                        success += 1;
                        break;
                    }
                }
            }
            let sr = 100.0 * success as f64 / episodes as f64;
            eprintln!(
                "  {name} seed {seed}: success {sr:.0}%, R² {r2:.3}, ρ {rho:.3}, jag {jag:.2}"
            );
            rows.push([sr, r2, rho, jag, pr]);
        }
        let stat = |k: usize| {
            let n = rows.len() as f64;
            let m = rows.iter().map(|r| r[k]).sum::<f64>() / n;
            let sd = (rows.iter().map(|r| (r[k] - m).powi(2)).sum::<f64>() / n).sqrt();
            (m, sd)
        };
        let f = |k: usize, prec: usize| {
            let (m, sd) = stat(k);
            format!("{m:.prec$}±{sd:.prec$}")
        };
        println!(
            "{name:<20} {:>13} {:>13} {:>13} {:>11} {:>11}",
            f(0, 1),
            f(1, 3),
            f(2, 3),
            f(3, 2),
            f(4, 1)
        );
    }
    Ok(())
}
