//! When content is decided (Section 5.5, Fig. 5b) and switching objectives
//! (App. F), on the arm/object world with a 3-D latent.
//!
//! 1. **Acquisition**: object readout R² every `--every` steps for SG, SVReg
//!    and Slow SVReg, mean over seeds, plus the Spearman correlation between
//!    each SVReg run's R² at step 0 (the random encoder) and at the end — the
//!    paper finds SVReg fails exactly from the initial encoders that read the
//!    object least.
//! 2. **Switching**: SG for `--switch` steps, then SVReg from those
//!    parameters for the rest, against SG and SVReg run for the whole budget.
//!
//! ```text
//! cargo run -p rlx-svreg --release --example content_dynamics -- \
//!     [--seeds 20] [--steps 4000] [--every 500] [--switch 1000] [--threads N]
//! ```

use anyhow::Result;
use rlx_svreg::metrics::spearman;
use rlx_svreg::train::default_threads;
use rlx_svreg::{
    ArmObjectWorld, Episode, Net, Objective, Rng, Slowness, TrainOptions, WorldModelConfig,
    par_map, train, train_with,
};
use rlx_tensor::Device;

fn mean_sd(xs: &[f64]) -> String {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let sd = (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
    format!("{m:.3}±{sd:.3}")
}

struct Data {
    world: ArmObjectWorld,
    train: Episode,
    fit: Episode,
    eval: Episode,
}

fn data(seed: u64) -> Data {
    let world = ArmObjectWorld::new(500 + seed);
    let mut rng = Rng::new(seed);
    let train = world.episode(20_000, &mut rng);
    let (fit, eval) = (
        world.held_out(40, 50, &mut rng),
        world.held_out(40, 50, &mut rng),
    );
    Data {
        world,
        train,
        fit,
        eval,
    }
}

fn cfg(objective: Objective) -> WorldModelConfig {
    WorldModelConfig::new(32, 2, 3, Net::Linear, Net::Linear, objective)
}

fn opts(steps: usize, seed: u64) -> TrainOptions {
    TrainOptions {
        steps,
        batch: 64,
        window: 4,
        encoder_lr: 1e-3,
        predictor_lr: 1e-3,
        seed,
        ..TrainOptions::default()
    }
}

fn main() -> Result<()> {
    let (mut seeds, mut steps, mut every, mut switch) = (20u64, 4000usize, 500usize, 1000usize);
    let mut threads = default_threads(Device::Cpu);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < args.len() {
        let v = &args[i + 1];
        match args[i].as_str() {
            "--seeds" => seeds = v.parse()?,
            "--steps" => steps = v.parse()?,
            "--every" => every = v.parse()?,
            "--switch" => switch = v.parse()?,
            "--threads" => threads = v.parse()?,
            other => anyhow::bail!("unknown option {other}"),
        }
        i += 2;
    }
    let lambda = 0.3;
    let slow = Objective {
        slowness: Some(Slowness {
            channels: 1,
            beta: 30.0,
        }),
        ..Objective::slow_svreg(lambda, 1)
    };
    let methods = [
        ("SG", Objective::sg()),
        ("SVReg", Objective::svreg(lambda)),
        ("Slow SVReg β=30", slow),
    ];

    // 1. Acquisition curves.
    let jobs: Vec<(usize, u64)> = (0..methods.len())
        .flat_map(|m| (0..seeds).map(move |s| (m, s)))
        .collect();
    let curves = par_map(&jobs, threads, |&(m, seed)| {
        let d = data(seed);
        let mut curve = Vec::new();
        train_with(
            &cfg(methods[m].1),
            std::slice::from_ref(&d.train.traj),
            &opts(steps, seed),
            every,
            |step, model| curve.push((step, d.world.score(model, &d.fit, &d.eval, seed).object_r2)),
        )
        .expect("training");
        curve
    });
    println!("object readout R² during training (mean over {seeds} seeds)");
    let points: Vec<usize> = curves[0].iter().map(|(s, _)| *s).collect();
    print!("{:<18}", "step");
    for p in &points {
        print!("{p:>8}");
    }
    println!();
    for (m, (name, _)) in methods.iter().enumerate() {
        print!("{name:<18}");
        for k in 0..points.len() {
            let v: Vec<f64> = jobs
                .iter()
                .zip(&curves)
                .filter(|((j, _), _)| *j == m)
                .map(|(_, c)| c[k].1)
                .collect();
            print!("{:>8.3}", v.iter().sum::<f64>() / v.len() as f64);
        }
        println!();
    }
    for (m, (name, _)) in methods.iter().enumerate() {
        let (first, last): (Vec<f64>, Vec<f64>) = jobs
            .iter()
            .zip(&curves)
            .filter(|((j, _), _)| *j == m)
            .map(|(_, c)| (c[0].1, c[c.len() - 1].1))
            .unzip();
        println!(
            "{name}: Spearman(initial R², final R²) = {:.2} over {} seeds",
            spearman(&first, &last),
            first.len()
        );
    }

    // 2. Switching objectives.
    let runs = par_map(&(0..seeds).collect::<Vec<_>>(), threads, |&seed| {
        let d = data(seed);
        let tr = std::slice::from_ref(&d.train.traj);
        let sg_part = train(&cfg(Objective::sg()), tr, &opts(switch, seed)).expect("training");
        let switched = train(
            &cfg(Objective::svreg(lambda)),
            tr,
            &TrainOptions {
                init: Some(sg_part.model.params),
                ..opts(steps - switch, seed)
            },
        )
        .expect("training")
        .model;
        let sg = train(&cfg(Objective::sg()), tr, &opts(steps, seed))
            .expect("training")
            .model;
        let sv = train(&cfg(Objective::svreg(lambda)), tr, &opts(steps, seed))
            .expect("training")
            .model;
        [&sg, &sv, &switched].map(|m| d.world.score(m, &d.fit, &d.eval, seed))
    });
    println!(
        "\nswitching: SG for {switch} steps, then SVReg for {} ({seeds} seeds)",
        steps - switch
    );
    println!(
        "{:<22} {:>12} {:>12} {:>12}",
        "run", "object kept", "object R²", "arm ρ"
    );
    for (k, name) in ["SG", "SVReg", "SG → SVReg"].iter().enumerate() {
        let r2: Vec<f64> = runs.iter().map(|r| r[k].object_r2).collect();
        let rho: Vec<f64> = runs.iter().map(|r| r[k].arm_rho).collect();
        let kept = r2.iter().filter(|v| **v >= 0.7).count();
        println!(
            "{name:<22} {kept:>8}/{seeds:<3} {:>12} {:>12}",
            mean_sd(&r2),
            mean_sd(&rho)
        );
    }
    Ok(())
}
