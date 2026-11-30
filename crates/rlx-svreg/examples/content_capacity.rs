//! Appendix B / Figure 7: an action-driven arm and a contact-driven object
//! compete for a latent of size `r` (3 < their joint 4-D state). Reports, per
//! objective, how many runs keep the object (held-out R² ≥ 0.7), the object
//! R², the arm geometry (Spearman correlation of latent and arm distances)
//! and the AUC of a linear arm-near-object readout. `--distractors N` adds N
//! uncontrolled 2-D AR(1) processes to the observation (Fig. 7's open
//! markers).
//!
//! ```text
//! cargo run -p rlx-svreg --release --example content_capacity -- \
//!     [--seeds 20] [--latent 3] [--steps 4000] [--distractors 0] [--threads N]
//! ```

use anyhow::Result;
use rlx_svreg::train::default_threads;
use rlx_svreg::{
    ArmObjectWorld, Net, Objective, Rng, Slowness, TrainOptions, WorldModelConfig, par_map, train,
};
use rlx_tensor::Device;

/// `mean±sd` (population s.d.) of `xs`.
fn mean_sd(xs: &[f64]) -> String {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let sd = (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
    format!("{m:.3}±{sd:.3}")
}

fn main() -> Result<()> {
    let (mut seeds, mut latent, mut steps, mut distractors) = (20u64, 3usize, 4000usize, 0usize);
    let mut threads = default_threads(Device::Cpu);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < args.len() {
        let v = &args[i + 1];
        match args[i].as_str() {
            "--seeds" => seeds = v.parse()?,
            "--latent" => latent = v.parse()?,
            "--steps" => steps = v.parse()?,
            "--distractors" => distractors = v.parse()?,
            "--threads" => threads = v.parse()?,
            other => anyhow::bail!("unknown option {other}"),
        }
        i += 2;
    }

    // Figure 7d: SVReg at λ = 0.3, moved along the frontier by a larger
    // slowness weight β or a smaller initial gate c₀.
    let lambda = 0.3;
    let slow = |beta: f32, c0: f32| Objective {
        slowness: Some(Slowness { channels: 1, beta }),
        gated_residual: Some(c0),
        ..Objective::svreg(lambda)
    };
    let objectives = [
        ("SG", Objective::sg()),
        ("SG (EMA 0.99)", Objective::sg_ema(0.99)),
        ("SG + SVReg", Objective::sg_svreg(lambda)),
        ("SVReg", Objective::svreg(lambda)),
        ("Slow SVReg β=3 c0=0.1", slow(3.0, 0.1)),
        ("Slow SVReg β=30 c0=0.1", slow(30.0, 0.1)),
        ("Slow SVReg β=3 c0=0.01", slow(3.0, 0.01)),
    ];

    let jobs: Vec<(usize, u64)> = (0..objectives.len())
        .flat_map(|o| (0..seeds).map(move |s| (o, s)))
        .collect();
    let scores = par_map(&jobs, threads, |&(o, seed)| {
        let world = ArmObjectWorld::with_distractors(500 + seed, distractors);
        let mut rng = Rng::new(seed);
        let data = world.episode(20_000, &mut rng);
        // Readout sets from many short episodes, so the object position
        // varies (one long episode may see no contact at all).
        let (fit, eval) = (
            world.held_out(40, 50, &mut rng),
            world.held_out(40, 50, &mut rng),
        );
        let cfg = WorldModelConfig::new(
            world.obs_dim,
            2,
            latent,
            Net::Linear,
            Net::Linear,
            objectives[o].1,
        );
        let opts = TrainOptions {
            steps,
            batch: 64,
            window: 4,
            encoder_lr: 1e-3,
            predictor_lr: 1e-3,
            seed,
            ..TrainOptions::default()
        };
        let m = train(&cfg, std::slice::from_ref(&data.traj), &opts)
            .expect("training")
            .model;
        world.score(&m, &fit, &eval, seed)
    });

    println!("latent {latent}, {distractors} distractors, {seeds} runs, {steps} steps");
    println!(
        "{:<24} {:>12} {:>12} {:>12} {:>12}",
        "objective", "object kept", "object R²", "arm ρ", "contact AUC"
    );
    for (o, (name, _)) in objectives.iter().enumerate() {
        let s: Vec<_> = jobs
            .iter()
            .zip(&scores)
            .filter(|((j, _), _)| *j == o)
            .map(|(_, s)| *s)
            .collect();
        let kept = s.iter().filter(|x| x.object_r2 >= 0.7).count();
        let col = |f: fn(&rlx_svreg::ArmObjectScores) -> f64| {
            mean_sd(&s.iter().map(f).collect::<Vec<_>>())
        };
        println!(
            "{name:<24} {:>8}/{seeds:<3} {:>12} {:>12} {:>12}",
            kept,
            col(|x| x.object_r2),
            col(|x| x.arm_rho),
            col(|x| x.contact_auc)
        );
    }
    Ok(())
}
