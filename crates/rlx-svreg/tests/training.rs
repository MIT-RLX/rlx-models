//! End-to-end checks on the training and inference paths (CPU, a few seconds).

use rlx_svreg::metrics::{Rows, ridge_r2};
use rlx_svreg::model::{self, predictor_graph};
use rlx_svreg::{
    ArmObjectWorld, Cem, CemOptions, CircleWorld, Net, Objective, PointNav, Rng, TrainOptions,
    Trajectory, WorldModel, WorldModelConfig, train,
};
use rlx_tensor::Device;

fn linear(obs_dim: usize, act_dim: usize, latent: usize, objective: Objective) -> WorldModelConfig {
    WorldModelConfig {
        obs_dim,
        act_dim,
        latent,
        encoder: Net::Linear,
        predictor: Net::Linear,
        objective,
        head: None,
        history: 1,
        anchor: 0,
        anchor_residual: false,
        hard_whiten: false,
    }
}

#[test]
fn gated_residual_is_identity_plus_gated_change() {
    let cfg = linear(6, 2, 4, Objective::slow_svreg(10.0, 1));
    let f = model::init(predictor_graph(&cfg, 3), &cfg, 5);
    let m = WorldModel::from_func(cfg, &f, Device::Cpu);
    let gate = m.param("pred_gate").unwrap();
    assert!(gate.iter().all(|c| *c == 0.1), "gate not at c0: {gate:?}");
    let (a, b) = (m.param("pred_a").unwrap(), m.param("pred_b").unwrap());
    let mut rng = Rng::new(1);
    let z: Vec<f32> = (0..12).map(|_| rng.normal() as f32).collect();
    let act: Vec<f32> = (0..6).map(|_| rng.normal() as f32).collect();
    let got = m.predict(&z, &act);
    for n in 0..3 {
        for j in 0..4 {
            let f: f32 = (0..4).map(|i| z[n * 4 + i] * a[i * 4 + j]).sum::<f32>()
                + (0..2).map(|i| act[n * 2 + i] * b[i * 4 + j]).sum::<f32>();
            let want = z[n * 4 + j] + gate[j] * f;
            assert!((got[n * 4 + j] - want).abs() < 1e-5, "row {n} col {j}");
        }
    }
}

/// Section 4: at a fast frequency on a short trajectory, SG reads the noise
/// while SVReg recovers the circle.
#[test]
fn svreg_recovers_a_fast_circle_that_sg_misses() {
    let world = CircleWorld::new(1.0, 100);
    let mut rng = Rng::new(0);
    let data = world.episode(250, &mut rng);
    let (fit, eval) = (world.episode(500, &mut rng), world.episode(500, &mut rng));
    let probe = |objective| {
        let opts = TrainOptions {
            steps: 2000,
            encoder_lr: 1e-3,
            predictor_lr: 1e-3,
            ..TrainOptions::default()
        };
        let m = train(
            &linear(32, 0, 4, objective),
            std::slice::from_ref(&data.traj),
            &opts,
        )
        .unwrap()
        .model;
        ridge_r2(
            Rows::new(&m.encode(&fit.traj.obs), 4),
            Rows::new(&fit.states, 2),
            Rows::new(&m.encode(&eval.traj.obs), 4),
            Rows::new(&eval.states, 2),
            1.0,
        )
    };
    let (sg, sv) = (probe(Objective::sg()), probe(Objective::svreg(10.0)));
    eprintln!("probe R²: SG {sg:.3}, SVReg {sv:.3}");
    assert!(sv > 0.75, "SVReg probe R² {sv:.3}");
    assert!(sv > sg + 0.15, "SVReg {sv:.3} not clearly above SG {sg:.3}");
}

/// Held-out object R² of a model trained on the arm/object world.
fn object_r2(objective: Objective, seed: u64) -> f64 {
    let world = ArmObjectWorld::new(500 + seed);
    let mut rng = Rng::new(seed);
    let data = world.episode(20_000, &mut rng);
    let held = |rng: &mut Rng| {
        let (mut obs, mut obj) = (Vec::new(), Vec::new());
        for _ in 0..40 {
            let ep = world.episode(50, rng);
            obs.extend(ep.traj.obs);
            obj.extend(ep.states.chunks(4).flat_map(|s| [s[2], s[3]]));
        }
        (obs, obj)
    };
    let ((fo, fy), (eo, ey)) = (held(&mut rng), held(&mut rng));
    let opts = TrainOptions {
        steps: 3000,
        batch: 64,
        encoder_lr: 1e-3,
        predictor_lr: 1e-3,
        seed,
        ..TrainOptions::default()
    };
    let m = train(&linear(32, 2, 3, objective), &[data.traj], &opts)
        .unwrap()
        .model;
    ridge_r2(
        Rows::new(&m.encode(&fo), 3),
        Rows::new(&fy, 2),
        Rows::new(&m.encode(&eo), 3),
        Rows::new(&ey, 2),
        1.0,
    )
}

/// Appendix B: in a latent too small for arm and object, SVReg trades the
/// contact-driven object away; the slow channel + gated residual keep it.
#[test]
fn slow_svreg_keeps_the_object_svreg_drops() {
    let mut slow = Objective::slow_svreg(0.3, 1);
    slow.slowness.as_mut().unwrap().beta = 30.0;
    let (mut a, mut b) = (0.0, 0.0);
    for seed in 0..3 {
        a += object_r2(Objective::svreg(0.3), seed) / 3.0;
        b += object_r2(slow, seed) / 3.0;
    }
    eprintln!("object R²: SVReg {a:.3}, Slow SVReg {b:.3}");
    assert!(
        b > a + 0.1,
        "Slow SVReg {b:.3} does not keep more of the object than SVReg {a:.3}"
    );
}

/// CEM on a hand-built model with known dynamics `z' = z + 0.1 a`: the first
/// planned action must point at the goal and saturate the bound.
#[test]
fn cem_plans_toward_the_goal_on_known_dynamics() {
    let cfg = linear(2, 2, 2, Objective::sg());
    let m = WorldModel {
        cfg,
        params: vec![
            ("enc_w".into(), vec![1.0, 0.0, 0.0, 1.0]),
            ("pred_a".into(), vec![1.0, 0.0, 0.0, 1.0]),
            ("pred_b".into(), vec![0.1, 0.0, 0.0, 0.1]),
        ],
        device: Device::Cpu,
    };
    let planner = Cem::new(&m, CemOptions::default());
    let plan = planner.plan(&[0.0, 0.0], &[2.0, -2.0], &mut Rng::new(3));
    assert!(
        plan[0] > 0.8 && plan[1] < -0.8,
        "first action {:?}",
        &plan[..2]
    );
}

/// A trained model plus CEM reaches nearby goals from random starts.
#[test]
fn cem_reaches_nearby_goals_with_a_trained_model() {
    let world = PointNav::new(64, 3);
    let mut rng = Rng::new(0);
    let data = world.episode(10_000, 5, &mut rng);
    let cfg = WorldModelConfig {
        obs_dim: 64,
        act_dim: 2,
        latent: 8,
        encoder: Net::Mlp { hidden: 128 },
        predictor: Net::Mlp { hidden: 128 },
        objective: Objective::slow_svreg(10.0, 1),
        head: None,
        history: 1,
        anchor: 0,
        anchor_residual: false,
        hard_whiten: false,
    };
    let opts = TrainOptions {
        steps: 1500,
        encoder_lr: 5e-4,
        predictor_lr: 5e-4,
        seed: 1,
        ..TrainOptions::default()
    };
    let m = train(&cfg, &[data.traj], &opts).unwrap().model;
    let planner = Cem::new(
        &m,
        CemOptions {
            samples: 64,
            elites: 8,
            iters: 6,
            horizon: 6,
            ..CemOptions::default()
        },
    );
    let mut reached = 0;
    for _ in 0..8 {
        let mut p = [rng.range(-0.7, 0.7), rng.range(-0.7, 0.7)];
        let th = rng.range(0.0, std::f64::consts::TAU);
        let goal = [
            (p[0] + 0.5 * th.cos()).clamp(-0.9, 0.9),
            (p[1] + 0.5 * th.sin()).clamp(-0.9, 0.9),
        ];
        let zg = m.encode(&world.observe(goal, &mut rng));
        for _ in 0..40 {
            let plan = planner.plan(&m.encode(&world.observe(p, &mut rng)), &zg, &mut rng);
            p = world.advance(p, [f64::from(plan[0]), f64::from(plan[1])]);
            if ((p[0] - goal[0]).powi(2) + (p[1] - goal[1]).powi(2)).sqrt() < 0.1 {
                reached += 1;
                break;
            }
        }
    }
    eprintln!("reached {reached}/8 goals");
    assert!(reached >= 6, "CEM reached {reached}/8 goals");
}

#[test]
fn bad_inputs_are_rejected() {
    let traj = Trajectory {
        obs: vec![0.0; 10 * 4],
        act: vec![0.0; 5],
        obs_dim: 4,
        act_dim: 1,
    };
    let cfg = linear(4, 1, 2, Objective::svreg(1.0));
    assert!(train(&cfg, &[traj], &TrainOptions::default()).is_err());
    let bad = linear(4, 0, 2, Objective::slow_svreg(1.0, 3));
    assert!(bad.check().is_err());
}
