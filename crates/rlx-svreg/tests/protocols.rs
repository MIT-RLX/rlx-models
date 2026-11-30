//! Training protocols (EMA target, frozen groups, warm starts, checkpoints,
//! per-term logging), the CNN encoder, SIGReg-BN, the maze world and the new
//! metrics.

use rlx_svreg::metrics::{Rows, auc, knn_overlap};
use rlx_svreg::{
    ArmObjectWorld, Geodesic, Maze, MazeWorld, Net, Objective, Pose, Rng, TrainOptions, WorldModel,
    WorldModelConfig, par_map, train,
};
use rlx_tensor::Device;

fn arm_cfg(objective: Objective) -> WorldModelConfig {
    WorldModelConfig::new(
        32,
        2,
        4,
        Net::Mlp { hidden: 32 },
        Net::Mlp { hidden: 32 },
        objective,
    )
}

fn arm_data() -> rlx_svreg::Trajectory {
    ArmObjectWorld::new(1).episode(2000, &mut Rng::new(2)).traj
}

fn opts(steps: usize) -> TrainOptions {
    TrainOptions {
        steps,
        ..TrainOptions::default()
    }
}

/// At momentum 0 the EMA target is the online encoder after every update, so
/// the run must equal plain stop-gradient training step for step.
#[test]
fn ema_at_momentum_zero_equals_stop_gradient() {
    let data = [arm_data()];
    let a = train(&arm_cfg(Objective::sg()), &data, &opts(50)).unwrap();
    let b = train(&arm_cfg(Objective::sg_ema(0.0)), &data, &opts(50)).unwrap();
    let gap = a
        .losses
        .iter()
        .zip(&b.losses)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(gap < 1e-5, "SG vs EMA(0) losses differ by {gap:e}");
}

/// At momentum 1 the target never moves: a different run from SG.
#[test]
fn ema_at_momentum_one_keeps_the_initial_target() {
    let data = [arm_data()];
    let a = train(&arm_cfg(Objective::sg()), &data, &opts(50)).unwrap();
    let b = train(&arm_cfg(Objective::sg_ema(1.0)), &data, &opts(50)).unwrap();
    assert_eq!(a.losses[0], b.losses[0], "same start");
    assert!(
        (a.losses[49] - b.losses[49]).abs() > 1e-4,
        "a frozen target should change the run"
    );
}

#[test]
fn frozen_parameters_do_not_move_and_warm_start_is_used() {
    let data = [arm_data()];
    let first = train(&arm_cfg(Objective::sg()), &data, &opts(30))
        .unwrap()
        .model;
    let mut cfg = arm_cfg(Objective::svreg(10.0));
    cfg.head = Some(16);
    let o = TrainOptions {
        steps: 30,
        init: Some(first.params.clone()),
        frozen: vec!["enc_".into()],
        ..TrainOptions::default()
    };
    let second = train(&cfg, &data, &o).unwrap().model;
    for (n, v) in &first.params {
        if n.starts_with("enc_") {
            assert_eq!(second.param(n).unwrap(), v.as_slice(), "{n} moved");
        }
    }
    assert!(second.param("head_w0").is_some(), "head not trained");
    assert_ne!(
        second.param("pred_w1").unwrap(),
        first.param("pred_w1").unwrap(),
        "predictor should keep training"
    );
}

#[test]
fn checkpoint_round_trip() {
    let m = train(
        &arm_cfg(Objective::slow_svreg(10.0, 1)),
        &[arm_data()],
        &opts(10),
    )
    .unwrap()
    .model;
    let path = std::env::temp_dir().join(format!("rlx_svreg_ckpt_{}.bin", std::process::id()));
    m.save(&path).unwrap();
    let back = WorldModel::load(&path, Device::Cpu).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(back.cfg, m.cfg);
    assert_eq!(back.params, m.params);
    let obs = &arm_data().obs[..32 * 5];
    assert_eq!(back.encode(obs), m.encode(obs));
}

#[test]
fn loss_terms_are_logged_and_sum_to_the_loss() {
    let o = TrainOptions {
        steps: 21,
        log_every: Some(10),
        ..TrainOptions::default()
    };
    let mut obj = Objective::slow_svreg(10.0, 1);
    obj.straightening = 0.5;
    let t = train(&arm_cfg(obj), &[arm_data()], &o).unwrap();
    assert_eq!(
        t.terms.iter().map(|x| x.step).collect::<Vec<_>>(),
        [0, 10, 20]
    );
    for x in &t.terms {
        let sum = x.prediction + x.regularizer + x.slowness + x.curvature;
        let loss = t.losses[x.step];
        assert!(
            (sum - loss).abs() < 1e-4 * (1.0 + loss.abs()),
            "step {}: {sum} vs {loss}",
            x.step
        );
        assert!(x.slowness > 0.0 && x.curvature > 0.0);
    }
}

#[test]
fn sigreg_bn_trains_both_statistic_forms() {
    for per_frame in [false, true] {
        let t = train(
            &arm_cfg(Objective::sigreg_bn(1.0, per_frame)),
            &[arm_data()],
            &opts(100),
        )
        .unwrap();
        let (a, b) = (t.losses[0], *t.losses.last().unwrap());
        assert!(b < a, "per_frame = {per_frame}: loss {a} → {b}");
    }
}

#[test]
fn cnn_encoder_trains_on_maze_images() {
    let world = MazeWorld::top_down(Maze::u_maze(), 40);
    let ep = world.episode(400, 3, &mut Rng::new(0));
    let cfg = WorldModelConfig::new(
        world.obs_dim(),
        2,
        8,
        Net::Cnn {
            channels: 1,
            height: 40,
            width: 40,
            filters: 8,
            extra: 0,
        },
        Net::Mlp { hidden: 32 },
        Objective::svreg(10.0),
    );
    let t = train(&cfg, &[ep.traj], &opts(60)).unwrap();
    assert!(t.losses.iter().all(|l| l.is_finite()));
    assert!(
        t.losses[59] < t.losses[0],
        "{} → {}",
        t.losses[0],
        t.losses[59]
    );
    let z = t
        .model
        .encode(&world.render(world.random_pose(&mut Rng::new(1))));
    assert_eq!(z.len(), 8);
}

#[test]
fn cnn_extra_features_reach_the_latent() {
    // Each observation: a 1×8×8 image, then 3 extra features that skip the
    // convolutions.
    let world = MazeWorld::top_down(Maze::u_maze(), 8);
    let ep = world.episode(400, 3, &mut Rng::new(0));
    let mut rng = Rng::new(4);
    let mut obs = Vec::new();
    for frame in ep.traj.obs.chunks(64) {
        obs.extend_from_slice(frame);
        obs.extend((0..3).map(|_| rng.normal() as f32));
    }
    let traj = rlx_svreg::Trajectory {
        obs,
        obs_dim: 67,
        ..ep.traj.clone()
    };
    let cnn = |extra| Net::Cnn {
        channels: 1,
        height: 8,
        width: 8,
        filters: 4,
        extra,
    };
    let bad = WorldModelConfig::new(67, 2, 4, cnn(0), Net::Linear, Objective::svreg(10.0));
    assert!(train(&bad, std::slice::from_ref(&traj), &opts(1)).is_err());
    let cfg = WorldModelConfig::new(
        67,
        2,
        4,
        cnn(3),
        Net::Mlp { hidden: 16 },
        Objective::svreg(10.0),
    );
    let t = train(&cfg, std::slice::from_ref(&traj), &opts(40)).unwrap();
    assert!(t.losses.iter().all(|l| l.is_finite()));
    assert_eq!(t.model.param("enc_wo").unwrap().len(), (2 * 4 + 3) * 4);
    // Changing only the extra features changes the latent.
    let a = traj.obs[..67].to_vec();
    let mut b = a.clone();
    b[64..].iter_mut().for_each(|v| *v += 1.0);
    let (za, zb) = (t.model.encode(&a), t.model.encode(&b));
    let diff: f32 = za.iter().zip(&zb).map(|(x, y)| (x - y).abs()).sum();
    assert!(diff > 1e-3, "extra features ignored ({diff})");
}

/// `frames` EEG-like frames of `c` channels × `t` samples: a rhythm whose
/// frequency and spatial pattern change slowly, plus noise.
fn eeg_frames(frames: usize, c: usize, t: usize, seed: u64) -> rlx_svreg::Trajectory {
    let mut rng = Rng::new(seed);
    let mut obs = Vec::with_capacity(frames * c * t);
    for f in 0..frames {
        let slow = (f as f64 / 40.0).sin();
        let freq = 6.0 + 4.0 * slow;
        for ch in 0..c {
            let gain = 1.0 + 0.5 * slow * (ch as f64 - c as f64 / 2.0) / c as f64;
            for s in 0..t {
                let time = (f * t + s) as f64 / 128.0;
                obs.push(
                    (gain * (std::f64::consts::TAU * freq * time).sin() + 0.3 * rng.normal())
                        as f32,
                );
            }
        }
    }
    rlx_svreg::Trajectory {
        obs,
        act: Vec::new(),
        obs_dim: c * t,
        act_dim: 0,
    }
}

#[test]
fn eegnet_encoder_trains_on_eeg_frames() {
    let (c, t) = (4, 64);
    let traj = eeg_frames(600, c, t, 1);
    let eegnet = |extra| Net::EegNet {
        channels: c,
        samples: t,
        f1: 4,
        depth: 2,
        f2: 8,
        extra,
    };
    let cfg = WorldModelConfig::new(
        c * t,
        0,
        4,
        eegnet(0),
        Net::Mlp { hidden: 16 },
        Objective::svreg(10.0),
    );
    let tr = train(&cfg, std::slice::from_ref(&traj), &opts(60)).unwrap();
    assert!(tr.losses.iter().all(|l| l.is_finite()));
    assert!(
        tr.losses[59] < tr.losses[0],
        "{} → {}",
        tr.losses[0],
        tr.losses[59]
    );
    // Kernel shapes: temporal 1×63, depthwise spatial c×1, separable 1×15,
    // pointwise; the head sees f2 · t/32 features.
    let len = |n: &str| tr.model.param(n).unwrap().len();
    assert_eq!(len("enc_t_w"), 4 * 63);
    assert_eq!(len("enc_s_w"), 8 * c);
    assert_eq!(len("enc_d_w"), 8 * 15);
    assert_eq!(len("enc_p_w"), 8 * 8);
    assert_eq!(len("enc_wo"), 8 * (t / 32) * 4);
    assert_eq!(tr.model.encode(&traj.obs[..c * t]).len(), 4);
    // Shape checks.
    let bad = WorldModelConfig::new(c * t, 0, 4, eegnet(1), Net::Linear, Objective::svreg(10.0));
    assert!(train(&bad, std::slice::from_ref(&traj), &opts(1)).is_err());
    let odd = WorldModelConfig::new(
        c * 48,
        0,
        4,
        Net::EegNet {
            channels: c,
            samples: 48,
            f1: 4,
            depth: 2,
            f2: 8,
            extra: 0,
        },
        Net::Linear,
        Objective::svreg(10.0),
    );
    assert!(odd.check().is_err());
}

#[test]
fn two_sided_svreg_bounds_the_widest_direction() {
    use rlx_svreg::metrics::participation_ratio;
    let data = arm_data();
    let cfg = |o| {
        WorldModelConfig::new(
            32,
            2,
            8,
            Net::Mlp { hidden: 32 },
            Net::Mlp { hidden: 32 },
            o,
        )
    };
    // (widest std over 500 random unit directions, effective dimension)
    let spread = |o| {
        let t = train(&cfg(o), std::slice::from_ref(&data), &opts(400)).unwrap();
        let z = t.model.encode(&data.obs[..32 * 1000]);
        let n = z.len() / 8;
        let mean: Vec<f64> = (0..8)
            .map(|j| (0..n).map(|i| f64::from(z[i * 8 + j])).sum::<f64>() / n as f64)
            .collect();
        let dirs = Rng::new(7).sphere_columns(8, 500);
        let widest = (0..500)
            .map(|k| {
                let p: Vec<f64> = (0..n)
                    .map(|i| {
                        (0..8)
                            .map(|j| {
                                (f64::from(z[i * 8 + j]) - mean[j]) * f64::from(dirs[j * 500 + k])
                            })
                            .sum()
                    })
                    .collect();
                (p.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt()
            })
            .fold(0.0, f64::max);
        (widest, participation_ratio(Rows::new(&z, 8)))
    };
    let (one, two) = (
        spread(Objective::svreg(10.0)),
        spread(Objective::iso_svreg(10.0)),
    );
    eprintln!(
        "widest std / effective dimension: SVReg {:.2} / {:.2}, Iso SVReg {:.2} / {:.2}",
        one.0, one.1, two.0, two.1
    );
    assert!(
        two.0 < one.0,
        "two-sided term should narrow the widest direction"
    );
    assert!(
        two.1 > one.1,
        "and spread the variance over more directions"
    );
    assert_eq!(Objective::iso_svreg(10.0).label(), "Iso SVReg");
    assert_eq!(Objective::slow_iso_svreg(10.0, 1).label(), "Slow Iso SVReg");
}

#[test]
fn per_channel_encoder_shares_weights_across_channels() {
    let pc = |c, extra| Net::PerChannel {
        channels: c,
        features: 16,
        hidden: 12,
        embed: 3,
        extra,
    };
    let size = |c: usize, extra: usize| {
        let traj = eeg_frames(300, c, 16, 3);
        let mut obs = Vec::new();
        for f in traj.obs.chunks(c * 16) {
            obs.extend_from_slice(f);
            obs.extend((0..extra).map(|k| k as f32));
        }
        let traj = rlx_svreg::Trajectory {
            obs,
            obs_dim: c * 16 + extra,
            ..traj
        };
        let cfg = WorldModelConfig::new(
            c * 16 + extra,
            0,
            4,
            pc(c, extra),
            Net::Mlp { hidden: 16 },
            Objective::svreg(10.0),
        );
        let t = train(&cfg, std::slice::from_ref(&traj), &opts(40)).unwrap();
        assert!(t.losses.iter().all(|l| l.is_finite()));
        assert!(
            t.losses[39] < t.losses[0],
            "{} → {}",
            t.losses[0],
            t.losses[39]
        );
        let len = |n: &str| t.model.param(n).unwrap().len();
        (len("enc_pc_w0"), len("enc_pc_w1"), len("enc_wo"))
    };
    // The per-channel MLP is the same size for 4 or 8 channels; only the
    // cross-channel mix grows.
    let (a, b) = (size(4, 0), size(8, 0));
    assert_eq!((a.0, a.1), (16 * 12, 12 * 3));
    assert_eq!((a.0, a.1), (b.0, b.1));
    assert_eq!((a.2, b.2), (4 * 3 * 4, 8 * 3 * 4));
    // Extras join the mix.
    assert_eq!(size(4, 2).2, (4 * 3 + 2) * 4);
    let bad = WorldModelConfig::new(65, 0, 4, pc(4, 0), Net::Linear, Objective::svreg(10.0));
    assert!(bad.check().is_err());
}

/// erf by Abramowitz & Stegun 7.1.26 (as RLX's GELU kernels).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    y.copysign(x)
}

#[test]
fn channel_attention_matches_a_host_forward_pass() {
    let (c, f, d, r) = (3, 2, 4, 2);
    let traj = eeg_frames(200, c, f, 4);
    let cfg = WorldModelConfig::new(
        c * f,
        0,
        r,
        Net::ChannelAttention {
            channels: c,
            features: f,
            dim: d,
            extra: 0,
            flatten: false,
        },
        Net::Mlp { hidden: 8 },
        Objective::svreg(10.0),
    );
    // A few training steps so no parameter is still at its initial zero.
    let t = train(&cfg, std::slice::from_ref(&traj), &opts(20)).unwrap();
    let w = |n: &str| -> Vec<f64> {
        t.model
            .param(n)
            .unwrap()
            .iter()
            .map(|v| f64::from(*v))
            .collect()
    };
    let lin = |x: &[f64], name: &str, a: usize, b: usize| -> Vec<f64> {
        let (wt, bs) = (
            w(&format!("enc_ca_{name}_w")),
            w(&format!("enc_ca_{name}_b")),
        );
        x.chunks(a)
            .flat_map(|row| {
                (0..b)
                    .map(|j| bs[j] + (0..a).map(|i| row[i] * wt[i * b + j]).sum::<f64>())
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let ln = |x: &[f64], name: &str| -> Vec<f64> {
        let (g, b) = (
            w(&format!("enc_ca_{name}_ln_g")),
            w(&format!("enc_ca_{name}_ln_b")),
        );
        x.chunks(d)
            .flat_map(|row| {
                let m = row.iter().sum::<f64>() / d as f64;
                let v = row.iter().map(|y| (y - m).powi(2)).sum::<f64>() / d as f64;
                (0..d)
                    .map(|j| (row[j] - m) / (v + 1e-5).sqrt() * g[j] + b[j])
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let gelu = |x: f64| 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2));
    let frame: Vec<f64> = traj.obs[..c * f].iter().map(|v| f64::from(*v)).collect();
    let chan = w("enc_ca_chan");
    let tok: Vec<f64> = lin(&frame, "in", f, d)
        .iter()
        .zip(&chan)
        .map(|(a, b)| a + b)
        .collect();
    let h = ln(&tok, "a");
    let (q, k, v) = (lin(&h, "q", d, d), lin(&h, "k", d, d), lin(&h, "v", d, d));
    let mut att_v = vec![0.0; c * d];
    for i in 0..c {
        let sc: Vec<f64> = (0..c)
            .map(|j| (0..d).map(|e| q[i * d + e] * k[j * d + e]).sum::<f64>() / (d as f64).sqrt())
            .collect();
        let mx = sc.iter().fold(f64::MIN, |a, b| a.max(*b));
        let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        for j in 0..c {
            for e in 0..d {
                att_v[i * d + e] += ex[j] / z * v[j * d + e];
            }
        }
    }
    let o = lin(&att_v, "o", d, d);
    let t1: Vec<f64> = tok.iter().zip(&o).map(|(a, b)| a + b).collect();
    let m1: Vec<f64> = lin(&ln(&t1, "m"), "m1", d, 2 * d)
        .into_iter()
        .map(gelu)
        .collect();
    let m2 = lin(&m1, "m2", 2 * d, d);
    let t2: Vec<f64> = t1.iter().zip(&m2).map(|(a, b)| a + b).collect();
    let pooled: Vec<f64> = (0..d)
        .map(|e| (0..c).map(|i| t2[i * d + e]).sum::<f64>() / c as f64)
        .collect();
    let (wo, bo) = (w("enc_wo"), w("enc_bo"));
    let want: Vec<f64> = (0..r)
        .map(|j| bo[j] + (0..d).map(|e| pooled[e] * wo[e * r + j]).sum::<f64>())
        .collect();
    let got = t.model.encode(&traj.obs[..c * f]);
    for j in 0..r {
        assert!(
            (f64::from(got[j]) - want[j]).abs() < 1e-4 * (1.0 + want[j].abs()),
            "latent {j}: graph {} vs host {}",
            got[j],
            want[j]
        );
    }
    assert!(t.losses.iter().all(|l| l.is_finite()));
}

#[test]
fn channel_attention_flatten_reads_every_channel() {
    let (c, f, d, r) = (3, 2, 4, 2);
    let traj = eeg_frames(200, c, f, 6);
    let ca = |flatten| Net::ChannelAttention {
        channels: c,
        features: f,
        dim: d,
        extra: 0,
        flatten,
    };
    let fit = |flatten| {
        let cfg = WorldModelConfig::new(
            c * f,
            0,
            r,
            ca(flatten),
            Net::Mlp { hidden: 8 },
            Objective::svreg(10.0),
        );
        train(&cfg, std::slice::from_ref(&traj), &opts(20)).unwrap()
    };
    let (mean, flat) = (fit(false), fit(true));
    assert_eq!(mean.model.param("enc_wo").unwrap().len(), d * r);
    assert_eq!(flat.model.param("enc_wo").unwrap().len(), c * d * r);
    assert!(flat.losses.iter().all(|l| l.is_finite()));
}

#[test]
fn whitening_raises_the_effective_dimension() {
    use rlx_svreg::metrics::participation_ratio;
    // The arm/object world has about four factors (arm and object positions).
    let data = arm_data();
    let fit = |w: f32| {
        let o = Objective::svreg(10.0).with_whitening(w);
        let cfg = WorldModelConfig::new(
            32,
            2,
            8,
            Net::Mlp { hidden: 32 },
            Net::Mlp { hidden: 32 },
            o,
        );
        let t = train(&cfg, std::slice::from_ref(&data), &opts(400)).unwrap();
        let z = t.model.encode(&data.obs);
        let zf: Vec<f64> = z.iter().map(|v| f64::from(*v)).collect();
        (
            participation_ratio(Rows::new(&z, 8)),
            rlx_svreg::loss::reference::whitening(&zf, z.len() / 8, 8),
        )
    };
    let ((pr0, w0), (pr10, w10)) = (fit(0.0), fit(10.0));
    eprintln!("effective dimension {pr0:.2} → {pr10:.2}, whitening term {w0:.2} → {w10:.2}");
    assert!(pr10 > 1.6 * pr0, "{pr0:.2} → {pr10:.2}");
    assert!(w10 < 0.2 * w0, "{w0:.2} → {w10:.2}");
    assert_eq!(
        Objective::svreg(10.0).with_whitening(1.0).label(),
        "SVReg + whitening"
    );
}

#[test]
fn maze_geodesic_goes_around_walls() {
    let maze = Maze::u_maze();
    let geo = Geodesic::new(&maze, 4);
    // Top-left to bottom-left of the U: 2 cells apart, ~6 around the bend.
    let (a, b) = ([1.5, 1.5], [1.5, 3.5]);
    let d = geo.distance(a, b);
    assert!((5.0..7.0).contains(&d), "geodesic {d}");
    assert!((geo.distance(a, a)).abs() < 1e-6);
    assert!((geo.distance(a, b) - geo.distance(b, a)).abs() < 1e-4);
    let path = geo.path(a, b);
    assert!(
        path.iter().all(|p| maze.clear(p[0], p[1])),
        "path enters a wall"
    );
    // Every free point reaches every other in both layouts.
    for m in [Maze::u_maze(), Maze::medium()] {
        let g = Geodesic::new(&m, 4);
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            let (p, q) = (m.random_point(&mut rng), m.random_point(&mut rng));
            assert!(g.distance(p, q).is_finite(), "disconnected maze");
        }
    }
}

#[test]
fn agents_never_enter_walls() {
    for world in [
        MazeWorld::place_cells(Maze::medium(), 32, 1),
        MazeWorld::first_person(Maze::medium(), 32, 16),
    ] {
        let mut rng = Rng::new(5);
        let start = world.random_pose(&mut rng);
        let (poses, acts) = world.explore(start, 3000, 10, &mut rng);
        assert_eq!(acts.len(), poses.len() - 1);
        assert!(poses.iter().all(|p| world.maze.clear(p.p[0], p.p[1])));
        // Exploration covers most of the free space.
        let cells: std::collections::HashSet<_> = poses
            .iter()
            .map(|p| (p.p[1].floor() as i64, p.p[0].floor() as i64))
            .collect();
        let free = world.maze.free_cells().len();
        assert!(
            cells.len() * 10 >= free * 7,
            "visited {} of {free} cells",
            cells.len()
        );
    }
}

#[test]
fn first_person_view_depends_on_heading() {
    let world = MazeWorld::first_person(Maze::medium(), 32, 16);
    let p = [1.5, 1.5];
    let a = world.render(Pose { p, heading: 0.0 });
    let b = world.render(Pose {
        p,
        heading: std::f64::consts::PI,
    });
    assert_eq!(a.len(), 3 * 32 * 16);
    let diff: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        diff > 10.0,
        "views facing opposite ways look alike ({diff})"
    );
}

#[test]
fn route_follows_the_shortest_path_at_constant_speed() {
    let world = MazeWorld::place_cells(Maze::u_maze(), 16, 0);
    let geo = Geodesic::new(&world.maze, 4);
    let r = world.route(&geo, [1.5, 1.5], [1.5, 3.5]);
    let steps: Vec<f64> = r
        .windows(2)
        .map(|w| ((w[1].p[0] - w[0].p[0]).powi(2) + (w[1].p[1] - w[0].p[1]).powi(2)).sqrt())
        .collect();
    assert!(
        steps.iter().all(|s| *s <= world.step + 1e-9),
        "jump in route"
    );
    let len: f64 = steps.iter().sum();
    assert!(
        (len - geo.distance([1.5, 1.5], [1.5, 3.5])).abs() < 0.5,
        "route length {len}"
    );
}

#[test]
fn auc_and_knn_overlap() {
    assert_eq!(auc(&[0.1, 0.2, 0.8, 0.9], &[false, false, true, true]), 1.0);
    assert_eq!(auc(&[0.9, 0.8, 0.2, 0.1], &[false, false, true, true]), 0.0);
    assert_eq!(auc(&[0.5; 4], &[false, true, false, true]), 0.5);
    // A latent equal to the state has perfect neighbour overlap.
    let mut rng = Rng::new(1);
    let s: Vec<f32> = (0..400).map(|_| rng.normal() as f32).collect();
    let o = knn_overlap(Rows::new(&s, 2), Rows::new(&s, 2), 10, 50, &mut Rng::new(2));
    assert!((o - 1.0).abs() < 1e-12);
}

#[test]
fn par_map_preserves_order() {
    let xs: Vec<u64> = (0..37).collect();
    assert_eq!(
        par_map(&xs, 8, |x| x * x),
        xs.iter().map(|x| x * x).collect::<Vec<_>>()
    );
    // Training runs in parallel threads give the same models as in sequence.
    let data = [arm_data()];
    let seeds = [1u64, 2, 3];
    let run = |s: &u64| {
        let o = TrainOptions {
            steps: 20,
            seed: *s,
            ..TrainOptions::default()
        };
        train(&arm_cfg(Objective::svreg(10.0)), &data, &o)
            .unwrap()
            .losses
    };
    assert_eq!(par_map(&seeds, 3, run), par_map(&seeds, 1, run));
}

/// A place cell in the top arm of the U does not respond to an agent in the
/// bottom arm (2 cells away through the wall, ~3.4 around it); a Euclidean
/// cell does.
#[test]
fn geodesic_place_cells_do_not_fire_through_walls() {
    use rlx_svreg::View;
    let maze = Maze::u_maze();
    let make = |geodesic: bool| MazeWorld {
        maze: maze.clone(),
        agent: rlx_svreg::Agent::Point,
        view: View::PlaceCells {
            centres: vec![[2.5, 1.5]],
            width: 1.0,
            geodesic: geodesic.then(|| Box::new(Geodesic::new(&maze, 4))),
        },
        step: 0.15,
        sigma: 0.0,
    };
    let across = Pose {
        p: [2.5, 3.5],
        heading: 0.0,
    };
    let (euclid, geo) = (make(false).render(across)[0], make(true).render(across)[0]);
    assert!(
        (euclid - (-2.0f32).exp()).abs() < 1e-4,
        "Euclidean response {euclid}"
    );
    // exp(−3.4²/2) ≈ 0.003, against exp(−2²/2) ≈ 0.135 through the wall.
    assert!(
        geo < 0.01 && euclid > 20.0 * geo,
        "geodesic cell fires through the wall: {geo}"
    );
    // On the same side both agree.
    let near = Pose {
        p: [2.0, 1.5],
        heading: 0.0,
    };
    let (a, b) = (make(false).render(near)[0], make(true).render(near)[0]);
    assert!((a - b).abs() < 0.05, "same-side responses {a} vs {b}");
}

fn history_model(objective: Objective) -> WorldModel {
    let cfg = WorldModelConfig {
        history: 3,
        ..WorldModelConfig::new(3, 1, 2, Net::Linear, Net::Linear, objective)
    };
    let mut rng = Rng::new(11);
    let mut p = |n: usize| (0..n).map(|_| rng.normal() as f32).collect::<Vec<f32>>();
    let mut params = vec![
        ("enc_w".to_string(), p(3 * 2)),
        ("pred_a".to_string(), p(6 * 2)),
        ("pred_b".to_string(), p(3 * 2)),
    ];
    if objective.gated_residual.is_some() {
        params.push(("pred_gate".to_string(), vec![0.3, -0.2]));
    }
    WorldModel {
        cfg,
        params,
        device: Device::Cpu,
    }
}

/// Host version of the history predictor: `zh [6] (3 frames × 2)`, `ah [3]`.
fn host_predict(m: &WorldModel, zh: &[f32], ah: &[f32]) -> Vec<f32> {
    let (a, b) = (m.param("pred_a").unwrap(), m.param("pred_b").unwrap());
    let mut f = [0f32; 2];
    for j in 0..2 {
        f[j] = (0..6).map(|i| zh[i] * a[i * 2 + j]).sum::<f32>()
            + (0..3).map(|i| ah[i] * b[i * 2 + j]).sum::<f32>();
    }
    match m.param("pred_gate") {
        Some(g) => (0..2).map(|j| zh[4 + j] + g[j] * f[j]).collect(),
        None => f.to_vec(),
    }
}

#[test]
fn history_predictor_matches_host() {
    for obj in [Objective::sg(), Objective::slow_svreg(10.0, 1)] {
        let m = history_model(obj);
        let mut rng = Rng::new(2);
        let zh: Vec<f32> = (0..12).map(|_| rng.normal() as f32).collect();
        let ah: Vec<f32> = (0..6).map(|_| rng.normal() as f32).collect();
        let got = m.predict(&zh, &ah);
        for n in 0..2 {
            let want = host_predict(&m, &zh[n * 6..(n + 1) * 6], &ah[n * 3..(n + 1) * 3]);
            for j in 0..2 {
                assert!(
                    (got[n * 2 + j] - want[j]).abs() < 1e-5,
                    "{}: row {n}",
                    obj.label()
                );
            }
        }
    }
}

/// The training loss with a 3-frame history equals the host loss: each
/// target frame `t ≥ 3` predicted from frames `t−3..t−1` and their actions.
#[test]
fn history_training_loss_matches_host() {
    let m = history_model(Objective::sg());
    let (batch, window) = (2usize, 6usize);
    let mut rng = Rng::new(3);
    let obs: Vec<f32> = (0..batch * window * 3)
        .map(|_| rng.normal() as f32)
        .collect();
    let act: Vec<f32> = (0..batch * (window - 1))
        .map(|_| rng.normal() as f32)
        .collect();
    let f = m.bind(rlx_svreg::model::train_graph(&m.cfg, batch, window));
    let loss = f64::from(f.run_on(Device::Cpu, &[("obs", &obs), ("act", &act)])[0][0]);
    let z = m.encode(&obs); // [batch·window, 2]
    let mut acc = 0.0;
    for b in 0..batch {
        for t in 3..window {
            let zh: Vec<f32> = (t - 3..t)
                .flat_map(|k| z[(b * window + k) * 2..(b * window + k) * 2 + 2].to_vec())
                .collect();
            let ah: Vec<f32> = (t - 3..t).map(|k| act[b * (window - 1) + k]).collect();
            let p = host_predict(&m, &zh, &ah);
            acc += (0..2)
                .map(|j| f64::from(p[j] - z[(b * window + t) * 2 + j]).powi(2))
                .sum::<f64>();
        }
    }
    let want = acc / (batch * (window - 3)) as f64;
    assert!(
        (loss - want).abs() < 1e-5 * (1.0 + want),
        "graph {loss} vs host {want}"
    );
}

/// CEM with history on known dynamics: the newest latent moves by 0.1·a and
/// older frames are ignored, so the first action points at the goal.
#[test]
fn cem_with_history_plans_toward_the_goal() {
    let mut m = history_model(Objective::sg());
    m.cfg.latent = 2;
    m.cfg.act_dim = 2;
    m.cfg.obs_dim = 2;
    let mut a = vec![0f32; 6 * 2];
    a[4 * 2] = 1.0; // newest frame, identity
    a[5 * 2 + 1] = 1.0;
    let mut b = vec![0f32; 6 * 2];
    b[4 * 2] = 0.1; // newest action
    b[5 * 2 + 1] = 0.1;
    m.params = vec![
        ("enc_w".into(), vec![1.0, 0.0, 0.0, 1.0]),
        ("pred_a".into(), a),
        ("pred_b".into(), b),
    ];
    let cem = rlx_svreg::Cem::new(&m, rlx_svreg::CemOptions::default());
    // Old frames far away must not matter.
    let zh = [9.0, 9.0, -9.0, 9.0, 0.0, 0.0];
    let past = [1.0, 1.0, -1.0, -1.0];
    let plan = cem.plan_from(&zh, &past, &[2.0, -2.0], &mut Rng::new(3));
    assert!(
        plan[0] > 0.8 && plan[1] < -0.8,
        "first action {:?}",
        &plan[..2]
    );
}

#[test]
fn history_model_trains_on_the_maze() {
    let world = MazeWorld::place_cells(Maze::u_maze(), 32, 1);
    let ep = world.episode(2000, 10, &mut Rng::new(0));
    let cfg = WorldModelConfig {
        history: 3,
        ..WorldModelConfig::new(
            32,
            2,
            8,
            Net::Mlp { hidden: 32 },
            Net::Mlp { hidden: 32 },
            Objective::slow_svreg(10.0, 1),
        )
    };
    let o = TrainOptions {
        steps: 100,
        window: 6,
        ..TrainOptions::default()
    };
    let t = train(&cfg, &[ep.traj], &o).unwrap();
    assert!(
        t.losses[99] < t.losses[0],
        "{} → {}",
        t.losses[0],
        t.losses[99]
    );
    assert_eq!(t.model.param("pred_w0").unwrap().len(), 3 * 8 * 32);
}

fn variance_cfg(o: Objective) -> WorldModelConfig {
    WorldModelConfig::new(
        32,
        2,
        8,
        Net::Mlp { hidden: 32 },
        Net::Mlp { hidden: 32 },
        o,
    )
}

fn column_vars(z: &[f32], r: usize) -> Vec<f64> {
    let n = z.len() / r;
    (0..r)
        .map(|j| {
            let m = (0..n).map(|i| f64::from(z[i * r + j])).sum::<f64>() / n as f64;
            (0..n)
                .map(|i| (f64::from(z[i * r + j]) - m).powi(2))
                .sum::<f64>()
                / n as f64
        })
        .collect()
}

#[test]
fn variance_target_sets_the_spectrum() {
    use rlx_svreg::model::{VarianceKind, VarianceTarget};
    let data = arm_data();
    let target = VarianceTarget {
        first: 2,
        count: 3,
        decay: 1.0,
        weight: 25.0,
        kind: VarianceKind::Covariance,
    };
    let cfg = variance_cfg(Objective::sg().with_variance(target));
    let t = train(&cfg, std::slice::from_ref(&data), &opts(1500)).unwrap();
    let v = column_vars(&t.model.encode(&data.obs), 8);
    eprintln!(
        "variances {v:.2?}, targets {:.2?}",
        target.stds().iter().map(|s| s * s).collect::<Vec<_>>()
    );
    assert!(
        v[2] > 1.5 * v[3] && v[3] > 1.3 * v[4] && v[2] > 1.2,
        "{v:?}"
    );
}

#[test]
fn anchored_block_stays_fixed_and_reaches_the_latent() {
    let data = arm_data();
    let k = 3;
    let mut rng = rlx_svreg::Rng::new(5);
    let anchor: Vec<f32> = (0..32 * k).map(|_| rng.normal() as f32).collect();
    let mut cfg = variance_cfg(
        Objective::slow_svreg(10.0, 1)
            .with_whitening(5.0)
            .with_cross(5.0),
    );
    cfg.anchor = k;
    let o = TrainOptions {
        init: Some(vec![("enc_anchor".into(), anchor.clone())]),
        ..opts(60)
    };
    let t = train(&cfg, std::slice::from_ref(&data), &o).unwrap();
    assert_eq!(t.model.param("enc_anchor").unwrap(), anchor.as_slice());
    let z = t.model.encode(&data.obs);
    for (row, zr) in data.obs.chunks(32).zip(z.chunks(8)).take(50) {
        for j in 0..k {
            let want: f32 = (0..32).map(|i| row[i] * anchor[i * k + j]).sum();
            assert!((zr[j] - want).abs() < 1e-3 * (1.0 + want.abs()));
        }
    }
    assert!(train(&cfg, std::slice::from_ref(&data), &opts(1)).is_err());
}

#[test]
fn hard_whitening_gives_white_latents() {
    let data = arm_data();
    let mut cfg = variance_cfg(Objective::sg());
    cfg.hard_whiten = true;
    let t = train(&cfg, std::slice::from_ref(&data), &opts(60)).unwrap();
    let z = t.model.encode(&data.obs);
    let v = column_vars(&z, 8);
    assert!(v.iter().all(|x| (0.7..1.05).contains(x)), "{v:?}");
}

#[test]
fn residual_anchor_starts_at_the_anchor() {
    let data = arm_data();
    let mut rng = rlx_svreg::Rng::new(5);
    let anchor: Vec<f32> = (0..32 * 8).map(|_| rng.normal() as f32).collect();
    let mut cfg = variance_cfg(Objective::slow_svreg(10.0, 1).with_whitening(5.0));
    (cfg.anchor, cfg.anchor_residual) = (8, true);
    let run = |steps: usize| {
        let o = TrainOptions {
            init: Some(vec![("enc_anchor".into(), anchor.clone())]),
            ..opts(steps)
        };
        train(&cfg, std::slice::from_ref(&data), &o).unwrap().model
    };
    let off = |m: &rlx_svreg::WorldModel| -> f32 {
        let z = m.encode(&data.obs);
        data.obs
            .chunks(32)
            .zip(z.chunks(8))
            .flat_map(|(row, zr)| {
                (0..8).map(|j| {
                    let want: f32 = (0..32).map(|i| row[i] * anchor[i * 8 + j]).sum();
                    (zr[j] - want).abs()
                })
            })
            .fold(0.0, f32::max)
    };
    let (start, end) = (run(0), run(40));
    assert!(off(&start) < 1e-3, "starts {} off the anchor", off(&start));
    assert!(off(&end) > 0.01, "never leaves the anchor");
    assert_eq!(end.param("enc_anchor").unwrap(), anchor.as_slice());
}

#[test]
fn grouped_batches_take_each_run_from_one_group() {
    use rlx_svreg::train::{Trajectory, WindowSampler};
    // Trajectory i holds the constant i; groups are unsorted ids.
    let data: Vec<Trajectory> = (0..6)
        .map(|i| Trajectory {
            obs: vec![i as f32; 5],
            act: Vec::new(),
            obs_dim: 1,
            act_dim: 0,
        })
        .collect();
    let group = [7, 2, 7, 9, 2, 9];
    let s = WindowSampler::new(&data, 3)
        .unwrap()
        .with_groups(&group, 4)
        .unwrap();
    let mut rng = rlx_svreg::Rng::new(1);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..20 {
        let (obs, _) = s.sample(12, &mut rng);
        for run in obs.chunks(4 * 3) {
            let ids: Vec<usize> = run.iter().map(|v| group[*v as usize]).collect();
            assert!(ids.iter().all(|g| *g == ids[0]), "{ids:?}");
            seen.insert(ids[0]);
        }
    }
    assert_eq!(seen.len(), 3);
    assert!(
        WindowSampler::new(&data, 3)
            .unwrap()
            .with_groups(&[1], 4)
            .is_err()
    );
    // Cycling: the same order of groups in every batch.
    let c = WindowSampler::new(&data, 3)
        .unwrap()
        .with_groups(&group, 4)
        .unwrap();
    let (obs, _) = c.cycling(true).sample(12, &mut rng);
    let order: Vec<usize> = obs.chunks(4 * 3).map(|r| group[r[0] as usize]).collect();
    assert_eq!(order, vec![2, 7, 9]);
}
