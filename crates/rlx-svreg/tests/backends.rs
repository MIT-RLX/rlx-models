//! Training on every compiled-in GPU backend follows the CPU run: same
//! per-step losses and the same encoder outputs, within float tolerance.
//!
//! ```text
//! cargo test -p rlx-svreg --release --features apple-silicon --test backends -- --nocapture
//! ```

use rlx_svreg::{Net, Objective, PointNav, Rng, TrainOptions, WorldModelConfig, train};
use rlx_tensor::{Device, available_devices};

#[test]
fn gpu_training_matches_cpu() {
    let world = PointNav::new(32, 3);
    let mut rng = Rng::new(0);
    let data = world.episode(3000, 5, &mut rng);
    let probe = world.episode(200, 5, &mut rng);
    let cfg = WorldModelConfig {
        obs_dim: 32,
        act_dim: 2,
        latent: 8,
        encoder: Net::Mlp { hidden: 64 },
        predictor: Net::Mlp { hidden: 64 },
        objective: Objective::slow_svreg(10.0, 1),
        head: None,
        history: 1,
        anchor: 0,
        anchor_residual: false,
        hard_whiten: false,
    };
    let run = |device| {
        let opts = TrainOptions {
            steps: 100,
            encoder_lr: 5e-4,
            predictor_lr: 5e-4,
            device,
            ..TrainOptions::default()
        };
        let t = train(&cfg, std::slice::from_ref(&data.traj), &opts).unwrap();
        (t.losses, t.model.encode(&probe.traj.obs))
    };
    let (cpu_loss, cpu_z) = run(Device::Cpu);
    let mut checked = 0;
    for device in available_devices() {
        if device == Device::Cpu {
            continue;
        }
        let (loss, z) = run(device);
        let dl = loss
            .iter()
            .zip(&cpu_loss)
            .map(|(a, b)| ((a - b) / b.abs().max(1e-3)).abs())
            .fold(0f32, f32::max);
        let scale = cpu_z.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let dz = z
            .iter()
            .zip(&cpu_z)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{device:?}: max relative loss gap {dl:.2e} over 100 steps, max |Δz| {dz:.2e} (|z| ≤ {scale:.2})"
        );
        assert!(dl < 1e-2, "{device:?}: loss differs from CPU by {dl:.3e}");
        assert!(
            dz < 2e-2 * scale.max(1.0),
            "{device:?}: encoder outputs differ by {dz:.3e}"
        );
        checked += 1;
    }
    eprintln!("checked {checked} GPU backend(s)");
}

/// The CNN encoder (first-person maze images) trains the same on every GPU
/// backend as on CPU.
#[test]
fn gpu_cnn_training_matches_cpu() {
    use rlx_svreg::{Maze, MazeWorld};
    let world = MazeWorld::first_person(Maze::u_maze(), 32, 16);
    let mut rng = Rng::new(0);
    let data = world.episode(600, 10, &mut rng);
    let probe = world.episode(50, 10, &mut rng);
    let cfg = WorldModelConfig::new(
        world.obs_dim(),
        2,
        8,
        Net::Cnn {
            channels: 3,
            height: 16,
            width: 32,
            filters: 8,
            extra: 0,
        },
        Net::Mlp { hidden: 32 },
        Objective::slow_svreg(10.0, 1),
    );
    let run = |device| {
        let opts = TrainOptions {
            steps: 30,
            encoder_lr: 5e-4,
            predictor_lr: 5e-4,
            device,
            ..TrainOptions::default()
        };
        let t = train(&cfg, std::slice::from_ref(&data.traj), &opts).unwrap();
        (t.losses, t.model.encode(&probe.traj.obs))
    };
    let (cpu_loss, cpu_z) = run(Device::Cpu);
    for device in available_devices() {
        if device == Device::Cpu {
            continue;
        }
        let (loss, z) = run(device);
        let dl = loss
            .iter()
            .zip(&cpu_loss)
            .map(|(a, b)| ((a - b) / b.abs().max(1e-3)).abs())
            .fold(0f32, f32::max);
        let scale = cpu_z.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let dz = z
            .iter()
            .zip(&cpu_z)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{device:?} CNN: max relative loss gap {dl:.2e}, max |Δz| {dz:.2e} (|z| ≤ {scale:.2})"
        );
        assert!(
            dl < 1e-2,
            "{device:?}: CNN loss differs from CPU by {dl:.3e}"
        );
        assert!(
            dz < 2e-2 * scale.max(1.0),
            "{device:?}: CNN encoder outputs differ by {dz:.3e}"
        );
    }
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

/// The EEGNet encoder (grouped convolutions, average pooling) trains the
/// same on every GPU backend as on CPU.
#[test]
fn gpu_eegnet_training_matches_cpu() {
    let (c, t) = (8, 128);
    let data = eeg_frames(400, c, t, 0);
    let probe = eeg_frames(40, c, t, 1);
    let cfg = WorldModelConfig::new(
        c * t,
        0,
        8,
        Net::EegNet {
            channels: c,
            samples: t,
            f1: 8,
            depth: 2,
            f2: 16,
            extra: 0,
        },
        Net::Mlp { hidden: 32 },
        Objective::slow_svreg(10.0, 1),
    );
    let run = |device| {
        let opts = TrainOptions {
            steps: 30,
            encoder_lr: 5e-4,
            predictor_lr: 5e-4,
            device,
            ..TrainOptions::default()
        };
        let t = train(&cfg, std::slice::from_ref(&data), &opts).unwrap();
        (t.losses, t.model.encode(&probe.obs))
    };
    let (cpu_loss, cpu_z) = run(Device::Cpu);
    for device in available_devices() {
        if device == Device::Cpu {
            continue;
        }
        let (loss, z) = run(device);
        let dl = loss
            .iter()
            .zip(&cpu_loss)
            .map(|(a, b)| ((a - b) / b.abs().max(1e-3)).abs())
            .fold(0f32, f32::max);
        let scale = cpu_z.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let dz = z
            .iter()
            .zip(&cpu_z)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{device:?} EEGNet: max relative loss gap {dl:.2e}, max |Δz| {dz:.2e} (|z| ≤ {scale:.2})"
        );
        assert!(
            dl < 1e-2,
            "{device:?}: EEGNet loss differs from CPU by {dl:.3e}"
        );
        assert!(
            dz < 2e-2 * scale.max(1.0),
            "{device:?}: EEGNet encoder outputs differ by {dz:.3e}"
        );
    }
}

/// The per-channel encoder trains the same on every GPU backend as on CPU.
#[test]
fn gpu_per_channel_training_matches_cpu() {
    let (c, t) = (8, 32);
    let data = eeg_frames(400, c, t, 2);
    let probe = eeg_frames(40, c, t, 3);
    let cfg = WorldModelConfig::new(
        c * t,
        0,
        8,
        Net::PerChannel {
            channels: c,
            features: t,
            hidden: 16,
            embed: 4,
            extra: 0,
        },
        Net::Mlp { hidden: 32 },
        Objective::slow_iso_svreg(10.0, 1),
    );
    let run = |device| {
        let opts = TrainOptions {
            steps: 30,
            encoder_lr: 5e-4,
            predictor_lr: 5e-4,
            device,
            ..TrainOptions::default()
        };
        let t = train(&cfg, std::slice::from_ref(&data), &opts).unwrap();
        (t.losses, t.model.encode(&probe.obs))
    };
    let (cpu_loss, cpu_z) = run(Device::Cpu);
    for device in available_devices() {
        if device == Device::Cpu {
            continue;
        }
        let (loss, z) = run(device);
        let dl = loss
            .iter()
            .zip(&cpu_loss)
            .map(|(a, b)| ((a - b) / b.abs().max(1e-3)).abs())
            .fold(0f32, f32::max);
        let scale = cpu_z.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let dz = z
            .iter()
            .zip(&cpu_z)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{device:?} per-channel: max relative loss gap {dl:.2e}, max |Δz| {dz:.2e} (|z| ≤ {scale:.2})"
        );
        assert!(dl < 1e-2, "{device:?}: loss differs from CPU by {dl:.3e}");
        assert!(
            dz < 2e-2 * scale.max(1.0),
            "{device:?}: outputs differ by {dz:.3e}"
        );
    }
}

/// The channel-attention encoder trains the same on every GPU backend as
/// on CPU.
#[test]
fn gpu_channel_attention_training_matches_cpu() {
    let (c, f) = (8, 4);
    let data = eeg_frames(400, c, f, 4);
    let probe = eeg_frames(40, c, f, 5);
    let cfg = WorldModelConfig::new(
        c * f,
        0,
        8,
        Net::ChannelAttention {
            channels: c,
            features: f,
            dim: 16,
            extra: 0,
            flatten: false,
        },
        Net::Mlp { hidden: 32 },
        Objective::slow_iso_svreg(10.0, 1),
    );
    let run = |device| {
        let opts = TrainOptions {
            steps: 30,
            encoder_lr: 5e-4,
            predictor_lr: 5e-4,
            device,
            ..TrainOptions::default()
        };
        let t = train(&cfg, std::slice::from_ref(&data), &opts).unwrap();
        (t.losses, t.model.encode(&probe.obs))
    };
    let (cpu_loss, cpu_z) = run(Device::Cpu);
    for device in available_devices() {
        if device == Device::Cpu {
            continue;
        }
        let (loss, z) = run(device);
        let dl = loss
            .iter()
            .zip(&cpu_loss)
            .map(|(a, b)| ((a - b) / b.abs().max(1e-3)).abs())
            .fold(0f32, f32::max);
        let scale = cpu_z.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let dz = z
            .iter()
            .zip(&cpu_z)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{device:?} channel attention: max relative loss gap {dl:.2e}, max |Δz| {dz:.2e} (|z| ≤ {scale:.2})"
        );
        assert!(dl < 1e-2, "{device:?}: loss differs from CPU by {dl:.3e}");
        assert!(
            dz < 2e-2 * scale.max(1.0),
            "{device:?}: outputs differ by {dz:.3e}"
        );
    }
}
