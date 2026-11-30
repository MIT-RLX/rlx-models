//! Goal reaching in walled mazes (Section 5, Tables 1–2) with the paper's
//! selection protocol (App. C.4): every method's grid is trained on
//! selection seeds and scored by planning success on a separate goal set;
//! the best setting (ties → lower learning rate, then smaller weight) is
//! retrained on fresh seeds and evaluated on a third goal set.
//!
//! Reports easy / hard planning success, geodesic and local distance rank
//! correlation, jaggedness over scripted shortest routes, position readout
//! R² and effective dimension — mean ± s.d. over seeds.
//!
//! ```text
//! cargo run -p rlx-svreg --release --example maze -- \
//!     [--layout medium|u] [--view place|place-euclidean|topdown|firstperson] [--sweep none|lr|full]
//!     [--seeds 6] [--sel-seeds 2] [--episodes 20] [--sel-episodes 12] [--steps 3000]
//!     [--frames N] [--latent 16] [--history 1] [--methods SG,SVReg,…] [--threads N] [--device cpu]
//!     [--plan-device cpu]   (e.g. train on metal, plan on cpu: CEM makes many tiny calls)
//!     [--out results.json]
//! ```

use anyhow::{Result, bail};
use rlx_svreg::metrics::{Rows, jaggedness, participation_ratio, ridge_r2, spearman};
use rlx_svreg::train::default_threads;
use rlx_svreg::{
    Cem, CemOptions, Geodesic, Maze, MazeWorld, Net, Objective, Pose, Rng, TrainOptions,
    Trajectory, WorldModel, WorldModelConfig, par_map, train,
};
use rlx_tensor::Device;

/// One method of the comparison and its sweep grid.
struct Method {
    name: &'static str,
    /// `(label, objective)` in ascending weight order.
    grid: Vec<(String, Objective)>,
    /// Grid entry used when weights are not swept.
    default: usize,
    two_stage: bool,
}

fn methods(latent: usize) -> Vec<Method> {
    let slow = (latent / 8).max(1);
    let weights = |ws: &[f32], f: &dyn Fn(f32) -> Objective| -> Vec<(String, Objective)> {
        ws.iter().map(|w| (format!("w={w}"), f(*w))).collect()
    };
    let lam = [1.0, 3.0, 10.0, 30.0, 100.0];
    let mut sigreg = weights(&[0.3, 3.0, 30.0], &|w| Objective::sigreg_bn(w, false));
    sigreg.extend(
        [0.3, 3.0, 30.0]
            .iter()
            .map(|w| (format!("w={w} per-frame"), Objective::sigreg_bn(*w, true))),
    );
    vec![
        Method {
            name: "SG",
            grid: vec![("-".into(), Objective::sg())],
            default: 0,
            two_stage: false,
        },
        Method {
            name: "SG (EMA 0.99)",
            grid: vec![("m=0.99".into(), Objective::sg_ema(0.99))],
            default: 0,
            two_stage: false,
        },
        Method {
            name: "SG + straightening",
            grid: weights(&[0.01, 0.1, 1.0, 10.0], &Objective::sg_straightening),
            default: 2,
            two_stage: false,
        },
        Method {
            name: "SG + SVReg",
            grid: weights(&[1.0, 10.0, 100.0], &Objective::sg_svreg),
            default: 1,
            two_stage: false,
        },
        Method {
            name: "VICReg",
            grid: weights(&[0.1, 1.0, 10.0], &Objective::vicreg),
            default: 1,
            two_stage: false,
        },
        Method {
            name: "SIGReg-BN",
            grid: sigreg,
            default: 1,
            two_stage: false,
        },
        Method {
            name: "Two-stage",
            grid: vec![("head SVReg w=10".into(), Objective::svreg(10.0))],
            default: 0,
            two_stage: true,
        },
        Method {
            name: "SVReg",
            grid: weights(&lam, &Objective::svreg),
            default: 2,
            two_stage: false,
        },
        Method {
            name: "Slow SVReg",
            grid: weights(&lam, &|w| Objective::slow_svreg(w, slow)),
            default: 2,
            two_stage: false,
        },
    ]
}

const LRS: [f32; 3] = [1e-4, 5e-4, 1e-3];
const DEFAULT_LR: f32 = 5e-4;

#[derive(Clone, Copy)]
struct Goal {
    start: Pose,
    goal: Pose,
}

/// `n` start/goal pairs with geodesic distance in `range`.
fn goals(world: &MazeWorld, geo: &Geodesic, n: usize, range: (f64, f64), seed: u64) -> Vec<Goal> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    while out.len() < n {
        let (a, b) = (world.random_pose(&mut rng), world.random_pose(&mut rng));
        let d = geo.distance(a.p, b.p);
        if d >= range.0 && d < range.1 {
            out.push(Goal { start: a, goal: b });
        }
    }
    out
}

struct Setup {
    world: MazeWorld,
    geo: Geodesic,
    data: Trajectory,
    held: rlx_svreg::Episode,
    routes: Vec<Vec<f32>>,
    cfg: WorldModelConfig,
    steps: usize,
    device: Device,
    /// Device for encoding and CEM rollouts after training.
    plan_device: Device,
}

/// One training run (two stages for the two-stage baseline).
fn train_run(s: &Setup, obj: Objective, two_stage: bool, lr: f32, seed: u64) -> Result<WorldModel> {
    let data = std::slice::from_ref(&s.data);
    let base = TrainOptions {
        steps: s.steps,
        batch: 32,
        // At least 3 predictions per window.
        window: (s.cfg.history + 3).max(4),
        encoder_lr: lr,
        predictor_lr: 5e-4,
        seed,
        device: s.device,
        ..TrainOptions::default()
    };
    if !two_stage {
        let cfg = WorldModelConfig {
            objective: obj,
            ..s.cfg
        };
        let mut m = train(&cfg, data, &base)?.model;
        m.device = s.plan_device;
        return Ok(m);
    }
    // Stage 1: SG encoder. Stage 2: frozen trunk, Linear–GELU–Linear head
    // and predictor trained with SVReg.
    let sg = WorldModelConfig {
        objective: Objective::sg(),
        ..s.cfg
    };
    let trunk = train(&sg, data, &base)?.model;
    let cfg = WorldModelConfig {
        objective: obj,
        head: Some(64),
        ..s.cfg
    };
    let o = TrainOptions {
        init: Some(trunk.params),
        frozen: vec!["enc_".into()],
        predictor_lr: lr.max(1e-4),
        ..base
    };
    let mut m = train(&cfg, data, &o)?.model;
    m.device = s.plan_device;
    Ok(m)
}

/// Planning success (%) on `goals` within 100 steps, success radius 0.4.
fn plan_success(s: &Setup, m: &WorldModel, goals: &[Goal], horizon: usize, seed: u64) -> f64 {
    let cem = Cem::new(
        m,
        CemOptions {
            samples: 128,
            elites: 16,
            iters: 8,
            horizon,
            ..CemOptions::default()
        },
    );
    let enc = m.encoder(1);
    let (h, r) = (m.cfg.history, m.cfg.latent);
    let mut rng = Rng::new(seed);
    let encode = |p: Pose, rng: &mut Rng| {
        let o = s.world.observe(p, rng);
        enc.run_on(m.device, &[("obs", &o)]).swap_remove(0)
    };
    let mut ok = 0;
    for g in goals {
        let zg = encode(g.goal, &mut rng);
        let mut pose = g.start;
        // The last `h` real latents and the `h − 1` actions between them,
        // started by repeating the first frame with zero actions.
        let z0 = encode(pose, &mut rng);
        let mut zh: Vec<f32> = (0..h).flat_map(|_| z0.iter().copied()).collect();
        let mut past = vec![0f32; 2 * (h - 1)];
        for step in 0..100 {
            if step > 0 {
                let z = encode(pose, &mut rng);
                zh.drain(..r);
                zh.extend_from_slice(&z);
            }
            let plan = cem.plan_from(&zh, &past, &zg, &mut rng);
            let a = [plan[0], plan[1]];
            pose = s.world.advance(pose, [f64::from(a[0]), f64::from(a[1])]);
            if h > 1 {
                past.drain(..2);
                past.extend_from_slice(&a);
            }
            let d = ((pose.p[0] - g.goal.p[0]).powi(2) + (pose.p[1] - g.goal.p[1]).powi(2)).sqrt();
            if d < 0.4 {
                ok += 1;
                break;
            }
        }
    }
    100.0 * ok as f64 / goals.len() as f64
}

/// `[geodesic ρ, local ρ, jaggedness, pos R², eff dim]`.
fn geometry(s: &Setup, m: &WorldModel) -> [f64; 5] {
    let r = s.cfg.latent;
    let z = m.encode(&s.held.traj.obs);
    let n = z.len() / r;
    let half = n / 2;
    let pos_r2 = ridge_r2(
        Rows::new(&z[..half * r], r),
        Rows::new(&s.held.states[..half * 2], 2),
        Rows::new(&z[half * r..], r),
        Rows::new(&s.held.states[half * 2..], 2),
        1.0,
    );
    let pr = participation_ratio(Rows::new(&z, r));
    let mut rng = Rng::new(17);
    let (mut dz, mut dg, mut lz, mut lg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let pos = |i: usize| {
        [
            f64::from(s.held.states[2 * i]),
            f64::from(s.held.states[2 * i + 1]),
        ]
    };
    for _ in 0..6000 {
        let (i, j) = (rng.below(n), rng.below(n));
        if i == j {
            continue;
        }
        let d: f64 = (0..r)
            .map(|k| f64::from(z[i * r + k] - z[j * r + k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let g = s.geo.distance(pos(i), pos(j));
        dz.push(d);
        dg.push(g);
        if g <= 1.0 {
            lz.push(d);
            lg.push(g);
        }
    }
    let jag = s
        .routes
        .iter()
        .map(|o| jaggedness(Rows::new(&m.encode(o), r), 9))
        .sum::<f64>()
        / s.routes.len() as f64;
    [spearman(&dz, &dg), spearman(&lz, &lg), jag, pos_r2, pr]
}

fn parse_device(v: &str) -> Result<Device> {
    Ok(match v {
        "cpu" => Device::Cpu,
        "metal" => Device::Metal,
        "mlx" => Device::Mlx,
        "cuda" => Device::Cuda,
        other => bail!("unknown device {other}"),
    })
}

fn mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    (
        m,
        (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt(),
    )
}

fn main() -> Result<()> {
    let mut layout = "medium".to_string();
    let mut view = "place".to_string();
    let mut sweep = "full".to_string();
    let (mut seeds, mut sel_seeds, mut episodes, mut sel_episodes) = (6u64, 2u64, 20usize, 12usize);
    let (mut steps, mut latent, mut history) = (3000usize, 16usize, 1usize);
    let mut frames: Option<usize> = None;
    let mut only: Option<Vec<String>> = None;
    let mut threads: Option<usize> = None;
    let mut device = Device::Cpu;
    let mut plan_device: Option<Device> = None;
    let mut out: Option<String> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < args.len() {
        let v = args[i + 1].clone();
        match args[i].as_str() {
            "--layout" => layout = v,
            "--view" => view = v,
            "--sweep" => sweep = v,
            "--seeds" => seeds = v.parse()?,
            "--sel-seeds" => sel_seeds = v.parse()?,
            "--episodes" => episodes = v.parse()?,
            "--sel-episodes" => sel_episodes = v.parse()?,
            "--steps" => steps = v.parse()?,
            "--frames" => frames = Some(v.parse()?),
            "--latent" => latent = v.parse()?,
            "--history" => history = v.parse()?,
            "--methods" => only = Some(v.split(',').map(|s| s.trim().to_string()).collect()),
            "--threads" => threads = Some(v.parse()?),
            "--out" => out = Some(v),
            "--device" => device = parse_device(&v)?,
            "--plan-device" => plan_device = Some(parse_device(&v)?),
            other => bail!("unknown option {other}"),
        }
        i += 2;
    }
    let threads = threads.unwrap_or_else(|| default_threads(device));

    let maze = match layout.as_str() {
        "u" => Maze::u_maze(),
        "medium" => Maze::medium(),
        other => bail!("unknown layout {other}"),
    };
    let frames = frames.unwrap_or(if layout == "u" { 5000 } else { 20_000 });
    let world = match view.as_str() {
        "place" => MazeWorld::place_cells(maze, 64, 3),
        "place-euclidean" => MazeWorld::place_cells_euclidean(maze, 64, 3),
        "topdown" => MazeWorld::top_down(maze, 40),
        "firstperson" => MazeWorld::first_person(maze, 32, 16),
        other => bail!("unknown view {other}"),
    };
    let encoder = match world.view.image() {
        None => Net::Mlp { hidden: 128 },
        Some((channels, height, width)) => Net::Cnn {
            channels,
            height,
            width,
            filters: 16,
            extra: 0,
        },
    };
    let geo = Geodesic::new(&world.maze, 4);
    let hold = 10;
    let mut rng = Rng::new(0);
    let data = world.episode(frames, hold, &mut rng).traj;
    let held = world.episode(4000, hold, &mut rng);
    // Five smooth shortest routes: two fixed far pairs, three random far pairs.
    let far = goals(&world, &geo, 5, (3.0, f64::INFINITY), 99);
    let routes: Vec<Vec<f32>> = far
        .iter()
        .map(|g| {
            let poses = world.route(&geo, g.start.p, g.goal.p);
            poses
                .iter()
                .flat_map(|p| world.observe(*p, &mut rng))
                .collect()
        })
        .collect();
    let setup = Setup {
        cfg: WorldModelConfig {
            history,
            ..WorldModelConfig::new(
                world.obs_dim(),
                2,
                latent,
                encoder,
                Net::Mlp { hidden: 128 },
                Objective::sg(),
            )
        },
        world,
        geo,
        data,
        held,
        routes,
        steps,
        device,
        plan_device: plan_device.unwrap_or(device),
    };
    // Selection goals mix easy and hard distances (hard goals alone are near
    // zero for every method in these worlds and would select nothing).
    let sel_goals = goals(
        &setup.world,
        &setup.geo,
        sel_episodes,
        (1.0, f64::INFINITY),
        7,
    );
    let easy = goals(&setup.world, &setup.geo, episodes, (1.0, 2.5), 8);
    let hard = goals(&setup.world, &setup.geo, episodes, (3.0, f64::INFINITY), 9);

    let mut ms = methods(latent);
    if let Some(only) = &only {
        ms.retain(|m| only.iter().any(|o| o == m.name));
    }
    eprintln!(
        "{layout} maze, {view} view, {frames} frames, history {history}, sweep {sweep}, {threads} thread(s), train on {}, plan on {}",
        rlx_tensor::device_label(device),
        rlx_tensor::device_label(setup.plan_device)
    );

    // Selection.
    let mut selected: Vec<(f32, usize)> = ms.iter().map(|m| (DEFAULT_LR, m.default)).collect();
    if sweep != "none" {
        let mut jobs = Vec::new();
        for (mi, m) in ms.iter().enumerate() {
            let gis: Vec<usize> = if sweep == "full" {
                (0..m.grid.len()).collect()
            } else {
                vec![m.default]
            };
            for &lr in &LRS {
                for &gi in &gis {
                    for seed in 0..sel_seeds {
                        jobs.push((mi, lr, gi, 1000 + seed));
                    }
                }
            }
        }
        eprintln!("selection: {} runs", jobs.len());
        let scores = par_map(&jobs, threads, |&(mi, lr, gi, seed)| {
            let m = &ms[mi];
            match train_run(&setup, m.grid[gi].1, m.two_stage, lr, seed) {
                Ok(model) => plan_success(&setup, &model, &sel_goals, 10, 123),
                Err(e) => {
                    eprintln!("  {} lr {lr} {}: {e}", m.name, m.grid[gi].0);
                    -1.0
                }
            }
        });
        for (mi, m) in ms.iter().enumerate() {
            // Mean over selection seeds; ascending lr then weight, strict > keeps ties low.
            let mut best = (f64::NEG_INFINITY, DEFAULT_LR, m.default);
            for &lr in &LRS {
                for gi in 0..m.grid.len() {
                    let v: Vec<f64> = jobs
                        .iter()
                        .zip(&scores)
                        .filter(|((j, l, g, _), _)| *j == mi && *l == lr && *g == gi)
                        .map(|(_, s)| *s)
                        .collect();
                    if v.is_empty() {
                        continue;
                    }
                    let mean = v.iter().sum::<f64>() / v.len() as f64;
                    eprintln!(
                        "  {:<20} lr {lr:<7} {:<18} selection success {mean:5.1}%",
                        m.name, m.grid[gi].0
                    );
                    if mean > best.0 {
                        best = (mean, lr, gi);
                    }
                }
            }
            selected[mi] = (best.1, best.2);
        }
    }

    // Evaluation on fresh seeds and fresh goals.
    let jobs: Vec<(usize, u64)> = (0..ms.len())
        .flat_map(|mi| (1..=seeds).map(move |s| (mi, s)))
        .collect();
    eprintln!("evaluation: {} runs", jobs.len());
    let rows = par_map(&jobs, threads, |&(mi, seed)| {
        let m = &ms[mi];
        let (lr, gi) = selected[mi];
        let model = train_run(&setup, m.grid[gi].1, m.two_stage, lr, seed).ok()?;
        let e = plan_success(&setup, &model, &easy, 5, 1000 + seed);
        let h = plan_success(&setup, &model, &hard, 10, 2000 + seed);
        let g = geometry(&setup, &model);
        eprintln!(
            "  {} seed {seed}: easy {e:.0}% hard {h:.0}% geo ρ {:.3} jag {:.2}",
            m.name, g[0], g[2]
        );
        Some([e, h, g[0], g[1], g[2], g[3], g[4]])
    });

    println!(
        "{:<20} {:<26} {:>11} {:>11} {:>12} {:>12} {:>10} {:>12} {:>9}",
        "method", "selected", "easy %", "hard %", "geo ρ", "local ρ", "jag", "pos R²", "eff dim"
    );
    let mut json = Vec::new();
    for (mi, m) in ms.iter().enumerate() {
        let rs: Vec<[f64; 7]> = jobs
            .iter()
            .zip(&rows)
            .filter(|((j, _), _)| *j == mi)
            .filter_map(|(_, r)| *r)
            .collect();
        let col = |k: usize| mean_sd(&rs.iter().map(|r| r[k]).collect::<Vec<_>>());
        let (lr, gi) = selected[mi];
        let setting = format!("lr {lr} {}", m.grid[gi].0);
        let f = |k: usize, p: usize| {
            let (a, b) = col(k);
            format!("{a:.p$}±{b:.p$}")
        };
        println!(
            "{:<20} {:<26} {:>11} {:>11} {:>12} {:>12} {:>10} {:>12} {:>9}",
            m.name,
            setting,
            f(0, 1),
            f(1, 1),
            f(2, 3),
            f(3, 3),
            f(4, 2),
            f(5, 3),
            f(6, 1)
        );
        json.push(serde_json::json!({
            "method": m.name, "setting": setting, "runs": rs.len(),
            "easy": col(0), "hard": col(1), "geodesic_rho": col(2), "local_rho": col(3),
            "jaggedness": col(4), "pos_r2": col(5), "eff_dim": col(6),
        }));
    }
    if let Some(path) = out {
        std::fs::write(&path, serde_json::to_string_pretty(&json)?)?;
        eprintln!("wrote {path}");
    }
    Ok(())
}
