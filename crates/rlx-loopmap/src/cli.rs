// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! `rlx-loopmap` — reconstruct, train, and run the controlled study.

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::dataset::{Dataset, DatasetOptions, SceneSpec};
use crate::graph::Geometry;
use crate::preprocess::load_images;
use crate::runner::{LoopMap, Stopping};
use crate::study::{Study, StudyConfig, StudyTrainOptions};
use crate::synthetic::Rng;
use crate::train::{RddTrainer, Sample, TrainOptions};

const HELP: &str = "rlx-loopmap — LoopMap structure-from-motion (looped VGGT-Omega)

usage:
  rlx-loopmap [run] --weights DIR --image A.jpg --image B.jpg … [options]
  rlx-loopmap train (--weights DIR | --random-init) (--scene SPEC… | --data DIR | --synthetic N) [options]
  rlx-loopmap dataset-info --scene SPEC … [--scenes LIST]
  rlx-loopmap make-scene --out DIR [--views N] [--size HxW] [--seed S]   (a procedural scene.json scene)
  rlx-loopmap make-samples --out DIR --count N [--scene SPEC… | synthetic] [--views V] [--size HxW]
  rlx-loopmap study [options]

run:
  --weights DIR        facebook/loopmap directory (model.safetensors + config.json)
  --image PATH         a view; repeat (same aspect ratio)
  --frames DIR         every .png / .jpg / .jpeg in DIR, in name order
  --long-side N        resize so the long side is N (512)
  --cutoff G           stop once the latent change is below G (0.2)
  --max-steps K        passes at most (32)
  --patience P         consecutive changes below the cutoff (1)
  --fixed K            exactly K passes (no stopping rule)
  --decode-steps LIST  also decode these passes, e.g. 1,4
  --device D           cpu | metal | mlx | wgpu | cuda | vulkan | rocm (cpu)
  --out DIR            cameras.json, depth.f32 ([F, H, W] little-endian), points.ply

train (random-depth detached, Sec. 3.4):
  --weights DIR        start from a checkpoint; or --random-init (small random model)
  --scene SPEC         a real scene, KIND:PATH[?key=value&…]; repeat. KIND = scene | colmap |
                       nerf | tum (see `rlx_loopmap::dataset`); a fresh sample every step
  --scenes LIST        a file of SPECs, one per line
  --views LIST         view counts to draw, e.g. 2,4,8 (4); each is one training graph
  --size HxW           training image size, multiples of 16 (224x320 real, 64x64 synthetic)
  --no-jitter          center crops instead of random ones
  --data DIR           or pre-made sample files (*.safetensors: images, depth, intrinsics, cam_from_world)
  --synthetic N        or N procedural scenes
  --steps N            (1000)   --lr F (1e-5)   --k-train K (4)
  --warmup N (100)     --decay N (steps / 5)    --weight-decay F (0.05)
  --muon               Muon on matrices (one geometry per run)
  --freeze-encoder     train everything but the image encoder
  --log-every N        (10)
  --eval-scene SPEC    held-out scene(s); every --eval-every N steps (and at the start and
                       end), the loss after 1..=--eval-passes K passes (4) on --eval-count
                       fixed samples (16), center-cropped, same --views / --size
  --out DIR            trained checkpoint (model.safetensors + config.json); with
                       --eval-scene, the one with the lowest held-out loss

study (controlled ring study, Sec. 5.1):
  --layers L (4)  --width W (256)  --heads H (8)  --steps N (100000)  --lr F (5e-4)
  --batch B (16)  --max-views V (65)  --min-views V (3)
  --loop-steps N       then add the looped fusion and train N more steps (lr --loop-lr, 1e-3)
  --k-max K (8)        passes per looped step drawn from 1..=K
  --detached           random-depth detached looped steps instead of full unrolling
  --clip F             gradient-norm clip (1.0; 0 = off)
  --save-single PATH   write the single-pass model; --load-single PATH skips its training
  --eval-views V (65)  --eval-rings N (512)  --eval-passes K (32)  --eval-overlap W (1)";

/// Entry point.
pub fn run(args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    match args.first().map(String::as_str) {
        Some("train") => train(&args[1..]),
        Some("make-samples") => make_samples(&args[1..]),
        Some("dataset-info") => dataset_info(&args[1..]),
        Some("make-scene") => make_scene(&args[1..]),
        Some("study") => study(&args[1..]),
        Some("run") => reconstruct(&args[1..]),
        _ => reconstruct(args),
    }
}

/// Flags as `(name, value)`; booleans get an empty value.
fn flags(args: &[String], booleans: &[&str]) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        ensure!(a.starts_with("--"), "unexpected argument {a}\n\n{HELP}");
        if booleans.contains(&a.as_str()) {
            out.push((a.clone(), String::new()));
            i += 1;
        } else {
            let v = req(args, &mut i)?;
            out.push((a.clone(), v));
        }
    }
    Ok(out)
}

fn get<'a>(f: &'a [(String, String)], name: &str) -> Option<&'a str> {
    f.iter()
        .rev()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

fn num<T: std::str::FromStr>(f: &[(String, String)], name: &str, default: T) -> Result<T> {
    match get(f, name) {
        Some(v) => v
            .parse()
            .map_err(|_| anyhow::anyhow!("{name}: cannot parse {v:?}")),
        None => Ok(default),
    }
}

fn size(f: &[(String, String)], default: (usize, usize)) -> Result<(usize, usize)> {
    match get(f, "--size") {
        Some(v) => {
            let (h, w) = v.split_once('x').context("--size is HxW")?;
            Ok((h.parse()?, w.parse()?))
        }
        None => Ok(default),
    }
}

fn reconstruct(args: &[String]) -> Result<()> {
    let f = flags(args, &[])?;
    let weights = get(&f, "--weights").context("--weights is required")?;
    let device = parse_standard_device("loopmap", get(&f, "--device").unwrap_or("cpu"))?;
    let mut images: Vec<PathBuf> = f
        .iter()
        .filter(|(k, _)| k == "--image")
        .map(|(_, v)| PathBuf::from(v))
        .collect();
    if let Some(dir) = get(&f, "--frames") {
        images.extend(frames_in(Path::new(dir))?);
    }
    ensure!(!images.is_empty(), "give views with --image or --frames");
    let mut lm = LoopMap::open(weights, device)?;
    let patch = lm.model().config.patch_size;
    let (pixels, h, w) = load_images(&images, num(&f, "--long-side", 512)?, patch)?;
    let g = Geometry {
        frames: images.len(),
        height: h,
        width: w,
    };
    let stopping = match get(&f, "--fixed") {
        Some(k) => Stopping::fixed(k.parse()?),
        None => Stopping {
            cutoff: num(&f, "--cutoff", 0.2)?,
            max_steps: num(&f, "--max-steps", 32)?,
            patience: num(&f, "--patience", 1)?,
        },
    };
    let decode: Vec<usize> = match get(&f, "--decode-steps") {
        Some(v) => v.split(',').map(str::parse).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let t0 = std::time::Instant::now();
    let out = lm.run(&pixels, g, stopping, &decode)?;
    eprintln!(
        "{} views {h}×{w}: stopped at pass {} ({}), {} passes in {:.1} s; latent changes {:?}",
        g.frames,
        out.stop_step,
        if out.stopped {
            "rule fired"
        } else {
            "max steps"
        },
        out.executed_steps,
        t0.elapsed().as_secs_f64(),
        out.signals
            .iter()
            .map(|s| (s * 1e3).round() / 1e3)
            .collect::<Vec<_>>()
    );
    let cams = out.cameras()?;
    if let Some(dir) = get(&f, "--out") {
        let dir = Path::new(dir);
        std::fs::create_dir_all(dir)?;
        let json = serde_json::json!({
            "views": images.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "height": h,
            "width": w,
            "stop_step": out.stop_step,
            "stopped": out.stopped,
            "signals": out.signals,
            "camera_to_world": cams.camera_to_world,
            "intrinsics": cams.intrinsics,
            "pose_enc": out.endpoint.pose_enc.chunks(9).collect::<Vec<_>>(),
        });
        std::fs::write(
            dir.join("cameras.json"),
            serde_json::to_string_pretty(&json)?,
        )?;
        let bytes: Vec<u8> = out
            .endpoint
            .depth
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(dir.join("depth.f32"), bytes)?;
        write_ply(&dir.join("points.ply"), &cams.points, &pixels, g)?;
        eprintln!("wrote {}", dir.display());
    } else {
        for (i, m) in cams.camera_to_world.iter().enumerate() {
            println!(
                "view {i}: position ({:.3}, {:.3}, {:.3})",
                m[0][3], m[1][3], m[2][3]
            );
        }
    }
    Ok(())
}

fn frames_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("png" | "jpg" | "jpeg")
            )
        })
        .collect();
    v.sort();
    Ok(v)
}

/// Colored points (every pixel of every view) as binary little-endian PLY.
fn write_ply(path: &Path, points: &[f32], images: &[f32], g: Geometry) -> Result<()> {
    let hw = g.height * g.width;
    let n = g.frames * hw;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(
        file,
        "ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )?;
    for f in 0..g.frames {
        for p in 0..hw {
            let o = (f * hw + p) * 3;
            for c in 0..3 {
                file.write_all(&points[o + c].to_le_bytes())?;
            }
            for c in 0..3 {
                let v = images[(f * 3 + c) * hw + p];
                file.write_all(&[(v.clamp(0.0, 1.0) * 255.0).round() as u8])?;
            }
        }
    }
    Ok(())
}

fn train(args: &[String]) -> Result<()> {
    let f = flags(
        args,
        &["--random-init", "--muon", "--freeze-encoder", "--no-jitter"],
    )?;
    let device = parse_standard_device("loopmap", get(&f, "--device").unwrap_or("cpu"))?;
    let lm = if let Some(w) = get(&f, "--weights") {
        LoopMap::open(w, device)?
    } else if get(&f, "--random-init").is_some() {
        let cfg = crate::tiny::tiny_config();
        let w = crate::tiny::random_checkpoint(
            &cfg,
            crate::tiny::TinyDims::default(),
            num(&f, "--seed", 0)?,
        );
        LoopMap::from_weights(w, cfg, device)?
    } else {
        bail!("train needs --weights DIR or --random-init");
    };
    let data = data_source(&f)?;
    let steps: usize = num(&f, "--steps", 1000)?;
    let opts = TrainOptions {
        k_train: num(&f, "--k-train", 4)?,
        lr: num(&f, "--lr", 1e-5)?,
        weight_decay: num(&f, "--weight-decay", 0.05)?,
        warmup: num(&f, "--warmup", 100)?,
        decay: num(&f, "--decay", steps / 5)?,
        steps,
        muon: get(&f, "--muon").is_some(),
        train_encoder: get(&f, "--freeze-encoder").is_none(),
        seed: num(&f, "--seed", 0)?,
        device,
        ..TrainOptions::default()
    };
    let log_every: usize = num(&f, "--log-every", 10)?;
    let mut tr = RddTrainer::new(lm, opts)?;
    let eval = eval_set(&f)?;
    let eval_every: usize = num(&f, "--eval-every", 500)?;
    let eval_passes: usize = num(&f, "--eval-passes", 4)?;
    let out = get(&f, "--out").map(PathBuf::from);
    // With a held-out set, `--out` keeps the checkpoint with the lowest
    // held-out loss (mean over the passes evaluated).
    let mut best = f64::INFINITY;
    if !eval.is_empty() {
        let rows = eval_losses(tr.loopmap(), &eval, eval_passes, &opts.loss)?;
        report_eval(0, &rows);
        best = mean_loss(&rows);
    }
    let mut ema: Option<f64> = None;
    for step in 0..steps {
        let s = data.next(step)?;
        let r = tr.step(&s)?;
        ema = Some(ema.map_or(r.loss as f64, |e| 0.95 * e + 0.05 * r.loss as f64));
        if step % log_every == 0 || step + 1 == steps {
            let t = r.terms;
            eprintln!(
                "step {step:5} k={} loss {:.4} (avg {:.4}) point {:.4} rel {:.4} ray {:.4} trans {:.4} rot {:.4} normal {:.4} lr {:.2e} {:.0} ms",
                r.k,
                r.loss,
                ema.unwrap_or(0.0),
                t.point,
                t.relative,
                t.ray,
                t.translation,
                t.rotation,
                t.normal,
                r.lr,
                r.ms
            );
        }
        let last = step + 1 == steps;
        if !eval.is_empty() && ((step + 1) % eval_every == 0 || last) {
            let rows = eval_losses(tr.loopmap(), &eval, eval_passes, &opts.loss)?;
            report_eval(step + 1, &rows);
            let mean = mean_loss(&rows);
            if mean < best {
                best = mean;
                if let Some(out) = &out {
                    tr.export(out)?;
                    eprintln!("held-out best {mean:.4}: wrote {}", out.display());
                }
            }
        }
    }
    if let (Some(out), true) = (&out, eval.is_empty()) {
        tr.export(out)?;
        eprintln!("wrote {}", out.display());
    }
    Ok(())
}

/// Fixed held-out samples from `--eval-scene` (center crops, seeded).
fn eval_set(f: &[(String, String)]) -> Result<Vec<Sample>> {
    let specs: Vec<SceneSpec> = f
        .iter()
        .filter(|(k, _)| k == "--eval-scene")
        .map(|(_, v)| v.parse())
        .collect::<Result<_>>()?;
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let opts = DatasetOptions {
        views: views_list(f)?,
        size: size(f, (224, 320))?,
        jitter: false,
        ..DatasetOptions::default()
    };
    let d = Dataset::open(&specs, opts)?;
    let mut rng = Rng::new(0xE7A1);
    (0..num(f, "--eval-count", 16)?)
        .map(|_| d.sample(&mut rng))
        .collect()
}

/// Mean host loss (total, point, rotation) after each of `passes` passes.
fn eval_losses(
    lm: &mut LoopMap,
    set: &[Sample],
    passes: usize,
    loss: &crate::train::LossOptions,
) -> Result<Vec<[f64; 3]>> {
    let mut acc = vec![[0.0; 3]; passes];
    for (i, s) in set.iter().enumerate() {
        let mut st = lm.encode(&s.images, s.geometry)?;
        for row in acc.iter_mut() {
            lm.step(&mut st)?;
            let d = lm.decode(&st)?;
            let t = crate::train::host_terms(s, &d.pose_enc, &d.depth, loss, i as u64)?;
            row[0] += t.total;
            row[1] += t.point;
            row[2] += t.rotation;
        }
    }
    let n = set.len() as f64;
    Ok(acc
        .into_iter()
        .map(|r| [r[0] / n, r[1] / n, r[2] / n])
        .collect())
}

/// Held-out loss averaged over the passes evaluated.
fn mean_loss(rows: &[[f64; 3]]) -> f64 {
    rows.iter().map(|r| r[0]).sum::<f64>() / rows.len() as f64
}

fn report_eval(step: usize, rows: &[[f64; 3]]) {
    let parts: Vec<String> = rows
        .iter()
        .enumerate()
        .map(|(k, r)| {
            format!(
                "k={} {:.4} (pt {:.4} rot {:.3}°)",
                k + 1,
                r[0],
                r[1],
                r[2].to_degrees()
            )
        })
        .collect();
    eprintln!("eval @ {step:5}: {}", parts.join("  "));
}

fn make_samples(args: &[String]) -> Result<()> {
    let f = flags(args, &["--no-jitter"])?;
    let out = PathBuf::from(get(&f, "--out").context("--out is required")?);
    std::fs::create_dir_all(&out)?;
    let n: usize = num(&f, "--count", 8)?;
    let mut f = f;
    if get(&f, "--data").is_none()
        && scene_specs(&f)?.is_empty()
        && get(&f, "--synthetic").is_none()
    {
        f.push(("--synthetic".into(), n.to_string()));
    }
    let data = data_source(&f)?;
    for i in 0..n {
        data.next(i)?
            .save(out.join(format!("sample-{i:05}.safetensors")))?;
    }
    eprintln!("wrote {n} samples to {}", out.display());
    Ok(())
}

/// `--scene` specs plus the lines of `--scenes` files.
fn scene_specs(f: &[(String, String)]) -> Result<Vec<SceneSpec>> {
    let mut specs: Vec<SceneSpec> = f
        .iter()
        .filter(|(k, _)| k == "--scene")
        .map(|(_, v)| v.parse())
        .collect::<Result<_>>()?;
    for (_, list) in f.iter().filter(|(k, _)| k == "--scenes") {
        specs.extend(Dataset::read_list(Path::new(list))?);
    }
    Ok(specs)
}

/// Where training samples come from.
enum Data {
    /// Real scenes, a fresh sample per step.
    Scenes(Box<Dataset>, std::cell::RefCell<Rng>),
    /// A fixed list (sample files or procedural scenes), in turn.
    Fixed(Vec<Sample>),
}

impl Data {
    fn next(&self, step: usize) -> Result<Sample> {
        match self {
            Data::Scenes(d, rng) => d.sample(&mut rng.borrow_mut()),
            Data::Fixed(v) => Ok(v[step % v.len()].clone()),
        }
    }
}

fn views_list(f: &[(String, String)]) -> Result<Vec<usize>> {
    get(f, "--views")
        .unwrap_or("4")
        .split(',')
        .map(|v| {
            v.trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("--views: cannot parse {v:?}"))
        })
        .collect()
}

fn data_source(f: &[(String, String)]) -> Result<Data> {
    let specs = scene_specs(f)?;
    let views = views_list(f)?;
    if !specs.is_empty() {
        let opts = DatasetOptions {
            views,
            size: size(f, (224, 320))?,
            jitter: get(f, "--no-jitter").is_none(),
            ..DatasetOptions::default()
        };
        ensure!(
            opts.size.0.is_multiple_of(16) && opts.size.1.is_multiple_of(16),
            "--size must be multiples of the patch size 16"
        );
        let d = Dataset::open(&specs, opts)?;
        for (name, n, edges, comp) in d.summary() {
            eprintln!("{name}: {n} views, {edges} covisible pairs, largest connected {comp}");
        }
        let seed: u64 = num(f, "--seed", 0)?;
        return Ok(Data::Scenes(
            Box::new(d),
            std::cell::RefCell::new(Rng::new(seed ^ 0xDA7A)),
        ));
    }
    if let Some(dir) = get(f, "--data") {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        ensure!(!paths.is_empty(), "no *.safetensors samples in {dir}");
        return Ok(Data::Fixed(
            paths.iter().map(Sample::load).collect::<Result<_>>()?,
        ));
    }
    if let Some(n) = get(f, "--synthetic") {
        let n: usize = n.parse()?;
        let (h, w) = size(f, (64, 64))?;
        let seed: u64 = num(f, "--seed", 0)?;
        let samples = (0..n)
            .map(|i| {
                let g = Geometry {
                    frames: views[i % views.len()],
                    height: h,
                    width: w,
                };
                crate::synthetic::scene(seed + 1000 + i as u64, g)
            })
            .collect();
        return Ok(Data::Fixed(samples));
    }
    bail!("give training data: --scene SPEC, --scenes LIST, --data DIR or --synthetic N")
}

/// A procedural scene written in the `scene.json` layout: the format real
/// datasets are converted to, with exact depth and cameras.
fn make_scene(args: &[String]) -> Result<()> {
    let f = flags(args, &[])?;
    let out = PathBuf::from(get(&f, "--out").context("--out is required")?);
    let (h, w) = size(&f, (240, 320))?;
    let g = Geometry {
        frames: num(&f, "--views", 24)?,
        height: h,
        width: w,
    };
    let s = crate::synthetic::scene(num(&f, "--seed", 0)?, g);
    let hw = h * w;
    let frames: Vec<_> = (0..g.frames)
        .map(|v| {
            let rgb: Vec<u8> = (0..hw)
                .flat_map(|p| (0..3).map(move |c| (p, c)))
                .map(|(p, c)| (s.images[(v * 3 + c) * hw + p] * 255.0).round() as u8)
                .collect();
            let depth = s.depth[v * hw..(v + 1) * hw].to_vec();
            (rgb, w, h, depth, s.intrinsics[v], s.cam_from_world[v])
        })
        .collect();
    crate::dataset::write_scene_json(&out, &frames)?;
    eprintln!("wrote {} views to {}/scene.json", g.frames, out.display());
    Ok(())
}

fn dataset_info(args: &[String]) -> Result<()> {
    let f = flags(args, &[])?;
    let specs = scene_specs(&f)?;
    ensure!(!specs.is_empty(), "give --scene SPEC or --scenes LIST");
    let d = Dataset::open(&specs, DatasetOptions::default())?;
    for (name, n, edges, comp) in d.summary() {
        println!("{name}: {n} views, {edges} covisible pairs, largest connected {comp}");
    }
    let mut rng = Rng::new(0);
    let s = d.sample(&mut rng)?;
    let valid = s.depth.iter().filter(|v| **v > 0.0).count() as f32 / s.depth.len() as f32;
    println!(
        "a sample: {} views {}×{}, {:.0} % pixels with depth",
        s.geometry.frames,
        s.geometry.height,
        s.geometry.width,
        valid * 100.0
    );
    // Geometry check: neighbors' depth reprojected into each other.
    for scene in &d.scenes {
        let (mut sum, mut n) = (0.0, 0);
        for _ in 0..16 {
            let i = rng.int(0, scene.frames.len() - 1);
            // The covisible neighbor farthest away: small baselines agree
            // whatever the geometry.
            let center = |k: usize| {
                let c = crate::dataset::invert(&scene.frames[k].cam_from_world);
                [c[0][3], c[1][3], c[2][3]]
            };
            let ci = center(i);
            let dist = |k: usize| {
                let c = center(k);
                (0..3).map(|a| (c[a] - ci[a]).powi(2)).sum::<f64>()
            };
            let Some(&j) = scene.neighbors[i]
                .iter()
                .max_by(|&&a, &&b| dist(a).total_cmp(&dist(b)))
            else {
                continue;
            };
            let pair = scene.sample(&[i, j], 240, 320, false, &mut rng)?;
            let (a, inside) = crate::dataset::reprojection_agreement(&pair, 0, 1, 0.05);
            if inside > 100 {
                sum += a;
                n += 1;
            }
        }
        if n > 0 {
            println!(
                "{}: widest covisible pairs agree on {:.1} % of reprojected depth (5 % tolerance, {n} pairs)",
                scene.name,
                100.0 * sum / n as f32
            );
        }
    }
    Ok(())
}

fn study(args: &[String]) -> Result<()> {
    let f = flags(args, &["--detached"])?;
    let device = parse_standard_device("loopmap", get(&f, "--device").unwrap_or("cpu"))?;
    let cfg = StudyConfig {
        width: num(&f, "--width", 256)?,
        heads: num(&f, "--heads", 8)?,
        layers: num(&f, "--layers", 4)?,
        ..StudyConfig::default()
    };
    let seed: u64 = num(&f, "--seed", 0)?;
    let steps: usize = num(&f, "--steps", 100_000)?;
    let base = StudyTrainOptions {
        steps,
        lr: num(&f, "--lr", 5e-4)?,
        warmup: num(&f, "--warmup", steps / 50)?,
        batch: num(&f, "--batch", 16)?,
        max_views: num(&f, "--max-views", 65)?,
        min_views: num(&f, "--min-views", 3)?,
        k_max: num(&f, "--k-max", 8)?,
        detached: get(&f, "--detached").is_some(),
        clip: match num(&f, "--clip", 1.0f32)? {
            c if c > 0.0 => Some(c),
            _ => None,
        },
        seed,
        device,
    };
    let log_every: usize = num(&f, "--log-every", 100)?;
    let eval_views: usize = num(&f, "--eval-views", 65)?;
    let eval_rings: usize = num(&f, "--eval-rings", 512)?;
    let eval_w: usize = num(&f, "--eval-overlap", 1)?;
    let eval_passes: usize = num(&f, "--eval-passes", 32)?;
    let mut model = Study::new(cfg, seed);
    let t0 = std::time::Instant::now();
    let mut ema = None::<f32>;
    if let Some(p) = get(&f, "--load-single") {
        model.load_params(Path::new(p))?;
        eprintln!("loaded the single-pass model from {p}");
    } else {
        model.train(&base, |s, _, l| {
            ema = Some(ema.map_or(l, |e| 0.98 * e + 0.02 * l));
            if s % log_every == 0 || s + 1 == base.steps {
                eprintln!(
                    "single-pass step {s:6} loss {l:.4} (avg {:.4}) {:.0} s",
                    ema.unwrap_or(l),
                    t0.elapsed().as_secs_f64()
                );
            }
        })?;
    }
    if let Some(p) = get(&f, "--save-single") {
        model.save(Path::new(p))?;
        eprintln!("wrote the single-pass model to {p}");
    }
    let acc = model.evaluate(eval_views, eval_w, eval_rings, 1, seed + 99, device)?;
    report("single pass", cfg.layers, &acc);
    let loop_steps: usize = num(&f, "--loop-steps", 0)?;
    if loop_steps > 0 {
        let mut looped = model.loop_passes(seed + 1);
        let o = StudyTrainOptions {
            steps: loop_steps,
            lr: num(&f, "--loop-lr", 1e-3)?,
            warmup: loop_steps / 50,
            ..base
        };
        let mut ema = None::<f32>;
        looped.train(&o, |s, k, l| {
            ema = Some(ema.map_or(l, |e| 0.98 * e + 0.02 * l));
            if s % log_every == 0 || s + 1 == o.steps {
                eprintln!(
                    "looped step {s:6} k={k} loss {l:.4} (avg {:.4}) {:.0} s",
                    ema.unwrap_or(l),
                    t0.elapsed().as_secs_f64()
                );
            }
        })?;
        let acc = looped.evaluate(
            eval_views,
            eval_w,
            eval_rings,
            eval_passes,
            seed + 99,
            device,
        )?;
        report("looped", cfg.layers, &acc);
    }
    Ok(())
}

fn report(name: &str, layers: usize, acc: &[Vec<f32>]) {
    for (pass, row) in acc.iter().enumerate() {
        let r = Study::radius(row, 0.9);
        let hops: Vec<String> = row
            .iter()
            .skip(1)
            .map(|a| format!("{:.0}", a * 100.0))
            .collect();
        println!(
            "{name} L={layers} pass {:2}: radius posed {r:2} (global layers {:3})  per-hop % [{}]",
            pass + 1,
            layers * (pass + 1),
            hops.join(" ")
        );
    }
}
