// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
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

//! ```text
//! rlx-taa train  --train train.bin --val val.bin --out DIR [--steps N] [--batch 8] [--crop 64]
//!                [--lr 1e-3] [--flicker 0.5] [--width 16,24] [--lite] [--no-kernel]
//!                [--dilate] [--unroll K] [--full-kernel] [--quarter] [--device cpu|metal|gpu]
//! rlx-taa eval   --data test.bin [--weights DIR/best.weights] [--device …]
//! rlx-taa export --weights DIR/best.weights --size W H --out PREFIX
//! ```
//!
//! `train` checks the validation split every `--every` steps (default 500)
//! and keeps the weights that score best there (`best.weights`); report on
//! the test split, which nothing was chosen against.

use anyhow::{Context, Result, bail};
use rlx_runtime::Device;
use rlx_taa::{
    Method, Net, Runner, Sequences, TrainBatch, TrainConfig, Trainer, UnrollFrame, UnrollTrainer,
    WarpTable, evaluate, export, frame_inputs, load_weights, save_weights, warp,
};

fn arg<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T> {
    match arg(args, name) {
        Some(v) => v.parse().map_err(|_| anyhow::anyhow!("{name} {v}")),
        None => Ok(default),
    }
}

fn device(args: &[String]) -> Result<Device> {
    Ok(match arg(args, "--device").unwrap_or("cpu") {
        "cpu" => Device::Cpu,
        "metal" => Device::Metal,
        "gpu" | "wgpu" => Device::Gpu,
        other => bail!("unknown device {other}"),
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--dilate") {
        rlx_taa::DILATE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    match args.get(1).map(String::as_str) {
        Some("train") => train(&args[2..]),
        Some("eval") => eval(&args[2..]),
        Some("export") => {
            let (net, params) = load_weights(arg(&args, "--weights").context("--weights")?)?;
            let at = args
                .iter()
                .position(|a| a == "--size")
                .context("--size W H")?;
            let (w, h): (usize, usize) = (args[at + 1].parse()?, args[at + 2].parse()?);
            let prefix = arg(&args, "--out").context("--out")?;
            export(&net, &params, h, w, prefix)?;
            eprintln!("{prefix}.graph.json + {prefix}.safetensors ({w}×{h})");
            Ok(())
        }
        _ => bail!("usage: rlx-taa train|eval|export … (see the source's header)"),
    }
}

/// xorshift, so a run is reproducible.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn scores(data: &Sequences, net: Net, params: &[Vec<f32>], device: Device) -> Result<()> {
    let raw = evaluate(data, Method::Raw, 8);
    let taa = evaluate(data, Method::Taa, 8);
    let threers = evaluate(data, Method::Threers, 8);
    let mut runner = Runner::new(net, 8, data.size, data.size, device);
    let learned = evaluate(data, Method::Learned(&mut runner, params), 8);
    println!("{:<14}{:>10}{:>10}", "", "error", "flicker");
    for (name, s) in [
        ("raw", raw),
        ("plain TAA", taa),
        ("threers TAA", threers),
        ("learned", learned),
    ] {
        println!("{name:<14}{:>10.3}{:>10.3}", s.error, s.flicker);
    }
    Ok(())
}

fn eval(args: &[String]) -> Result<()> {
    let data = Sequences::open(arg(args, "--data").context("--data")?)?;
    let (net, params) = match arg(args, "--weights") {
        Some(p) => load_weights(p)?,
        None => (Net::default(), Net::default().init(0x7aa_5eed)),
    };
    scores(&data, net, &params, device(args)?)
}

fn train(args: &[String]) -> Result<()> {
    let train = Sequences::open(arg(args, "--train").context("--train")?)?;
    let val = Sequences::open(arg(args, "--val").context("--val")?)?;
    let out = std::path::PathBuf::from(arg(args, "--out").context("--out")?);
    std::fs::create_dir_all(&out)?;
    let steps: u32 = num(args, "--steps", 6000)?;
    let batch: usize = num(args, "--batch", 8)?;
    let crop: usize = num(args, "--crop", 64)?;
    let every: u32 = num(args, "--every", 500)?;
    let widths: Vec<usize> = arg(args, "--width")
        .unwrap_or("16,24")
        .split(',')
        .map(|v| v.parse())
        .collect::<Result<_, _>>()?;
    let net = Net {
        w0: widths[0],
        w1: widths[1],
        lite: args.iter().any(|a| a == "--lite" || a == "--quarter"),
        kernel: !args.iter().any(|a| a == "--no-kernel"),
        full_kernel: args.iter().any(|a| a == "--full-kernel"),
        quarter: args.iter().any(|a| a == "--quarter"),
    };
    let config = TrainConfig {
        learning_rate: num(args, "--lr", 1e-3)?,
        flicker_weight: num(args, "--flicker", 0.5)?,
        total_steps: steps,
    };
    let device = device(args)?;
    eprintln!(
        "{} train / {} val sequences of {} frames, {}²; net {}/{}{}{}, batch {batch} × {crop}², {steps} steps",
        train.count,
        val.count,
        train.frames,
        train.size,
        net.w0,
        net.w1,
        if net.lite { " lite" } else { "" },
        if net.kernel { "" } else { " no-kernel" }
    );
    let unroll: usize = num(args, "--unroll", 1)?;
    let mut one = (unroll <= 1).then(|| Trainer::new(net, batch, crop, crop, device, config));
    let mut many =
        (unroll > 1).then(|| UnrollTrainer::new(net, unroll, batch, crop, crop, device, config));
    let mut chunk: Vec<UnrollFrame> = Vec::new();
    let params = |one: &Option<Trainer>, many: &Option<UnrollTrainer>| -> Vec<Vec<f32>> {
        match (one, many) {
            (Some(t), _) => t.params.clone(),
            (_, Some(t)) => t.params.clone(),
            _ => unreachable!(),
        }
    };
    let mut runner = Runner::new(net, batch, crop, crop, device);
    let mut val_runner = Runner::new(net, 8, val.size, val.size, device);
    let mut rng = Rng(0x5eed_7aa1);
    let (mut best, mut since, mut loss_sum) = (f64::MAX, 0u32, 0f64);
    let started = std::time::Instant::now();
    let px = crop * crop;
    let mut step = 0;
    while step < steps {
        // A batch of sequences, each at its own crop, stepped frame by frame:
        // every frame trains, and its output is the next frame's history.
        let picks: Vec<(usize, (usize, usize))> = (0..batch)
            .map(|_| {
                let s = rng.below(train.count);
                (
                    s,
                    (
                        rng.below(train.size - crop + 1),
                        rng.below(train.size - crop + 1),
                    ),
                )
            })
            .collect();
        let mut prev: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; batch];
        for t in 0..train.frames {
            if step >= steps {
                break;
            }
            let mut b = TrainBatch::default();
            let mut table = WarpTable::default();
            for (k, &(s, at)) in picks.iter().enumerate() {
                let color = train.crop(s, t, 0, 3, at, crop);
                let dist = train.crop(s, t, 3, 1, at, crop);
                let (mx, my) = (
                    train.crop(s, t, 4, 1, at, crop),
                    train.crop(s, t, 5, 1, at, crop),
                );
                let jitter = (train.plane(s, t, 6)[0], train.plane(s, t, 7)[0]);
                let f = frame_inputs(
                    &color,
                    &dist,
                    (&mx, &my),
                    jitter,
                    prev[k].as_ref().map(|(o, d)| (o.as_slice(), d.as_slice())),
                    crop,
                );
                let reference = train.crop(s, t, 8, 3, at, crop);
                let change = if t > 0 {
                    let (wr, _) = warp(&train.crop(s, t - 1, 8, 3, at, crop), 3, crop, &mx, &my);
                    reference.iter().zip(&wr).map(|(a, b)| a - b).collect()
                } else {
                    vec![0.0; 3 * px]
                };
                b.x.push(&f);
                b.target.extend_from_slice(&reference);
                b.target_change.extend_from_slice(&change);
                if many.is_some() {
                    let (tx, ty) = if rlx_taa::DILATE.load(std::sync::atomic::Ordering::Relaxed) {
                        rlx_taa::dilate_motion(&dist, (&mx, &my), crop)
                    } else {
                        (mx.clone(), my.clone())
                    };
                    table.push(k, crop, &tx, &ty);
                }
            }
            let current = params(&one, &many);
            let outs = runner.run(&current, &b.x);
            match (&mut one, &mut many) {
                (Some(tr), _) => {
                    loss_sum += tr.step(&b)? as f64;
                    step += 1;
                    since += 1;
                }
                (_, Some(tr)) => {
                    // A chunk starts at a frame whose history is given; each
                    // later one warps the one before inside the graph.
                    chunk.push(UnrollFrame {
                        x: b.x,
                        target: b.target,
                        target_change: b.target_change,
                        table,
                    });
                    if chunk.len() == unroll {
                        loss_sum += tr.step(&chunk)? as f64;
                        chunk.clear();
                        step += 1;
                        since += 1;
                    } else {
                        // Validation and saving only on a whole step.
                        for (k, &(s, at)) in picks.iter().enumerate() {
                            prev[k] = Some((
                                outs[k * 3 * px..(k + 1) * 3 * px].to_vec(),
                                train.crop(s, t, 3, 1, at, crop),
                            ));
                        }
                        continue;
                    }
                }
                _ => unreachable!(),
            }
            for (k, &(s, at)) in picks.iter().enumerate() {
                prev[k] = Some((
                    outs[k * 3 * px..(k + 1) * 3 * px].to_vec(),
                    train.crop(s, t, 3, 1, at, crop),
                ));
            }
            if step % every == 0 || step == steps {
                let current = params(&one, &many);
                let score = evaluate(&val, Method::Learned(&mut val_runner, &current), 8);
                let total = score.error + score.flicker;
                let mark = if total < best {
                    best = total;
                    save_weights(&net, &current, out.join("best.weights"))?;
                    " *"
                } else {
                    ""
                };
                eprintln!(
                    "step {step:>6}  loss {:.5}  val error {:.3} flicker {:.3}  lr {:.2e}  {:.0} s{mark}",
                    loss_sum / since as f64,
                    score.error,
                    score.flicker,
                    one.as_ref().map_or_else(
                        || many.as_ref().unwrap().learning_rate(),
                        |t| t.learning_rate()
                    ),
                    started.elapsed().as_secs_f64()
                );
                loss_sum = 0.0;
                since = 0;
            }
        }
    }
    save_weights(&net, &params(&one, &many), out.join("last.weights"))?;
    eprintln!("validation, best weights:");
    let (net, params) = load_weights(out.join("best.weights"))?;
    scores(&val, net, &params, device)
}
