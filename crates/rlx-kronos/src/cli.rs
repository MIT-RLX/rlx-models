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

//! Command line.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::{Candles, ForecastOptions, KronosPredictor, Timestamp, csv};

const HELP: &str =
    "Kronos: forecast candlesticks. The output is a model's guess, not financial advice.

rlx-kronos --model-dir <dir> --tokenizer-dir <dir> --csv <file> [--csv <file> ...]
  Kronos-mini goes with Kronos-Tokenizer-2k, Kronos-small and -base with Kronos-Tokenizer-base.
  --csv <file>          header with timestamps, open, high, low, close and perhaps volume and
                        amount; oldest first. Several files are forecast side by side.
  --future <file>       a column of timestamps to forecast, one file per --csv, or
  --horizon <n>         n candles, spaced as most of the history is
  [--skip-weekends]     with --horizon: no Saturdays and Sundays
  [--lookback <n>]      use the last n candles (default: as many as the model looks back on)
  [--out <path>]        a file, or with several --csv a folder (default: standard output)
  [--temperature 1.0] [--top-k 0] [--top-p 0.9] [--samples 1] [--seed 0] [--greedy]
                        --samples forecasts are averaged; --top-k above 0 overrides --top-p
  [--max-context <n>]   let the model look back on fewer candles than it can
  [--no-cache]          recompute the whole window for every candle
  [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]";

/// The usual distance between candles.
fn spacing(times: &[Timestamp]) -> Result<i64> {
    let mut steps: Vec<i64> = times.windows(2).map(|t| t[1].0 - t[0].0).collect();
    steps.retain(|&s| s > 0);
    steps.sort_unstable();
    let runs = steps.chunk_by(|a, b| a == b);
    // the shortest of the most frequent
    let most = runs.rev().max_by_key(|r| r.len());
    let most = most.context("the timestamps do not say how far apart candles are; use --future")?;
    Ok(most[0])
}

/// `n` timestamps after the history.
fn continue_times(times: &[Timestamp], n: usize, skip_weekends: bool) -> Result<Vec<Timestamp>> {
    let step = spacing(times)?;
    let last = times.last().context("no candles")?;
    ensure!(
        !skip_weekends || step < 5 * 86_400,
        "--skip-weekends with candles of {} days",
        step / 86_400
    );
    let all = (1..).map(|i| Timestamp(last.0 + i * step));
    Ok(all
        .filter(|t| !skip_weekends || !t.is_weekend())
        .take(n)
        .collect())
}

fn name(path: &Path) -> String {
    let name = path.file_name().unwrap_or(path.as_os_str());
    name.to_string_lossy().into_owned()
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut tokenizer, mut out) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut inputs, mut futures) = (Vec::<PathBuf>::new(), Vec::<PathBuf>::new());
    let (mut horizon, mut lookback, mut context) = (None, None, None);
    let mut o = ForecastOptions::default();
    let (mut greedy, mut skip_weekends, mut cache) = (false, false, true);
    let mut device = "cpu".to_string();
    fn number<T: std::str::FromStr>(flag: &str, s: String) -> Result<T> {
        let v = s.parse().ok();
        v.with_context(|| format!("{flag} {s:?} is not a valid number"))
    }
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let mut value = || req(args, &mut i);
        match flag {
            "--model-dir" | "--weights" => model = Some(value()?.into()),
            "--tokenizer-dir" => tokenizer = Some(value()?.into()),
            "--csv" => inputs.push(value()?.into()),
            "--future" => futures.push(value()?.into()),
            "--out" => out = Some(value()?.into()),
            "--horizon" => horizon = Some(number::<usize>(flag, value()?)?),
            "--lookback" => lookback = Some(number::<usize>(flag, value()?)?),
            "--max-context" => context = Some(number(flag, value()?)?),
            "--temperature" => o.temperature = number(flag, value()?)?,
            "--top-k" => o.top_k = number(flag, value()?)?,
            "--top-p" => o.top_p = number(flag, value()?)?,
            "--samples" => o.samples = number(flag, value()?)?,
            "--seed" => o.seed = number(flag, value()?)?,
            "--device" => device = value()?,
            "--greedy" | "--skip-weekends" | "--no-cache" => {
                match flag {
                    "--greedy" => greedy = true,
                    "--no-cache" => cache = false,
                    _ => skip_weekends = true,
                }
                i += 1;
            }
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    if greedy {
        ensure!(o.top_k <= 1, "--greedy and --top-k {} disagree", o.top_k);
        (o.top_k, o.temperature) = (1, 1.0);
    }
    let model = model.with_context(|| format!("--model-dir is required\n{HELP}"))?;
    let tokenizer = tokenizer.with_context(|| format!("--tokenizer-dir is required\n{HELP}"))?;
    ensure!(!inputs.is_empty(), "--csv is required\n{HELP}");
    ensure!(
        horizon.is_some() == futures.is_empty(),
        "give either --horizon or --future"
    );
    ensure!(
        futures.is_empty() || futures.len() == inputs.len(),
        "{} --future files for {} --csv files",
        futures.len(),
        inputs.len()
    );
    ensure!(lookback != Some(0), "--lookback 0");
    let device = parse_standard_device("kronos", &device)?;
    let histories: Vec<Candles> = inputs.iter().map(csv::read).collect::<Result<_>>()?;
    let targets = out.map(|o| targets(&o, &inputs)).transpose()?;

    let t0 = Instant::now();
    let mut p = KronosPredictor::load(&model, &tokenizer, device)?;
    if let Some(n) = context {
        p.model.set_max_context(n)?;
    }
    p.model.cache = cache;
    let loaded = t0.elapsed().as_secs_f32();

    let keep = lookback.unwrap_or(p.model.max_context());
    let histories: Vec<Candles> = histories.iter().map(|h| h.tail(keep)).collect();
    for (h, path) in histories.iter().zip(&inputs) {
        ensure!(
            h.len() == histories[0].len(),
            "{} has {} candles and {} has {}: choose a --lookback that all have",
            path.display(),
            h.len(),
            inputs[0].display(),
            histories[0].len()
        );
        ensure!(
            lookback.is_none_or(|n| n == h.len()),
            "{} has {} candles, fewer than --lookback",
            path.display(),
            h.len()
        );
    }
    let futures: Vec<Vec<Timestamp>> = match horizon {
        Some(n) => {
            let most = p.model.max_context();
            ensure!(
                (1..=most).contains(&n),
                "--horizon {n}: 1 to {most} is possible"
            );
            let one = |h: &Candles| continue_times(&h.timestamps, n, skip_weekends);
            histories.iter().map(one).collect::<Result<_>>()?
        }
        None => futures
            .iter()
            .map(csv::read_timestamps)
            .collect::<Result<_>>()?,
    };
    let t0 = Instant::now();
    let forecasts = p.predict_batch(&histories, &futures, &o)?;
    eprintln!(
        "loaded in {loaded:.2} s; {} series of {} candles, {} ahead, {} samples in {:.2} s \
         (compiling included). Not financial advice.",
        histories.len(),
        histories[0].len(),
        futures[0].len(),
        o.samples,
        t0.elapsed().as_secs_f32()
    );
    match targets {
        Some(paths) => {
            for (f, path) in forecasts.iter().zip(&paths) {
                std::fs::write(path, csv::write(f))
                    .with_context(|| format!("writing {}", path.display()))?;
            }
        }
        None if inputs.len() > 1 => {
            println!("series,{}", csv::HEADER);
            for (f, path) in forecasts.iter().zip(&inputs) {
                let name = name(path).replace([',', '"', '\n', '\r'], "_");
                print!("{}", csv::rows(f, &format!("{name},")));
            }
        }
        None => print!("{}", csv::write(&forecasts[0])),
    }
    Ok(())
}

/// The file each forecast goes to: `out`, or one in the folder `out` for each of several
/// inputs. Never an input.
fn targets(out: &Path, inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let paths = if let [_] = inputs {
        vec![out.to_path_buf()]
    } else {
        std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
        inputs.iter().map(|p| out.join(name(p))).collect()
    };
    for (i, path) in paths.iter().enumerate() {
        ensure!(
            !paths[..i].contains(path),
            "two --csv files are named {}; --out would keep one of their forecasts",
            name(path)
        );
        if let Ok(to) = path.canonicalize() {
            let same = |p: &PathBuf| p.canonicalize().is_ok_and(|p| p == to);
            ensure!(
                !inputs.iter().any(same),
                "--out: {} is an input",
                path.display()
            );
        }
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times(s: &[&str]) -> Vec<Timestamp> {
        s.iter().map(|s| s.parse().expect("time")).collect()
    }

    #[test]
    fn horizons() {
        let t = times(&[
            "2024-06-18 11:20",
            "2024-06-18 11:25",
            "2024-06-18 11:30",
            "2024-06-18 13:05",
        ]);
        let next = continue_times(&t, 2, false).expect("times");
        assert_eq!(next, times(&["2024-06-18 13:10", "2024-06-18 13:15"]));
        let t = times(&["2024-06-19", "2024-06-20", "2024-06-21"]);
        let next = continue_times(&t, 2, true).expect("times");
        assert_eq!(next, times(&["2024-06-24", "2024-06-25"]));
        assert!(continue_times(&t[..1], 2, false).is_err());
        let weekly = times(&["2024-06-15", "2024-06-22"]);
        assert!(continue_times(&weekly, 2, true).is_err());
    }

    #[test]
    fn outputs_do_not_overwrite() {
        let dir = std::env::temp_dir().join(format!("rlx-kronos-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("b")).expect("folder");
        let (a, b) = (dir.join("a.csv"), dir.join("b/a.csv"));
        std::fs::write(&a, "").expect("file");
        let one = std::slice::from_ref(&a);
        assert!(targets(&a, one).is_err());
        assert_eq!(targets(&b, one).expect("file"), vec![b.clone()]);
        assert!(targets(&dir.join("out"), &[a.clone(), b]).is_err());
        let two = [a, dir.join("c.csv")];
        assert!(targets(&dir, &two).is_err());
        let out = dir.join("out");
        let got = targets(&out, &two).expect("files");
        assert_eq!(got, [out.join("a.csv"), out.join("c.csv")]);
        std::fs::remove_dir_all(dir).expect("clean up");
    }
}
