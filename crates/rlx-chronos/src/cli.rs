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

//! `rlx-chronos`: a table of series → quantile forecasts as CSV.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::{Chronos, KnownCovariate, PredictOptions, Task};

const HELP: &str = "rlx-chronos --model-dir <dir> --series <file|-> --horizon <n>
  [--target a,b]          columns to forecast (default: every numeric column not named below)
  [--past c,d]            past-only covariates (Chronos-2)
  [--known e,f]           covariates known over the horizon, read from --future (Chronos-2)
  [--future <file>]       table with the --known columns and one row per step of the horizon
  [--independent]         forecast the targets one by one instead of jointly (Chronos-2)
  [--quantiles 0.1,0.5,0.9] [--context-length <n>]
  [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

--series is comma, semicolon, tab or space separated, one row per time step, oldest first,
with or without a header (columns are then named 0, 1, …). A file with a single row is one
series. Empty fields, nan, na and null are missing values. Prints target,step,<quantiles>.";

pub fn run(args: &[String]) -> Result<()> {
    let (mut dir, mut series, mut future) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let mut horizon = None::<usize>;
    let (mut targets, mut past, mut known) = (vec![], vec![], vec![]);
    let mut quantiles = vec![0.1, 0.5, 0.9];
    let mut opts = PredictOptions::default();
    let mut independent = false;
    let mut device = "cpu".to_string();
    let names = |s: String| -> Vec<String> { s.split(',').map(|n| n.trim().into()).collect() };
    let count = |s: String| s.parse::<usize>().with_context(|| format!("number {s:?}"));
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" | "--weights" => dir = Some(req(args, &mut i)?.into()),
            "--series" => series = Some(req(args, &mut i)?.into()),
            "--future" => future = Some(req(args, &mut i)?.into()),
            "--horizon" => horizon = Some(count(req(args, &mut i)?)?),
            "--context-length" => opts.context_length = Some(count(req(args, &mut i)?)?),
            "--target" => targets = names(req(args, &mut i)?),
            "--past" => past = names(req(args, &mut i)?),
            "--known" => known = names(req(args, &mut i)?),
            "--independent" => {
                independent = true;
                i += 1;
            }
            "--device" => device = req(args, &mut i)?,
            "--quantiles" => {
                quantiles = req(args, &mut i)?
                    .split(',')
                    .map(|s| s.trim().parse().with_context(|| format!("quantile {s:?}")))
                    .collect::<Result<_>>()?;
            }
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    let dir = dir.with_context(|| format!("--model-dir is required\n{HELP}"))?;
    let series = series.with_context(|| format!("--series is required\n{HELP}"))?;
    let horizon = horizon.with_context(|| format!("--horizon is required\n{HELP}"))?;
    ensure!(
        quantiles.iter().all(|q| (0.0..=1.0).contains(q)),
        "--quantiles must lie in 0..=1"
    );
    ensure!(
        known.is_empty() != future.is_some(),
        "--known and --future go together"
    );
    let table = Table::read(&series)?;
    if targets.is_empty() {
        targets = table.numeric_except(&[&past, &known]);
        ensure!(
            !targets.is_empty(),
            "no numeric column in {}",
            series.display()
        );
    }
    let columns = |t: &Table, names: &[String]| -> Result<Vec<Vec<f32>>> {
        names.iter().map(|n| t.column(n)).collect()
    };
    let mut task = Task::multivariate(columns(&table, &targets)?);
    task.past_covariates = columns(&table, &past)?;
    if let Some(f) = future {
        let f = Table::read(&f)?;
        for n in &known {
            let (past, future) = (table.column(n)?, f.column(n)?);
            task.known_covariates.push(KnownCovariate { past, future });
        }
    }
    let tasks: Vec<Task> = if independent {
        let one = |t: &Vec<f32>| Task {
            targets: vec![t.clone()],
            ..task.clone()
        };
        task.targets.iter().map(one).collect()
    } else {
        vec![task]
    };

    let t0 = Instant::now();
    let mut model = Chronos::load(&dir, parse_standard_device("chronos", &device)?)?;
    let loaded = t0.elapsed();
    let t0 = Instant::now();
    let out = model.predict(&tasks, horizon, &opts)?;
    eprintln!(
        "loaded in {:.2} s, forecast {} series x {horizon} steps in {:.2} s (first run compiles)",
        loaded.as_secs_f32(),
        targets.len(),
        t0.elapsed().as_secs_f32()
    );

    let head: Vec<String> = quantiles.iter().map(|q| format!("q{q}")).collect();
    println!("target,step,{}", head.join(","));
    for (name, f) in targets.iter().zip(out.iter().flatten()) {
        let q = quantiles
            .iter()
            .map(|&q| f.quantile(q))
            .collect::<Result<Vec<_>>>()?;
        for t in 0..horizon {
            let row: Vec<String> = q.iter().map(|v| v[t].to_string()).collect();
            println!("{name},{},{}", t + 1, row.join(","));
        }
    }
    Ok(())
}

/// A parsed text table; fields that are not numbers stay `None`.
struct Table {
    names: Vec<String>,
    /// `[column][row]`
    columns: Vec<Vec<Option<f32>>>,
}

/// A number, NaN for a missing value, `None` for other text.
fn field(s: &str) -> Option<f32> {
    match s.to_ascii_lowercase().as_str() {
        "" | "nan" | "na" | "null" => Some(f32::NAN),
        s => s.parse().ok(),
    }
}

impl Table {
    fn read(path: &Path) -> Result<Self> {
        let text = if path == Path::new("-") {
            std::io::read_to_string(std::io::stdin()).context("reading stdin")?
        } else {
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
        };
        Self::parse(&text).with_context(|| format!("in {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let first = text.lines().find(|l| !l.trim().is_empty());
        let first = first.context("the table is empty")?;
        let sep = [',', ';', '\t'].into_iter().find(|&c| first.contains(c));
        let split = |l: &str| -> Vec<String> {
            let clean = |s: &str| s.trim().trim_matches('"').trim().to_string();
            match sep {
                Some(c) => l.split(c).map(clean).collect(),
                None => l.split_whitespace().map(clean).collect(),
            }
        };
        // With one column, an empty line inside the table is a missing value.
        let single = split(first).len() == 1;
        let body = text.trim_end().lines().skip_while(|l| l.trim().is_empty());
        let mut rows: Vec<Vec<String>> = body
            .filter(|l| single || !l.trim().is_empty())
            .map(|l| {
                let r = split(l);
                if r.is_empty() { vec![String::new()] } else { r }
            })
            .collect();
        let width = rows[0].len();
        for (i, r) in rows.iter().enumerate() {
            ensure!(
                r.len() == width,
                "row {} has {} fields, the first {width}",
                i + 1,
                r.len()
            );
        }
        // A header has no number in it; data rows have at least one or are all missing.
        let number = |s: &String| field(s).is_some_and(|v| !v.is_nan());
        let text = |s: &String| field(s).is_none();
        let header = rows[0].iter().any(text) && !rows[0].iter().any(number);
        let names = if header {
            rows.remove(0)
        } else {
            (0..width).map(|i| i.to_string()).collect()
        };
        ensure!(!rows.is_empty(), "the table has a header but no rows");
        if !header && rows.len() == 1 && width > 1 {
            let row = rows[0].iter().map(|s| field(s)).collect();
            return Ok(Self {
                names: vec!["0".into()],
                columns: vec![row],
            });
        }
        let columns = (0..width)
            .map(|c| rows.iter().map(|r| field(&r[c])).collect())
            .collect();
        Ok(Self { names, columns })
    }

    fn numeric_except(&self, taken: &[&Vec<String>]) -> Vec<String> {
        let free = |n: &String| !taken.iter().any(|t| t.contains(n));
        self.names
            .iter()
            .zip(&self.columns)
            .filter(|(n, c)| free(n) && c.iter().all(Option::is_some))
            .map(|(n, _)| n.clone())
            .collect()
    }

    fn column(&self, name: &str) -> Result<Vec<f32>> {
        let i = self.names.iter().position(|n| n == name);
        let i = i.with_context(|| format!("no column {name:?} among {:?}", self.names))?;
        let numbers = self.columns[i].iter().enumerate().map(|(r, v)| {
            v.with_context(|| {
                format!(
                    "column {name:?}, row {}: not a number (encode categories as numbers)",
                    r + 1
                )
            })
        });
        numbers.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x == y || x.is_nan() && y.is_nan())
    }

    #[test]
    fn csv_with_header_and_dates() {
        let t = Table::parse("date,y,\"x\"\n2024-01-01,1,2\n2024-01-02,,nan\n").expect("table");
        assert_eq!(t.numeric_except(&[]), ["y", "x"]);
        assert_eq!(t.numeric_except(&[&vec!["x".to_string()]]), ["y"]);
        assert!(same(&t.column("y").expect("y"), &[1.0, f32::NAN]));
        assert!(t.column("date").is_err() && t.column("z").is_err());
    }

    #[test]
    fn whitespace_and_bare_columns() {
        let t = Table::parse("1 2 3\n").expect("row");
        assert_eq!(t.column("0").expect("0"), [1.0, 2.0, 3.0]);
        let t = Table::parse("1 2\n3 4\n").expect("table");
        assert_eq!(t.column("1").expect("1"), [2.0, 4.0]);
        let t = Table::parse("5\n\n7\n").expect("column");
        assert!(same(&t.column("0").expect("0"), &[5.0, f32::NAN, 7.0]));
        assert!(Table::parse("1,2\n3\n").is_err() && Table::parse("\n").is_err());
        // a first data row with a date is not a header
        let t = Table::parse("2024-01-01,1\n2024-01-02,2\n").expect("table");
        assert_eq!(t.column("1").expect("1"), [1.0, 2.0]);
    }
}
