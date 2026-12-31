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

//! Candle tables: comma, semicolon or tab separated, with a header.

use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::candles::{Candles, Timestamp};
use crate::predictor::Forecast;

/// Header of a table written by [`write`].
pub const HEADER: &str = "timestamps,open,high,low,close,volume,amount";

const TIME_NAMES: [&str; 5] = ["timestamps", "timestamp", "datetime", "date", "time"];

/// The fields of a line; separators inside double quotes do not count.
fn split(line: &str, sep: char) -> Vec<String> {
    let (mut out, mut field, mut quoted) = (vec![], String::new(), false);
    for c in line.chars() {
        match c {
            '"' => quoted = !quoted,
            c if c == sep && !quoted => out.push(std::mem::take(&mut field)),
            c => field.push(c),
        }
    }
    out.push(field);
    out.iter().map(|f| f.trim().to_string()).collect()
}

/// A table's lines by column name.
struct Table {
    names: Vec<String>,
    /// Line number in the file and fields.
    rows: Vec<(usize, Vec<String>)>,
}

impl Table {
    fn parse(text: &str) -> Result<Self> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let lines = text.lines().enumerate();
        let mut lines = lines.filter(|(_, l)| !l.trim().is_empty());
        let (_, header) = lines.next().context("the table is empty")?;
        let sep = [',', ';', '\t'].into_iter().find(|&c| header.contains(c));
        let sep = sep.unwrap_or(',');
        let names: Vec<String> = split(header, sep)
            .iter()
            .map(|n| n.to_lowercase())
            .collect();
        let rows: Vec<_> = lines.map(|(i, l)| (i + 1, split(l, sep))).collect();
        ensure!(!rows.is_empty(), "the table has no rows");
        for (line, r) in &rows {
            ensure!(
                r.len() == names.len(),
                "line {line} has {} fields, the header {}",
                r.len(),
                names.len()
            );
        }
        Ok(Self { names, rows })
    }

    fn position(&self, name: &str) -> Result<Option<usize>> {
        let mut found = (0..self.names.len()).filter(|&i| self.names[i] == name);
        let first = found.next();
        ensure!(found.next().is_none(), "two columns are named {name}");
        Ok(first)
    }

    fn times(&self) -> Result<Vec<Timestamp>> {
        let mut found = vec![];
        for name in TIME_NAMES {
            if let Some(i) = self.position(name)? {
                found.push((name, i));
            }
        }
        // a day in one column and the time of day in another
        if let [("date", day), ("time", time)] = found[..] {
            let one = |(line, r): &(usize, Vec<String>)| {
                let both = format!("{} {}", r[day], r[time]);
                both.parse().with_context(|| format!("line {line}"))
            };
            return self.rows.iter().map(one).collect();
        }
        let i = found.first().map(|f| f.1).with_context(|| {
            format!(
                "no column named {} among {:?}",
                TIME_NAMES.join(", "),
                self.names
            )
        })?;
        let one =
            |(line, r): &(usize, Vec<String>)| r[i].parse().with_context(|| format!("line {line}"));
        self.rows.iter().map(one).collect()
    }

    fn numbers(&self, name: &str) -> Result<Option<Vec<f64>>> {
        let Some(i) = self.position(name)? else {
            return Ok(None);
        };
        let one = |(line, r): &(usize, Vec<String>)| {
            let v = r[i].parse::<f64>().ok().filter(|v| v.is_finite());
            v.with_context(|| format!("line {line}: {name} is {:?}, not a number", r[i]))
        };
        self.rows.iter().map(one).collect::<Result<_>>().map(Some)
    }
}

/// Candles from a table with a time column (`timestamps`, `timestamp`, `datetime`, `date` or
/// `time`, or a `date` and a `time` of day), `open`, `high`, `low`, `close` and perhaps `volume` and `amount`, in any order and
/// case. Other columns are ignored.
pub fn parse(text: &str) -> Result<Candles> {
    let t = Table::parse(text)?;
    let price = |name: &str| -> Result<Vec<f64>> {
        let x = t.numbers(name)?;
        x.with_context(|| format!("no column named {name} among {:?}", t.names))
    };
    Ok(Candles {
        timestamps: t.times()?,
        open: price("open")?,
        high: price("high")?,
        low: price("low")?,
        close: price("close")?,
        volume: t.numbers("volume")?,
        amount: t.numbers("amount")?,
    })
}

/// The time column alone.
pub fn parse_timestamps(text: &str) -> Result<Vec<Timestamp>> {
    Table::parse(text)?.times()
}

fn load<T>(path: &Path, parse: impl Fn(&str) -> Result<T>) -> Result<T> {
    let text = std::fs::read_to_string(path);
    let text = text.with_context(|| format!("reading {}", path.display()))?;
    parse(&text).with_context(|| format!("in {}", path.display()))
}

/// [`parse`] a file.
pub fn read(path: impl AsRef<Path>) -> Result<Candles> {
    load(path.as_ref(), parse)
}

/// [`parse_timestamps`] of a file.
pub fn read_timestamps(path: impl AsRef<Path>) -> Result<Vec<Timestamp>> {
    load(path.as_ref(), parse_timestamps)
}

/// The rows of a forecast, each after `prefix`, without the header.
pub fn rows(f: &Forecast, prefix: &str) -> String {
    let mut s = String::new();
    for (t, c) in f.timestamps.iter().zip(&f.candles) {
        let values = c.map(|v| v.to_string()).join(",");
        // writing to a String cannot fail
        let _ = writeln!(s, "{prefix}{t},{values}");
    }
    s
}

/// A forecast as a table that [`parse`] reads back.
pub fn write(f: &Forecast) -> String {
    format!("{HEADER}\n{}", rows(f, ""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables() {
        let text = "\u{feff}Date;Close;Open;HIGH;low;name\r\n\
                    2024-01-02;1;2;3;4;\"a;b\"\r\n\r\n2024-01-03;5;6;7;8;\r\n";
        let c = parse(text).expect("table");
        assert_eq!(c.close, [1.0, 5.0]);
        assert_eq!((c.open[1], c.high[1], c.low[1]), (6.0, 7.0, 8.0));
        assert_eq!((c.volume, c.amount), (None, None));
        assert_eq!(c.timestamps[1].to_string(), "2024-01-03 00:00:00");
        let times = parse_timestamps("time\n2024-01-02 10:00\n").expect("times");
        assert_eq!(times.len(), 1);
        let text = "date,time,open,high,low,close\n2024-01-02,09:30,1,2,3,4\n";
        let c = parse(text).expect("table");
        assert_eq!(c.timestamps[0].to_string(), "2024-01-02 09:30:00");
    }

    #[test]
    fn bad_tables() {
        let err = |s: &str| format!("{:#}", parse(s).expect_err(s));
        assert!(err("").contains("empty"));
        assert!(err("date,open,high,low,close\n").contains("no rows"));
        assert!(err("date,open,high,low\n2024-01-02,1,2,3\n").contains("close"));
        assert!(err("open,high,low,close\n1,2,3,4\n").contains("timestamps"));
        let head = "date,open,high,low,close\n2024-01-02,1,2,3,4\n";
        assert!(err(&format!("{head}2024-01-03,1,2,,4\n")).contains("line 3: low"));
        assert!(err(&format!("{head}2024-01-03,1,2,nan,4\n")).contains("line 3: low"));
        assert!(err(&format!("{head}2024-01-03,1,2\n")).contains("line 3"));
        assert!(err(&format!("{head}yesterday,1,2,3,4\n")).contains("yesterday"));
        assert!(err("date,open,open,high,low,close\n2024-01-02,1,1,2,3,4\n").contains("two"));
    }

    #[test]
    fn forecasts_read_back() {
        let f = Forecast {
            timestamps: vec!["2024-01-02 09:30".parse().expect("time")],
            candles: vec![[1.5, 2.0, 1.0, 1.25, 300.0, 1e7]],
            tokens: vec![],
        };
        let c = parse(&write(&f)).expect("table");
        assert_eq!((c.open[0], c.close[0]), (1.5, 1.25));
        assert_eq!(c.amount, Some(vec![1e7]));
        assert_eq!(
            rows(&f, "a,"),
            "a,2024-01-02 09:30:00,1.5,2,1,1.25,300,10000000\n"
        );
    }
}
