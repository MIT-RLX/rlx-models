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

//! Candles, their timestamps, and the normalisation of the published predictor.

use std::fmt;
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};

use crate::config::FEATURES;

/// Minute, hour, weekday (Monday is 0), day of the month, month.
pub type TimeFeatures = [u8; TIME_FEATURES];
pub(crate) const TIME_FEATURES: usize = 5;

/// Normalised values are clipped to ±5.
const CLIP: f32 = 5.0;

const DAY: i64 = 86_400;

/// Wall-clock time in seconds since 1970-01-01 00:00, without a time zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp(pub i64);

/// Year, month and day of a day number (0 is 1970-01-01), Gregorian.
fn date(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, doy - (153 * mp + 2) / 5 + 1)
}

/// The day number of a date; the inverse of [`date`].
fn day_number(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    y.div_euclid(400) * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

impl Timestamp {
    pub fn features(self) -> TimeFeatures {
        let days = self.0.div_euclid(DAY);
        let second = self.0.rem_euclid(DAY);
        let (_, month, day) = date(days);
        // 1970-01-01 was a Thursday
        let weekday = (days + 3).rem_euclid(7);
        [second / 60 % 60, second / 3600, weekday, day, month].map(|v| v as u8)
    }

    /// Saturday or Sunday.
    pub fn is_weekend(self) -> bool {
        self.features()[2] >= 5
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (y, m, d) = date(self.0.div_euclid(DAY));
        let s = self.0.rem_euclid(DAY);
        let (h, min, s) = (s / 3600, s / 60 % 60, s % 60);
        write!(f, "{y:04}-{m:02}-{d:02} {h:02}:{min:02}:{s:02}")
    }
}

/// `n` digits at the start of `s`, and what follows.
fn digits(s: &str, n: usize) -> Option<(i64, &str)> {
    let head = s.get(..n)?;
    let all = head.bytes().all(|b| b.is_ascii_digit());
    Some((all.then(|| head.parse().ok())??, &s[n..]))
}

fn parse(s: &str) -> Option<i64> {
    if s.bytes().all(|b| b.is_ascii_digit()) {
        let n: i64 = s.parse().ok()?;
        match s.len() {
            10 => return Some(n),
            13 => return Some(n / 1000),
            _ => {}
        }
    }
    let (year, rest) = digits(s, 4)?;
    let sep = rest.chars().next().filter(|c| "-/".contains(*c));
    let skip = |s| match sep {
        Some(c) => str::strip_prefix(s, c),
        None => Some(s),
    };
    let (month, rest) = digits(skip(rest)?, 2)?;
    let (day, rest) = digits(skip(rest)?, 2)?;
    let days = day_number(year, month, day);
    // a day the month does not have comes back as another
    if !(1..=12).contains(&month) || date(days) != (year, month, day) {
        return None;
    }
    let mut seconds = 0;
    let mut rest = rest;
    if !rest.is_empty() {
        rest = rest.strip_prefix(['T', ' '])?;
        let hour;
        (hour, rest) = digits(rest, 2)?;
        let minute;
        (minute, rest) = digits(rest.strip_prefix(':')?, 2)?;
        let mut second = 0;
        if let Some(r) = rest.strip_prefix(':') {
            (second, rest) = digits(r, 2)?;
            if let Some(r) = rest.strip_prefix('.') {
                let end = r.find(|c: char| !c.is_ascii_digit());
                rest = &r[end.unwrap_or(r.len())..];
            }
        }
        if hour > 23 || minute > 59 || second > 59 {
            return None;
        }
        seconds = hour * 3600 + minute * 60 + second;
    }
    let zone = rest.strip_prefix(['+', '-']).unwrap_or("");
    let zone = !zone.is_empty() && zone.bytes().all(|b| b.is_ascii_digit() || b == b':');
    (rest.is_empty() || rest == "Z" || zone).then_some(days * DAY + seconds)
}

impl FromStr for Timestamp {
    type Err = anyhow::Error;

    /// `2024-06-18`, `2024/06/18 11:15`, `2024-06-18T11:15:00.000+08:00`, `20240618`, or
    /// Unix seconds (10 digits) or milliseconds (13). A zone is dropped: the model was
    /// trained on the exchange's clock.
    fn from_str(s: &str) -> Result<Self> {
        let t = parse(s.trim());
        t.map(Self).with_context(|| {
            format!("{s:?} is not a time such as 2024-06-18 11:15:00 or Unix seconds")
        })
    }
}

/// A price history, oldest candle first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Candles {
    pub timestamps: Vec<Timestamp>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    /// Without it the networks get zeros for volume and amount.
    pub volume: Option<Vec<f64>>,
    /// Turnover; without it, volume times the mean of the four prices.
    pub amount: Option<Vec<f64>>,
}

/// Numpy's pairwise sum of a contiguous column. The tokens near a threshold depend on the
/// last bits of the mean and the deviation.
fn sum(x: &[f32]) -> f32 {
    if x.len() < 8 {
        return x.iter().fold(0.0, |a, b| a + b);
    }
    if x.len() > 128 {
        let half = x.len() / 2;
        let (a, b) = x.split_at(half - half % 8);
        return sum(a) + sum(b);
    }
    let mut r = [0f32; 8];
    let (blocks, rest) = x.as_chunks::<8>();
    for b in blocks {
        for (r, v) in r.iter_mut().zip(b) {
            *r += v;
        }
    }
    let all = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    rest.iter().fold(all, |a, b| a + b)
}

/// Mean and standard deviation of each field of a history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale {
    pub mean: [f32; FEATURES],
    pub std: [f32; FEATURES],
}

impl Scale {
    fn widths(&self) -> [f32; FEATURES] {
        self.std.map(|s| s + 1e-5)
    }

    /// A normalised candle in the units of the history.
    pub fn restore(&self, x: &[f32]) -> [f32; FEATURES] {
        let w = self.widths();
        std::array::from_fn(|i| x[i] * w[i] + self.mean[i])
    }
}

/// Every timestamp at or after the one before.
pub(crate) fn check_order(times: &[Timestamp]) -> Result<()> {
    match times.windows(2).position(|t| t[1] < t[0]) {
        None => Ok(()),
        Some(i) => bail!(
            "{} comes after {}: the oldest candle must be first",
            times[i + 1],
            times[i]
        ),
    }
}

impl Candles {
    pub fn len(&self) -> usize {
        self.timestamps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timestamps.is_empty()
    }

    /// The last `n` candles.
    pub fn tail(&self, n: usize) -> Self {
        let last = |x: &Vec<f64>| x[x.len().saturating_sub(n)..].to_vec();
        Self {
            timestamps: self.timestamps[self.len().saturating_sub(n)..].to_vec(),
            open: last(&self.open),
            high: last(&self.high),
            low: last(&self.low),
            close: last(&self.close),
            volume: self.volume.as_ref().map(last),
            amount: self.amount.as_ref().map(last),
        }
    }

    pub(crate) fn time_features(&self) -> impl Iterator<Item = TimeFeatures> {
        self.timestamps.iter().map(|t| t.features())
    }

    /// Normalised candles `[len, 6]` and the scale that undoes it.
    pub fn normalize(&self) -> Result<(Vec<f32>, Scale)> {
        let n = self.len();
        ensure!(n > 0, "no candles");
        check_order(&self.timestamps)?;
        let prices = [&self.open, &self.high, &self.low, &self.close];
        let names = ["open", "high", "low", "close", "volume", "amount"];
        let given = [self.volume.as_ref(), self.amount.as_ref()];
        for (x, name) in prices.into_iter().map(Some).chain(given).zip(names) {
            let Some(x) = x else { continue };
            ensure!(x.len() == n, "{} values of {name} for {n} candles", x.len());
            if let Some(i) = x.iter().position(|v| !v.is_finite()) {
                bail!("{name} is {} at {}", x[i], self.timestamps[i]);
            }
        }
        let zeros = || vec![0.0; n];
        let mean_price = |i: usize| prices.iter().map(|p| p[i]).sum::<f64>() / 4.0;
        let (volume, amount) = match given {
            [None, _] => (zeros(), zeros()),
            [Some(v), Some(a)] => (v.clone(), a.clone()),
            [Some(v), None] => (v.clone(), (0..n).map(|i| v[i] * mean_price(i)).collect()),
        };
        let mut scale = Scale {
            mean: [0.0; FEATURES],
            std: [0.0; FEATURES],
        };
        let mut out = vec![0f32; n * FEATURES];
        for (f, x) in prices.into_iter().chain([&volume, &amount]).enumerate() {
            let x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let mean = sum(&x) / n as f32;
            let squares: Vec<f32> = x.iter().map(|v| (v - mean) * (v - mean)).collect();
            let std = (sum(&squares) / n as f32).sqrt();
            ensure!(
                mean.is_finite() && std.is_finite(),
                "{} is too large for single precision",
                names[f]
            );
            (scale.mean[f], scale.std[f]) = (mean, std);
            let width = std + 1e-5;
            for (row, v) in out.as_chunks_mut::<FEATURES>().0.iter_mut().zip(&x) {
                row[f] = ((v - mean) / width).clamp(-CLIP, CLIP);
            }
        }
        Ok((out, scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn time(s: &str) -> Timestamp {
        s.parse().expect(s)
    }

    #[test]
    fn dates() {
        assert_eq!(time("1970-01-01").0, 0);
        assert_eq!(time("2024-06-18 11:15:00").features(), [15, 11, 1, 18, 6]);
        assert_eq!(time("2000-02-29").features(), [0, 0, 1, 29, 2]);
        assert_eq!(time("1969-12-31 23:59").features(), [59, 23, 2, 31, 12]);
        for d in (-800_000..800_000).step_by(37) {
            let (y, m, day) = date(d);
            assert_eq!(day_number(y, m, day), d);
        }
        assert!(time("2024-06-22").is_weekend() && !time("2024-06-24").is_weekend());
    }

    #[test]
    fn time_formats() {
        let t = time("2024-06-18 11:15:00");
        for s in [
            "2024-06-18 11:15",
            "2024/06/18 11:15:00",
            "2024-06-18T11:15:00.250Z",
            "2024-06-18T11:15:00+08:00",
            " 20240618 11:15 ",
            "1718709300",
            "1718709300999",
        ] {
            assert_eq!(time(s), t, "{s}");
            assert_eq!(time(s).to_string(), "2024-06-18 11:15:00");
        }
        for s in [
            "",
            "x",
            "2024",
            "2024-13-01",
            "2024-02-30",
            "2024-00-10",
            "18/06/2024",
            "2024-06/18",
            "2024-06-18 24:00",
            "2024-06-18 11",
            "2024-06-18x",
            "2024-06-18 11:15 pm",
            "２０２４-06-18",
        ] {
            assert!(s.parse::<Timestamp>().is_err(), "{s}");
        }
    }

    fn candles(n: usize) -> Candles {
        let x: Vec<f64> = (0..n).map(|i| 10.0 + (i % 7) as f64).collect();
        Candles {
            timestamps: (0..n as i64).map(|i| Timestamp(i * 60)).collect(),
            open: x.clone(),
            high: x.clone(),
            low: x.clone(),
            close: x.clone(),
            volume: Some(x.clone()),
            amount: Some(x),
        }
    }

    #[test]
    fn bad_histories() {
        let mut c = candles(9);
        assert!(c.normalize().is_ok() && Candles::default().normalize().is_err());
        c.high[3] = f64::NAN;
        let e = format!("{:#}", c.normalize().expect_err("nan"));
        assert!(e.contains("high") && e.contains("00:03:00"), "{e}");
        let mut c = candles(9);
        c.low.pop();
        assert!(c.normalize().is_err());
        let mut c = candles(9);
        c.timestamps.reverse();
        assert!(c.normalize().is_err());
        let mut c = candles(9);
        c.volume = Some(vec![1e30; 9]);
        assert!(c.normalize().is_ok(), "constant");
        c.volume.as_mut().expect("volume")[0] = 3e38;
        assert!(c.normalize().is_err(), "overflow");
    }

    #[test]
    fn values_are_clipped_and_restored() {
        let mut c = candles(200);
        c.close[100] = 1e6;
        let (x, scale) = c.normalize().expect("candles");
        assert_eq!(x[100 * 6 + 3], CLIP);
        let back = scale.restore(&x[..6]);
        assert!((back[0] - 10.0).abs() < 1e-4);
    }

    #[test]
    fn tail_keeps_the_newest() {
        let c = candles(9).tail(4);
        assert_eq!((c.len(), c.timestamps[0]), (4, Timestamp(300)));
        assert_eq!(c.close, [15.0, 16.0, 10.0, 11.0]);
        assert_eq!(candles(3).tail(9), candles(3));
    }
}
