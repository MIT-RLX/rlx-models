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

//! Host-side preparation of a series: instance norm, patches, and the forecast type.

use anyhow::{Result, ensure};

use crate::quantiles::{interpolate, level_index, sorted_quantile};

/// Mean and standard deviation of the observed steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocScale {
    pub loc: f32,
    pub scale: f32,
}

impl LocScale {
    /// Of the values that are not NaN. A constant series gets scale 1e-5, one without
    /// observations (0, 1).
    pub fn of(x: &[f32]) -> Self {
        let seen = || x.iter().filter(|v| !v.is_nan()).map(|&v| f64::from(v));
        let n = seen().count();
        if n == 0 {
            return Self {
                loc: 0.0,
                scale: 1.0,
            };
        }
        let loc = (seen().sum::<f64>() / n as f64) as f32;
        let var = seen().map(|v| (v - f64::from(loc)).powi(2)).sum::<f64>() / n as f64;
        let scale = var.sqrt() as f32;
        Self {
            loc,
            scale: if scale == 0.0 { 1e-5 } else { scale },
        }
    }

    pub fn normalize(&self, v: f32, arcsinh: bool) -> f32 {
        let y = (v - self.loc) / self.scale;
        if arcsinh {
            f64::from(y).asinh() as f32
        } else {
            y
        }
    }

    pub fn restore(&self, y: f32, arcsinh: bool) -> f32 {
        let y = if arcsinh {
            f64::from(y).sinh() as f32
        } else {
            y
        };
        y * self.scale + self.loc
    }
}

/// The last `n` values.
pub fn tail(x: &[f32], n: usize) -> &[f32] {
    &x[x.len().saturating_sub(n)..]
}

/// Context patches the graph is compiled for when `n` are needed: at most 1/8 more, so
/// that few shapes serve every length. The extra patches are masked like the reference's
/// own left padding.
pub fn context_bucket(n: usize, max: usize) -> usize {
    let step = (n.next_power_of_two() / 8).max(4);
    (n.div_ceil(step) * step).min(max).max(n)
}

pub(crate) fn check_series(x: &[f32], what: &str) -> Result<()> {
    ensure!(!x.is_empty(), "{what} is empty");
    ensure!(
        !x.iter().any(|v| v.is_infinite()),
        "{what} holds an infinite value (NaN marks a missing one)"
    );
    Ok(())
}

/// How levels between the trained ones are read off, as each reference pipeline does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Between {
    /// Chronos-Bolt: `torch.quantile` over the outputs with both ends repeated, which
    /// is right for evenly spaced levels.
    Sorted,
    /// Chronos-2: linear between the neighbouring levels.
    Linear,
}

/// Quantile forecast of one series.
#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    /// Levels the model was trained on.
    pub levels: Vec<f64>,
    pub horizon: usize,
    /// `[levels, horizon]`, row-major. Not sorted across levels: the models can
    /// return crossing quantiles.
    pub values: Vec<f32>,
    pub(crate) between: Between,
}

impl Forecast {
    /// The forecast at `level`, one value per step. Levels the model was not trained on
    /// are interpolated; beyond its lowest and highest they are held flat.
    ///
    /// A trained level is always the model's own output. The reference's Chronos-Bolt
    /// pipeline interpolates those too when any requested level is untrained, which
    /// changes them where quantiles cross.
    pub fn quantile(&self, level: f64) -> Result<Vec<f32>> {
        ensure!((0.0..=1.0).contains(&level), "quantile level {level}");
        let h = self.horizon;
        if let Some(i) = level_index(&self.levels, level) {
            return Ok(self.values[i * h..(i + 1) * h].to_vec());
        }
        let nq = self.levels.len();
        let levels: Vec<f32> = self.levels.iter().map(|&l| l as f32).collect();
        Ok((0..h)
            .map(|t| {
                let mut v: Vec<f32> = (0..nq).map(|q| self.values[q * h + t]).collect();
                match self.between {
                    Between::Linear => interpolate(&levels, &v, level as f32),
                    Between::Sorted => {
                        v.insert(0, v[0]);
                        v.push(v[nq]);
                        v.sort_by(f32::total_cmp);
                        sorted_quantile(&v, level)
                    }
                }
            })
            .collect())
    }

    /// The 0.5 quantile, which the reference also returns as its point forecast.
    pub fn median(&self) -> Vec<f32> {
        self.quantile(0.5).expect("0.5 is a valid level")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_ignores_missing() {
        let s = LocScale::of(&[f32::NAN, 1.0, 3.0]);
        assert_eq!((s.loc, s.scale), (2.0, 1.0));
        assert_eq!(LocScale::of(&[0.1; 9]).scale, 1e-5);
        let s = LocScale::of(&[f32::NAN]);
        assert_eq!((s.loc, s.scale), (0.0, 1.0));
        let y = s.normalize(-300.0, true);
        assert!((s.restore(y, true) + 300.0).abs() < 1e-3);
    }

    #[test]
    fn buckets() {
        assert_eq!(context_bucket(1, 128), 4);
        assert_eq!(context_bucket(33, 128), 40);
        assert_eq!(context_bucket(127, 128), 128);
        assert_eq!(context_bucket(10, 11), 11);
        assert!((1..=512).all(|n| context_bucket(n, 512) >= n));
    }
}
