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

//! Quantiles of quantiles: how the reference pipelines reduce rolled-out samples and
//! answer levels the head was not trained on.

/// Position of `level` in `levels`, if it is one of them.
pub fn level_index(levels: &[f64], level: f64) -> Option<usize> {
    levels.iter().position(|&l| (l - level).abs() < 1e-9)
}

/// `torch.quantile` (linear) of ascending `sorted`.
pub fn sorted_quantile(sorted: &[f32], q: f64) -> f32 {
    let rank = q as f32 * (sorted.len() - 1) as f32;
    let lo = (rank.floor() as usize).min(sorted.len() - 1);
    let hi = (rank.ceil() as usize).min(sorted.len() - 1);
    let (a, b) = (sorted[lo], sorted[hi]);
    a + (rank - lo as f32) * (b - a)
}

/// Linear interpolation of `values` at ascending `levels`; flat beyond both ends.
pub fn interpolate(levels: &[f32], values: &[f32], q: f32) -> f32 {
    let up = levels.partition_point(|&l| l <= q);
    if up == 0 {
        return values[0];
    }
    if up == levels.len() {
        return values[up - 1];
    }
    let (l0, l1) = (levels[up - 1], levels[up]);
    values[up - 1] + (q - l0) / (l1 - l0) * (values[up] - values[up - 1])
}

/// Share of the probability mass each level stands for: half the distance between
/// its neighbours, with 0 and 1 at the ends, normalised.
pub fn level_mass(levels: &[f64]) -> Vec<f32> {
    let at = |i: usize| match i {
        0 => 0.0,
        i if i > levels.len() => 1.0,
        i => levels[i - 1] as f32,
    };
    let mass: Vec<f32> = (0..levels.len())
        .map(|i| (at(i + 2) - at(i)) / 2.0)
        .collect();
    let total: f32 = mass.iter().sum();
    mass.iter().map(|m| m / total).collect()
}

/// The levels `queries` of the distribution given by weighted `samples`, which are
/// reordered.
pub fn weighted_quantiles(samples: &mut [(f32, f32)], queries: &[f64]) -> Vec<f32> {
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = samples.iter().map(|s| f64::from(s.1)).sum();
    let mut sum = 0.0;
    let (levels, values): (Vec<f32>, Vec<f32>) = samples
        .iter()
        .map(|&(v, w)| {
            sum += f64::from(w) / total;
            ((sum as f32).min(1.0), v)
        })
        .unzip();
    queries
        .iter()
        .map(|&q| interpolate(&levels, &values, q as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_quantile() {
        let v = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(sorted_quantile(&v, 0.0), 1.0);
        assert_eq!(sorted_quantile(&v, 0.5), 3.0);
        assert_eq!(sorted_quantile(&v, 1.0), 8.0);
        assert_eq!(sorted_quantile(&[5.0], 0.3), 5.0);
    }

    #[test]
    fn interpolation_is_flat_outside() {
        let (l, v) = ([0.1, 0.5, 0.9], [1.0, 3.0, 2.0]);
        assert_eq!(interpolate(&l, &v, 0.01), 1.0);
        assert_eq!(interpolate(&l, &v, 0.5), 3.0);
        assert!((interpolate(&l, &v, 0.7) - 2.5).abs() < 1e-6);
        assert_eq!(interpolate(&l, &v, 0.99), 2.0);
    }

    #[test]
    fn mass_and_weights() {
        let m = level_mass(&[0.1, 0.5, 0.9]);
        // widths 0.25, 0.4, 0.25
        assert!((m[1] - 0.4 / 0.9).abs() < 1e-6 && (m[0] - m[2]).abs() < 1e-6);
        // cumulative mass 0.25 at 1, 1.0 at 3
        let q = weighted_quantiles(&mut [(3.0, 3.0), (1.0, 1.0)], &[0.1, 0.25, 0.625]);
        assert_eq!(q, [1.0, 1.0, 2.0]);
    }
}
