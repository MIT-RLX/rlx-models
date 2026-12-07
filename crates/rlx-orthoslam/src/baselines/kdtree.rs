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

//! Exact nearest neighbours (`scipy.spatial.cKDTree.query`).

/// A static k-d tree over `D`-dimensional points.
pub struct KdTree<const D: usize> {
    points: Vec<[f64; D]>,
    /// Implicit tree: `order[lo..hi]` split at the middle element.
    order: Vec<usize>,
}

impl<const D: usize> KdTree<D> {
    pub fn new(points: Vec<[f64; D]>) -> Self {
        let mut order: Vec<usize> = (0..points.len()).collect();
        build(&points, &mut order, 0);
        Self { points, order }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Distance and index of the nearest point; `None` when none lies within
    /// `upper` (exclusive, like `distance_upper_bound`).
    pub fn nearest(&self, q: &[f64; D], upper: f64) -> Option<(f64, usize)> {
        let mut best = (upper * upper, usize::MAX);
        self.search(q, 0, self.order.len(), 0, &mut best);
        (best.1 != usize::MAX).then(|| (best.0.sqrt(), best.1))
    }

    fn search(&self, q: &[f64; D], lo: usize, hi: usize, depth: usize, best: &mut (f64, usize)) {
        if lo >= hi {
            return;
        }
        let mid = (lo + hi) / 2;
        let i = self.order[mid];
        let p = &self.points[i];
        let d2: f64 = (0..D).map(|k| (p[k] - q[k]).powi(2)).sum();
        if d2 < best.0 || (d2 == best.0 && i < best.1) {
            *best = (d2, i);
        }
        let axis = depth % D;
        let diff = q[axis] - p[axis];
        let (first, second) = if diff < 0.0 {
            ((lo, mid), (mid + 1, hi))
        } else {
            ((mid + 1, hi), (lo, mid))
        };
        self.search(q, first.0, first.1, depth + 1, best);
        if diff * diff <= best.0 {
            self.search(q, second.0, second.1, depth + 1, best);
        }
    }
}

fn build<const D: usize>(points: &[[f64; D]], order: &mut [usize], depth: usize) {
    if order.len() <= 1 {
        return;
    }
    let axis = depth % D;
    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |a, b| points[*a][axis].total_cmp(&points[*b][axis]));
    let (left, right) = order.split_at_mut(mid);
    build(points, left, depth + 1);
    build(points, &mut right[1..], depth + 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_brute_force_neighbour() {
        let pts: Vec<[f64; 3]> = (0..500)
            .map(|i| {
                let f = i as f64;
                [
                    (f * 0.731).sin() * 10.0,
                    (f * 1.37).cos() * 10.0,
                    (f * 0.17).sin(),
                ]
            })
            .collect();
        let tree = KdTree::new(pts.clone());
        for j in 0..50 {
            let f = j as f64;
            let q = [(f * 2.1).cos() * 9.0, (f * 0.7).sin() * 9.0, 0.3];
            let brute = pts
                .iter()
                .enumerate()
                .map(|(i, p)| ((0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>(), i))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            assert_eq!(tree.nearest(&q, f64::INFINITY).unwrap().1, brute.1);
        }
        assert!(tree.nearest(&[100.0, 100.0, 0.0], 1.0).is_none());
    }
}
