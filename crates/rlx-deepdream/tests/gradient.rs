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

//! The image gradient against finite differences, and the dream loop end to
//! end, on a synthetic GoogLeNet (real topology, widths / 16, random weights).
//!
//! The finite difference is taken along a random direction rather than per
//! pixel: a directional derivative sums over every pixel, so a ReLU kink or a
//! max-pool switch at one pixel moves it by a negligible amount. It is still a
//! loose check: with random weights the trunk is dense in kinks, and the
//! central difference only approaches the analytic value as ε shrinks (at
//! ε = 1e-2 it is 10–40% off on the deeper layers, at 1e-3 a few percent).
//! `tests/parity.rs` is the exact check, against torchvision's autograd.

use rlx_deepdream::{DreamConfig, Dreamer, GoogLeNet, Objective, Planar};
use rlx_runtime::Device;

fn net() -> GoogLeNet {
    GoogLeNet::from_state_dict(&GoogLeNet::synthetic_state_dict(16, 0x5eed)).unwrap()
}

fn image(h: usize, w: usize, seed: u64) -> Planar {
    let mut s = seed;
    let data = (0..3 * h * w)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            0.2 + 0.6 * ((s >> 33) as f32 / (1u64 << 31) as f32)
        })
        .collect();
    Planar::new(3, h, w, data).unwrap()
}

fn directional_check(objectives: Vec<Objective>, h: usize, w: usize) {
    let mut d = Dreamer::new(net(), objectives.clone(), Device::Cpu).unwrap();
    let x = image(h, w, 3);
    let (_, g) = d.gradient(&x).unwrap();
    assert!(g.iter().all(|v| v.is_finite()));
    assert!(g.iter().any(|v| *v != 0.0), "{objectives:?}: zero gradient");

    let dir = image(h, w, 11);
    let dir: Vec<f32> = dir.data.iter().map(|v| v - 0.5).collect();
    let analytic: f64 = g
        .iter()
        .zip(&dir)
        .map(|(a, b)| (*a as f64) * (*b as f64))
        .sum();
    let eps = 1e-3f32;
    let shifted = |sign: f32| {
        let data = x
            .data
            .iter()
            .zip(&dir)
            .map(|(p, q)| p + sign * eps * q)
            .collect();
        Planar::new(3, h, w, data).unwrap()
    };
    let (lp, _) = d.gradient(&shifted(1.0)).unwrap();
    let (lm, _) = d.gradient(&shifted(-1.0)).unwrap();
    let numeric = (lp as f64 - lm as f64) / (2.0 * eps as f64);
    let rel = (analytic - numeric).abs() / numeric.abs().max(1e-12);
    eprintln!("{objectives:?}: analytic {analytic:.6e} numeric {numeric:.6e} rel {rel:.2e}");
    assert!(
        rel < 8e-2,
        "{objectives:?}: analytic {analytic} vs numeric {numeric}"
    );
}

#[test]
fn gradient_matches_finite_differences_shallow() {
    directional_check(vec![Objective::layer("conv3")], 40, 48);
}

#[test]
fn gradient_matches_finite_differences_inception() {
    directional_check(vec![Objective::layer("inception4c")], 64, 72);
}

#[test]
fn gradient_matches_finite_differences_channel_and_sum() {
    directional_check(
        vec![
            Objective::channel("inception3b", 3),
            Objective {
                weight: 0.5,
                ..Objective::layer("inception5b")
            },
        ],
        67,
        53,
    );
}

#[test]
fn tiled_gradient_equals_whole_on_one_tile() {
    let mut d = Dreamer::new(net(), vec![Objective::layer("inception3a")], Device::Cpu).unwrap();
    let x = image(48, 40, 5);
    let (l0, g0) = d.gradient(&x).unwrap();
    let (l1, g1) = d.tiled_gradient(&x, 64).unwrap();
    assert_eq!(l0, l1);
    assert_eq!(g0, g1);
    // Several tiles: every pixel gets a gradient from some tile.
    let (_, gt) = d.tiled_gradient(&x, 24).unwrap();
    assert_eq!(gt.len(), g0.len());
    assert!(gt.iter().all(|v| v.is_finite()));
}

#[test]
fn dream_raises_the_objective() {
    let objectives = vec![Objective::layer("inception4a")];
    let mut d = Dreamer::new(net(), objectives, Device::Cpu).unwrap();
    let x = image(64, 64, 9);
    let cfg = DreamConfig {
        octaves: 2,
        steps: 6,
        tile: 0,
        ..DreamConfig::default()
    };
    let mut first = None;
    let mut last = 0.0;
    let out = d
        .dream(&x, &cfg, |s| {
            if s.octave == cfg.octaves - 1 {
                first.get_or_insert(s.objective);
                last = s.objective;
            }
        })
        .unwrap();
    assert_eq!((out.height, out.width), (64, 64));
    assert!(out.data.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(last > first.unwrap(), "objective {first:?} → {last}");
}
