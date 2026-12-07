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

//! Procedural multi-view scenes with exact geometry: a textured ground,
//! back wall and a few boxes, ray-cast from cameras on an arc. Colors come
//! from the 3-D hit point, so the views agree with each other, and depth,
//! intrinsics and poses are exact — training samples and tests without a
//! dataset download.

use crate::camera::Mat3;
use crate::graph::Geometry;
use crate::train::Sample;

/// A small deterministic generator (SplitMix64).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// Seeded generator.
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.uniform()
    }

    /// Uniform integer in `[lo, hi]`.
    pub fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as usize
    }

    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// An axis-aligned box with a base color.
#[derive(Debug, Clone, Copy)]
struct Aabb {
    lo: [f32; 3],
    hi: [f32; 3],
    color: [f32; 3],
}

/// A scene: boxes plus the ground (`y = ground`) and back wall (`z = wall`).
#[derive(Debug, Clone)]
struct Scene {
    boxes: Vec<Aabb>,
    ground: f32,
    wall: f32,
    phase: [f32; 3],
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

impl Scene {
    fn random(rng: &mut Rng) -> Self {
        let n = rng.int(2, 5);
        let boxes = (0..n)
            .map(|_| {
                let c = [
                    rng.range(-1.5, 1.5),
                    rng.range(0.2, 1.0),
                    rng.range(3.0, 6.0),
                ];
                let s = [
                    rng.range(0.3, 0.9),
                    rng.range(0.3, 1.2),
                    rng.range(0.3, 0.9),
                ];
                let lo = [c[0] - s[0], 1.5 - 2.0 * s[1], c[2] - s[2]];
                let hi = [c[0] + s[0], 1.5, c[2] + s[2]];
                Aabb {
                    lo,
                    hi,
                    color: [
                        rng.range(0.2, 1.0),
                        rng.range(0.2, 1.0),
                        rng.range(0.2, 1.0),
                    ],
                }
            })
            .collect();
        Self {
            boxes,
            ground: 1.5,
            wall: 9.0,
            phase: [
                rng.range(0.0, 6.0),
                rng.range(0.0, 6.0),
                rng.range(0.0, 6.0),
            ],
        }
    }

    /// Nearest hit along `o + t·d`: distance and color.
    fn trace(&self, o: [f32; 3], d: [f32; 3]) -> Option<(f32, [f32; 3])> {
        let mut best: Option<(f32, [f32; 3])> = None;
        let mut consider = |t: f32, color: [f32; 3]| {
            if t > 1e-3 && best.is_none_or(|(b, _)| t < b) {
                best = Some((t, color));
            }
        };
        for b in &self.boxes {
            let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
            for a in 0..3 {
                if d[a].abs() < 1e-9 {
                    if o[a] < b.lo[a] || o[a] > b.hi[a] {
                        t0 = f32::INFINITY;
                    }
                    continue;
                }
                let (u, v) = ((b.lo[a] - o[a]) / d[a], (b.hi[a] - o[a]) / d[a]);
                t0 = t0.max(u.min(v));
                t1 = t1.min(u.max(v));
            }
            if t0 <= t1 {
                consider(t0, b.color);
            }
        }
        if d[1] > 1e-6 {
            consider((self.ground - o[1]) / d[1], [0.55, 0.5, 0.45]);
        }
        if d[2] > 1e-6 {
            consider((self.wall - o[2]) / d[2], [0.4, 0.5, 0.6]);
        }
        best
    }

    /// Texture at world point `p` with base color `c`.
    fn shade(&self, p: [f32; 3], c: [f32; 3]) -> [f32; 3] {
        let checker = ((p[0] * 2.0).floor() + (p[1] * 2.0).floor() + (p[2] * 2.0).floor()) as i64;
        let k = if checker.rem_euclid(2) == 0 { 1.0 } else { 0.6 };
        let mut out = [0f32; 3];
        for i in 0..3 {
            let wave =
                0.15 * ((p[0] * 5.3 + self.phase[i]).sin() * (p[2] * 4.1 - p[1] * 3.7).cos());
            out[i] = (c[i] * k + wave).clamp(0.0, 1.0);
        }
        out
    }
}

/// A random scene seen by `g.frames` cameras on an arc looking at it.
pub fn scene(seed: u64, g: Geometry) -> Sample {
    let mut rng = Rng::new(seed);
    let scene = Scene::random(&mut rng);
    let fov_w = rng.range(50.0, 70.0).to_radians();
    let fx = (g.width as f32 / 2.0) / (fov_w / 2.0).tan();
    let fy = fx;
    let k: Mat3 = [
        [fx, 0.0, g.width as f32 / 2.0],
        [0.0, fy, g.height as f32 / 2.0],
        [0.0, 0.0, 1.0],
    ];
    let target = [0.0, 0.5, 4.5];
    let radius = rng.range(3.5, 5.0);
    let spread = rng.range(0.4, 1.2);
    let start = rng.range(-0.5, 0.5);
    let hw = g.height * g.width;
    let mut images = vec![0f32; g.frames * 3 * hw];
    let mut depth = vec![0f32; g.frames * hw];
    let mut intrinsics = Vec::with_capacity(g.frames);
    let mut cam_from_world = Vec::with_capacity(g.frames);
    for f in 0..g.frames {
        let a = start + spread * (f as f32 / (g.frames.max(2) - 1) as f32 - 0.5);
        let pos = [
            target[0] + radius * a.sin(),
            rng.range(-0.6, 0.2),
            target[2] - radius * a.cos(),
        ];
        let look = [
            target[0] + rng.range(-0.3, 0.3),
            target[1] + rng.range(-0.2, 0.2),
            target[2],
        ];
        let fwd = normalize(sub(look, pos));
        let right = normalize(cross([0.0, 1.0, 0.0], fwd));
        let down = cross(fwd, right);
        // Camera-to-world rotation columns: right, down, forward.
        let mut e = [[0f32; 4]; 3];
        e[0][..3].copy_from_slice(&right);
        e[1][..3].copy_from_slice(&down);
        e[2][..3].copy_from_slice(&fwd);
        for i in 0..3 {
            e[i][3] = -(0..3).map(|j| e[i][j] * pos[j]).sum::<f32>();
        }
        for v in 0..g.height {
            for u in 0..g.width {
                let x = (u as f32 - k[0][2]) / fx;
                let y = (v as f32 - k[1][2]) / fy;
                let dir = [
                    right[0] * x + down[0] * y + fwd[0],
                    right[1] * x + down[1] * y + fwd[1],
                    right[2] * x + down[2] * y + fwd[2],
                ];
                let pix = v * g.width + u;
                // `dir` has unit z in the camera, so the hit parameter is the z-depth.
                if let Some((t, c)) = scene.trace(pos, dir) {
                    let p = [
                        pos[0] + t * dir[0],
                        pos[1] + t * dir[1],
                        pos[2] + t * dir[2],
                    ];
                    let col = scene.shade(p, c);
                    for ch in 0..3 {
                        images[(f * 3 + ch) * hw + pix] = col[ch];
                    }
                    depth[f * hw + pix] = t;
                }
            }
        }
        intrinsics.push(k);
        cam_from_world.push(e);
    }
    Sample {
        geometry: g,
        images,
        depth,
        intrinsics,
        cam_from_world,
    }
}
