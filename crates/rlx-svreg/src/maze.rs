//! Mazes with walls: the setting where latent geometry matters, because the
//! shortest path bends around walls and a planner following latent distance
//! can get stuck behind one.
//!
//! - [`Maze`] — a grid of wall / free cells, continuous positions in cell
//!   units, collision with a round agent of radius [`AGENT_RADIUS`].
//! - [`Geodesic`] — shortest-path distances inside the maze (Dijkstra on a
//!   sub-cell grid), the "geodesic ρ" of App. C.5 and the scripted routes
//!   used for jaggedness.
//! - [`MazeWorld`] — an agent and a view: place-cell features, a top-down
//!   image of the whole maze, or a first-person raycast image (the
//!   first-person PointMaze of Table 2: the agent sees only the corridor in
//!   front, drives a unicycle, and must infer where it is).
//!
//! The layouts are this crate's own, sized like the paper's U-maze (5×5)
//! and Medium (8×8) mazes.

use crate::rng::Rng;
use crate::train::Trajectory;
use crate::worlds::Episode;

/// Radius of the agent, in cells.
pub const AGENT_RADIUS: f64 = 0.15;

/// A grid maze. Cell `(r, c)` covers `x ∈ [c, c+1)`, `y ∈ [r, r+1)`.
#[derive(Clone, Debug)]
pub struct Maze {
    pub rows: usize,
    pub cols: usize,
    /// Row-major, `true` = wall.
    pub wall: Vec<bool>,
}

impl Maze {
    /// Parse rows of `#` (wall) and `.` (free).
    pub fn parse(rows: &[&str]) -> Self {
        let cols = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == cols), "ragged maze");
        let wall = rows
            .iter()
            .flat_map(|r| r.bytes().map(|b| b == b'#'))
            .collect();
        Self {
            rows: rows.len(),
            cols,
            wall,
        }
    }

    /// A 5×5 U-shaped corridor.
    pub fn u_maze() -> Self {
        Self::parse(&["#####", "#...#", "###.#", "#...#", "#####"])
    }

    /// An 8×8 maze with branches, loops and dead ends.
    pub fn medium() -> Self {
        Self::parse(&[
            "########", //
            "#..#...#", //
            "#..#.#.#", //
            "#.##...#", //
            "#...#..#", //
            "##.#..##", //
            "#......#", //
            "########", //
        ])
    }

    /// Wall at cell `(r, c)`; outside the grid counts as wall.
    pub fn is_wall(&self, r: i64, c: i64) -> bool {
        r < 0
            || c < 0
            || r >= self.rows as i64
            || c >= self.cols as i64
            || self.wall[r as usize * self.cols + c as usize]
    }

    /// Whether a round agent at `(x, y)` overlaps no wall.
    pub fn clear(&self, x: f64, y: f64) -> bool {
        let r = AGENT_RADIUS;
        [(-r, -r), (-r, r), (r, -r), (r, r)]
            .iter()
            .all(|(dx, dy)| !self.is_wall((y + dy).floor() as i64, (x + dx).floor() as i64))
    }

    /// Move from `p` by `d`: the full step if it is clear, else the
    /// clear axis component, else stay.
    pub fn slide(&self, p: [f64; 2], d: [f64; 2]) -> [f64; 2] {
        for q in [
            [p[0] + d[0], p[1] + d[1]],
            [p[0] + d[0], p[1]],
            [p[0], p[1] + d[1]],
        ] {
            if self.clear(q[0], q[1]) {
                return q;
            }
        }
        p
    }

    /// Free cells `(r, c)`.
    pub fn free_cells(&self) -> Vec<(usize, usize)> {
        (0..self.rows)
            .flat_map(|r| (0..self.cols).map(move |c| (r, c)))
            .filter(|&(r, c)| !self.wall[r * self.cols + c])
            .collect()
    }

    /// A uniform point in a random free cell, clear of walls.
    pub fn random_point(&self, rng: &mut Rng) -> [f64; 2] {
        let cells = self.free_cells();
        loop {
            let (r, c) = cells[rng.below(cells.len())];
            let p = [c as f64 + rng.uniform(), r as f64 + rng.uniform()];
            if self.clear(p[0], p[1]) {
                return p;
            }
        }
    }
}

/// All-pairs shortest-path distances on a sub-cell grid of the free space.
#[derive(Clone, Debug)]
pub struct Geodesic {
    sub: usize,
    cols: usize,
    /// Grid node index → dense free-node index.
    node: Vec<Option<usize>>,
    /// Dense free node → grid coordinates `(gx, gy)`.
    coords: Vec<(usize, usize)>,
    /// `[free, free]` distances in cells.
    dist: Vec<f32>,
    /// `[free, free]` next hop toward the target (for routes).
    next: Vec<u32>,
}

impl Geodesic {
    /// Grid of `sub × sub` nodes per cell; a node exists where an agent at
    /// its centre is clear of walls.
    pub fn new(maze: &Maze, sub: usize) -> Self {
        let (gw, gh) = (maze.cols * sub, maze.rows * sub);
        let centre = |g: usize| (g as f64 + 0.5) / sub as f64;
        let mut node = vec![None; gw * gh];
        let mut coords = Vec::new();
        for gy in 0..gh {
            for gx in 0..gw {
                if maze.clear(centre(gx), centre(gy)) {
                    node[gy * gw + gx] = Some(coords.len());
                    coords.push((gx, gy));
                }
            }
        }
        let n = coords.len();
        let h = 1.0 / sub as f32;
        let mut dist = vec![f32::INFINITY; n * n];
        let mut next = vec![u32::MAX; n * n];
        // Dijkstra from every target t: `next[s·n + t]` = the neighbour of s
        // on a shortest path to t.
        for t in 0..n {
            let row = &mut dist[t * n..(t + 1) * n];
            let mut heap = std::collections::BinaryHeap::new();
            row[t] = 0.0;
            heap.push((std::cmp::Reverse(OrdF32(0.0)), t));
            while let Some((std::cmp::Reverse(OrdF32(d)), u)) = heap.pop() {
                if d > row[u] {
                    continue;
                }
                let (ux, uy) = coords[u];
                for (dx, dy) in [
                    (-1i64, 0i64),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (-1, 1),
                    (1, -1),
                    (1, 1),
                ] {
                    let (vx, vy) = (ux as i64 + dx, uy as i64 + dy);
                    if vx < 0 || vy < 0 || vx >= gw as i64 || vy >= gh as i64 {
                        continue;
                    }
                    let Some(v) = node[vy as usize * gw + vx as usize] else {
                        continue;
                    };
                    // Diagonal moves need both side nodes free (no corner cutting).
                    if dx != 0 && dy != 0 {
                        let a = node[uy * gw + vx as usize];
                        let b = node[vy as usize * gw + ux];
                        if a.is_none() || b.is_none() {
                            continue;
                        }
                    }
                    let nd = d + if dx != 0 && dy != 0 {
                        h * std::f32::consts::SQRT_2
                    } else {
                        h
                    };
                    if nd < row[v] {
                        row[v] = nd;
                        next[v * n + t] = u as u32;
                        heap.push((std::cmp::Reverse(OrdF32(nd)), v));
                    }
                }
            }
        }
        // dist[t·n + s] filled per target row; it is symmetric.
        Self {
            sub,
            cols: gw,
            node,
            coords,
            dist,
            next,
        }
    }

    fn nearest(&self, p: [f64; 2]) -> usize {
        let gx = (p[0] * self.sub as f64).floor().max(0.0) as usize;
        let gy = (p[1] * self.sub as f64).floor().max(0.0) as usize;
        if let Some(Some(i)) = self.node.get(gy * self.cols + gx) {
            return *i;
        }
        // Off-grid (touching a wall): the closest free node.
        let mut best = (f64::INFINITY, 0);
        for (i, &(x, y)) in self.coords.iter().enumerate() {
            let c = [
                (x as f64 + 0.5) / self.sub as f64,
                (y as f64 + 0.5) / self.sub as f64,
            ];
            let d = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2);
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    }

    /// Shortest-path distance between two positions, in cells.
    pub fn distance(&self, a: [f64; 2], b: [f64; 2]) -> f64 {
        let n = self.coords.len();
        f64::from(self.dist[self.nearest(b) * n + self.nearest(a)])
    }

    /// Node centres along a shortest path from `a` to `b`, starting at `a`'s
    /// node and ending at `b`'s.
    pub fn path(&self, a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
        let n = self.coords.len();
        let (mut u, t) = (self.nearest(a), self.nearest(b));
        let centre = |i: usize| {
            let (x, y) = self.coords[i];
            [
                (x as f64 + 0.5) / self.sub as f64,
                (y as f64 + 0.5) / self.sub as f64,
            ]
        };
        let mut out = vec![centre(u)];
        while u != t {
            let v = self.next[u * n + t];
            if v == u32::MAX {
                break;
            }
            u = v as usize;
            out.push(centre(u));
        }
        out
    }
}

/// `f32` ordered by `total_cmp`, for the Dijkstra heap.
#[derive(Clone, Copy)]
struct OrdF32(f32);
impl PartialEq for OrdF32 {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for OrdF32 {}
impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for OrdF32 {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// What the agent observes.
#[derive(Clone, Debug)]
pub enum View {
    /// `exp(−d(p, c_i)² / 2w²)` for place cells `c_i` scattered over the
    /// free space. With `geodesic`, `d` is the shortest-path distance inside
    /// the maze, so a cell does not fire through a wall; without it, `d` is
    /// Euclidean and cells on either side of a wall respond alike.
    PlaceCells {
        centres: Vec<[f64; 2]>,
        width: f64,
        geodesic: Option<Box<Geodesic>>,
    },
    /// A 1-channel `size × size` image of the whole maze: walls at 0.5, the
    /// agent a Gaussian blob of peak 1.
    TopDown { size: usize },
    /// A 3-channel `height × width` raycast of what lies ahead over a 90°
    /// field of view; each wall cell has its own colour, shaded by distance.
    FirstPerson { width: usize, height: usize },
}

impl View {
    /// Place cells that respect walls (geodesic distance).
    pub fn place_cells(maze: &Maze, n: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        View::PlaceCells {
            centres: (0..n).map(|_| maze.random_point(&mut rng)).collect(),
            width: 0.6,
            geodesic: Some(Box::new(Geodesic::new(maze, 4))),
        }
    }

    /// Place cells on Euclidean distance, which fire through walls.
    pub fn place_cells_euclidean(maze: &Maze, n: usize, seed: u64) -> Self {
        match Self::place_cells(maze, n, seed) {
            View::PlaceCells { centres, width, .. } => View::PlaceCells {
                centres,
                width,
                geodesic: None,
            },
            _ => unreachable!(),
        }
    }

    pub fn obs_dim(&self) -> usize {
        match self {
            View::PlaceCells { centres, .. } => centres.len(),
            View::TopDown { size } => size * size,
            View::FirstPerson { width, height } => 3 * width * height,
        }
    }

    /// `(channels, height, width)` of image views.
    pub fn image(&self) -> Option<(usize, usize, usize)> {
        match self {
            View::PlaceCells { .. } => None,
            View::TopDown { size } => Some((1, *size, *size)),
            View::FirstPerson { width, height } => Some((3, *height, *width)),
        }
    }
}

/// How the agent moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Agent {
    /// Action `(dx, dy) ∈ [−1, 1]²`, moves `step · a`.
    Point,
    /// Action `(forward, turn) ∈ [−1, 1]²`: heading `θ += 0.5·turn`, then
    /// moves `step · forward` along the new heading.
    Unicycle,
}

/// A pose: position and heading (radians, 0 = +x).
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub p: [f64; 2],
    pub heading: f64,
}

/// A maze, an agent and a view.
#[derive(Clone, Debug)]
pub struct MazeWorld {
    pub maze: Maze,
    pub agent: Agent,
    pub view: View,
    /// Cells per frame at full action.
    pub step: f64,
    /// Observation noise.
    pub sigma: f64,
}

/// Deterministic colour of wall cell `(r, c)`.
fn wall_colour(r: i64, c: i64) -> [f64; 3] {
    let mut h = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (c as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 29;
    let ch = |k: u32| 0.25 + 0.75 * (((h >> (k * 8)) & 0xFF) as f64 / 255.0);
    [ch(0), ch(1), ch(2)]
}

impl MazeWorld {
    /// Top-down point agent seeing `cells` place cells.
    /// Top-down point agent seeing `cells` place cells that do not fire
    /// through walls.
    pub fn place_cells(maze: Maze, cells: usize, seed: u64) -> Self {
        let view = View::place_cells(&maze, cells, seed);
        Self::point(maze, view)
    }

    /// Top-down point agent seeing `cells` Euclidean place cells, which fire
    /// through walls.
    pub fn place_cells_euclidean(maze: Maze, cells: usize, seed: u64) -> Self {
        let view = View::place_cells_euclidean(&maze, cells, seed);
        Self::point(maze, view)
    }

    fn point(maze: Maze, view: View) -> Self {
        Self {
            maze,
            agent: Agent::Point,
            view,
            step: 0.15,
            sigma: 0.02,
        }
    }

    /// Top-down point agent seeing a `size × size` image of the maze.
    pub fn top_down(maze: Maze, size: usize) -> Self {
        Self {
            maze,
            agent: Agent::Point,
            view: View::TopDown { size },
            step: 0.15,
            sigma: 0.02,
        }
    }

    /// Unicycle agent seeing a `3 × height × width` first-person raycast.
    pub fn first_person(maze: Maze, width: usize, height: usize) -> Self {
        Self {
            maze,
            agent: Agent::Unicycle,
            view: View::FirstPerson { width, height },
            step: 0.15,
            sigma: 0.02,
        }
    }

    pub fn obs_dim(&self) -> usize {
        self.view.obs_dim()
    }

    /// Advance `pose` by action `a`.
    pub fn advance(&self, pose: Pose, a: [f64; 2]) -> Pose {
        let a = [a[0].clamp(-1.0, 1.0), a[1].clamp(-1.0, 1.0)];
        match self.agent {
            Agent::Point => {
                let d = [self.step * a[0], self.step * a[1]];
                let p = self.maze.slide(pose.p, d);
                let heading = if d[0] != 0.0 || d[1] != 0.0 {
                    d[1].atan2(d[0])
                } else {
                    pose.heading
                };
                Pose { p, heading }
            }
            Agent::Unicycle => {
                let heading = pose.heading + 0.5 * a[1];
                let d = [
                    self.step * a[0] * heading.cos(),
                    self.step * a[0] * heading.sin(),
                ];
                Pose {
                    p: self.maze.slide(pose.p, d),
                    heading,
                }
            }
        }
    }

    /// Observation of `pose` with noise.
    pub fn observe(&self, pose: Pose, rng: &mut Rng) -> Vec<f32> {
        let mut o = self.render(pose);
        for v in &mut o {
            *v += (self.sigma * rng.normal()) as f32;
        }
        o
    }

    /// Noise-free observation of `pose`.
    pub fn render(&self, pose: Pose) -> Vec<f32> {
        let p = pose.p;
        match &self.view {
            View::PlaceCells {
                centres,
                width,
                geodesic,
            } => {
                let w2 = 2.0 * width * width;
                centres
                    .iter()
                    .map(|c| {
                        let d2 = match geodesic {
                            Some(g) => g.distance(p, *c).powi(2),
                            None => (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2),
                        };
                        (-d2 / w2).exp() as f32
                    })
                    .collect()
            }
            View::TopDown { size } => {
                let (rows, cols) = (self.maze.rows as f64, self.maze.cols as f64);
                let scale = (*size as f64) / rows.max(cols);
                let mut img = vec![0f32; size * size];
                for py in 0..*size {
                    for px in 0..*size {
                        let (x, y) = ((px as f64 + 0.5) / scale, (py as f64 + 0.5) / scale);
                        let mut v = if self.maze.is_wall(y.floor() as i64, x.floor() as i64) {
                            0.5
                        } else {
                            0.0
                        };
                        let d2 = (x - p[0]).powi(2) + (y - p[1]).powi(2);
                        v += (-d2 / (2.0 * 0.25 * 0.25)).exp();
                        img[py * size + px] = v as f32;
                    }
                }
                img
            }
            View::FirstPerson { width, height } => self.raycast(pose, *width, *height),
        }
    }

    /// `[3, height, width]` raycast, channel-major.
    fn raycast(&self, pose: Pose, width: usize, height: usize) -> Vec<f32> {
        let fov = std::f64::consts::FRAC_PI_2;
        let mut img = vec![0f32; 3 * width * height];
        for col in 0..width {
            let a = pose.heading + fov * ((col as f64 + 0.5) / width as f64 - 0.5);
            let (dx, dy) = (a.cos(), a.sin());
            // DDA through the grid.
            let (mut cx, mut cy) = (pose.p[0].floor() as i64, pose.p[1].floor() as i64);
            let (sx, sy) = (if dx > 0.0 { 1 } else { -1 }, if dy > 0.0 { 1 } else { -1 });
            let ddx = if dx == 0.0 {
                f64::INFINITY
            } else {
                (1.0 / dx).abs()
            };
            let ddy = if dy == 0.0 {
                f64::INFINITY
            } else {
                (1.0 / dy).abs()
            };
            let mut tx = if dx > 0.0 {
                (cx as f64 + 1.0 - pose.p[0]) * ddx
            } else {
                (pose.p[0] - cx as f64) * ddx
            };
            let mut ty = if dy > 0.0 {
                (cy as f64 + 1.0 - pose.p[1]) * ddy
            } else {
                (pose.p[1] - cy as f64) * ddy
            };
            let (mut dist, mut side) = (20.0, 0);
            for _ in 0..64 {
                if tx < ty {
                    dist = tx;
                    tx += ddx;
                    cx += sx;
                    side = 0;
                } else {
                    dist = ty;
                    ty += ddy;
                    cy += sy;
                    side = 1;
                }
                if self.maze.is_wall(cy, cx) {
                    break;
                }
            }
            // Perpendicular distance avoids fish-eye.
            let perp = (dist * (a - pose.heading).cos()).max(1e-3);
            let wall_h = (height as f64 / perp).min(height as f64 * 4.0);
            let top = (height as f64 - wall_h) / 2.0;
            let colour = wall_colour(cy, cx);
            let shade = (if side == 1 { 0.75 } else { 1.0 }) / (1.0 + 0.25 * perp);
            for row in 0..height {
                let y = row as f64 + 0.5;
                let px = if y >= top && y < top + wall_h {
                    [colour[0] * shade, colour[1] * shade, colour[2] * shade]
                } else if y < top {
                    [0.55, 0.55, 0.6] // ceiling
                } else {
                    [0.3, 0.28, 0.25] // floor
                };
                for ch in 0..3 {
                    img[(ch * height + row) * width + col] = px[ch] as f32;
                }
            }
        }
        img
    }

    /// Exploration with random actions. Point: uniform actions held for
    /// `hold` frames (10 covers the Medium maze in 3k frames; 3 stays in a
    /// few cells, since a short random walk rarely lines up with a doorway). Unicycle: smooth random driving — mostly forward, a
    /// slowly varying turn rate, and a random turn when blocked.
    pub fn explore(
        &self,
        start: Pose,
        len: usize,
        hold: usize,
        rng: &mut Rng,
    ) -> (Vec<Pose>, Vec<[f64; 2]>) {
        let mut pose = start;
        let (mut poses, mut acts) = (vec![pose], Vec::new());
        let mut a = [0.0, 0.0];
        let mut turn = 0.0;
        for t in 1..len {
            a = match self.agent {
                Agent::Point => {
                    if (t - 1).is_multiple_of(hold.max(1)) {
                        [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]
                    } else {
                        a
                    }
                }
                Agent::Unicycle => {
                    turn = (0.8 * turn + 0.5 * rng.normal()).clamp(-1.0, 1.0);
                    [(0.7 + 0.3 * rng.normal()).clamp(-1.0, 1.0), turn]
                }
            };
            let next = self.advance(pose, a);
            if self.agent == Agent::Unicycle && next.p == pose.p {
                // Blocked: turn in place this frame instead.
                a = [0.0, if rng.uniform() < 0.5 { -1.0 } else { 1.0 }];
                pose = self.advance(pose, a);
            } else {
                pose = next;
            }
            poses.push(pose);
            acts.push(a);
        }
        (poses, acts)
    }

    /// A random start pose.
    pub fn random_pose(&self, rng: &mut Rng) -> Pose {
        Pose {
            p: self.maze.random_point(rng),
            heading: rng.range(-std::f64::consts::PI, std::f64::consts::PI),
        }
    }

    /// One exploration episode of `len` frames from a random start; states
    /// are positions `[x, y]`.
    pub fn episode(&self, len: usize, hold: usize, rng: &mut Rng) -> Episode {
        let start = self.random_pose(rng);
        let (poses, acts) = self.explore(start, len, hold, rng);
        self.to_episode(&poses, &acts, rng)
    }

    /// Observe a pose sequence (and its actions) as an [`Episode`].
    pub fn to_episode(&self, poses: &[Pose], acts: &[[f64; 2]], rng: &mut Rng) -> Episode {
        let mut obs = Vec::with_capacity(poses.len() * self.obs_dim());
        let mut states = Vec::with_capacity(2 * poses.len());
        for p in poses {
            obs.extend(self.observe(*p, rng));
            states.extend([p.p[0] as f32, p.p[1] as f32]);
        }
        Episode {
            traj: Trajectory {
                obs,
                act: acts
                    .iter()
                    .flat_map(|a| [a[0] as f32, a[1] as f32])
                    .collect(),
                obs_dim: self.obs_dim(),
                act_dim: 2,
            },
            states,
            state_dim: 2,
            contact: Vec::new(),
        }
    }

    /// Poses along the shortest path from `a` to `b` at `step` per frame,
    /// heading along the direction of travel — the smooth scripted routes of
    /// the jaggedness measure.
    pub fn route(&self, geo: &Geodesic, a: [f64; 2], b: [f64; 2]) -> Vec<Pose> {
        let path = geo.path(a, b);
        let mut out = Vec::new();
        let mut carry = 0.0;
        for w in path.windows(2) {
            let (p, q) = (w[0], w[1]);
            let len = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
            let heading = (q[1] - p[1]).atan2(q[0] - p[0]);
            let mut s = carry;
            while s < len {
                let f = s / len;
                out.push(Pose {
                    p: [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])],
                    heading,
                });
                s += self.step;
            }
            carry = s - len;
        }
        if out.is_empty()
            && let Some(p) = path.first()
        {
            out.push(Pose {
                p: *p,
                heading: 0.0,
            });
        }
        out
    }
}
