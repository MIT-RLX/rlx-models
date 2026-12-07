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

//! MultiFly flights (Fraunhofer, RGB + OxTS INS) and the Bavarian DOP20 /
//! DOM20 map tiles (`datasets/multifly.py`, `data/download_multifly_history.py`).
//!
//! Frames: *world* is the INS local ENU frame at `ins/nav_sat_ref.json`
//! (ellipsoidal heights); *map* is ETRS89 / UTM 32N + DHHN2016 heights, the
//! frame of the 1 km tiles named `32{E_km}_{N_km}`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};

use crate::lie::{Mat3, SO3, Vec3};
use crate::npz::{self, Array};
use crate::scene::Orthophoto;
use crate::surface::GridSurface;

pub const FLIGHTS: [&str; 8] = [
    "scene_1_30m",
    "scene_1_50m",
    "scene_2_30m",
    "scene_2_50m",
    "scene_3_30m",
    "scene_3_50m",
    "scene_4_30m",
    "scene_4_50m",
];
pub const GSD: f64 = 0.2;
const A_GRS80: f64 = 6378137.0;
const F_GRS80: f64 = 1.0 / 298.257222101;
pub const MARGIN_M: f64 = 400.0;
/// The fixed transforms from the INS reference to the map frame.
pub const ALIGNMENT: &str = include_str!("../../configs/multifly_alignment.json");

// ------------------------------------------------------------------ geodesy

/// Geodetic (deg, GRS80) -> UTM 32N `(E, N)`, Krüger series (mm accuracy).
pub fn latlon_to_utm32(lat: f64, lon: f64) -> (f64, f64) {
    let (a, f) = (A_GRS80, F_GRS80);
    let (k0, lon0, fe) = (0.9996, 9f64.to_radians(), 500000.0);
    let n = f / (2.0 - f);
    let aa = a / (1.0 + n) * (1.0 + n * n / 4.0 + n.powi(4) / 64.0);
    let al = [
        n / 2.0 - 2.0 * n * n / 3.0 + 5.0 * n.powi(3) / 16.0,
        13.0 * n * n / 48.0 - 3.0 * n.powi(3) / 5.0,
        61.0 * n.powi(3) / 240.0,
    ];
    let e = (f * (2.0 - f)).sqrt();
    let (phi, lam) = (lat.to_radians(), lon.to_radians() - lon0);
    let t = (phi.sin().atanh() - e * (e * phi.sin()).atanh()).sinh();
    let xi = t.atan2(lam.cos());
    let eta = (lam.sin() / (1.0 + t * t).sqrt()).atanh();
    let mut x = xi;
    let mut y = eta;
    for (j, alj) in al.iter().enumerate() {
        let k = 2.0 * (j + 1) as f64;
        x += alj * (k * xi).sin() * (k * eta).cosh();
        y += alj * (k * xi).cos() * (k * eta).sinh();
    }
    (fe + k0 * aa * y, k0 * aa * x)
}

pub fn geodetic_to_ecef(lat: f64, lon: f64, h: f64) -> Vec3 {
    let e2 = F_GRS80 * (2.0 - F_GRS80);
    let (phi, lam) = (lat.to_radians(), lon.to_radians());
    let n = A_GRS80 / (1.0 - e2 * phi.sin().powi(2)).sqrt();
    Vec3::new(
        (n + h) * phi.cos() * lam.cos(),
        (n + h) * phi.cos() * lam.sin(),
        (n * (1.0 - e2) + h) * phi.sin(),
    )
}

pub fn ecef_to_geodetic(x: &Vec3) -> (f64, f64, f64) {
    let e2 = F_GRS80 * (2.0 - F_GRS80);
    let lon = x.y.atan2(x.x);
    let p = x.x.hypot(x.y);
    let mut phi = x.z.atan2(p * (1.0 - e2));
    let mut h = 0.0;
    for _ in 0..6 {
        let n = A_GRS80 / (1.0 - e2 * phi.sin().powi(2)).sqrt();
        h = p / phi.cos() - n;
        phi = x.z.atan2(p * (1.0 - e2 * n / (n + h)));
    }
    (phi.to_degrees(), lon.to_degrees(), h)
}

/// ENU -> ECEF rotation at `(lat, lon)`.
pub fn enu_rotation(lat: f64, lon: f64) -> Mat3 {
    let (p, l) = (lat.to_radians(), lon.to_radians());
    Mat3::new(
        -l.sin(),
        -p.sin() * l.cos(),
        p.cos() * l.cos(),
        l.cos(),
        -p.sin() * l.sin(),
        p.cos() * l.sin(),
        0.0,
        p.cos(),
        p.sin(),
    )
}

/// INS reference `(latitude, longitude, altitude)`.
#[derive(Debug, Clone, Copy)]
pub struct Reference {
    pub lat: f64,
    pub lon: f64,
    pub alt: f64,
}

/// World (local ENU) -> `(E, N, ellipsoidal h)`.
pub fn world_to_utm(r: &Reference, p: &Vec3) -> Vec3 {
    let x = geodetic_to_ecef(r.lat, r.lon, r.alt) + enu_rotation(r.lat, r.lon) * p;
    let (lat, lon, h) = ecef_to_geodetic(&x);
    let (e, n) = latlon_to_utm32(lat, lon);
    Vec3::new(e, n, h)
}

/// Least-squares similarity `q = s R p + t` from world to UTM over `points`
/// (`world_to_utm_similarity`): `(s, R, t, max residual)`.
pub fn world_to_utm_similarity(r: &Reference, points: &[Vec3]) -> (f64, Mat3, Vec3, f64) {
    let q: Vec<Vec3> = points.iter().map(|p| world_to_utm(r, p)).collect();
    umeyama(points, &q)
}

/// Similarity `q ≈ s R p + t` (Umeyama) and the largest residual.
pub fn umeyama(p: &[Vec3], q: &[Vec3]) -> (f64, Mat3, Vec3, f64) {
    let n = p.len() as f64;
    let mp = p.iter().fold(Vec3::zeros(), |a, b| a + b) / n;
    let mq = q.iter().fold(Vec3::zeros(), |a, b| a + b) / n;
    let mut cov = Mat3::zeros();
    let mut var = 0.0;
    for (a, b) in p.iter().zip(q) {
        cov += (a - mp) * (b - mq).transpose();
        var += (a - mp).norm_squared();
    }
    let svd = cov.svd(true, true);
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let d = Mat3::from_diagonal(&Vec3::new(1.0, 1.0, (u * vt).determinant().signum()));
    let r = (u * d * vt).transpose();
    let s = (Mat3::from_diagonal(&svd.singular_values) * d).trace() / var;
    let t = mq - s * r * mp;
    let res = p
        .iter()
        .zip(q)
        .map(|(a, b)| (b - (s * r * a + t)).norm())
        .fold(0.0, f64::max);
    (s, r, t, res)
}

// ------------------------------------------------------------------ flight

fn read_csv(path: &Path) -> Result<HashMap<String, Vec<f64>>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines();
    let head: Vec<String> = lines
        .next()
        .context("empty CSV")?
        .split(',')
        .map(|s| s.trim().into())
        .collect();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); head.len()];
    let mut numeric = vec![true; head.len()];
    for l in lines.filter(|l| !l.trim().is_empty()) {
        for (i, v) in l.split(',').enumerate().take(head.len()) {
            let v = v.trim();
            match v.parse::<f64>() {
                Ok(x) => cols[i].push(x),
                Err(_) if v.is_empty() => cols[i].push(f64::NAN),
                Err(_) => numeric[i] = false,
            }
        }
    }
    Ok(head
        .into_iter()
        .zip(cols)
        .zip(numeric)
        .filter(|(_, n)| *n)
        .map(|((h, c), _)| (h, c))
        .collect())
}

/// One MultiFly flight: calibration, INS and image timestamps (`Flight`).
pub struct Flight {
    pub name: String,
    pub dir: PathBuf,
    pub k: Mat3,
    pub dist: Vec<f64>,
    pub wh: (usize, usize),
    /// IMU <- camera.
    pub t_ic_r: Mat3,
    pub t_ic_t: Vec3,
    pub reference: Reference,
    pub ins: HashMap<String, Vec<f64>>,
    pub ins_t: Vec<i64>,
    pub img_t: Vec<i64>,
    pub p: Vec<Vec3>,
    pt: Vec<i64>,
    pp: Vec<Vec3>,
    pq: Vec<SO3>,
    pub valid: Vec<bool>,
}

impl Flight {
    pub fn open(name: &str, root: &Path) -> Result<Self> {
        let cal: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("calibration.json"))?)?;
        let c = &cal["camera"];
        let f = |v: &Value| -> Vec<f64> {
            v.as_array()
                .into_iter()
                .flatten()
                .flat_map(|x| match x {
                    Value::Array(a) => a.iter().filter_map(Value::as_f64).collect(),
                    _ => x.as_f64().into_iter().collect::<Vec<_>>(),
                })
                .collect()
        };
        let k = f(&c["K"]);
        ensure!(k.len() == 9, "calibration K must be 3x3");
        let t = f(&cal["T_imu_cam"]["matrix"]);
        ensure!(t.len() == 16, "T_imu_cam must be 4x4");
        let dir = root.join(name);
        let r: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("ins/nav_sat_ref.json"))?)?;
        let ins = read_csv(&dir.join("ins/ins.csv"))?;
        let col = |k: &str| {
            ins.get(k)
                .cloned()
                .with_context(|| format!("ins.csv without {k}"))
        };
        let ins_t: Vec<i64> = col("timestamp_ns")?.iter().map(|v| *v as i64).collect();
        let img_t: Vec<i64> = std::fs::read_to_string(dir.join("cam_4/timestamp/timestamp.csv"))?
            .split_whitespace()
            .map(|v| v.parse::<i64>().map_err(|e| anyhow!("{e}")))
            .collect::<Result<_>>()?;
        let (px, py, pz) = (col("pos_x")?, col("pos_y")?, col("pos_z")?);
        let (qx, qy, qz, qw) = (col("qx")?, col("qy")?, col("qz")?, col("qw")?);
        let p: Vec<Vec3> = (0..ins_t.len())
            .map(|i| Vec3::new(px[i], py[i], pz[i]))
            .collect();
        let (mut pt, mut pp, mut pq) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..ins_t.len() {
            let q = [qx[i], qy[i], qz[i], qw[i]];
            if p[i].iter().all(|v| v.is_finite()) && q.iter().all(|v| v.is_finite()) {
                pt.push(ins_t[i]);
                pp.push(p[i]);
                pq.push(SO3(nalgebra::UnitQuaternion::from_quaternion(
                    nalgebra::Quaternion::new(q[3], q[0], q[1], q[2]),
                )));
            }
        }
        let valid = col("pos_std_x")?.iter().map(|v| v.is_finite()).collect();
        Ok(Self {
            name: name.into(),
            k: Mat3::from_row_slice(&k),
            dist: f(&c["distortion"]),
            wh: (
                c["image_width"].as_u64().context("image_width")? as usize,
                c["image_height"].as_u64().context("image_height")? as usize,
            ),
            t_ic_r: Mat3::new(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]),
            t_ic_t: Vec3::new(t[3], t[7], t[11]),
            reference: Reference {
                lat: r["latitude"].as_f64().context("latitude")?,
                lon: r["longitude"].as_f64().context("longitude")?,
                alt: r["altitude"].as_f64().context("altitude")?,
            },
            dir,
            ins,
            ins_t,
            img_t,
            p,
            pt,
            pp,
            pq,
            valid,
        })
    }

    /// `(R_wb, p_wb)` at `t` ns: linear position, slerped attitude (clamped).
    pub fn imu_pose(&self, t_ns: i64) -> (Mat3, Vec3) {
        let t = t_ns.clamp(self.pt[0], *self.pt.last().unwrap());
        let i = self
            .pt
            .partition_point(|x| *x <= t)
            .clamp(1, self.pt.len() - 1);
        let (a, b) = (self.pt[i - 1], self.pt[i]);
        let w = if b > a {
            (t - a) as f64 / (b - a) as f64
        } else {
            0.0
        };
        let p = self.pp[i - 1] + w * (self.pp[i] - self.pp[i - 1]);
        let r0 = self.pq[i - 1].matrix();
        let d = SO3::from_matrix(&(r0.transpose() * self.pq[i].matrix())).log();
        (r0 * SO3::exp(&(d * w)).matrix(), p)
    }

    /// Camera -> world `(R_wc, C_w)` at `t` ns.
    pub fn camera_pose(&self, t_ns: i64) -> (Mat3, Vec3) {
        let (r, p) = self.imu_pose(t_ns);
        (r * self.t_ic_r, p + r * self.t_ic_t)
    }

    pub fn ins_valid_at(&self, t_ns: i64) -> bool {
        let i = self
            .ins_t
            .partition_point(|x| *x < t_ns)
            .min(self.valid.len() - 1);
        self.valid[i]
    }
}

// ------------------------------------------------------------------ map tiles

/// DOP + DSM mosaic of the 1 km tiles over an `(E, N)` box (`MapTiles`).
pub struct MapTiles {
    pub left: f64,
    pub top: f64,
    pub w: usize,
    pub h: usize,
    pub dop: Vec<u8>,
    pub dsm: Vec<f32>,
    pub tiles: Vec<String>,
}

impl MapTiles {
    pub fn load(e0: f64, n0: f64, e1: f64, n1: f64, root: &Path) -> Result<Self> {
        let left = (e0 / 1000.0).floor() * 1000.0;
        let bottom = (n0 / 1000.0).floor() * 1000.0;
        let right = (e1 / 1000.0).ceil() * 1000.0;
        let top = (n1 / 1000.0).ceil() * 1000.0;
        let w = ((right - left) / GSD).round() as usize;
        let h = ((top - bottom) / GSD).round() as usize;
        let mut dop = vec![0u8; w * h * 3];
        let mut dsm = vec![f32::NAN; w * h];
        let mut tiles = Vec::new();
        for te in (left as i64 / 1000)..(right as i64 / 1000) {
            for tn in (bottom as i64 / 1000)..(top as i64 / 1000) {
                let c0 = ((te as f64 * 1000.0 - left) / GSD).round() as usize;
                let r0 = ((top - (tn + 1) as f64 * 1000.0) / GSD).round() as usize;
                let name = format!("32{te}_{tn}");
                let (pd, ps) = (
                    root.join("dop").join(format!("{name}.tif")),
                    root.join("dsm").join(format!("{name}_20_DOM.tif")),
                );
                if !(pd.exists() && ps.exists()) {
                    eprintln!("MapTiles: {name} missing, left empty");
                    continue;
                }
                let o = Orthophoto::from_geotiff(&pd)?;
                ensure!(
                    (o.left, o.top) == (te as f64 * 1000.0, (tn + 1) as f64 * 1000.0),
                    "unexpected tile origin in {}",
                    pd.display()
                );
                for y in 0..o.rgb.h.min(h - r0) {
                    for x in 0..o.rgb.w.min(w - c0) {
                        let d = ((r0 + y) * w + c0 + x) * 3;
                        dop[d..d + 3].copy_from_slice(
                            &o.rgb.data[(y * o.rgb.w + x) * 3..(y * o.rgb.w + x) * 3 + 3],
                        );
                    }
                }
                let g = GridSurface::load(&ps)?;
                ensure!(
                    (g.left, g.top) == (te as f64 * 1000.0, (tn + 1) as f64 * 1000.0),
                    "unexpected tile origin in {}",
                    ps.display()
                );
                for y in 0..g.h.min(h - r0) {
                    for x in 0..g.w.min(w - c0) {
                        let v = g.height[y * g.w + x];
                        dsm[(r0 + y) * w + c0 + x] = if v <= -9998.0 { f32::NAN } else { v };
                    }
                }
                tiles.push(name);
            }
        }
        Ok(Self {
            left,
            top,
            w,
            h,
            dop,
            dsm,
            tiles,
        })
    }

    pub fn to_px(&self, e: f64, n: f64) -> (f64, f64) {
        ((e - self.left) / GSD - 0.5, (self.top - n) / GSD - 0.5)
    }
}

/// The flight in its local map frame (`scene_map`).
pub struct SceneMap {
    pub flight: Flight,
    pub origin: (f64, f64),
    pub dop: crate::flexglue::Rgb,
    pub dsm: Vec<f32>,
    pub bounds: [f64; 4],
    pub rs: Vec<Mat3>,
    pub cs: Vec<Vec3>,
    pub tiles: Vec<String>,
}

pub fn scene_map(scene: &str, root: &Path, calibration: &Value) -> Result<SceneMap> {
    let fl = Flight::open(scene, root)?;
    let t: Vec<f64> = calibration["flights"][scene]["T_map_world"]
        .as_array()
        .with_context(|| format!("no T_map_world for {scene}"))?
        .iter()
        .flat_map(|r| r.as_array().into_iter().flatten().filter_map(Value::as_f64))
        .collect();
    ensure!(t.len() == 16, "T_map_world must be 4x4");
    let a = Mat3::new(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
    let tr = Vec3::new(t[3], t[7], t[11]);
    let s = a.column(0).norm();
    let r_mw = a / s;
    let (e0, n0) = latlon_to_utm32(fl.reference.lat, fl.reference.lon);
    let (e0, n0) = (e0.round(), n0.round());
    let (mut rs, mut cs) = (Vec::new(), Vec::new());
    for &ti in &fl.img_t {
        let (r, c) = fl.camera_pose(ti);
        cs.push(a * c + tr - Vec3::new(e0, n0, 0.0));
        rs.push(r_mw * r);
    }
    let pv: Vec<Vec3> =
        fl.p.iter()
            .zip(&fl.valid)
            .filter(|(_, v)| **v)
            .map(|(p, _)| a * p + tr)
            .collect();
    ensure!(!pv.is_empty(), "no valid INS positions");
    let lo = [
        pv.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) - MARGIN_M,
        pv.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) - MARGIN_M,
    ];
    let hi = [
        pv.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) + MARGIN_M,
        pv.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) + MARGIN_M,
    ];
    let tiles = MapTiles::load(lo[0], lo[1], hi[0], hi[1], root)?;
    let (c0, r1) = tiles.to_px(lo[0], lo[1]);
    let (c1, r0) = tiles.to_px(hi[0], hi[1]);
    let (c0, r1) = (c0.floor().max(0.0) as usize, r1.floor() as usize);
    let (c1, r0) = (c1.ceil() as usize, r0.ceil().max(0.0) as usize);
    let (c1, r1) = (c1.min(tiles.w - 1), r1.min(tiles.h - 1));
    let (w, h) = (c1 - c0 + 1, r1 - r0 + 1);
    let mut dop = vec![0u8; w * h * 3];
    let mut dsm = vec![0f32; w * h];
    for y in 0..h {
        let src = ((r0 + y) * tiles.w + c0) * 3;
        dop[y * w * 3..(y + 1) * w * 3].copy_from_slice(&tiles.dop[src..src + w * 3]);
        let s2 = (r0 + y) * tiles.w + c0;
        dsm[y * w..(y + 1) * w].copy_from_slice(&tiles.dsm[s2..s2 + w]);
    }
    let left = tiles.left + c0 as f64 * GSD - e0;
    let top = tiles.top - r0 as f64 * GSD - n0;
    Ok(SceneMap {
        bounds: [left, top - h as f64 * GSD, left + w as f64 * GSD, top],
        origin: (e0, n0),
        dop: crate::flexglue::Rgb { w, h, data: dop },
        dsm,
        rs,
        cs,
        tiles: tiles.tiles,
        flight: fl,
    })
}

/// Writes a prepared scene with local XY and the INS reference in the same
/// frame (`prepare`).
pub fn prepare(
    scene: &str,
    root: &Path,
    output: &Path,
    calibration: &Value,
    preserve_inputs: bool,
) -> Result<SceneMap> {
    let m = scene_map(scene, root, calibration)?;
    let fl = &m.flight;
    std::fs::create_dir_all(output)?;
    super::link(&output.join("images"), &fl.dir.join("cam_4/image_raw"))?;
    let (w, h) = fl.wh;
    let k = fl.k;
    let kj = json!([
        [k[(0, 0)], k[(0, 1)], k[(0, 2)]],
        [k[(1, 0)], k[(1, 1)], k[(1, 2)]],
        [k[(2, 0)], k[(2, 1)], k[(2, 2)]]
    ]);
    let intrinsics = json!({"width": w, "height": h, "fx": k[(0, 0)], "fy": k[(1, 1)], "cx": k[(0, 2)], "cy": k[(1, 2)]});
    let rectification =
        json!({"raw_K": kj, "raw_distortion": fl.dist, "rectified_K": kj, "width": w, "height": h});
    let mut meta = json!({
        "width": w,
        "height": h,
        "frame_rate": 10,
        "num_frames": fl.img_t.len(),
        "image_ext": ".png",
        "dops": {"current": {"file": "orthophoto.png", "year": 2026, "bounds": m.bounds, "gsd": GSD, "is_truedop": false}},
    });
    let meta_file = output.join("meta.json");
    if meta_file.exists() {
        let old: Value = serde_json::from_str(&std::fs::read_to_string(&meta_file)?)?;
        let mut dops = old["dops"].as_object().cloned().unwrap_or_default();
        dops.extend(meta["dops"].as_object().unwrap().clone());
        meta["dops"] = Value::Object(dops);
    }
    meta["map_origin_xy"] = json!([m.origin.0, m.origin.1]);
    for (name, data) in [
        ("intrinsics", intrinsics),
        ("rectification", rectification),
        ("meta", meta),
    ] {
        let p = output.join(format!("{name}.json"));
        if !preserve_inputs || !p.exists() {
            std::fs::write(p, serde_json::to_string_pretty(&data)? + "\n")?;
        }
    }
    image::RgbImage::from_raw(m.dop.w as u32, m.dop.h as u32, m.dop.data.clone())
        .context("orthophoto buffer")?
        .save(output.join("orthophoto.png"))?;
    let mut a = BTreeMap::new();
    a.insert(
        "height".into(),
        Array::f64(
            &[m.dop.h, m.dop.w],
            m.dsm.iter().map(|v| *v as f64).collect(),
        ),
    );
    a.insert("bounds".into(), Array::f64(&[4], m.bounds.to_vec()));
    a.insert("gsd".into(), Array::f64(&[], vec![GSD]));
    npz::write_npz(&output.join("dsm.npz"), &a)?;
    let reference = output.join("reference.npz");
    if !preserve_inputs || !reference.exists() {
        let pv: Vec<Vec3> =
            fl.p.iter()
                .zip(&fl.valid)
                .filter(|(_, v)| **v)
                .map(|(p, _)| *p)
                .collect();
        let (_, r_utm, _, _) = world_to_utm_similarity(&fl.reference, &pv);
        let (mut cs, mut rs) = (Vec::new(), Vec::new());
        for &t in &fl.img_t {
            let (r, c) = fl.camera_pose(t);
            let u = world_to_utm(&fl.reference, &c) - Vec3::new(m.origin.0, m.origin.1, 0.0);
            cs.extend([u.x, u.y, u.z]);
            let rr = r_utm * r;
            rs.extend((0..9).map(|i| rr[(i / 3, i % 3)]));
        }
        let n = fl.img_t.len();
        let mut a = BTreeMap::new();
        a.insert("C".into(), Array::f64(&[n, 3], cs));
        a.insert("R".into(), Array::f64(&[n, 3, 3], rs));
        npz::write_npz(&reference, &a)?;
    }
    Ok(m)
}

/// Links the images, or prepares the scene when its map crops are missing.
pub fn assemble_flight(scene: &Path, source: &Path) -> Result<()> {
    let name = scene
        .file_name()
        .context("scene name")?
        .to_string_lossy()
        .into_owned();
    if scene.join("orthophoto.png").is_file() && scene.join("dsm.npz").is_file() {
        super::link(
            &scene.join("images"),
            &source.join(&name).join("cam_4/image_raw"),
        )
    } else {
        let cal: Value = serde_json::from_str(ALIGNMENT)?;
        prepare(&name, source, scene, &cal, true).map(|_| ())
    }
}

/// WMS of the historical Bavarian orthophotos.
pub const HISTORY_SERVICE: &str = "https://geoservices.bayern.de/od/wms/histdop/v1/histdop";

/// Downloads the `year` orthophoto on a scene's native grid
/// (`download_multifly_history.py`) and registers it in `meta.json`.
pub fn download_history(scene: &Path, year: i64) -> Result<()> {
    let meta_path = scene.join("meta.json");
    let mut meta: Value = serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
    let current = meta["dops"]["current"].clone();
    let spacing = current["gsd"].as_f64().context("current gsd")?;
    let b: Vec<f64> = current["bounds"]
        .as_array()
        .context("bounds")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let o: Vec<f64> = meta["map_origin_xy"]
        .as_array()
        .context("map_origin_xy")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    ensure!(
        b.len() == 4 && o.len() == 2,
        "invalid scene bounds or origin"
    );
    let (left, right, top) = (b[0] + o[0], b[2] + o[0], b[3] + o[1]);
    let bottom = b[1] + o[1];
    let w = ((right - left) / spacing).round() as usize;
    let h = ((top - bottom) / spacing).round() as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for row in (0..h).step_by(2048) {
        for col in (0..w).step_by(2048) {
            let (th, tw) = (2048.min(h - row), 2048.min(w - col));
            let (x, y) = (left + col as f64 * spacing, top - row as f64 * spacing);
            let bbox = format!(
                "{:.6},{:.6},{:.6},{:.6}",
                x,
                y - th as f64 * spacing,
                x + tw as f64 * spacing,
                y
            );
            let url = format!(
                "{HISTORY_SERVICE}?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap&LAYERS=by_dop_{year}_h&STYLES=&SRS=EPSG%3A25832&BBOX={}&WIDTH={tw}&HEIGHT={th}&FORMAT=image%2Fpng&TRANSPARENT=TRUE",
                bbox.replace(',', "%2C")
            );
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(
                &mut ureq::get(&url)
                    .timeout(std::time::Duration::from_secs(60))
                    .call()?
                    .into_reader(),
                &mut bytes,
            )?;
            let img = image::load_from_memory(&bytes)?.to_rgba8();
            ensure!(
                (img.width() as usize, img.height() as usize) == (tw, th)
                    && img.pixels().all(|p| p[3] == 255),
                "historical map coverage is incomplete for {} in {year}",
                scene.display()
            );
            for (i, p) in img.pixels().enumerate() {
                let (yy, xx) = (row + i / tw, col + i % tw);
                rgb[(yy * w + xx) * 3..(yy * w + xx) * 3 + 3].copy_from_slice(&p.0[..3]);
            }
        }
    }
    let file = format!("{year}.png");
    image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .context("map buffer")?
        .save(scene.join(&file))?;
    let mut entry = current;
    entry["file"] = json!(file);
    entry["year"] = json!(year);
    meta["dops"][year.to_string()] = entry;
    std::fs::write(meta_path, serde_json::to_string_pretty(&meta)? + "\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utm_and_ecef_round_trip() {
        // value of OrthoSLAM's latlon_to_utm32
        let (e, n) = latlon_to_utm32(48.13862, 11.57355);
        assert!(
            (e - 691453.434610781).abs() < 1e-6 && (n - 5334910.759504083).abs() < 1e-6,
            "{e} {n}"
        );
        let x = geodetic_to_ecef(48.1, 11.5, 520.0);
        let (lat, lon, h) = ecef_to_geodetic(&x);
        assert!((lat - 48.1).abs() < 1e-9 && (lon - 11.5).abs() < 1e-9 && (h - 520.0).abs() < 1e-5);
        let r = Reference {
            lat: 48.1,
            lon: 11.5,
            alt: 500.0,
        };
        let p: Vec<Vec3> = (0..20)
            .map(|i| Vec3::new(i as f64 * 10.0, (i * i) as f64, 3.0 * i as f64))
            .collect();
        let (s, _, _, res) = world_to_utm_similarity(&r, &p);
        assert!((s - 1.0).abs() < 1e-3 && res < 0.01, "{s} {res}");
    }
}
