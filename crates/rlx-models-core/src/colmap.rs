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

//! COLMAP sparse models: cameras and registered images, binary
//! (`cameras.bin`, `images.bin`) or text (`cameras.txt`, `images.txt`).
//!
//! Only what multi-view training and evaluation need — intrinsics and
//! camera-from-world poses; the 2-D observations are skipped and
//! `points3D` is not read. No linear-algebra dependency: poses are plain
//! arrays.
//!
//! COLMAP's pixel convention puts the center of the top-left pixel at
//! `(0.5, 0.5)`; [`Camera::pinhole`](crate::colmap::Camera::pinhole) returns the principal point in that
//! convention and [`Camera::pinhole_integer_centers`](crate::colmap::Camera::pinhole_integer_centers) in the OpenCV one
//! (top-left pixel center at `(0, 0)`).

use anyhow::{Context, Result, anyhow, bail, ensure};
use std::collections::BTreeMap;
use std::io::{BufRead, Read};
use std::path::Path;

/// COLMAP camera models by id, with their parameter counts.
const MODELS: [(&str, usize); 12] = [
    ("SIMPLE_PINHOLE", 3),
    ("PINHOLE", 4),
    ("SIMPLE_RADIAL", 4),
    ("RADIAL", 5),
    ("OPENCV", 8),
    ("OPENCV_FISHEYE", 8),
    ("FULL_OPENCV", 12),
    ("FOV", 5),
    ("SIMPLE_RADIAL_FISHEYE", 4),
    ("RADIAL_FISHEYE", 5),
    ("THIN_PRISM_FISHEYE", 12),
    ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
];

/// A camera: model name, size, parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    /// COLMAP model name (`PINHOLE`, `OPENCV`, …).
    pub model: String,
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Model parameters in COLMAP's order.
    pub params: Vec<f64>,
}

impl Camera {
    /// Number of focal parameters before the principal point (1 or 2).
    fn focal_params(&self) -> usize {
        match self.model.as_str() {
            "SIMPLE_PINHOLE"
            | "SIMPLE_RADIAL"
            | "RADIAL"
            | "SIMPLE_RADIAL_FISHEYE"
            | "RADIAL_FISHEYE"
            | "FOV" => 1,
            _ => 2,
        }
    }

    /// `(fx, fy, cx, cy)`, principal point in COLMAP's convention.
    pub fn pinhole(&self) -> (f64, f64, f64, f64) {
        let p = &self.params;
        if self.focal_params() == 1 {
            (p[0], p[0], p[1], p[2])
        } else {
            (p[0], p[1], p[2], p[3])
        }
    }

    /// `(fx, fy, cx, cy)` with integer pixel centers (OpenCV convention).
    pub fn pinhole_integer_centers(&self) -> (f64, f64, f64, f64) {
        let (fx, fy, cx, cy) = self.pinhole();
        (fx, fy, cx - 0.5, cy - 0.5)
    }

    /// Whether the model has non-zero distortion parameters (the image is
    /// not a pinhole image; undistort it first, e.g. `colmap
    /// image_undistorter`).
    pub fn distorted(&self) -> bool {
        let skip = self.focal_params() + 2;
        self.params.iter().skip(skip).any(|&v| v != 0.0)
    }
}

/// A registered image.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    /// File name relative to the image folder.
    pub name: String,
    /// Its camera.
    pub camera_id: u32,
    /// Rotation quaternion `(w, x, y, z)` of the camera-from-world transform.
    pub qvec: [f64; 4],
    /// Translation of the camera-from-world transform.
    pub tvec: [f64; 3],
}

impl Image {
    /// Camera-from-world rotation.
    pub fn rotation(&self) -> [[f64; 3]; 3] {
        let [w, x, y, z] = self.qvec;
        let n = (w * w + x * x + y * y + z * z).sqrt();
        let (w, x, y, z) = (w / n, x / n, y / n, z / n);
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Camera-from-world `[R | t]`.
    pub fn cam_from_world(&self) -> [[f64; 4]; 3] {
        let r = self.rotation();
        let mut m = [[0.0; 4]; 3];
        for i in 0..3 {
            m[i][..3].copy_from_slice(&r[i]);
            m[i][3] = self.tvec[i];
        }
        m
    }
}

/// A sparse model's cameras and images.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Model {
    /// Cameras by id.
    pub cameras: BTreeMap<u32, Camera>,
    /// Registered images by id.
    pub images: BTreeMap<u32, Image>,
}

struct Bin<R: Read>(R);

impl<R: Read> Bin<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.0.read_exact(&mut b)?;
        Ok(b)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        let copied = std::io::copy(&mut (&mut self.0).take(n), &mut std::io::sink())?;
        ensure!(copied == n, "truncated COLMAP file");
        Ok(())
    }
}

fn open(path: &Path) -> Result<Bin<std::io::BufReader<std::fs::File>>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(Bin(std::io::BufReader::new(f)))
}

/// Non-comment, non-empty lines (`images.txt` keeps its empty
/// observation lines, so blank lines are kept there by the caller).
fn lines(path: &Path, keep_blank: bool) -> Result<Vec<String>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = Vec::new();
    for l in std::io::BufReader::new(f).lines() {
        let l = l?;
        if l.starts_with('#') || (!keep_blank && l.trim().is_empty()) {
            continue;
        }
        out.push(l);
    }
    Ok(out)
}

impl Model {
    /// Read the model in `dir` (binary when `images.bin` exists, else text).
    pub fn read(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        if dir.join("images.bin").is_file() {
            Self::read_bin(dir)
        } else if dir.join("images.txt").is_file() {
            Self::read_text(dir)
        } else {
            bail!(
                "no COLMAP model (images.bin / images.txt) in {}",
                dir.display()
            )
        }
    }

    fn read_bin(dir: &Path) -> Result<Self> {
        let mut m = Model::default();
        let mut f = open(&dir.join("cameras.bin"))?;
        for _ in 0..f.u64()? {
            let id = f.i32()? as u32;
            let model = f.i32()? as usize;
            let (name, n) = *MODELS
                .get(model)
                .ok_or_else(|| anyhow!("unknown COLMAP camera model {model}"))?;
            let (width, height) = (f.u64()? as usize, f.u64()? as usize);
            let params = (0..n).map(|_| f.f64()).collect::<Result<_>>()?;
            m.cameras.insert(
                id,
                Camera {
                    model: name.into(),
                    width,
                    height,
                    params,
                },
            );
        }
        let mut f = open(&dir.join("images.bin"))?;
        for _ in 0..f.u64()? {
            let id = f.u32()?;
            let qvec = [f.f64()?, f.f64()?, f.f64()?, f.f64()?];
            let tvec = [f.f64()?, f.f64()?, f.f64()?];
            let camera_id = f.u32()?;
            let mut name = Vec::new();
            loop {
                let [c] = f.bytes::<1>()?;
                if c == 0 {
                    break;
                }
                name.push(c);
            }
            // points2D: (x f64, y f64, point3D_id i64) each.
            let n = f.u64()?;
            f.skip(n * 24)?;
            m.images.insert(
                id,
                Image {
                    name: String::from_utf8(name)?,
                    camera_id,
                    qvec,
                    tvec,
                },
            );
        }
        Ok(m)
    }

    fn read_text(dir: &Path) -> Result<Self> {
        let mut m = Model::default();
        for l in lines(&dir.join("cameras.txt"), false)? {
            let p: Vec<&str> = l.split_whitespace().collect();
            ensure!(p.len() >= 4, "malformed cameras.txt line: {l}");
            m.cameras.insert(
                p[0].parse()?,
                Camera {
                    model: p[1].into(),
                    width: p[2].parse()?,
                    height: p[3].parse()?,
                    params: p[4..].iter().map(|s| s.parse()).collect::<Result<_, _>>()?,
                },
            );
        }
        let ls = lines(&dir.join("images.txt"), true)?;
        // Image lines alternate with observation lines (possibly empty).
        let mut i = 0;
        while i < ls.len() {
            let l = ls[i].trim();
            if l.is_empty() {
                i += 1;
                continue;
            }
            let p: Vec<&str> = l.split_whitespace().collect();
            ensure!(p.len() >= 10, "malformed images.txt line: {l}");
            let v: Vec<f64> = p[1..8]
                .iter()
                .map(|s| s.parse())
                .collect::<Result<_, _>>()?;
            m.images.insert(
                p[0].parse()?,
                Image {
                    name: p[9..].join(" "),
                    camera_id: p[8].parse()?,
                    qvec: [v[0], v[1], v[2], v[3]],
                    tvec: [v[4], v[5], v[6]],
                },
            );
            i += 2;
        }
        Ok(m)
    }

    /// Write the text format (`cameras.txt`, `images.txt` with empty
    /// observation lines, empty `points3D.txt`).
    pub fn write_text(&self, dir: impl AsRef<Path>) -> Result<()> {
        use std::fmt::Write as _;
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let mut c = String::from("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n");
        for (id, cam) in &self.cameras {
            let params: Vec<String> = cam.params.iter().map(|v| format!("{v:.17}")).collect();
            writeln!(
                c,
                "{id} {} {} {} {}",
                cam.model,
                cam.width,
                cam.height,
                params.join(" ")
            )?;
        }
        std::fs::write(dir.join("cameras.txt"), c)?;
        let mut s = String::from("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[]\n");
        for (id, im) in &self.images {
            let [w, x, y, z] = im.qvec;
            let [tx, ty, tz] = im.tvec;
            writeln!(
                s,
                "{id} {w:.17} {x:.17} {y:.17} {z:.17} {tx:.17} {ty:.17} {tz:.17} {} {}\n",
                im.camera_id, im.name
            )?;
        }
        std::fs::write(dir.join("images.txt"), s)?;
        std::fs::write(dir.join("points3D.txt"), "")?;
        Ok(())
    }
}

/// Quaternion `(w, x, y, z)` of a rotation matrix (Shepperd's method).
pub fn rotation_to_qvec(r: &[[f64; 3]; 3]) -> [f64; 4] {
    let t = r[0][0] + r[1][1] + r[2][2];
    let q = if t > 0.0 {
        let s = (t + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    if q[0] < 0.0 {
        [-q[0], -q[1], -q[2], -q[3]]
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_round_trip_and_rotation() {
        let r = {
            let (a, b) = (0.3f64, -0.7f64);
            let (ca, sa, cb, sb) = (a.cos(), a.sin(), b.cos(), b.sin());
            // Rz(a) · Rx(b)
            [
                [ca, -sa * cb, sa * sb],
                [sa, ca * cb, -ca * sb],
                [0.0, sb, cb],
            ]
        };
        let q = rotation_to_qvec(&r);
        let mut m = Model::default();
        m.cameras.insert(
            1,
            Camera {
                model: "PINHOLE".into(),
                width: 640,
                height: 480,
                params: vec![500.0, 510.0, 320.5, 240.5],
            },
        );
        m.images.insert(
            7,
            Image {
                name: "a b.jpg".into(),
                camera_id: 1,
                qvec: q,
                tvec: [0.1, -0.2, 3.0],
            },
        );
        let dir = std::env::temp_dir().join(format!("rlx-colmap-{}", std::process::id()));
        m.write_text(&dir).unwrap();
        let back = Model::read(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(back.images[&7].name, "a b.jpg");
        let rr = back.images[&7].rotation();
        for i in 0..3 {
            for j in 0..3 {
                assert!((rr[i][j] - r[i][j]).abs() < 1e-12);
            }
        }
        let (_, _, cx, cy) = back.cameras[&1].pinhole_integer_centers();
        assert_eq!((cx, cy), (320.0, 240.0));
        assert!(!back.cameras[&1].distorted());
    }
}
