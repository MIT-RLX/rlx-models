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

//! Calibrated COLMAP reconstruction shared by the geometric baselines
//! (`baselines/colmap/sfm.py`, `orthoslam/reconstruction.py`). COLMAP runs
//! as the `colmap` program; its models are read and written here in the
//! binary or text format.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow, bail, ensure};
use nalgebra::{Quaternion, UnitQuaternion};

use super::dop::LocalModel;
use super::{Cloud, SceneData, resize_lanczos, save_rgb};
use crate::evaluation::Trajectory;
use crate::lie::{Mat3, Vec2, Vec3};

#[derive(Debug, Clone)]
pub struct Camera {
    pub model: String,
    pub width: usize,
    pub height: usize,
    pub params: Vec<f64>,
}

impl Camera {
    /// `calibration_matrix` of the pinhole part of a COLMAP camera model.
    pub fn k(&self) -> Mat3 {
        let p = &self.params;
        let (fx, fy, cx, cy) = match self.model.as_str() {
            "SIMPLE_PINHOLE"
            | "SIMPLE_RADIAL"
            | "RADIAL"
            | "SIMPLE_RADIAL_FISHEYE"
            | "RADIAL_FISHEYE"
            | "FOV" => (p[0], p[0], p[1], p[2]),
            _ => (p[0], p[1], p[2], p[3]),
        };
        Mat3::new(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0)
    }
}

/// A registered image: `cam_from_world = (r, t)` and its keypoints with the
/// observed point (`None` without one).
#[derive(Debug, Clone)]
pub struct Image {
    pub name: String,
    pub camera_id: u32,
    pub r: Mat3,
    pub t: Vec3,
    pub points2d: Vec<(Vec2, Option<u64>)>,
}

impl Image {
    pub fn center(&self) -> Vec3 {
        -self.r.transpose() * self.t
    }
}

#[derive(Debug, Clone)]
pub struct Point {
    pub xyz: Vec3,
    pub rgb: [u8; 3],
    pub error: f64,
    pub track: Vec<(u32, u32)>,
}

/// A COLMAP sparse model.
#[derive(Debug, Clone, Default)]
pub struct Model {
    pub cameras: BTreeMap<u32, Camera>,
    pub images: BTreeMap<u32, Image>,
    pub points: BTreeMap<u64, Point>,
}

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

fn quat_matrix(w: f64, x: f64, y: f64, z: f64) -> Mat3 {
    UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z))
        .to_rotation_matrix()
        .into_inner()
}

fn matrix_quat(r: &Mat3) -> [f64; 4] {
    let q = UnitQuaternion::from_matrix(r);
    let q = if q.w < 0.0 {
        -q.into_inner()
    } else {
        q.into_inner()
    };
    [q.w, q.i, q.j, q.k]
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
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.bytes()?))
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
}

fn open_bin(path: &Path) -> Result<Bin<std::io::BufReader<std::fs::File>>> {
    Ok(Bin(std::io::BufReader::new(
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
    )))
}

fn text_lines(path: &Path) -> Result<Vec<String>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(std::io::BufReader::new(f)
        .lines()
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .collect())
}

fn nums<T: std::str::FromStr>(s: &str) -> Result<Vec<T>> {
    s.split_whitespace()
        .map(|v| {
            v.parse::<T>()
                .map_err(|_| anyhow!("malformed COLMAP value {v}"))
        })
        .collect()
}

impl Model {
    /// Reads a binary (`*.bin`) or text (`*.txt`) model directory.
    pub fn read(dir: &Path) -> Result<Self> {
        if dir.join("images.bin").is_file() {
            Self::read_bin(dir)
        } else if dir.join("images.txt").is_file() {
            Self::read_text(dir)
        } else {
            bail!("no COLMAP model in {}", dir.display())
        }
    }

    fn read_bin(dir: &Path) -> Result<Self> {
        let mut m = Model::default();
        let mut f = open_bin(&dir.join("cameras.bin"))?;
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
        let mut f = open_bin(&dir.join("images.bin"))?;
        for _ in 0..f.u64()? {
            let id = f.u32()?;
            let q: Vec<f64> = (0..4).map(|_| f.f64()).collect::<Result<_>>()?;
            let t = Vec3::new(f.f64()?, f.f64()?, f.f64()?);
            let camera_id = f.u32()?;
            let mut name = Vec::new();
            loop {
                let c = f.u8()?;
                if c == 0 {
                    break;
                }
                name.push(c);
            }
            let n = f.u64()?;
            let mut points2d = Vec::with_capacity(n as usize);
            for _ in 0..n {
                let xy = Vec2::new(f.f64()?, f.f64()?);
                let pid = f.i64()?;
                points2d.push((xy, (pid >= 0).then_some(pid as u64)));
            }
            m.images.insert(
                id,
                Image {
                    name: String::from_utf8(name)?,
                    camera_id,
                    r: quat_matrix(q[0], q[1], q[2], q[3]),
                    t,
                    points2d,
                },
            );
        }
        let mut f = open_bin(&dir.join("points3D.bin"))?;
        for _ in 0..f.u64()? {
            let id = f.u64()?;
            let xyz = Vec3::new(f.f64()?, f.f64()?, f.f64()?);
            let rgb = [f.u8()?, f.u8()?, f.u8()?];
            let error = f.f64()?;
            let n = f.u64()?;
            let track = (0..n)
                .map(|_| Ok((f.i32()? as u32, f.i32()? as u32)))
                .collect::<Result<_>>()?;
            m.points.insert(
                id,
                Point {
                    xyz,
                    rgb,
                    error,
                    track,
                },
            );
        }
        Ok(m)
    }

    fn read_text(dir: &Path) -> Result<Self> {
        let mut m = Model::default();
        for l in text_lines(&dir.join("cameras.txt"))? {
            let p: Vec<&str> = l.split_whitespace().collect();
            ensure!(p.len() >= 4, "malformed cameras.txt line");
            m.cameras.insert(
                p[0].parse()?,
                Camera {
                    model: p[1].into(),
                    width: p[2].parse()?,
                    height: p[3].parse()?,
                    params: nums(&p[4..].join(" "))?,
                },
            );
        }
        let lines = text_lines(&dir.join("images.txt"))?;
        for pair in lines.chunks(2) {
            let p: Vec<&str> = pair[0].split_whitespace().collect();
            ensure!(p.len() >= 10, "malformed images.txt line");
            let v: Vec<f64> = nums(&p[1..8].join(" "))?;
            let obs: Vec<&str> = pair
                .get(1)
                .map(|s| s.split_whitespace().collect())
                .unwrap_or_default();
            let points2d = obs
                .chunks(3)
                .filter(|c| c.len() == 3)
                .map(|c| -> Result<(Vec2, Option<u64>)> {
                    let pid: i64 = c[2].parse()?;
                    Ok((
                        Vec2::new(c[0].parse()?, c[1].parse()?),
                        (pid >= 0).then_some(pid as u64),
                    ))
                })
                .collect::<Result<_>>()?;
            m.images.insert(
                p[0].parse()?,
                Image {
                    name: p[9..].join(" "),
                    camera_id: p[8].parse()?,
                    r: quat_matrix(v[0], v[1], v[2], v[3]),
                    t: Vec3::new(v[4], v[5], v[6]),
                    points2d,
                },
            );
        }
        if dir.join("points3D.txt").is_file() {
            for l in text_lines(&dir.join("points3D.txt"))? {
                let p: Vec<&str> = l.split_whitespace().collect();
                ensure!(p.len() >= 8, "malformed points3D.txt line");
                let track = p[8..]
                    .chunks(2)
                    .filter(|c| c.len() == 2)
                    .map(|c| Ok((c[0].parse()?, c[1].parse()?)))
                    .collect::<Result<_>>()?;
                m.points.insert(
                    p[0].parse()?,
                    Point {
                        xyz: Vec3::new(p[1].parse()?, p[2].parse()?, p[3].parse()?),
                        rgb: [p[4].parse()?, p[5].parse()?, p[6].parse()?],
                        error: p[7].parse()?,
                        track,
                    },
                );
            }
        }
        Ok(m)
    }

    /// Writes the text format (`cameras.txt`, `images.txt`, `points3D.txt`).
    pub fn write_text(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut c = String::new();
        for (id, cam) in &self.cameras {
            let p: Vec<String> = cam.params.iter().map(|v| format!("{v:.17}")).collect();
            c += &format!(
                "{id} {} {} {} {}\n",
                cam.model,
                cam.width,
                cam.height,
                p.join(" ")
            );
        }
        std::fs::write(dir.join("cameras.txt"), c)?;
        let mut s = String::new();
        for (id, im) in &self.images {
            let q = matrix_quat(&im.r);
            s += &format!(
                "{id} {:.17} {:.17} {:.17} {:.17} {:.17} {:.17} {:.17} {} {}\n",
                q[0], q[1], q[2], q[3], im.t.x, im.t.y, im.t.z, im.camera_id, im.name
            );
            let obs: Vec<String> = im
                .points2d
                .iter()
                .map(|(xy, p)| format!("{} {} {}", xy.x, xy.y, p.map_or(-1, |v| v as i64)))
                .collect();
            s += &obs.join(" ");
            s.push('\n');
        }
        std::fs::write(dir.join("images.txt"), s)?;
        let mut p = String::new();
        for (id, pt) in &self.points {
            let tr: Vec<String> = pt.track.iter().map(|(i, k)| format!("{i} {k}")).collect();
            p += &format!(
                "{id} {} {} {} {} {} {} {} {}\n",
                pt.xyz.x,
                pt.xyz.y,
                pt.xyz.z,
                pt.rgb[0],
                pt.rgb[1],
                pt.rgb[2],
                pt.error,
                tr.join(" ")
            );
        }
        std::fs::write(dir.join("points3D.txt"), p)?;
        Ok(())
    }

    /// Image ids by name.
    pub fn by_name(&self) -> HashMap<&str, u32> {
        self.images
            .iter()
            .map(|(id, im)| (im.name.as_str(), *id))
            .collect()
    }
}

/// The numeric stem of an image name (`int(Path(name).stem)`).
pub fn stem_frame(name: &str) -> Result<i64> {
    Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("image {name} is not named by its frame"))
}

/// Registered cameras sorted by frame, the first camera's intrinsics and all
/// sparse points (`cameras`).
pub fn cameras(model: &Model, frame_id: &dyn Fn(&str) -> Result<i64>) -> Result<LocalModel> {
    let mut images: Vec<(i64, &Image)> = model
        .images
        .values()
        .map(|im| Ok((frame_id(&im.name)?, im)))
        .collect::<Result<_>>()?;
    images.sort_by_key(|(f, _)| *f);
    ensure!(
        !images.is_empty(),
        "the reconstruction has no registered images"
    );
    let cam = &model.cameras[&images[0].1.camera_id];
    Ok(LocalModel {
        frames: images.iter().map(|(f, _)| *f).collect(),
        c: images.iter().map(|(_, im)| im.center()).collect(),
        r: images.iter().map(|(_, im)| im.r.transpose()).collect(),
        k: cam.k(),
        image_size: (cam.width, cam.height),
        sparse_xyz: model.points.values().map(|p| p.xyz).collect(),
    })
}

/// `local.npz` of a reconstruction (`frames`, `C`, `R`, `K`, `image_size`,
/// `sparse_xyz`).
pub fn save_local(path: &Path, m: &LocalModel) -> Result<()> {
    let mut a = super::trajectory_arrays(&Trajectory {
        frames: m.frames.clone(),
        c: m.c.clone(),
        r: m.r.clone(),
        timestamps: Vec::new(),
    });
    a.insert("K".into(), super::mat3_array(&m.k));
    a.insert(
        "image_size".into(),
        crate::npz::Array::i64(vec![m.image_size.0 as i64, m.image_size.1 as i64]),
    );
    a.insert("sparse_xyz".into(), super::vec3s(&m.sparse_xyz));
    crate::npz::write_npz(path, &a)
}

/// Reads `local.npz` (per-frame `K` keeps the first).
pub fn load_local(path: &Path) -> Result<LocalModel> {
    let (t, a) = super::load_trajectory(path)?;
    let k = a.get("K").context("local model without K")?.as_f64()?;
    let size = a
        .get("image_size")
        .context("local model without image_size")?
        .as_f64()?;
    Ok(LocalModel {
        frames: t.frames,
        c: t.c,
        r: t.r,
        k: Mat3::from_row_slice(&k[..9]),
        image_size: (size[0] as usize, size[1] as usize),
        sparse_xyz: a
            .get("sparse_xyz")
            .map(crate::evaluation::rows3)
            .transpose()?
            .unwrap_or_default(),
    })
}

/// Frames resized by `scale` as `NNNNNN.jpg` (`export_images`); returns the
/// scaled intrinsics.
pub fn export_images(scene: &SceneData, frames: &[i64], dir: &Path, scale: f64) -> Result<Mat3> {
    std::fs::create_dir_all(dir)?;
    let (k, (w, h)) = scene.scaled_camera(scale);
    for &f in frames {
        let img = scene.frames.frame(f)?;
        save_rgb(
            &resize_lanczos(&img, w, h),
            &dir.join(format!("{f:06}.jpg")),
        )?;
    }
    Ok(k)
}

/// The SfM program behind [`Colmap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// COLMAP's C++ `colmap` program.
    Colmap,
    /// The Rust port at `colmap-rs` (its `colmap` binary): features,
    /// matching and the mapper; no fixed-pose triangulation or dense MVS yet.
    ColmapRs,
    /// The same port linked as a library (feature `colmap-rs`), in-process.
    ColmapRsLibrary,
}

impl Engine {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "colmap" => Ok(Self::Colmap),
            "colmap-rs" => Ok(Self::ColmapRs),
            _ => bail!("--engine must be colmap or colmap-rs, not {s}"),
        }
    }
}

/// The `colmap` program (COLMAP or colmap-rs).
#[derive(Debug, Clone)]
pub struct Colmap {
    pub binary: PathBuf,
    pub cpu: bool,
    pub gpu_index: String,
    pub engine: Engine,
    /// Device of the in-process engine's descriptor matching (GPUs through
    /// RLX; the CPU uses colmap-rs's own GEMM).
    pub device: rlx_runtime::Device,
}

impl Default for Colmap {
    fn default() -> Self {
        Self {
            binary: PathBuf::from("colmap"),
            cpu: false,
            gpu_index: "0".into(),
            engine: Engine::Colmap,
            device: rlx_runtime::Device::Cpu,
        }
    }
}

impl Colmap {
    pub fn run(&self, command: &str, args: &[String]) -> Result<()> {
        // colmap-rs spells commands and plain options in kebab case
        let (command, args): (String, Vec<String>) = match self.engine {
            Engine::Colmap => (command.into(), args.to_vec()),
            Engine::ColmapRsLibrary => {
                bail!("colmap-rs in-process has no `{command}`; use --engine colmap")
            }
            Engine::ColmapRs => (
                command.replace('_', "-"),
                args.iter()
                    .map(|a| match a.strip_prefix("--") {
                        Some(o) if !o.contains('.') => format!("--{}", o.replace('_', "-")),
                        _ => a.clone(),
                    })
                    .collect(),
            ),
        };
        let command = command.as_str();
        let status = Command::new(&self.binary)
            .arg(command)
            .args(args)
            .status()
            .with_context(|| {
                format!(
                    "running {} {command} (install COLMAP or pass --colmap)",
                    self.binary.display()
                )
            })?;
        ensure!(status.success(), "colmap {command} failed with {status}");
        Ok(())
    }

    /// Option group of `command`'s GPU switch: COLMAP 3.12 renamed
    /// `SiftExtraction`/`SiftMatching` to `FeatureExtraction`/`FeatureMatching`.
    fn gpu_flag(&self, command: &str, old: &str, new: &str) -> Vec<String> {
        if self.engine == Engine::ColmapRs {
            // CPU only
            return Vec::new();
        }
        let help = Command::new(&self.binary)
            .args([command, "--help"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let group = if help.contains(&format!("--{new}.use_gpu")) {
            new
        } else {
            old
        };
        vec![format!("--{group}.use_gpu"), self.gpu()]
    }

    fn unsupported(&self, what: &str) -> Result<()> {
        // both colmap-rs engines lack these steps
        ensure!(
            self.engine == Engine::Colmap,
            "colmap-rs has no {what} yet; use --engine colmap"
        );
        Ok(())
    }

    fn gpu(&self) -> String {
        if self.cpu { "0".into() } else { "1".into() }
    }

    /// Features and matches of the requested views (`extract`): exhaustive
    /// up to 300 views, else sequential with vocabulary-tree loop detection.
    pub fn extract(
        &self,
        scene: &SceneData,
        frames: &[i64],
        output: &Path,
        vocabulary: Option<&Path>,
    ) -> Result<(PathBuf, PathBuf)> {
        let images = output.join("images");
        let database = output.join("database.db");
        ensure!(
            !database.exists(),
            "use a new reconstruction directory: {}",
            output.display()
        );
        let k = export_images(scene, frames, &images, 0.5)?;
        self.features_and_matches(&database, &images, &k, frames.len(), vocabulary)?;
        Ok((database, images))
    }

    /// Features with fixed PINHOLE intrinsics `k` and matches of the
    /// exported views: exhaustive up to 300 views, else sequential with
    /// vocabulary-tree loop detection.
    pub fn features_and_matches(
        &self,
        database: &Path,
        images: &Path,
        k: &Mat3,
        views: usize,
        vocabulary: Option<&Path>,
    ) -> Result<()> {
        if self.engine == Engine::ColmapRsLibrary {
            ensure!(
                views <= 300,
                "colmap-rs has no vocabulary-tree loop detection yet (flights over 300 views); use --engine colmap"
            );
            return library::features_and_matches(database, images, k, self.device);
        }
        let s = |p: &Path| p.to_string_lossy().into_owned();
        let mut args = vec![
            "--database_path".into(),
            s(database),
            "--image_path".into(),
            s(images),
            "--ImageReader.camera_model".into(),
            "PINHOLE".into(),
            "--ImageReader.camera_params".into(),
            format!("{},{},{},{}", k[(0, 0)], k[(1, 1)], k[(0, 2)], k[(1, 2)]),
            "--ImageReader.single_camera".into(),
            "1".into(),
            "--SiftExtraction.max_num_features".into(),
            "8192".into(),
        ];
        args.extend(self.gpu_flag("feature_extractor", "SiftExtraction", "FeatureExtraction"));
        self.run("feature_extractor", &args)?;
        if views <= 300 {
            let mut args = vec!["--database_path".into(), s(database)];
            args.extend(self.gpu_flag("exhaustive_matcher", "SiftMatching", "FeatureMatching"));
            return self.run("exhaustive_matcher", &args);
        }
        self.unsupported("vocabulary-tree loop detection (flights over 300 views)")?;
        let vocabulary = vocabulary.filter(|v| v.is_file()).ok_or_else(|| {
            anyhow!("supply the COLMAP vocabulary tree for flights with more than 300 views")
        })?;
        let mut args: Vec<String> = vec![
            "--database_path".into(),
            s(database),
            "--SequentialMatching.overlap".into(),
            "10".into(),
            "--SequentialMatching.quadratic_overlap".into(),
            "1".into(),
            "--SequentialMatching.loop_detection".into(),
            "1".into(),
            "--SequentialMatching.loop_detection_period".into(),
            "10".into(),
            "--SequentialMatching.vocab_tree_path".into(),
            s(vocabulary),
        ];
        args.extend(self.gpu_flag("sequential_matcher", "SiftMatching", "FeatureMatching"));
        self.run("sequential_matcher", &args)
    }

    /// Incremental mapping with fixed intrinsics; the model with the most
    /// registered images is copied to `output/model` (`reconstruct`).
    pub fn reconstruct(
        &self,
        database: &Path,
        images: &Path,
        output: &Path,
    ) -> Result<(Model, PathBuf)> {
        if self.engine == Engine::ColmapRsLibrary {
            // the largest model, written as text where the binary engines
            // leave theirs (`--sfm` reads it back)
            let model = library::mapper(database, images)?
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("colmap-rs did not reconstruct a model"))?;
            let folder = output.join("model");
            model.write_text(&folder)?;
            return Ok((model, folder));
        }
        let sparse = output.join("sparse");
        std::fs::create_dir_all(&sparse)?;
        let s = |p: &Path| p.to_string_lossy().into_owned();
        let mut args = vec![
            "--database_path".into(),
            s(database),
            "--image_path".into(),
            s(images),
            "--output_path".into(),
            s(&sparse),
            "--Mapper.ba_refine_focal_length".into(),
            "0".into(),
            "--Mapper.ba_refine_extra_params".into(),
            "0".into(),
        ];
        if self.engine == Engine::Colmap {
            // colmap-rs keeps the principal point of calibrated cameras fixed
            args.extend(["--Mapper.ba_refine_principal_point".into(), "0".into()]);
        }
        self.run("mapper", &args)?;
        let mut best: Option<(usize, PathBuf, Model)> = None;
        for e in std::fs::read_dir(&sparse)? {
            let dir = e?.path();
            if let Ok(m) = Model::read(&dir) {
                let n = m.images.len();
                if best.as_ref().is_none_or(|(b, _, _)| n > *b) {
                    best = Some((n, dir, m));
                }
            }
        }
        let (_, dir, model) = best.ok_or_else(|| anyhow!("COLMAP did not reconstruct a model"))?;
        let folder = output.join("model");
        std::fs::create_dir_all(&folder)?;
        for e in std::fs::read_dir(&dir)? {
            let p = e?.path();
            std::fs::copy(&p, folder.join(p.file_name().unwrap()))?;
        }
        Ok((model, folder))
    }

    /// Triangulates the database's matches with fixed camera poses
    /// (`triangulate`); poses are checked to stay unchanged.
    pub fn triangulate(
        &self,
        trajectory: &Trajectory,
        database: &Path,
        images: &Path,
        k: &Mat3,
        size: (usize, usize),
        output: &Path,
    ) -> Result<(Model, PathBuf)> {
        self.unsupported("point_triangulator")?;
        std::fs::create_dir_all(output)?;
        let db = output.join("database.db");
        std::fs::copy(database, &db)?;
        let mut names: Vec<String> = std::fs::read_dir(images)?
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".jpg"))
            .collect();
        names.sort();
        let mut model = Model::default();
        model.cameras.insert(
            1,
            Camera {
                model: "PINHOLE".into(),
                width: size.0,
                height: size.1,
                params: vec![k[(0, 0)], k[(1, 1)], k[(0, 2)], k[(1, 2)]],
            },
        );
        let poses: HashMap<i64, (Mat3, Vec3)> = trajectory
            .frames
            .iter()
            .zip(trajectory.r.iter().zip(&trajectory.c))
            .map(|(f, (r, c))| (*f, (*r, *c)))
            .collect();
        let mut expected = HashMap::new();
        for (i, name) in names.iter().enumerate() {
            let Ok(frame) = stem_frame(name) else {
                continue;
            };
            let Some((r, c)) = poses.get(&frame) else {
                continue;
            };
            if !(r.iter().chain(c.iter()).all(|v| v.is_finite())) {
                continue;
            }
            let (rc, t) = (r.transpose(), -r.transpose() * c);
            expected.insert(name.clone(), (rc, t));
            model.images.insert(
                i as u32 + 1,
                Image {
                    name: name.clone(),
                    camera_id: 1,
                    r: rc,
                    t,
                    points2d: Vec::new(),
                },
            );
        }
        ensure!(
            !expected.is_empty(),
            "no poses correspond to images in the COLMAP database"
        );
        let input = output.join("posed");
        model.write_text(&input)?;
        let model_dir = output.join("triangulated");
        std::fs::create_dir_all(&model_dir)?;
        let s = |p: &Path| p.to_string_lossy().into_owned();
        self.run(
            "point_triangulator",
            &[
                "--database_path".into(),
                s(&db),
                "--image_path".into(),
                s(images),
                "--input_path".into(),
                s(&input),
                "--output_path".into(),
                s(&model_dir),
                "--clear_points".into(),
                "1".into(),
                "--refine_intrinsics".into(),
                "0".into(),
            ],
        )?;
        let model = Model::read(&model_dir)?;
        for im in model.images.values() {
            if let Some((r, t)) = expected.get(&im.name) {
                ensure!(
                    (im.r - r).abs().max() <= 1e-6 && (im.t - t).abs().max() <= 1e-6,
                    "triangulation changed the fixed pose of {}",
                    im.name
                );
            }
        }
        Ok((model, model_dir))
    }

    /// Multi-view stereo of `views` with up to 20 co-observing sources each,
    /// fused to `output/fused.npz` (`densify`).
    pub fn densify(
        &self,
        model: &Model,
        model_dir: &Path,
        images: &Path,
        views: &[i64],
        output: &Path,
    ) -> Result<Cloud> {
        self.unsupported("dense reconstruction (undistortion, PatchMatch, fusion)")?;
        let registered: HashMap<&str, &Image> = model
            .images
            .values()
            .map(|im| (im.name.as_str(), im))
            .collect();
        let names: Vec<String> = views
            .iter()
            .map(|f| format!("{f:06}.jpg"))
            .filter(|n| registered.contains_key(n.as_str()))
            .collect();
        ensure!(
            names.len() >= 2,
            "dense reconstruction needs at least two registered views"
        );
        ensure!(
            !output.exists(),
            "use a new dense directory: {}",
            output.display()
        );
        std::fs::create_dir_all(output)?;
        let list = output.join("image_list.txt");
        std::fs::write(&list, names.join("\n") + "\n")?;
        let s = |p: &Path| p.to_string_lossy().into_owned();
        self.run(
            "image_undistorter",
            &[
                "--image_path".into(),
                s(images),
                "--input_path".into(),
                s(model_dir),
                "--output_path".into(),
                s(output),
                "--output_type".into(),
                "COLMAP".into(),
                "--image_list_path".into(),
                s(&list),
            ],
        )?;
        let observed: HashMap<&str, HashSet<u64>> = names
            .iter()
            .map(|n| {
                (
                    n.as_str(),
                    registered[n.as_str()]
                        .points2d
                        .iter()
                        .filter_map(|(_, p)| *p)
                        .collect(),
                )
            })
            .collect();
        let mut pairs = Vec::new();
        for name in &names {
            let mut cand: Vec<(usize, &String)> = names
                .iter()
                .filter(|o| *o != name)
                .map(|o| {
                    (
                        observed[name.as_str()]
                            .intersection(&observed[o.as_str()])
                            .count(),
                        o,
                    )
                })
                .collect();
            cand.sort_by(|a, b| b.cmp(a));
            let sources: Vec<&str> = cand
                .iter()
                .filter(|(c, _)| *c > 0)
                .take(20)
                .map(|(_, o)| o.as_str())
                .collect();
            if !sources.is_empty() {
                pairs.push(name.clone());
                pairs.push(sources.join(", "));
            }
        }
        ensure!(
            !pairs.is_empty(),
            "no overlap between the requested MVS views"
        );
        let stereo = output.join("stereo");
        std::fs::create_dir_all(&stereo)?;
        std::fs::write(stereo.join("patch-match.cfg"), pairs.join("\n") + "\n")?;
        std::fs::write(stereo.join("fusion.cfg"), names.join("\n") + "\n")?;
        self.run(
            "patch_match_stereo",
            &[
                "--workspace_path".into(),
                s(output),
                "--workspace_format".into(),
                "COLMAP".into(),
                "--PatchMatchStereo.geom_consistency".into(),
                "true".into(),
                "--PatchMatchStereo.gpu_index".into(),
                self.gpu_index.clone(),
            ],
        )?;
        let ply = output.join("fused.ply");
        self.run(
            "stereo_fusion",
            &[
                "--workspace_path".into(),
                s(output),
                "--workspace_format".into(),
                "COLMAP".into(),
                "--input_type".into(),
                "geometric".into(),
                "--output_path".into(),
                s(&ply),
                "--StereoFusion.num_threads".into(),
                "4".into(),
            ],
        )?;
        let cloud = read_ply(&ply)?;
        cloud.save(&output.join("fused.npz"))?;
        Ok(cloud)
    }
}

/// Vertices of a PLY point cloud (`x y z` and `red green blue`), ASCII or
/// binary little-endian.
pub fn read_ply(path: &Path) -> Result<Cloud> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let end = bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or_else(|| anyhow!("PLY without end_header"))?;
    let header = std::str::from_utf8(&bytes[..end])?;
    let mut body = &bytes[end + 10..];
    while let Some((&c, rest)) = body.split_first() {
        body = rest;
        if c == b'\n' {
            break;
        }
    }
    let mut ascii = false;
    let mut count = 0usize;
    let mut props: Vec<(String, String)> = Vec::new();
    let mut in_vertex = false;
    for l in header.lines() {
        let p: Vec<&str> = l.split_whitespace().collect();
        match p.as_slice() {
            ["format", f, ..] => {
                ascii = *f == "ascii";
                ensure!(
                    ascii || *f == "binary_little_endian",
                    "unsupported PLY format {f}"
                );
            }
            ["element", "vertex", n] => {
                count = n.parse()?;
                in_vertex = true;
            }
            ["element", ..] => in_vertex = false,
            ["property", t, name] if in_vertex => props.push((t.to_string(), name.to_string())),
            _ => {}
        }
    }
    let size = |t: &str| -> Result<usize> {
        Ok(match t {
            "char" | "uchar" | "int8" | "uint8" => 1,
            "short" | "ushort" | "int16" | "uint16" => 2,
            "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
            "double" | "float64" => 8,
            _ => bail!("unsupported PLY property type {t}"),
        })
    };
    let pos = |n: &str| props.iter().position(|(_, p)| p == n);
    let (ix, iy, iz) = (
        pos("x").context("PLY without x")?,
        pos("y").context("PLY without y")?,
        pos("z").context("PLY without z")?,
    );
    let colors = [pos("red"), pos("green"), pos("blue")];
    let mut cloud = Cloud::default();
    let mut values = vec![0f64; props.len()];
    if ascii {
        let text = std::str::from_utf8(body)?;
        for l in text.lines().take(count) {
            let v: Vec<f64> = nums(l)?;
            cloud.xyz.push(Vec3::new(v[ix], v[iy], v[iz]));
            cloud.rgb.push(colors.map(|c| c.map_or(0, |i| v[i] as u8)));
        }
    } else {
        let mut r = Bin(body);
        for _ in 0..count {
            for (v, (t, _)) in values.iter_mut().zip(&props) {
                *v = match (t.as_str(), size(t)?) {
                    ("float" | "float32", _) => f32::from_le_bytes(r.bytes()?) as f64,
                    ("double" | "float64", _) => r.f64()?,
                    ("char" | "int8", _) => r.u8()? as i8 as f64,
                    (_, 1) => r.u8()? as f64,
                    ("short" | "int16", _) => i16::from_le_bytes(r.bytes()?) as f64,
                    (_, 2) => u16::from_le_bytes(r.bytes()?) as f64,
                    ("int" | "int32", _) => r.i32()? as f64,
                    _ => r.u32()? as f64,
                };
            }
            cloud
                .xyz
                .push(Vec3::new(values[ix], values[iy], values[iz]));
            cloud
                .rgb
                .push(colors.map(|c| c.map_or(0, |i| values[i] as u8)));
        }
    }
    Ok(cloud)
}

/// Writes a binary little-endian PLY of `x y z red green blue`.
pub fn write_ply(path: &Path, cloud: &Cloud) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(
        f,
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        cloud.xyz.len()
    )?;
    for (p, c) in cloud.xyz.iter().zip(&cloud.rgb) {
        for v in [p.x, p.y, p.z] {
            f.write_all(&(v as f32).to_le_bytes())?;
        }
        f.write_all(c)?;
    }
    Ok(())
}

/// colmap-rs linked in-process (`--engine colmap-rs` with feature
/// `colmap-rs`): COLMAP's steps with the benchmark's settings, the result
/// read through its plain-array `SparseModel`.
#[cfg(feature = "colmap-rs")]
mod library {
    use std::path::Path;

    use anyhow::Result;
    use colmap_rs::api::SparseModel;
    use colmap_rs::controllers::feature::{
        FeatureMatchingOptions, ImageReaderOptions, exhaustive_matching, extract_features,
    };
    use colmap_rs::controllers::incremental_pipeline::{
        IncrementalPipelineOptions, extract_colors, reconstruct,
    };
    use colmap_rs::feature::sift::SiftExtractionOptions;
    use colmap_rs::scene::{Database, DatabaseCache};

    use super::{Camera, Image, Model, Point};
    use crate::lie::{Mat3, Vec2, Vec3};

    /// `feature_extractor` (fixed PINHOLE `k`, one camera, 8192 features)
    /// and `exhaustive_matcher`.
    pub fn features_and_matches(
        database: &Path,
        images: &Path,
        k: &Mat3,
        device: rlx_runtime::Device,
    ) -> Result<()> {
        let reader = ImageReaderOptions {
            camera_model: "PINHOLE".into(),
            single_camera: true,
            camera_params: format!("{},{},{},{}", k[(0, 0)], k[(1, 1)], k[(0, 2)], k[(1, 2)]),
            ..Default::default()
        };
        let sift = SiftExtractionOptions {
            max_num_features: 8192,
            ..Default::default()
        };
        extract_features(database, images, None, &reader, &sift)?;
        let mut matching = FeatureMatchingOptions::default();
        if device != rlx_runtime::Device::Cpu {
            matching.backend =
                std::sync::Arc::new(crate::baselines::rlx_matcher::RlxSimilarity::new(device));
        }
        exhaustive_matching(database, &matching)?;
        Ok(())
    }

    /// `mapper` with the intrinsics held fixed; models largest first.
    pub fn mapper(database: &Path, images: &Path) -> Result<Vec<Model>> {
        let options = IncrementalPipelineOptions {
            ba_refine_focal_length: false,
            ba_refine_principal_point: false,
            ba_refine_extra_params: false,
            ..Default::default()
        };
        let db = Database::open(database)?;
        let cache = DatabaseCache::load(&db, options.min_num_matches, options.ignore_watermarks)?;
        let mut models = reconstruct(&cache, &options);
        Ok(models
            .iter_mut()
            .map(|m| {
                extract_colors(m, images);
                m.update_point3d_errors();
                convert(&SparseModel::from(&*m))
            })
            .collect())
    }

    fn convert(s: &SparseModel) -> Model {
        let mut m = Model::default();
        for c in &s.cameras {
            m.cameras.insert(
                c.camera_id,
                Camera {
                    model: c.model.clone(),
                    width: c.width,
                    height: c.height,
                    params: c.params.clone(),
                },
            );
        }
        for im in &s.images {
            m.images.insert(
                im.image_id,
                Image {
                    name: im.name.clone(),
                    camera_id: im.camera_id,
                    r: Mat3::from_fn(|i, j| im.rotation[i][j]),
                    t: Vec3::from(im.translation),
                    points2d: im
                        .points2d
                        .iter()
                        .map(|(xy, p)| (Vec2::from(*xy), *p))
                        .collect(),
                },
            );
        }
        for p in &s.points {
            m.points.insert(
                p.point3d_id,
                Point {
                    xyz: Vec3::from(p.xyz),
                    rgb: p.rgb,
                    error: p.error,
                    track: p.track.clone(),
                },
            );
        }
        m
    }
}

/// Without the `colmap-rs` feature the library engine is unavailable.
#[cfg(not(feature = "colmap-rs"))]
mod library {
    use std::path::Path;

    use anyhow::{Result, bail};

    use super::Model;
    use crate::lie::Mat3;

    const MISSING: &str = "built without the `colmap-rs` feature: rebuild with --features colmap-rs or pass --colmap (a colmap-rs binary)";

    pub fn features_and_matches(
        _: &Path,
        _: &Path,
        _: &Mat3,
        _: rlx_runtime::Device,
    ) -> Result<()> {
        bail!(MISSING)
    }

    pub fn mapper(_: &Path, _: &Path) -> Result<Vec<Model>> {
        bail!(MISSING)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Model {
        let mut m = Model::default();
        m.cameras.insert(
            1,
            Camera {
                model: "PINHOLE".into(),
                width: 640,
                height: 480,
                params: vec![500.0, 510.0, 320.0, 240.0],
            },
        );
        let r = crate::lie::SO3::exp(&Vec3::new(0.1, 0.2, -0.3)).matrix();
        m.images.insert(
            3,
            Image {
                name: "000012.jpg".into(),
                camera_id: 1,
                r,
                t: Vec3::new(1.0, 2.0, 3.0),
                points2d: vec![
                    (Vec2::new(10.5, 20.25), Some(7)),
                    (Vec2::new(1.0, 2.0), None),
                ],
            },
        );
        m.points.insert(
            7,
            Point {
                xyz: Vec3::new(4.0, 5.0, 6.0),
                rgb: [1, 2, 3],
                error: 0.5,
                track: vec![(3, 0)],
            },
        );
        m
    }

    #[test]
    fn text_models_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let m = sample();
        m.write_text(dir.path()).unwrap();
        let r = Model::read(dir.path()).unwrap();
        let (a, b) = (&m.images[&3], &r.images[&3]);
        assert!((a.r - b.r).abs().max() < 1e-12 && a.points2d.len() == b.points2d.len());
        assert_eq!(b.points2d[0].1, Some(7));
        let local = cameras(&r, &stem_frame).unwrap();
        assert_eq!(local.frames, vec![12]);
        assert!((local.c[0] - a.center()).norm() < 1e-12);
        assert_eq!(local.k[(1, 1)], 510.0);
    }

    #[test]
    fn binary_ply_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let cloud = Cloud {
            xyz: vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(-1.5, 0.25, 8.0)],
            rgb: vec![[9, 8, 7], [255, 0, 1]],
        };
        let p = dir.path().join("c.ply");
        write_ply(&p, &cloud).unwrap();
        let r = read_ply(&p).unwrap();
        assert_eq!(r.rgb, cloud.rgb);
        assert!((r.xyz[1] - cloud.xyz[1]).norm() < 1e-6);
    }
}
