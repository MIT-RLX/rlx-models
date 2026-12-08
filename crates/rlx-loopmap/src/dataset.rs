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

//! Real multi-view data for training: scenes with images, depth and
//! cameras → [`Sample`](crate::train::Sample)s.
//!
//! A scene is given as `KIND:PATH[?key=value&…]`:
//!
//! | kind | layout |
//! |---|---|
//! | `scene` | `PATH/scene.json` (this crate's format, below) — the target for converting anything else |
//! | `colmap` | a COLMAP sparse model (`sparse/0`, `sparse` or `PATH` itself; `model=`), images in `images/` (`images=`), depth in `depth/` (`depth=`, matched by image stem) — e.g. ETH3D, ScanNet++ DSLR, a `colmap image_undistorter` output with `stereo/depth_maps` |
//! | `nerf` | `transforms.json` (Instant-NGP / nerfstudio: `fl_x`/`camera_angle_x`, OpenGL camera-to-world, optional `depth_file_path`) |
//! | `tum` | TUM RGB-D (`rgb.txt`, `depth.txt`, `groundtruth.txt`; Freiburg 1/2/3 intrinsics from the folder name or `fx=…&fy=…&cx=…&cy=…`) |
//!
//! Depth files are read by extension: 16-bit `.png` (times `depth_scale`,
//! default 1e-3; TUM 1/5000), `.npy` (f16 / f32 / f64 / u16), `.pfm`, or
//! COLMAP's dense `.bin`; 0 or non-finite means no depth. Images with a
//! distorted COLMAP camera are refused (undistort first).
//!
//! `scene.json`:
//!
//! ```json
//! { "frames": [ { "image": "rgb/000.png", "depth": "depth/000.png", "depth_scale": 0.001,
//!                 "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
//!                 "cam_from_world": [[r00, r01, r02, tx], [r10, r11, r12, ty], [r20, r21, r22, tz]] } ] }
//! ```
//!
//! with OpenCV axes and integer pixel centers (the top-left pixel's center
//! is `(0, 0)`; COLMAP's `(0.5, 0.5)` is converted on reading).
//!
//! Views of a sample are drawn as App. B describes: a randomized
//! depth-first walk over the covisibility graph, a compact breadth-first
//! growth from a random view, or random views, mixed 0.4 / 0.4 / 0.2. The
//! directed overlap of view `i` with `j` is the fraction of `i`'s depth
//! pixels whose 3-D points land in `j` at a consistent depth; two views are
//! covisible when the geometric mean of both directions is at least 0.25.
//! Scenes are drawn in proportion to the square root of their size. Each
//! view is scaled to cover the training size and cropped, with the
//! intrinsics following.

use anyhow::{Context, Result, bail, ensure};
use rlx_core::colmap;
use rlx_core::image_preprocess::{Filter, pil_resize_rgb8_exact};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::camera::Mat3;
use crate::graph::Geometry;
use crate::synthetic::Rng;
use crate::train::Sample;

/// Where one view's depth comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum DepthFile {
    /// No depth (the view still supervises cameras through its pairs).
    None,
    /// A file read by extension; 16-bit PNGs are multiplied by `scale`.
    File {
        /// Path.
        path: PathBuf,
        /// Units per stored value (16-bit PNG only).
        scale: f32,
    },
}

/// One view of a scene.
#[derive(Debug, Clone)]
pub struct Frame {
    /// RGB image.
    pub image: PathBuf,
    /// Depth.
    pub depth: DepthFile,
    /// Pinhole intrinsics, integer pixel centers, at `width × height`.
    pub k: [[f64; 3]; 3],
    /// Camera-from-world `[R | t]`, OpenCV axes.
    pub cam_from_world: [[f64; 4]; 3],
    /// Image width the intrinsics refer to.
    pub width: usize,
    /// Image height.
    pub height: usize,
}

/// A scene: its views and their covisibility.
#[derive(Debug, Clone)]
pub struct Scene {
    /// Name (the spec).
    pub name: String,
    /// Views.
    pub frames: Vec<Frame>,
    /// Covisible neighbors of each view (filled by [`Scene::covisibility`]).
    pub neighbors: Vec<Vec<usize>>,
}

/// A parsed `KIND:PATH?key=value&…`.
#[derive(Debug, Clone)]
pub struct SceneSpec {
    /// `scene`, `colmap`, `nerf` or `tum`.
    pub kind: String,
    /// Root directory (or file).
    pub path: PathBuf,
    /// Options.
    pub options: HashMap<String, String>,
}

impl std::str::FromStr for SceneSpec {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let (kind, rest) = s
            .split_once(':')
            .context("scene spec is KIND:PATH[?key=value&…]")?;
        let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
        let options = query
            .split('&')
            .filter(|q| !q.is_empty())
            .map(|q| {
                let (k, v) = q.split_once('=').context("option is key=value")?;
                Ok((k.to_string(), v.to_string()))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            kind: kind.to_string(),
            path: PathBuf::from(path),
            options,
        })
    }
}

impl SceneSpec {
    fn opt<T: std::str::FromStr>(&self, key: &str) -> Result<Option<T>> {
        self.options
            .get(key)
            .map(|v| {
                v.parse()
                    .map_err(|_| anyhow::anyhow!("{key}: cannot parse {v:?}"))
            })
            .transpose()
    }
}

// ── readers ─────────────────────────────────────────────────────────────

impl Scene {
    /// Open the scene `spec` (covisibility not yet computed).
    pub fn open(spec: &SceneSpec) -> Result<Self> {
        let frames = match spec.kind.as_str() {
            "scene" => read_scene_json(spec)?,
            "colmap" => read_colmap(spec)?,
            "nerf" => read_nerf(spec)?,
            "tum" => read_tum(spec)?,
            k => bail!("unknown scene kind {k:?} (scene, colmap, nerf, tum)"),
        };
        ensure!(!frames.is_empty(), "{}: no frames", spec.path.display());
        let stride: usize = spec.opt("stride")?.unwrap_or(1).max(1);
        let frames = frames.into_iter().step_by(stride).collect::<Vec<_>>();
        let n = frames.len();
        Ok(Self {
            name: format!("{}:{}", spec.kind, spec.path.display()),
            frames,
            neighbors: vec![Vec::new(); n],
        })
    }
}

#[derive(Deserialize)]
struct SceneJson {
    frames: Vec<SceneJsonFrame>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
struct SceneJsonFrame {
    image: String,
    #[serde(default)]
    depth: Option<String>,
    #[serde(default)]
    depth_scale: Option<f32>,
    #[serde(rename = "K")]
    k: [[f64; 3]; 3],
    cam_from_world: [[f64; 4]; 3],
    #[serde(default)]
    width: Option<usize>,
    #[serde(default)]
    height: Option<usize>,
}

fn read_scene_json(spec: &SceneSpec) -> Result<Vec<Frame>> {
    let (root, file) = if spec.path.is_dir() {
        (spec.path.clone(), spec.path.join("scene.json"))
    } else {
        (
            spec.path.parent().unwrap_or(Path::new(".")).to_path_buf(),
            spec.path.clone(),
        )
    };
    let text =
        std::fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?;
    let s: SceneJson =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", file.display()))?;
    s.frames
        .into_iter()
        .map(|f| {
            let image = root.join(&f.image);
            let (width, height) = match (f.width, f.height) {
                (Some(w), Some(h)) => (w, h),
                _ => image_size(&image)?,
            };
            Ok(Frame {
                depth: match f.depth {
                    Some(d) => DepthFile::File {
                        path: root.join(d),
                        scale: f.depth_scale.unwrap_or(1e-3),
                    },
                    None => DepthFile::None,
                },
                image,
                k: f.k,
                cam_from_world: f.cam_from_world,
                width,
                height,
            })
        })
        .collect()
}

fn image_size(path: &Path) -> Result<(usize, usize)> {
    let (w, h) =
        image::image_dimensions(path).with_context(|| format!("reading {}", path.display()))?;
    Ok((w as usize, h as usize))
}

/// The depth file of `stem` in `dir`, trying the usual names and extensions.
fn find_depth(dir: &Path, name: &str) -> Option<PathBuf> {
    let stem = Path::new(name).file_stem()?.to_string_lossy().to_string();
    let base = Path::new(name).with_extension("");
    let candidates = [
        format!("{name}.geometric.bin"),
        format!("{name}.photometric.bin"),
        format!("{}.png", base.display()),
        format!("{}.npy", base.display()),
        format!("{}.pfm", base.display()),
        format!("{stem}.png"),
        format!("{stem}.npy"),
        format!("{stem}.pfm"),
    ];
    candidates.iter().map(|c| dir.join(c)).find(|p| p.is_file())
}

fn read_colmap(spec: &SceneSpec) -> Result<Vec<Frame>> {
    let root = &spec.path;
    let model_dir = match spec.options.get("model") {
        Some(m) => root.join(m),
        None => ["sparse/0", "sparse", "."]
            .iter()
            .map(|d| root.join(d))
            .find(|d| d.join("images.bin").is_file() || d.join("images.txt").is_file())
            .with_context(|| format!("no COLMAP model under {}", root.display()))?,
    };
    let images = root.join(
        spec.options
            .get("images")
            .map(String::as_str)
            .unwrap_or("images"),
    );
    let depth_dir = match spec.options.get("depth") {
        Some(d) => Some(root.join(d)),
        None => ["depth", "depths", "stereo/depth_maps"]
            .iter()
            .map(|d| root.join(d))
            .find(|d| d.is_dir()),
    };
    let scale: f32 = spec.opt("depth_scale")?.unwrap_or(1e-3);
    let model = colmap::Model::read(&model_dir)?;
    let mut frames = Vec::new();
    for im in model.images.values() {
        let cam = model
            .cameras
            .get(&im.camera_id)
            .with_context(|| format!("image {} has no camera {}", im.name, im.camera_id))?;
        ensure!(
            !cam.distorted(),
            "{}: camera {} ({}) has distortion; undistort the images first (colmap image_undistorter)",
            im.name,
            im.camera_id,
            cam.model
        );
        let (fx, fy, cx, cy) = cam.pinhole_integer_centers();
        let depth = depth_dir
            .as_ref()
            .and_then(|d| find_depth(d, &im.name))
            .map_or(DepthFile::None, |path| DepthFile::File { path, scale });
        frames.push(Frame {
            image: images.join(&im.name),
            depth,
            k: [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            cam_from_world: im.cam_from_world(),
            width: cam.width,
            height: cam.height,
        });
    }
    // Name order: the capture order for sequences.
    frames.sort_by(|a, b| a.image.cmp(&b.image));
    Ok(frames)
}

#[derive(Deserialize)]
struct NerfJson {
    fl_x: Option<f64>,
    fl_y: Option<f64>,
    cx: Option<f64>,
    cy: Option<f64>,
    w: Option<f64>,
    h: Option<f64>,
    camera_angle_x: Option<f64>,
    depth_unit_scale_factor: Option<f32>,
    frames: Vec<NerfFrame>,
}

#[derive(Deserialize)]
struct NerfFrame {
    file_path: String,
    transform_matrix: Vec<Vec<f64>>,
    depth_file_path: Option<String>,
    fl_x: Option<f64>,
    fl_y: Option<f64>,
    cx: Option<f64>,
    cy: Option<f64>,
}

fn read_nerf(spec: &SceneSpec) -> Result<Vec<Frame>> {
    let file = if spec.path.is_dir() {
        spec.path.join(
            spec.options
                .get("file")
                .map(String::as_str)
                .unwrap_or("transforms.json"),
        )
    } else {
        spec.path.clone()
    };
    let root = file.parent().unwrap_or(Path::new(".")).to_path_buf();
    let text =
        std::fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?;
    let j: NerfJson =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", file.display()))?;
    let scale = spec
        .opt("depth_scale")?
        .or(j.depth_unit_scale_factor)
        .unwrap_or(1e-3);
    let mut frames = Vec::new();
    for f in &j.frames {
        let mut image = root.join(&f.file_path);
        if image.extension().is_none() {
            image.set_extension("png");
        }
        let (width, height) = match (j.w, j.h) {
            (Some(w), Some(h)) => (w as usize, h as usize),
            _ => image_size(&image)?,
        };
        let fx = f
            .fl_x
            .or(j.fl_x)
            .or(j
                .camera_angle_x
                .map(|a| 0.5 * width as f64 / (0.5 * a).tan()))
            .context("transforms.json has neither fl_x nor camera_angle_x")?;
        let fy = f.fl_y.or(j.fl_y).unwrap_or(fx);
        // Instant-NGP / nerfstudio principal points use the corner convention.
        let cx = f.cx.or(j.cx).unwrap_or(width as f64 / 2.0) - 0.5;
        let cy = f.cy.or(j.cy).unwrap_or(height as f64 / 2.0) - 0.5;
        ensure!(
            f.transform_matrix.len() >= 3,
            "transform_matrix needs 3 rows"
        );
        // OpenGL camera-to-world (x right, y up, z back) → OpenCV camera-from-world.
        let mut c2w = [[0.0; 4]; 3];
        for i in 0..3 {
            for jj in 0..4 {
                let flip = if jj == 1 || jj == 2 { -1.0 } else { 1.0 };
                c2w[i][jj] = f.transform_matrix[i][jj] * flip;
            }
        }
        frames.push(Frame {
            depth: f
                .depth_file_path
                .as_ref()
                .map_or(DepthFile::None, |d| DepthFile::File {
                    path: root.join(d),
                    scale,
                }),
            image,
            k: [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            cam_from_world: invert(&c2w),
            width,
            height,
        });
    }
    Ok(frames)
}

/// TUM RGB-D intrinsics by Freiburg sensor.
fn tum_intrinsics(path: &Path) -> [f64; 4] {
    let s = path.to_string_lossy();
    if s.contains("freiburg1") {
        [517.3, 516.5, 318.6, 255.3]
    } else if s.contains("freiburg2") {
        [520.9, 521.0, 325.1, 249.7]
    } else {
        [535.4, 539.2, 320.1, 247.6]
    }
}

fn read_tum(spec: &SceneSpec) -> Result<Vec<Frame>> {
    let root = &spec.path;
    let list = |name: &str| -> Result<Vec<(f64, Vec<String>)>> {
        let text = std::fs::read_to_string(root.join(name))
            .with_context(|| format!("reading {}", root.join(name).display()))?;
        text.lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| {
                let p: Vec<String> = l.split_whitespace().map(str::to_string).collect();
                Ok((p[0].parse()?, p[1..].to_vec()))
            })
            .collect()
    };
    let rgb = list("rgb.txt")?;
    let depth = list("depth.txt")?;
    let gt = list("groundtruth.txt")?;
    let max_dt: f64 = spec.opt("max_dt")?.unwrap_or(0.02);
    let nearest = |t: f64, v: &[(f64, Vec<String>)]| -> Option<usize> {
        let i = v.partition_point(|(s, _)| *s < t);
        [i.checked_sub(1), (i < v.len()).then_some(i)]
            .into_iter()
            .flatten()
            .min_by(|&a, &b| (v[a].0 - t).abs().total_cmp(&(v[b].0 - t).abs()))
            .filter(|&k| (v[k].0 - t).abs() <= max_dt)
    };
    let [dfx, dfy, dcx, dcy] = tum_intrinsics(root);
    let fx = spec.opt("fx")?.unwrap_or(dfx);
    let fy = spec.opt("fy")?.unwrap_or(dfy);
    let cx = spec.opt("cx")?.unwrap_or(dcx);
    let cy = spec.opt("cy")?.unwrap_or(dcy);
    let scale = spec.opt("depth_scale")?.unwrap_or(1.0 / 5000.0);
    let mut frames = Vec::new();
    for (t, r) in &rgb {
        let (Some(d), Some(p)) = (nearest(*t, &depth), nearest(*t, &gt)) else {
            continue;
        };
        let v: Vec<f64> = gt[p]
            .1
            .iter()
            .map(|s| s.parse())
            .collect::<Result<_, _>>()?;
        ensure!(v.len() == 7, "groundtruth line needs tx ty tz qx qy qz qw");
        // World-from-camera pose → camera-from-world.
        let q = colmap::Image {
            name: String::new(),
            camera_id: 0,
            qvec: [v[6], v[3], v[4], v[5]],
            tvec: [0.0; 3],
        };
        let r_wc = q.rotation();
        let mut w2c_inv = [[0.0; 4]; 3];
        for i in 0..3 {
            w2c_inv[i][..3].copy_from_slice(&r_wc[i]);
            w2c_inv[i][3] = v[i];
        }
        let image = root.join(&r[0]);
        frames.push(Frame {
            depth: DepthFile::File {
                path: root.join(&depth[d].1[0]),
                scale,
            },
            image,
            k: [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            cam_from_world: invert(&w2c_inv),
            width: 640,
            height: 480,
        });
    }
    Ok(frames)
}

/// Inverse of a rigid `[R | t]` in f64.
pub fn invert(m: &[[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let mut o = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = m[j][i];
        }
        o[i][3] = -(0..3).map(|j| m[j][i] * m[j][3]).sum::<f64>();
    }
    o
}

// ── depth files ─────────────────────────────────────────────────────────

/// A depth map `(values, width, height)`; 0 where there is no depth.
pub fn read_depth(path: &Path, png_scale: f32) -> Result<(Vec<f32>, usize, usize)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (mut v, w, h) = match ext.as_str() {
        "png" => {
            let img = image::open(path).with_context(|| format!("reading {}", path.display()))?;
            let g = img.to_luma16();
            let (w, h) = (g.width() as usize, g.height() as usize);
            (
                g.into_raw()
                    .into_iter()
                    .map(|d| d as f32 * png_scale)
                    .collect(),
                w,
                h,
            )
        }
        "npy" => read_npy(path)?,
        "pfm" => read_pfm(path)?,
        "bin" => read_colmap_depth(path)?,
        e => bail!("{}: unknown depth format .{e}", path.display()),
    };
    for d in &mut v {
        if !d.is_finite() || *d < 0.0 {
            *d = 0.0;
        }
    }
    Ok((v, w, h))
}

/// A 2-D (or `H × W × 1`) little-endian `.npy` of f16 / f32 / f64 / u16.
fn read_npy(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        b.len() > 10 && &b[..6] == b"\x93NUMPY",
        "{}: not a .npy file",
        path.display()
    );
    let (hlen, start) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&b[start..start + hlen])?;
    ensure!(
        !header.contains("'fortran_order': True"),
        "{}: Fortran-order .npy",
        path.display()
    );
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.split('\'').nth(1))
        .context("npy header has no descr")?;
    let shape: Vec<usize> = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .context("npy header has no shape")?
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .collect::<Result<_, _>>()?;
    ensure!(
        shape.len() == 2 || (shape.len() == 3 && shape[2] == 1),
        "{}: depth .npy must be H×W, got {shape:?}",
        path.display()
    );
    let (h, w) = (shape[0], shape[1]);
    let data = &b[start + hlen..];
    let v: Vec<f32> = match descr {
        "<f4" => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        "<f8" => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c) as f32)
            .collect(),
        "<f2" => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        "<u2" => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c) as f32)
            .collect(),
        d => bail!("{}: unsupported .npy dtype {d}", path.display()),
    };
    ensure!(v.len() >= h * w, "{}: truncated .npy", path.display());
    Ok((v[..h * w].to_vec(), w, h))
}

/// A single-channel `.pfm` (rows stored bottom to top).
fn read_pfm(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let mut fields = Vec::new();
    let mut pos = 0;
    while fields.len() < 4 {
        while pos < b.len() && b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let s = pos;
        while pos < b.len() && !b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        fields.push(std::str::from_utf8(&b[s..pos])?.to_string());
    }
    pos += 1;
    ensure!(
        fields[0] == "Pf",
        "{}: only single-channel PFM (Pf) depth",
        path.display()
    );
    let (w, h): (usize, usize) = (fields[1].parse()?, fields[2].parse()?);
    let scale: f32 = fields[3].parse()?;
    let data = &b[pos..];
    ensure!(data.len() >= w * h * 4, "{}: truncated PFM", path.display());
    let read = |c: &[u8; 4]| {
        if scale < 0.0 {
            f32::from_le_bytes(*c)
        } else {
            f32::from_be_bytes(*c)
        }
    };
    let raw: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .take(w * h)
        .map(read)
        .collect();
    let mut v = vec![0.0; w * h];
    for y in 0..h {
        v[y * w..(y + 1) * w].copy_from_slice(&raw[(h - 1 - y) * w..(h - y) * w]);
    }
    Ok((v, w, h))
}

/// COLMAP dense depth (`W&H&C&` then f32, column-major in `(W, H, C)`).
fn read_colmap_depth(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let mut amps = 0;
    let mut pos = 0;
    while amps < 3 && pos < b.len() {
        if b[pos] == b'&' {
            amps += 1;
        }
        pos += 1;
    }
    let header = std::str::from_utf8(&b[..pos])?;
    let dims: Vec<usize> = header
        .split('&')
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().parse())
        .collect::<Result<_, _>>()?;
    ensure!(
        dims.len() == 3 && dims[2] == 1,
        "{}: depth map must have one channel",
        path.display()
    );
    let (w, h) = (dims[0], dims[1]);
    let v: Vec<f32> = b[pos..]
        .as_chunks::<4>()
        .0
        .iter()
        .take(w * h)
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    ensure!(v.len() == w * h, "{}: truncated depth map", path.display());
    // Column-major (x fastest within a column of the transposed array) is
    // x + W·y, i.e. already row-major [H][W].
    Ok((v, w, h))
}

// ── one view at the training size ───────────────────────────────────────

/// A view resized and cropped to the training size.
#[derive(Debug, Clone)]
pub struct View {
    /// RGB `[3, H, W]` in `[0, 1]`.
    pub rgb: Vec<f32>,
    /// Depth `[H, W]` (0 = none).
    pub depth: Vec<f32>,
    /// Intrinsics at the training size.
    pub k: Mat3,
    /// Camera-from-world.
    pub cam_from_world: [[f32; 4]; 3],
}

/// Where in the scaled image the crop sits: `(0.5, 0.5)` is centered.
pub type CropAt = (f32, f32);

impl Frame {
    /// The scale that covers `(th, tw)`, the scaled size, and the crop offset.
    fn layout(&self, th: usize, tw: usize, at: CropAt) -> (usize, usize, usize, usize) {
        let s = (th as f64 / self.height as f64).max(tw as f64 / self.width as f64);
        let sw = ((self.width as f64 * s).round() as usize).max(tw);
        let sh = ((self.height as f64 * s).round() as usize).max(th);
        let ox = ((sw - tw) as f32 * at.0).round() as usize;
        let oy = ((sh - th) as f32 * at.1).round() as usize;
        (sw, sh, ox, oy)
    }

    /// Load this view scaled to cover `th × tw` (Pillow bicubic for color,
    /// nearest for depth) and cropped at `at`.
    pub fn load(&self, th: usize, tw: usize, at: CropAt) -> Result<View> {
        let img = image::open(&self.image)
            .with_context(|| format!("reading {}", self.image.display()))?
            .to_rgb8();
        let (iw, ih) = (img.width() as usize, img.height() as usize);
        ensure!(
            iw == self.width && ih == self.height,
            "{} is {iw}×{ih} but its intrinsics are for {}×{}",
            self.image.display(),
            self.width,
            self.height
        );
        let (sw, sh, ox, oy) = self.layout(th, tw, at);
        let resized = pil_resize_rgb8_exact(img.as_raw(), iw, ih, sw, sh, Filter::Bicubic);
        let hw = th * tw;
        let mut rgb = vec![0f32; 3 * hw];
        for y in 0..th {
            for x in 0..tw {
                let src = ((y + oy) * sw + (x + ox)) * 3;
                for c in 0..3 {
                    rgb[c * hw + y * tw + x] = resized[src + c] as f32 / 255.0;
                }
            }
        }
        // Pixel centers: u' = s·(u + ½) − ½ − offset, per axis.
        let (sx, sy) = (
            sw as f64 / self.width as f64,
            sh as f64 / self.height as f64,
        );
        let mut k = [[0f32; 3]; 3];
        k[0][0] = (self.k[0][0] * sx) as f32;
        k[0][1] = (self.k[0][1] * sx) as f32;
        k[0][2] = (sx * (self.k[0][2] + 0.5) - 0.5 - ox as f64) as f32;
        k[1][1] = (self.k[1][1] * sy) as f32;
        k[1][2] = (sy * (self.k[1][2] + 0.5) - 0.5 - oy as f64) as f32;
        k[2][2] = 1.0;
        let depth = match &self.depth {
            DepthFile::None => vec![0.0; hw],
            DepthFile::File { path, scale } => {
                let (d, dw, dh) = read_depth(path, *scale)?;
                let mut out = vec![0f32; hw];
                for y in 0..th {
                    // Target pixel → original image pixel → depth-map pixel (nearest).
                    let yi = (y + oy) as f64 + 0.5;
                    let yd = ((yi / sy) * dh as f64 / self.height as f64).floor() as usize;
                    for x in 0..tw {
                        let xi = (x + ox) as f64 + 0.5;
                        let xd = ((xi / sx) * dw as f64 / self.width as f64).floor() as usize;
                        out[y * tw + x] = d[yd.min(dh - 1) * dw + xd.min(dw - 1)];
                    }
                }
                out
            }
        };
        let mut e = [[0f32; 4]; 3];
        for i in 0..3 {
            for j in 0..4 {
                e[i][j] = self.cam_from_world[i][j] as f32;
            }
        }
        Ok(View {
            rgb,
            depth,
            k,
            cam_from_world: e,
        })
    }
}

// ── covisibility ────────────────────────────────────────────────────────

/// Settings of the covisibility graph.
#[derive(Debug, Clone, Copy)]
pub struct CovisOptions {
    /// Long side of the depth grid the overlaps are measured on.
    pub grid: usize,
    /// Relative depth tolerance of a consistent reprojection.
    pub depth_tolerance: f32,
    /// Geometric-mean overlap above which two views are covisible.
    pub threshold: f32,
    /// Candidate partners per view (nearest camera centers); `0` = all.
    pub candidates: usize,
}

impl Default for CovisOptions {
    fn default() -> Self {
        Self {
            grid: 32,
            depth_tolerance: 0.05,
            threshold: 0.25,
            candidates: 64,
        }
    }
}

/// A view's depth on a coarse grid: world points and its own projection.
struct Probe {
    world: Vec<[f64; 3]>,
    k: [[f64; 3]; 3],
    e: [[f64; 4]; 3],
    depth: Vec<f32>,
    w: usize,
    h: usize,
}

impl Probe {
    fn new(f: &Frame, grid: usize) -> Result<Option<Self>> {
        let DepthFile::File { path, scale } = &f.depth else {
            return Ok(None);
        };
        let (d, dw, dh) = read_depth(path, *scale)?;
        let s = grid as f64 / f.width.max(f.height) as f64;
        let (w, h) = (
            ((f.width as f64 * s).round() as usize).max(2),
            ((f.height as f64 * s).round() as usize).max(2),
        );
        let (sx, sy) = (w as f64 / f.width as f64, h as f64 / f.height as f64);
        let mut k = f.k;
        k[0][0] *= sx;
        k[0][1] *= sx;
        k[0][2] = sx * (k[0][2] + 0.5) - 0.5;
        k[1][1] *= sy;
        k[1][2] = sy * (k[1][2] + 0.5) - 0.5;
        let c2w = invert(&f.cam_from_world);
        let mut depth = vec![0f32; w * h];
        let mut world = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let xd = (((x as f64 + 0.5) / sx) * dw as f64 / f.width as f64) as usize;
                let yd = (((y as f64 + 0.5) / sy) * dh as f64 / f.height as f64) as usize;
                let z = d[yd.min(dh - 1) * dw + xd.min(dw - 1)];
                depth[y * w + x] = z;
                if z > 0.0 {
                    let cy = (y as f64 - k[1][2]) / k[1][1];
                    let cx = (x as f64 - k[0][2] - k[0][1] * cy) / k[0][0];
                    let p = [cx * z as f64, cy * z as f64, z as f64];
                    world.push(std::array::from_fn(|i| {
                        c2w[i][0] * p[0] + c2w[i][1] * p[1] + c2w[i][2] * p[2] + c2w[i][3]
                    }));
                }
            }
        }
        Ok(Some(Self {
            world,
            k,
            e: f.cam_from_world,
            depth,
            w,
            h,
        }))
    }

    /// Fraction of `other`'s points landing in this view at a consistent depth.
    fn overlap_from(&self, other: &Probe, tol: f32) -> f32 {
        if other.world.is_empty() {
            return 0.0;
        }
        let mut hit = 0;
        for p in &other.world {
            let c: [f64; 3] = std::array::from_fn(|i| {
                self.e[i][0] * p[0] + self.e[i][1] * p[1] + self.e[i][2] * p[2] + self.e[i][3]
            });
            if c[2] <= 1e-6 {
                continue;
            }
            let u = self.k[0][0] * c[0] / c[2] + self.k[0][1] * c[1] / c[2] + self.k[0][2];
            let v = self.k[1][1] * c[1] / c[2] + self.k[1][2];
            let (x, y) = (u.round(), v.round());
            if x < 0.0 || y < 0.0 || x >= self.w as f64 || y >= self.h as f64 {
                continue;
            }
            let d = self.depth[y as usize * self.w + x as usize] as f64;
            if d > 0.0 && (d - c[2]).abs() <= tol as f64 * d {
                hit += 1;
            }
        }
        hit as f32 / other.world.len() as f32
    }
}

impl Scene {
    /// Compute the covisibility graph (views without depth have no edges).
    pub fn covisibility(&mut self, o: &CovisOptions) -> Result<()> {
        let probes: Vec<Option<Probe>> = self
            .frames
            .iter()
            .map(|f| Probe::new(f, o.grid))
            .collect::<Result<_>>()?;
        let centers: Vec<[f64; 3]> = self
            .frames
            .iter()
            .map(|f| {
                let c = invert(&f.cam_from_world);
                [c[0][3], c[1][3], c[2][3]]
            })
            .collect();
        let n = self.frames.len();
        let mut neighbors = vec![Vec::new(); n];
        for i in 0..n {
            let Some(pi) = &probes[i] else { continue };
            let mut cand: Vec<usize> = (0..n).filter(|&j| j != i && probes[j].is_some()).collect();
            if o.candidates > 0 && cand.len() > o.candidates {
                let d2 = |j: usize| {
                    (0..3)
                        .map(|a| (centers[i][a] - centers[j][a]).powi(2))
                        .sum::<f64>()
                };
                cand.sort_by(|&a, &b| d2(a).total_cmp(&d2(b)));
                cand.truncate(o.candidates);
            }
            for j in cand {
                if j < i && neighbors[j].contains(&i) {
                    neighbors[i].push(j);
                    continue;
                }
                let pj = probes[j].as_ref().expect("filtered");
                let a = pj.overlap_from(pi, o.depth_tolerance);
                let b = pi.overlap_from(pj, o.depth_tolerance);
                if (a * b).sqrt() >= o.threshold {
                    neighbors[i].push(j);
                    if j > i {
                        neighbors[j].push(i);
                    }
                }
            }
        }
        for v in &mut neighbors {
            v.sort_unstable();
            v.dedup();
        }
        self.neighbors = neighbors;
        Ok(())
    }

    /// Edges and the size of the largest connected component.
    pub fn graph_stats(&self) -> (usize, usize) {
        let edges = self.neighbors.iter().map(Vec::len).sum::<usize>() / 2;
        let n = self.frames.len();
        let mut seen = vec![false; n];
        let mut best = 0;
        for s in 0..n {
            if seen[s] {
                continue;
            }
            let mut stack = vec![s];
            seen[s] = true;
            let mut size = 0;
            while let Some(v) = stack.pop() {
                size += 1;
                for &u in &self.neighbors[v] {
                    if !seen[u] {
                        seen[u] = true;
                        stack.push(u);
                    }
                }
            }
            best = best.max(size);
        }
        (edges, best)
    }
}

// ── view sampling ───────────────────────────────────────────────────────

/// How a sample's views are picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Randomized depth-first walk over covisible views (long, chain-like).
    Walk,
    /// Breadth-first growth from a random view (compact, dense).
    Grow,
    /// Random views, random order.
    Random,
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.int(0, i));
    }
}

impl Scene {
    /// `n` views by `strategy`, or `None` when the graph cannot supply them
    /// (try another start or scene).
    pub fn pick(&self, n: usize, strategy: Strategy, rng: &mut Rng) -> Option<Vec<usize>> {
        let total = self.frames.len();
        if total < n {
            return None;
        }
        match strategy {
            Strategy::Random => {
                let mut all: Vec<usize> = (0..total).collect();
                shuffle(&mut all, rng);
                all.truncate(n);
                Some(all)
            }
            Strategy::Walk => {
                let start = rng.int(0, total - 1);
                let mut picked = vec![start];
                let mut on = vec![false; total];
                on[start] = true;
                let mut stack = vec![start];
                while picked.len() < n {
                    let v = *stack.last()?;
                    let mut next: Vec<usize> = self.neighbors[v]
                        .iter()
                        .copied()
                        .filter(|&u| !on[u])
                        .collect();
                    if next.is_empty() {
                        stack.pop();
                        continue;
                    }
                    shuffle(&mut next, rng);
                    on[next[0]] = true;
                    picked.push(next[0]);
                    stack.push(next[0]);
                }
                Some(picked)
            }
            Strategy::Grow => {
                let start = rng.int(0, total - 1);
                let mut picked = vec![start];
                let mut on = vec![false; total];
                on[start] = true;
                while picked.len() < n {
                    let frontier: Vec<usize> = picked
                        .iter()
                        .flat_map(|&v| self.neighbors[v].iter().copied())
                        .filter(|&u| !on[u])
                        .collect();
                    if frontier.is_empty() {
                        return None;
                    }
                    let u = frontier[rng.int(0, frontier.len() - 1)];
                    on[u] = true;
                    picked.push(u);
                }
                Some(picked)
            }
        }
    }

    /// One training sample of the views `idx` at `th × tw`, cropped at random
    /// (`jitter`) or centered.
    pub fn sample(
        &self,
        idx: &[usize],
        th: usize,
        tw: usize,
        jitter: bool,
        rng: &mut Rng,
    ) -> Result<Sample> {
        let g = Geometry {
            frames: idx.len(),
            height: th,
            width: tw,
        };
        let mut s = Sample {
            geometry: g,
            images: Vec::with_capacity(idx.len() * 3 * th * tw),
            depth: Vec::with_capacity(idx.len() * th * tw),
            intrinsics: Vec::with_capacity(idx.len()),
            cam_from_world: Vec::with_capacity(idx.len()),
        };
        for &i in idx {
            let at = if jitter {
                (rng.uniform(), rng.uniform())
            } else {
                (0.5, 0.5)
            };
            let v = self.frames[i].load(th, tw, at)?;
            s.images.extend(v.rgb);
            s.depth.extend(v.depth);
            s.intrinsics.push(v.k);
            s.cam_from_world.push(v.cam_from_world);
        }
        Ok(s)
    }
}

// ── datasets ────────────────────────────────────────────────────────────

/// Sampling settings.
#[derive(Debug, Clone)]
pub struct DatasetOptions {
    /// View counts to draw from (each is one training-graph geometry).
    pub views: Vec<usize>,
    /// Training image size `(H, W)`, multiples of the patch size.
    pub size: (usize, usize),
    /// Weights of walk / grow / random view picking (App. B: 0.4 / 0.4 / 0.2).
    pub mix: [f32; 3],
    /// Random crop placement (else centered).
    pub jitter: bool,
    /// Fewest pixels with depth a sample needs, as a fraction.
    pub min_valid: f32,
    /// Covisibility graph settings.
    pub covis: CovisOptions,
}

impl Default for DatasetOptions {
    fn default() -> Self {
        Self {
            views: vec![4],
            size: (224, 320),
            mix: [0.4, 0.4, 0.2],
            jitter: true,
            min_valid: 0.05,
            covis: CovisOptions::default(),
        }
    }
}

/// Scenes to draw samples from, each in proportion to the square root of
/// its view count.
pub struct Dataset {
    /// Scenes.
    pub scenes: Vec<Scene>,
    /// Settings.
    pub opts: DatasetOptions,
}

impl Dataset {
    /// Open `specs` and build their covisibility graphs.
    pub fn open(specs: &[SceneSpec], opts: DatasetOptions) -> Result<Self> {
        ensure!(!specs.is_empty(), "no scenes");
        ensure!(
            !opts.views.is_empty() && opts.views.iter().all(|&v| v >= 1),
            "views must be ≥ 1"
        );
        let mut scenes = Vec::with_capacity(specs.len());
        for spec in specs {
            let mut s = Scene::open(spec)?;
            s.covisibility(&opts.covis)?;
            scenes.push(s);
        }
        Ok(Self { scenes, opts })
    }

    /// Read `KIND:PATH` specs, one per line (`#` comments), from `path`.
    pub fn read_list(path: &Path) -> Result<Vec<SceneSpec>> {
        std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::parse)
            .collect()
    }

    /// Draw one sample (retrying scenes / starts that cannot supply one).
    pub fn sample(&self, rng: &mut Rng) -> Result<Sample> {
        let weights: Vec<f64> = self
            .scenes
            .iter()
            .map(|s| (s.frames.len() as f64).sqrt())
            .collect();
        let total: f64 = weights.iter().sum();
        let mix_total: f32 = self.opts.mix.iter().sum();
        let (th, tw) = self.opts.size;
        for _ in 0..64 {
            let mut r = rng.uniform() as f64 * total;
            let mut si = 0;
            while si + 1 < weights.len() && r >= weights[si] {
                r -= weights[si];
                si += 1;
            }
            let scene = &self.scenes[si];
            let n = self.opts.views[rng.int(0, self.opts.views.len() - 1)];
            let mut m = rng.uniform() * mix_total;
            let strategy = if m < self.opts.mix[0] {
                Strategy::Walk
            } else {
                m -= self.opts.mix[0];
                if m < self.opts.mix[1] {
                    Strategy::Grow
                } else {
                    Strategy::Random
                }
            };
            let Some(idx) = scene.pick(n, strategy, rng) else {
                continue;
            };
            let s = scene.sample(&idx, th, tw, self.opts.jitter, rng)?;
            let valid = s.depth.iter().filter(|d| **d > 0.0).count() as f32 / s.depth.len() as f32;
            if valid >= self.opts.min_valid {
                return Ok(s);
            }
        }
        bail!(
            "no sample of {:?} views with ≥ {:.0} % depth after 64 tries; check the scenes' depth and covisibility",
            self.opts.views,
            self.opts.min_valid * 100.0
        )
    }

    /// Per-scene `(name, views, covisible edges, largest component)`.
    pub fn summary(&self) -> Vec<(String, usize, usize, usize)> {
        self.scenes
            .iter()
            .map(|s| {
                let (e, c) = s.graph_stats();
                (s.name.clone(), s.frames.len(), e, c)
            })
            .collect()
    }
}

/// Write a scene in this crate's `scene.json` layout (PNG images, 16-bit PNG
/// depth in millimetres) — the conversion target for other datasets.
pub fn write_scene_json(
    dir: &Path,
    frames: &[(Vec<u8>, usize, usize, Vec<f32>, Mat3, [[f32; 4]; 3])],
) -> Result<()> {
    std::fs::create_dir_all(dir.join("rgb"))?;
    std::fs::create_dir_all(dir.join("depth"))?;
    let mut list = Vec::new();
    for (i, (rgb, w, h, depth, k, e)) in frames.iter().enumerate() {
        let img =
            image::RgbImage::from_raw(*w as u32, *h as u32, rgb.clone()).context("rgb size")?;
        img.save(dir.join(format!("rgb/{i:05}.png")))?;
        let d: Vec<u16> = depth
            .iter()
            .map(|v| (v * 1000.0).round().clamp(0.0, 65535.0) as u16)
            .collect();
        let dimg = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(*w as u32, *h as u32, d)
            .context("depth size")?;
        dimg.save(dir.join(format!("depth/{i:05}.png")))?;
        list.push(serde_json::json!({
            "image": format!("rgb/{i:05}.png"),
            "depth": format!("depth/{i:05}.png"),
            "depth_scale": 0.001,
            "K": k,
            "cam_from_world": e,
            "width": w,
            "height": h,
        }));
    }
    std::fs::write(
        dir.join("scene.json"),
        serde_json::to_string_pretty(&serde_json::json!({ "frames": list }))?,
    )?;
    Ok(())
}

/// The fraction of view `i`'s depth points that land in view `j` within
/// `tol` (relative) of `j`'s depth, and how many landed inside `j` — a check
/// of a scene's poses, intrinsics and depth scale (occlusions keep it below
/// 1 even when everything is right).
pub fn reprojection_agreement(s: &Sample, i: usize, j: usize, tol: f32) -> (f32, usize) {
    let g = s.geometry;
    let (w, h) = (g.width, g.height);
    let hw = w * h;
    let (di, dj) = (
        &s.depth[i * hw..(i + 1) * hw],
        &s.depth[j * hw..(j + 1) * hw],
    );
    let (ki, kj) = (s.intrinsics[i], s.intrinsics[j]);
    let (ei, ej) = (s.cam_from_world[i], s.cam_from_world[j]);
    let (mut inside, mut agree) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let z = di[y * w + x];
            if z <= 0.0 {
                continue;
            }
            let cy = (y as f32 - ki[1][2]) / ki[1][1];
            let cx = (x as f32 - ki[0][2] - ki[0][1] * cy) / ki[0][0];
            let c = [cx * z, cy * z, z];
            let world: [f32; 3] =
                std::array::from_fn(|a| (0..3).map(|b| ei[b][a] * (c[b] - ei[b][3])).sum());
            let p: [f32; 3] = std::array::from_fn(|a| {
                (0..3).map(|b| ej[a][b] * world[b]).sum::<f32>() + ej[a][3]
            });
            if p[2] <= 0.0 {
                continue;
            }
            let u = (kj[0][0] * p[0] / p[2] + kj[0][1] * p[1] / p[2] + kj[0][2]).round();
            let v = (kj[1][1] * p[1] / p[2] + kj[1][2]).round();
            if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
                continue;
            }
            let d = dj[v as usize * w + u as usize];
            if d <= 0.0 {
                continue;
            }
            inside += 1;
            if (d - p[2]).abs() <= tol * d {
                agree += 1;
            }
        }
    }
    (
        if inside == 0 {
            0.0
        } else {
            agree as f32 / inside as f32
        },
        inside,
    )
}
