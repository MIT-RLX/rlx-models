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

//! The paper's baselines (`baselines/`). Each adapter runs its upstream
//! system (COLMAP, ORB-SLAM3, VINS-Mono, DROID-SLAM, DPVO, VGGT-SLAM,
//! VidMap, OrthoTrack) as an external program and registers the result to
//! the orthophoto with the shared code here; trajectories use the common
//! `frames`, `C`, `R` format.

pub mod align;
pub mod cli;
pub mod colmap;
pub mod dop;
pub mod image_registration;
pub mod kdtree;
pub mod kume;
pub mod larsson;
pub mod mao;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal_nn;
pub mod odometry;
pub mod orbslam3;
pub mod orthotrack;
#[cfg(feature = "colmap-rs")]
pub mod rlx_matcher;
pub mod rng;
pub mod sift;
pub mod studies;
pub mod upstream;
pub mod vins;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::evaluation::{Trajectory, rows3};
use crate::flexglue::{FlexGlue, MatchOptions, Rgb};
use crate::lie::{Mat3, Vec2, Vec3};
use crate::npz::{self, Array};
use crate::pipeline::Frames;
use crate::romav2::{RomaV2, Setting};
use crate::scene::{Scene, SensorStream};

/// `frames`, `C`, `R` of a trajectory archive.
pub fn trajectory_arrays(t: &Trajectory) -> BTreeMap<String, Array> {
    let mut a = BTreeMap::new();
    a.insert("frames".into(), Array::i64(t.frames.clone()));
    a.insert("C".into(), vec3s(&t.c));
    a.insert("R".into(), mat3s(&t.r));
    a
}

pub fn save_trajectory(path: &Path, t: &Trajectory) -> Result<()> {
    npz::write_npz(path, &trajectory_arrays(t))
}

pub fn vec3s(v: &[Vec3]) -> Array {
    Array::f64(
        &[v.len(), 3],
        v.iter().flat_map(|p| [p.x, p.y, p.z]).collect(),
    )
}

pub fn vec2s(v: &[Vec2]) -> Array {
    Array::f64(&[v.len(), 2], v.iter().flat_map(|p| [p.x, p.y]).collect())
}

pub fn mat3s(v: &[Mat3]) -> Array {
    Array::f64(
        &[v.len(), 3, 3],
        v.iter()
            .flat_map(|m| (0..9).map(move |i| m[(i / 3, i % 3)]))
            .collect(),
    )
}

pub fn mat3_array(m: &Mat3) -> Array {
    Array::f64(&[3, 3], (0..9).map(|i| m[(i / 3, i % 3)]).collect())
}

pub fn matrix_json(m: &Mat3) -> serde_json::Value {
    serde_json::json!(
        (0..3)
            .map(|i| [m[(i, 0)], m[(i, 1)], m[(i, 2)]])
            .collect::<Vec<_>>()
    )
}

/// A coloured point cloud (`xyz`, `rgb`).
#[derive(Debug, Clone, Default)]
pub struct Cloud {
    pub xyz: Vec<Vec3>,
    pub rgb: Vec<[u8; 3]>,
}

impl Cloud {
    pub fn load(path: &Path) -> Result<Self> {
        let a = npz::read_npz(path)?;
        let xyz = rows3(a.get("xyz").context("cloud without xyz")?)?;
        let rgb: Vec<[u8; 3]> = a
            .get("rgb")
            .context("cloud without rgb")?
            .as_f64()?
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [c[0] as u8, c[1] as u8, c[2] as u8])
            .collect();
        ensure!(xyz.len() == rgb.len(), "cloud xyz and rgb differ in length");
        Ok(Self { xyz, rgb })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut a = BTreeMap::new();
        a.insert("xyz".into(), vec3s(&self.xyz));
        a.insert(
            "rgb".into(),
            Array::u8(
                &[self.rgb.len(), 3],
                self.rgb.iter().flatten().copied().collect(),
            ),
        );
        npz::write_npz(path, &a)
    }
}

/// Reads `frames`, `C`, `R` and any extra arrays of an archive.
pub fn load_trajectory(path: &Path) -> Result<(Trajectory, BTreeMap<String, Array>)> {
    let a = npz::read_npz(path)?;
    Ok((Trajectory::from_arrays(&a, "")?, a))
}

pub(crate) fn array_vec3(a: &BTreeMap<String, Array>, k: &str) -> Result<Vec<Vec3>> {
    rows3(a.get(k).with_context(|| format!("missing {k}"))?)
}

/// Correspondences in integer-centred pixels (`RomaTurbo.__call__`).
#[derive(Debug, Clone, Default)]
pub struct PixelMatches {
    pub a: Vec<Vec2>,
    pub b: Vec<Vec2>,
    pub confidence: Vec<f64>,
}

/// An image matcher with the baselines' call convention.
pub trait Matcher {
    fn pair(&mut self, a: &Rgb, b: &Rgb, n: usize) -> Result<PixelMatches>;

    /// Reseeds the sampling (`torch.manual_seed`).
    fn seed(&mut self, seed: u64);
}

/// RoMa v2 turbo (`RomaTurbo`).
pub struct Roma {
    pub model: RomaV2,
    rng: StdRng,
}

impl Roma {
    pub fn load(path: &Path, device: rlx_runtime::Device) -> Result<Self> {
        Ok(Self {
            model: RomaV2::load(path, Setting::Turbo, device)?,
            rng: StdRng::seed_from_u64(0),
        })
    }
}

impl Matcher for Roma {
    fn pair(&mut self, a: &Rgb, b: &Rgb, n: usize) -> Result<PixelMatches> {
        let preds = self.model.match_pair(a, b)?;
        let s = RomaV2::sample(&preds, n, &mut self.rng);
        let mut out = PixelMatches::default();
        for (m, c) in s.matches.iter().zip(&s.confidence) {
            let pa = RomaV2::to_pixel([m[0], m[1]], a.w, a.h);
            let pb = RomaV2::to_pixel([m[2], m[3]], b.w, b.h);
            out.a
                .push(Vec2::new(pa[0] as f64 - 0.5, pa[1] as f64 - 0.5));
            out.b
                .push(Vec2::new(pb[0] as f64 - 0.5, pb[1] as f64 - 0.5));
            out.confidence.push(*c as f64);
        }
        Ok(out)
    }

    fn seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }
}

/// FlexGlue with RoMa's pixel convention (`FlexGlueTurbo`).
pub struct Glue {
    pub model: FlexGlue,
    rng: StdRng,
}

impl Glue {
    pub fn load(path: &Path, device: rlx_runtime::Device) -> Result<Self> {
        Ok(Self {
            model: FlexGlue::load(path, 640, device)?,
            rng: StdRng::seed_from_u64(0),
        })
    }
}

impl Matcher for Glue {
    fn pair(&mut self, a: &Rgb, b: &Rgb, n: usize) -> Result<PixelMatches> {
        let opt = MatchOptions {
            max_num_samples: n,
            ..Default::default()
        };
        let m = self.model.match_pair(a, b, &opt, &mut self.rng)?;
        let mut out = PixelMatches::default();
        for ((p, q), s) in m.kpts0.iter().zip(&m.kpts1).zip(&m.scores) {
            out.a.push(Vec2::new(p[0] as f64 - 0.5, p[1] as f64 - 0.5));
            out.b.push(Vec2::new(q[0] as f64 - 0.5, q[1] as f64 - 0.5));
            out.confidence.push(*s as f64);
        }
        Ok(out)
    }

    fn seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }
}

/// A prepared scene with its sensor stream and frames (`orthoslam.input.Scene`).
pub struct SceneData {
    pub scene: Scene,
    pub stream: SensorStream,
    pub frames: Frames,
}

impl SceneData {
    pub fn open(root: &Path) -> Result<Self> {
        let scene = Scene::open(root)?;
        let stream = SensorStream::load(&root.join("sensors.npz"))?;
        let frames = crate::experiments::scene_frames(&scene)?;
        Ok(Self {
            scene,
            stream,
            frames,
        })
    }

    /// `p_imu_in_camera` of the stream metadata.
    pub fn lever(&self) -> Vec3 {
        meta_vec3(&self.stream.metadata["p_imu_in_camera"])
    }

    /// `gravity_world` of the stream metadata.
    pub fn gravity(&self) -> Vec3 {
        meta_vec3(&self.stream.metadata["gravity_world"])
    }

    /// The dataset name: the scene's grandparent directory.
    pub fn dataset(&self) -> String {
        std::fs::canonicalize(&self.scene.root)
            .unwrap_or_else(|_| self.scene.root.clone())
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub fn name(&self) -> String {
        std::fs::canonicalize(&self.scene.root)
            .unwrap_or_else(|_| self.scene.root.clone())
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// `shift_camera_times`: applies an offline camera-to-IMU time offset.
    pub fn shift_camera_times(&mut self, offset_s: f64) -> Result<()> {
        ensure!(
            offset_s.is_finite() && offset_s.abs() <= 1.0,
            "implausible camera time offset"
        );
        let s = &mut self.stream;
        let first = s.camera_times[0] + offset_s;
        let last = s.camera_times[s.camera_times.len() - 1] + offset_s;
        ensure!(
            s.imu_times[0] <= first && s.imu_times[s.imu_times.len() - 1] >= last,
            "shifted camera interval leaves the IMU recording"
        );
        s.camera_times.iter_mut().for_each(|t| *t += offset_s);
        Ok(())
    }

    /// `K` and size of the frames scaled by `scale` (pixel centres kept).
    pub fn scaled_camera(&self, scale: f64) -> (Mat3, (usize, usize)) {
        let mut k = self.scene.k;
        for i in 0..2 {
            for j in 0..2 {
                k[(i, j)] *= scale;
            }
            k[(i, 2)] = (k[(i, 2)] + 0.5) * scale - 0.5;
        }
        let (w, h) = self.scene.size;
        (
            k,
            (
                (w as f64 * scale).round() as usize,
                (h as f64 * scale).round() as usize,
            ),
        )
    }
}

fn meta_vec3(v: &serde_json::Value) -> Vec3 {
    let f = crate::experiments::floats(v);
    if f.len() == 3 {
        Vec3::new(f[0], f[1], f[2])
    } else {
        Vec3::zeros()
    }
}

/// Saves an RGB image (JPEG quality 95, or PNG by extension).
pub fn save_rgb(img: &Rgb, path: &Path) -> Result<()> {
    let buf = image::RgbImage::from_raw(img.w as u32, img.h as u32, img.data.clone())
        .context("image buffer")?;
    if path.extension().is_some_and(|e| e == "jpg" || e == "jpeg") {
        let file = std::io::BufWriter::new(std::fs::File::create(path)?);
        image::codecs::jpeg::JpegEncoder::new_with_quality(file, 95).encode_image(&buf)?;
    } else {
        buf.save(path)?;
    }
    Ok(())
}

/// Lanczos resize (`PIL.Image.resize(..., LANCZOS)`).
pub fn resize_lanczos(img: &Rgb, w: usize, h: usize) -> Rgb {
    let buf = image::RgbImage::from_raw(img.w as u32, img.h as u32, img.data.clone())
        .expect("image buffer");
    let out = image::imageops::resize(
        &buf,
        w as u32,
        h as u32,
        image::imageops::FilterType::Lanczos3,
    );
    Rgb {
        w,
        h,
        data: out.into_raw(),
    }
}

pub fn load_rgb(path: &Path) -> Result<Rgb> {
    let img = image::open(path)
        .with_context(|| format!("reading {}", path.display()))?
        .to_rgb8();
    Ok(Rgb {
        w: img.width() as usize,
        h: img.height() as usize,
        data: img.into_raw(),
    })
}

/// Luma of an RGB image (OpenCV `COLOR_RGB2GRAY` weights).
pub fn gray(img: &Rgb) -> crate::image::Gray {
    let data = img
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| (0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64).round() as u8)
        .collect();
    crate::image::Gray::new(img.w, img.h, data)
}
