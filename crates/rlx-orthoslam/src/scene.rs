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

//! Scene inputs (port of OrthoSLAM `input.py`, `images.py`,
//! `sensor_stream.py` and `matching.py`): camera intrinsics, the north-up
//! orthophoto and its pose-guided crops, numbered frames and the prepared
//! sensor stream.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

use crate::flexglue::Rgb;
use crate::image::Gray;
use crate::imu::ImuData;
use crate::lie::{Mat3, Vec2, Vec3};
use crate::npz;

pub fn camera_matrix(j: &Value) -> Result<(Mat3, (usize, usize))> {
    let f = |k: &str| {
        j[k].as_f64()
            .ok_or_else(|| anyhow!("intrinsics without {k}"))
    };
    let k = Mat3::new(
        f("fx")?,
        0.0,
        f("cx")?,
        0.0,
        f("fy")?,
        f("cy")?,
        0.0,
        0.0,
        1.0,
    );
    let w = j["width"].as_u64().unwrap_or(0) as usize;
    let h = j["height"].as_u64().unwrap_or(0) as usize;
    Ok((k, (w, h)))
}

/// A north-up orthophoto with square pixels in a projected metric CRS.
pub struct Orthophoto {
    pub rgb: Rgb,
    pub left: f64,
    pub top: f64,
    pub gsd: f64,
}

impl Orthophoto {
    /// Prepared map: an image file plus `bounds` `[left, bottom, right, top]` and `gsd`.
    pub fn from_image(path: &Path, bounds: [f64; 4], gsd: f64) -> Result<Self> {
        let img = image::open(path)
            .with_context(|| format!("reading orthophoto {}", path.display()))?
            .to_rgb8();
        Ok(Self {
            rgb: Rgb {
                w: img.width() as usize,
                h: img.height() as usize,
                data: img.into_raw(),
            },
            left: bounds[0],
            top: bounds[3],
            gsd,
        })
    }

    /// GeoTIFF with `ModelPixelScale` + `ModelTiepoint` (north-up, square).
    /// The CRS itself is not checked: it must be projected and in meters.
    pub fn from_geotiff(path: &Path) -> Result<Self> {
        use tiff::decoder::{Decoder, DecodingResult};
        use tiff::tags::Tag;
        let file =
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut dec = Decoder::new(std::io::BufReader::new(file))?
            .with_limits(tiff::decoder::Limits::unlimited());
        let scale = dec
            .get_tag_f64_vec(Tag::ModelPixelScaleTag)
            .context("GeoTIFF without ModelPixelScaleTag")?;
        let tie = dec
            .get_tag_f64_vec(Tag::ModelTiepointTag)
            .context("GeoTIFF without ModelTiepointTag")?;
        ensure!(
            scale.len() >= 2 && tie.len() >= 6,
            "malformed GeoTIFF georeferencing"
        );
        ensure!(
            scale[0] > 0.0 && (scale[0] - scale[1]).abs() <= 1e-9 * scale[0],
            "expected square north-up pixels, got scale {:?}",
            &scale[..2]
        );
        if let Ok(t) = dec.get_tag_f64_vec(Tag::ModelTransformationTag) {
            ensure!(
                t.len() >= 6 && t[1] == 0.0 && t[4] == 0.0,
                "rotated GeoTIFF transforms are not supported"
            );
        }
        let (w, h) = dec.dimensions()?;
        let color = dec.colortype()?;
        let data = match dec.read_image()? {
            DecodingResult::U8(v) => v,
            _ => bail!("expected an 8-bit orthophoto"),
        };
        let channels = data.len() / (w as usize * h as usize);
        ensure!(channels >= 3, "expected an RGB orthophoto, got {color:?}");
        let rgb: Vec<u8> = data
            .chunks_exact(channels)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let gsd = scale[0];
        Ok(Self {
            rgb: Rgb {
                w: w as usize,
                h: h as usize,
                data: rgb,
            },
            left: tie[3] - tie[0] * gsd,
            top: tie[4] + tie[1] * gsd,
            gsd,
        })
    }

    /// Similarity crop: crop pixel `(u, v)` -> world `XY = A (u, v, 1)`; the
    /// crop's `+u` axis points along world heading `yaw`.
    pub fn crop(
        &self,
        center: Vec2,
        yaw: f64,
        half_w: f64,
        half_h: f64,
        out_w: usize,
    ) -> (Rgb, [[f64; 3]; 2]) {
        let out_h = (out_w as f64 * half_h / half_w).round().max(1.0) as usize;
        let s = 2.0 * half_w / out_w as f64;
        let (c, sn) = (yaw.cos(), yaw.sin());
        let (ex, ey) = (Vec2::new(c, sn), Vec2::new(sn, -c));
        let o = center - half_w * ex - half_h * ey;
        let a = [[s * ex.x, s * ey.x, o.x], [s * ex.y, s * ey.y, o.y]];
        let mut data = vec![0u8; out_w * out_h * 3];
        let src = &self.rgb;
        for v in 0..out_h {
            for u in 0..out_w {
                let x = a[0][0] * u as f64 + a[0][1] * v as f64 + a[0][2];
                let y = a[1][0] * u as f64 + a[1][1] * v as f64 + a[1][2];
                let col = (x - self.left) / self.gsd - 0.5;
                let row = (self.top - y) / self.gsd - 0.5;
                let (c0, r0) = (col.floor(), row.floor());
                let (fx, fy) = (col - c0, row - r0);
                let (c0, r0) = (c0 as i64, r0 as i64);
                for ch in 0..3 {
                    let px = |cc: i64, rr: i64| -> f64 {
                        if cc < 0 || rr < 0 || cc >= src.w as i64 || rr >= src.h as i64 {
                            0.0
                        } else {
                            src.data[(rr as usize * src.w + cc as usize) * 3 + ch] as f64
                        }
                    };
                    let val = (1.0 - fy) * ((1.0 - fx) * px(c0, r0) + fx * px(c0 + 1, r0))
                        + fy * ((1.0 - fx) * px(c0, r0 + 1) + fx * px(c0 + 1, r0 + 1));
                    data[(v * out_w + u) * 3 + ch] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        (
            Rgb {
                w: out_w,
                h: out_h,
                data,
            },
            a,
        )
    }

    /// Crop around the footprint on a plane `agl` below the camera
    /// (`crop_from_estimate`, margin 1.3).
    pub fn crop_from_estimate(
        &self,
        k: &Mat3,
        r: &Mat3,
        cxy: Vec2,
        agl: f64,
        wh: (usize, usize),
        pad_m: f64,
        out_w: usize,
    ) -> (Rgb, [[f64; 3]; 2]) {
        let (center, yaw, hw, hh) = estimate_crop(k, r, cxy, agl, wh, 1.3, pad_m);
        self.crop(center, yaw, hw, hh, out_w)
    }
}

/// Center, yaw and half extents of the projected footprint.
pub fn estimate_crop(
    k: &Mat3,
    r: &Mat3,
    cxy: Vec2,
    agl: f64,
    (w, h): (usize, usize),
    margin: f64,
    pad_m: f64,
) -> (Vec2, f64, f64, f64) {
    let (wf, hf) = (w as f64, h as f64);
    let cols = ((64.0 * wf / hf).sqrt() as usize).max(2);
    let rows = (64 / cols).max(2);
    let kinv = k.try_inverse().unwrap_or_else(Mat3::identity);
    let mut pts = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            let x = (wf - 1.0) * i as f64 / (cols - 1) as f64;
            let y = (hf - 1.0) * j as f64 / (rows - 1) as f64;
            let d = r * (kinv * Vec3::new(x, y, 1.0));
            if d.z < -0.05 {
                let t = (agl / -d.z).min(6.0 * agl);
                pts.push(cxy + t * d.xy());
            }
        }
    }
    if pts.len() < 4 {
        let s = 1.5 * agl.max(30.0);
        pts = vec![
            cxy + Vec2::new(-s, -s),
            cxy + Vec2::new(s, -s),
            cxy + Vec2::new(s, s),
            cxy + Vec2::new(-s, s),
        ];
    }
    let fwd = r * Vec3::x();
    let yaw = fwd.y.atan2(fwd.x);
    let ctr = pts.iter().fold(Vec2::zeros(), |a, p| a + p) / pts.len() as f64;
    let (c, s) = (yaw.cos(), yaw.sin());
    let (mut mx, mut my) = (0f64, 0f64);
    for p in &pts {
        let d = p - ctr;
        mx = mx.max((c * d.x + s * d.y).abs());
        my = my.max((s * d.x - c * d.y).abs());
    }
    (ctr, yaw, margin * mx + pad_m, margin * my + pad_m)
}

/// Frames as numbered images `NNNNNN.<ext>` in a directory.
pub struct FrameSource {
    dir: PathBuf,
    ext: String,
}

impl FrameSource {
    pub fn new(dir: &Path, ext: Option<&str>) -> Result<Self> {
        let ext = match ext {
            Some(e) => e.trim_start_matches('.').to_string(),
            None => std::fs::read_dir(dir)
                .with_context(|| format!("reading frame directory {}", dir.display()))?
                .filter_map(|f| f.ok()?.path().extension()?.to_str().map(str::to_lowercase))
                .find(|e| matches!(e.as_str(), "jpg" | "jpeg" | "png"))
                .ok_or_else(|| anyhow!("no numbered .jpg/.png frames in {}", dir.display()))?,
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            ext,
        })
    }

    pub fn frame(&self, i: i64) -> Result<Rgb> {
        let p = self.dir.join(format!("{i:06}.{}", self.ext));
        let img = image::open(&p)
            .with_context(|| format!("reading frame {}", p.display()))?
            .to_rgb8();
        Ok(Rgb {
            w: img.width() as usize,
            h: img.height() as usize,
            data: img.into_raw(),
        })
    }
}

/// Half-resolution grayscale (`cv2.resize(INTER_AREA, 0.5)` then `RGB2GRAY`).
pub fn tracking_gray(rgb: &Rgb) -> Gray {
    let (w, h) = (rgb.w / 2, rgb.h / 2);
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut c = [0f32; 3];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let i = ((2 * y + dy) * rgb.w + 2 * x + dx) * 3;
                for k in 0..3 {
                    c[k] += rgb.data[i + k] as f32;
                }
            }
            let c = c.map(|v| (v / 4.0).round());
            out[y * w + x] = (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    Gray::new(w, h, out)
}

/// The prepared, calibrated sensor stream (`sensors.npz`).
pub struct SensorStream {
    pub frames: Vec<i64>,
    pub camera_times: Vec<f64>,
    pub imu_times: Vec<f64>,
    /// `[n][gx gy gz ax ay az]` in the IMU frame.
    pub imu: Vec<[f64; 6]>,
    pub altitude: Vec<f64>,
    pub metadata: Value,
    /// IMU-to-camera rotation.
    pub q: Mat3,
    /// gyro density, accel density, gyro bias walk, accel bias walk
    pub noise: [f64; 4],
}

impl SensorStream {
    pub fn load(path: &Path) -> Result<Self> {
        let z = npz::read_npz(path)?;
        let get = |k: &str| {
            z.get(k)
                .ok_or_else(|| anyhow!("{}: missing {k}", path.display()))
        };
        let expected = [
            "frames",
            "camera_times",
            "imu_times",
            "imu",
            "altitude",
            "metadata",
        ];
        ensure!(
            z.keys()
                .all(|k| expected.contains(&k.as_str()) || k == "attitude"),
            "estimator sensor file contains unexpected fields"
        );
        let metadata: Value = serde_json::from_str(get("metadata")?.as_str()?)?;
        let imu_flat = get("imu")?.as_f64()?;
        Self::from_parts(
            get("frames")?.as_f64()?.iter().map(|v| *v as i64).collect(),
            get("camera_times")?.as_f64()?,
            get("imu_times")?.as_f64()?,
            imu_flat.as_chunks::<6>().0.to_vec(),
            get("altitude")?.as_f64()?,
            metadata,
        )
    }

    /// A stream from its channels, with the checks of `SensorStream.__init__`.
    pub fn from_parts(
        frames: Vec<i64>,
        camera_times: Vec<f64>,
        imu_times: Vec<f64>,
        imu: Vec<[f64; 6]>,
        altitude: Vec<f64>,
        metadata: Value,
    ) -> Result<Self> {
        let increasing = |v: &[f64]| v.windows(2).all(|w| w[1] > w[0]);
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        ensure!(
            frames.len() >= 2
                && frames.windows(2).all(|w| w[1] - w[0] == 1)
                && camera_times.len() == frames.len()
                && altitude.len() == frames.len()
                && imu_times.len() >= 3
                && imu.len() == imu_times.len()
                && finite(&camera_times)
                && finite(&imu_times)
                && finite(&altitude)
                && imu.iter().flatten().all(|x| x.is_finite())
                && increasing(&camera_times)
                && increasing(&imu_times)
                && imu_times[0] <= camera_times[0]
                && imu_times[imu_times.len() - 1] >= camera_times[camera_times.len() - 1],
            "invalid or incomplete sensor stream"
        );
        ensure!(
            metadata["schema"] == "orthostereo_sensors_v1"
                && metadata["admitted_to_estimator"].as_bool() == Some(true),
            "sensor file has not passed its preparation checks"
        );
        let m3 = |v: &Value| -> Result<Mat3> {
            let rows: Vec<f64> = v
                .as_array()
                .ok_or_else(|| anyhow!("expected a 3x3 matrix"))?
                .iter()
                .flat_map(|r| r.as_array().into_iter().flatten().filter_map(Value::as_f64))
                .collect();
            ensure!(rows.len() == 9, "expected a 3x3 matrix");
            Ok(Mat3::from_row_slice(&rows))
        };
        let noise: Vec<f64> = metadata["imu_noise"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        ensure!(noise.len() == 4, "metadata.imu_noise needs 4 values");
        Ok(Self {
            frames,
            camera_times,
            imu_times,
            imu,
            altitude,
            q: m3(&metadata["R_imu_to_camera"])?,
            noise: [noise[0], noise[1], noise[2], noise[3]],
            metadata,
        })
    }

    pub fn index(&self, frame: i64) -> Result<usize> {
        let i = frame - self.frames[0];
        ensure!(
            i >= 0 && (i as usize) < self.frames.len(),
            "frame {frame} outside the sensor stream"
        );
        Ok(i as usize)
    }

    pub fn time(&self, frame: i64) -> Result<f64> {
        Ok(self.camera_times[self.index(frame)?])
    }

    /// Camera-to-world tilt from the mean accelerometer of the last second
    /// (yaw arbitrary), like `gravity_attitude`.
    pub fn gravity_attitude(&self, frame: i64) -> Result<Mat3> {
        let t = self.time(frame)?;
        let mut acc = Vec3::zeros();
        let mut n = 0;
        for (ti, s) in self.imu_times.iter().zip(&self.imu) {
            if *ti <= t && *ti >= t - 1.0 {
                acc += Vec3::new(s[3], s[4], s[5]);
                n += 1;
            }
        }
        if n == 0 {
            let i = self.imu_times.partition_point(|x| *x <= t);
            ensure!(i > 0, "no causal accelerometer sample for frame {frame}");
            let s = self.imu[i - 1];
            acc = Vec3::new(s[3], s[4], s[5]);
        }
        let up = (self.q * acc.normalize()).normalize();
        let target = Vec3::z();
        let cross = up.cross(&target);
        let (sine, cosine) = (cross.norm(), up.dot(&target).clamp(-1.0, 1.0));
        if sine < 1e-12 {
            return Ok(if cosine > 0.0 {
                Mat3::identity()
            } else {
                Mat3::from_diagonal(&Vec3::new(1.0, -1.0, -1.0))
            });
        }
        let k = crate::lie::hat(&cross);
        Ok(Mat3::identity() + k + k * k * ((1.0 - cosine) / (sine * sine)))
    }

    /// IMU samples in `(t0, t1]`, rotated into the camera frame.
    pub fn imu_between(&self, t0: f64, t1: f64) -> Vec<ImuData> {
        let lo = self.imu_times.partition_point(|x| *x <= t0);
        let hi = self.imu_times.partition_point(|x| *x <= t1);
        (lo..hi)
            .map(|i| {
                let s = self.imu[i];
                ImuData {
                    t_ns: (self.imu_times[i] * 1e9).round() as i64,
                    gyro: self.q * Vec3::new(s[0], s[1], s[2]),
                    accel: self.q * Vec3::new(s[3], s[4], s[5]),
                }
            })
            .collect()
    }
}

/// A prepared scene directory (`meta.json`, `intrinsics.json`, orthophoto,
/// `sensors.npz`, `images/`).
pub struct Scene {
    pub root: PathBuf,
    pub k: Mat3,
    pub size: (usize, usize),
    pub meta: Value,
}

impl Scene {
    pub fn open(root: &Path) -> Result<Self> {
        let read = |n: &str| -> Result<Value> {
            Ok(serde_json::from_str(
                &std::fs::read_to_string(root.join(n)).with_context(|| format!("reading {n}"))?,
            )?)
        };
        let meta = read("meta.json")?;
        let intr = read("intrinsics.json")?;
        let (k, (w, h)) = camera_matrix(&intr)?;
        let size = (
            if w > 0 {
                w
            } else {
                meta["width"].as_u64().unwrap_or(0) as usize
            },
            if h > 0 {
                h
            } else {
                meta["height"].as_u64().unwrap_or(0) as usize
            },
        );
        Ok(Self {
            root: root.to_path_buf(),
            k,
            size,
            meta,
        })
    }

    /// The scene's orthophoto: the newest true orthophoto, else any.
    pub fn orthophoto(&self) -> Result<Orthophoto> {
        self.orthophoto_kind("true", None)
    }

    /// `select_dop`: the newest orthophoto of `kind` (`true`, `standard` or
    /// `any`) and optional `year`; `true`/`standard` fall back to the newest
    /// of any kind when none exists and no year is requested.
    pub fn orthophoto_kind(&self, kind: &str, year: Option<i64>) -> Result<Orthophoto> {
        ensure!(
            matches!(kind, "true" | "standard" | "any"),
            "orthophoto kind must be true, standard or any"
        );
        let mut entries: Vec<&Value> = self.meta["dops"]
            .as_object()
            .map(|m| m.values().collect())
            .unwrap_or_default();
        entries.sort_by_key(|e| e["year"].as_i64().unwrap_or(0));
        if let Some(y) = year {
            entries.retain(|e| e["year"].as_i64() == Some(y));
            ensure!(
                !entries.is_empty(),
                "requested orthophoto year {y} is unavailable"
            );
        }
        let subset: Vec<&Value> = entries
            .iter()
            .copied()
            .filter(|e| e["is_truedop"].as_bool().unwrap_or(false) == (kind == "true"))
            .collect();
        if kind != "any" && !subset.is_empty() {
            entries = subset;
        } else if kind != "any" && year.is_some() {
            bail!(
                "orthophoto year {} is not of the requested kind {kind}",
                year.unwrap()
            );
        }
        let e = *entries
            .last()
            .ok_or_else(|| anyhow!("meta.json lists no orthophoto (dops)"))?;
        let b: Vec<f64> = e["bounds"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        ensure!(b.len() == 4, "orthophoto entry without bounds");
        let gsd = e["gsd"]
            .as_f64()
            .ok_or_else(|| anyhow!("orthophoto entry without gsd"))?;
        let file = e["file"]
            .as_str()
            .ok_or_else(|| anyhow!("orthophoto entry without file"))?;
        Orthophoto::from_image(&self.root.join(file), [b[0], b[1], b[2], b[3]], gsd)
    }

    pub fn frames(&self) -> Result<FrameSource> {
        let dir = self.meta["image_source_dir"]
            .as_str()
            .map(PathBuf::from)
            .unwrap_or_else(|| self.root.join("images"));
        FrameSource::new(&dir, self.meta["image_ext"].as_str())
    }
}
