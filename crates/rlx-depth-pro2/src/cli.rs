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

//! `rlx-depth-pro2`: photos, a clip, or a video's frames → depth.

use crate::{DepthPro2, VideoMode};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use std::path::{Path, PathBuf};

const HELP: &str = "rlx-depth-pro2 — Apple Depth Pro 2 metric monocular depth

flags:
  --weights DIR        apple/DepthPro2-{S,B,L,H} directory (config.json + model.safetensors)
  --fov DIR            apple/DepthPro2-focal directory; estimates the focal length
  --image PATH         input photo; repeat for the frames of one clip (same size)
  --frames DIR         a video's frames: the .png / .jpg / .jpeg files in DIR, in name order
  --video MODE         buffered | unbuffered — stream the frames instead of one clip:
                       buffered predicts overlapping clips (a frame also sees later ones),
                       unbuffered predicts each frame as it arrives from the ones before it
  --window N           frames attended together: clip length (buffered) or cache size,
                       the current frame included (unbuffered); default 16
  --overlap N          frames shared by consecutive clips, buffered only; default 4
  --host-cache         unbuffered: round-trip the cache through the host every frame instead
                       of keeping it on the device (the fallback path; for comparison)
  --f-px F             focal length in pixels (skips the estimator)
  --device D           cpu | metal | mlx | wgpu | cuda | vulkan | rocm   (default cpu)
  --out PNG            inverse depth as a 16-bit grayscale PNG (near = bright); frame i of a
                       clip or video goes to PNG with `-i` before the extension
  --dump-depth FILE    depth in meters, f32 little-endian [frames, H, W]";

/// Parse args and run.
pub fn run(args: &[String]) -> Result<()> {
    let mut weights: Option<PathBuf> = None;
    let mut fov: Option<PathBuf> = None;
    let mut images: Vec<PathBuf> = Vec::new();
    let mut frames_dir: Option<PathBuf> = None;
    let mut video: Option<VideoMode> = None;
    let mut window = 16usize;
    let mut overlap = 4usize;
    let mut host_cache = false;
    let mut f_px: Option<f32> = None;
    let mut device = "cpu".to_string();
    let mut out: Option<PathBuf> = None;
    let mut dump: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights = Some(req(args, &mut i)?.into()),
            "--fov" => fov = Some(req(args, &mut i)?.into()),
            "--image" => images.push(req(args, &mut i)?.into()),
            "--frames" => frames_dir = Some(req(args, &mut i)?.into()),
            "--video" => {
                video = Some(match req(args, &mut i)?.as_str() {
                    "buffered" => VideoMode::Buffered,
                    "unbuffered" => VideoMode::Unbuffered,
                    other => bail!("--video: buffered or unbuffered, got {other:?}"),
                })
            }
            "--window" => window = req(args, &mut i)?.parse().context("--window: integer")?,
            "--overlap" => overlap = req(args, &mut i)?.parse().context("--overlap: integer")?,
            "--host-cache" => {
                host_cache = true;
                i += 1;
            }
            "--f-px" => f_px = Some(req(args, &mut i)?.parse().context("--f-px: number")?),
            "--device" => device = req(args, &mut i)?,
            "--out" => out = Some(req(args, &mut i)?.into()),
            "--dump-depth" => dump = Some(req(args, &mut i)?.into()),
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other} (see --help)"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required"))?;
    if let Some(dir) = &frames_dir {
        images.extend(list_frames(dir)?);
    }
    ensure!(!images.is_empty(), "--image or --frames is required");
    let device = parse_standard_device("depth-pro2", &device)?;

    let mut model = DepthPro2::open(&weights, device)?;
    if let Some(f) = &fov {
        model = model.with_fov(f)?;
    }
    model.set_resident_cache(!host_cache);
    let (_, h, w) = load_rgb(&images[0])?;
    let dims = model.model().trunk.dims();
    eprintln!(
        "[rlx-depth-pro2] {} blocks × {} wide, {} frame(s) of {h}×{w} on {device:?}",
        dims.depth,
        dims.embed_dim,
        images.len()
    );
    let mut sink = Sink {
        out,
        frames: images.len(),
        scale: None,
        depth: Vec::new(),
        h,
        w,
        index: 0,
    };
    let t0 = std::time::Instant::now();
    let focal = match video {
        None => {
            let mut rgb = Vec::new();
            for p in &images {
                let (img, ih, iw) = load_rgb(p)?;
                ensure!(
                    (ih, iw) == (h, w),
                    "{}: {ih}×{iw}, the clip's frames are {h}×{w}",
                    p.display()
                );
                rgb.extend_from_slice(&img);
            }
            let pred = model.infer_rgb(&rgb, images.len(), h, w, f_px)?;
            let plane = h * w;
            for f in 0..images.len() {
                let depth = pred
                    .depth
                    .as_ref()
                    .map(|d| d[f * plane..(f + 1) * plane].to_vec());
                sink.frame(&pred.inverse_depth[f * plane..(f + 1) * plane], depth)?;
            }
            pred.focal_px
        }
        Some(mode) => {
            let mut stream = model.stream(window, overlap, f_px, mode)?;
            let mut focal = None;
            for p in &images {
                let (img, ih, iw) = load_rgb(p)?;
                let x = crate::preprocess::normalize_rgb(&img, ih, iw);
                for pred in stream.step(&x, ih, iw)? {
                    focal = pred.focal_px;
                    sink.frame(&pred.inverse_depth, pred.depth)?;
                }
            }
            for pred in stream.flush()? {
                focal = pred.focal_px;
                sink.frame(&pred.inverse_depth, pred.depth)?;
            }
            focal
        }
    };
    let dt = t0.elapsed();
    eprintln!(
        "[rlx-depth-pro2] {} frame(s) in {dt:.2?} ({:.2?} per frame, compiles included)",
        images.len(),
        dt / images.len() as u32
    );
    if let Some(f) = focal {
        eprintln!("[rlx-depth-pro2] focal length {f:.1} px");
    }
    let finite: Vec<f32> = sink
        .depth
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if !finite.is_empty() {
        let mut s = finite;
        s.sort_by(f32::total_cmp);
        eprintln!(
            "[rlx-depth-pro2] depth m: min {:.2}  median {:.2}  max {:.2}",
            s[0],
            s[s.len() / 2],
            s[s.len() - 1]
        );
    }
    if let Some(path) = &dump {
        ensure!(
            sink.depth.len() == images.len() * h * w,
            "--dump-depth needs a focal length: pass --fov or --f-px"
        );
        let bytes: Vec<u8> = sink.depth.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
        eprintln!("[rlx-depth-pro2] wrote {}", path.display());
    }
    Ok(())
}

/// Where predictions go, one frame at a time.
struct Sink {
    out: Option<PathBuf>,
    frames: usize,
    /// One brightness scale for the whole sequence (the first frame's
    /// largest inverse depth), so the PNGs do not flicker.
    scale: Option<f32>,
    depth: Vec<f32>,
    h: usize,
    w: usize,
    index: usize,
}

impl Sink {
    fn frame(&mut self, inverse_depth: &[f32], depth: Option<Vec<f32>>) -> Result<()> {
        if let Some(d) = depth {
            self.depth.extend(d);
        }
        if let Some(path) = &self.out {
            let scale = *self.scale.get_or_insert_with(|| {
                inverse_depth
                    .iter()
                    .copied()
                    .fold(0f32, f32::max)
                    .max(f32::MIN_POSITIVE)
            });
            let px: Vec<u16> = inverse_depth
                .iter()
                .map(|v| ((v / scale).clamp(0.0, 1.0) * 65535.0).round() as u16)
                .collect();
            let img = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(
                self.w as u32,
                self.h as u32,
                px,
            )
            .context("inverse depth buffer")?;
            let target = if self.frames == 1 {
                path.clone()
            } else {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("depth");
                path.with_file_name(format!("{stem}-{}.png", self.index))
            };
            img.save(&target)
                .with_context(|| format!("writing {}", target.display()))?;
        }
        self.index += 1;
        Ok(())
    }
}

/// An image as RGB `u8` HWC, with its height and width.
fn load_rgb(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let img = image::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .to_rgb8();
    let (h, w) = (img.height() as usize, img.width() as usize);
    Ok((img.into_raw(), h, w))
}

/// The image files in `dir`, in name order.
fn list_frames(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg"))
        })
        .collect();
    v.sort();
    ensure!(!v.is_empty(), "no .png / .jpg frames in {}", dir.display());
    Ok(v)
}
