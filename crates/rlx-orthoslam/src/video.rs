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

//! Video frames through the `ffmpeg` and `ffprobe` executables (in place
//! of OpenCV's `VideoCapture`): sequential decoding through a pipe, short
//! forward hops by skipping frames and a restart with an input seek
//! otherwise.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::flexglue::Rgb;

/// Frame count, rate and size of a video's first video stream.
#[derive(Debug, Clone, Copy)]
pub struct VideoInfo {
    pub count: usize,
    pub fps: f64,
    pub size: (usize, usize),
}

fn rate(s: &str) -> Option<f64> {
    let (n, d) = s.split_once('/')?;
    let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
    (d > 0.0 && n > 0.0).then(|| n / d)
}

/// `video_info` via `ffprobe` (display size after rotation metadata).
pub fn video_info(path: &Path) -> Result<VideoInfo> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("running ffprobe (install FFmpeg to read video files)")?;
    ensure!(
        out.status.success(),
        "could not open video {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr).trim()
    );
    let j: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let s = &j["streams"][0];
    let (mut w, mut h) = (
        s["width"].as_u64().unwrap_or(0) as usize,
        s["height"].as_u64().unwrap_or(0) as usize,
    );
    let rotation = s["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|d| d["rotation"].as_f64())
        .unwrap_or(0.0);
    if (rotation.abs() - 90.0).abs() < 1.0 || (rotation.abs() - 270.0).abs() < 1.0 {
        std::mem::swap(&mut w, &mut h);
    }
    let fps = s["avg_frame_rate"]
        .as_str()
        .and_then(rate)
        .or_else(|| s["r_frame_rate"].as_str().and_then(rate))
        .unwrap_or(0.0);
    let count = s["nb_frames"]
        .as_str()
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| {
            let d: f64 = s["duration"].as_str()?.parse().ok()?;
            Some((d * fps).round() as usize)
        })
        .unwrap_or(0);
    ensure!(
        count >= 2 && w > 0 && h > 0 && fps.is_finite() && fps > 0.0,
        "could not read video dimensions, length, or rate: {}",
        path.display()
    );
    Ok(VideoInfo {
        count,
        fps,
        size: (w, h),
    })
}

/// Decoded RGB frames of a video by index.
pub struct VideoSource {
    path: PathBuf,
    pub info: VideoInfo,
    decoder: Option<(Child, ChildStdout)>,
    next: usize,
}

impl VideoSource {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            info: video_info(path)?,
            path: path.to_path_buf(),
            decoder: None,
            next: 0,
        })
    }

    fn start(&mut self, i: usize) -> Result<()> {
        self.stop();
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-nostdin"]);
        if i > 0 {
            // an input seek half a frame before the target lands on frame i
            cmd.args(["-ss", &format!("{:.6}", (i as f64 - 0.5) / self.info.fps)]);
        }
        cmd.arg("-i")
            .arg(&self.path)
            .args(["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd
            .spawn()
            .context("running ffmpeg (install FFmpeg to read video files)")?;
        let out = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("ffmpeg without stdout"))?;
        self.decoder = Some((child, out));
        self.next = i;
        Ok(())
    }

    fn stop(&mut self) {
        if let Some((mut child, _)) = self.decoder.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn read_next(&mut self) -> Result<Rgb> {
        let (w, h) = self.info.size;
        let mut data = vec![0u8; w * h * 3];
        let (_, out) = self
            .decoder
            .as_mut()
            .ok_or_else(|| anyhow!("video decoder not started"))?;
        out.read_exact(&mut data)
            .with_context(|| format!("frame {} of {}", self.next, self.path.display()))?;
        self.next += 1;
        Ok(Rgb { w, h, data })
    }

    /// Frame `i` (decoding is sequential where possible).
    pub fn frame(&mut self, i: usize) -> Result<Rgb> {
        if i >= self.info.count {
            bail!(
                "frame {i} is outside the video ({} frames)",
                self.info.count
            );
        }
        let hop = i as i64 - self.next as i64;
        if self.decoder.is_none() || !(0..=8).contains(&hop) {
            self.start(i)?;
        } else {
            for _ in 0..hop {
                self.read_next()?;
            }
        }
        self.read_next()
    }
}

impl Drop for VideoSource {
    fn drop(&mut self) {
        self.stop();
    }
}
