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

//! Video: [`DepthStream`], a port of `depth_pro_2.streaming.DepthStream`.
//!
//! Each frame's prediction is returned once, in order, never revised.
//!
//! - [`VideoMode::Buffered`] predicts clips of `window` frames overlapping by
//!   `overlap`. A frame also sees the frames after it, so it is returned only
//!   once its clip is done; the overlapping frames of consecutive clips are
//!   cross-faded with a linear ramp (no scale fit — its error would build up
//!   over a long video).
//! - [`VideoMode::Unbuffered`] predicts each frame as it arrives. In every
//!   cross-frame block its patches attend to the `window − 1` frames before it
//!   through a key–value cache ([`KvRing`](crate::stream::KvRing)) plus the mean of the visible
//!   frames' class and register tokens.
//!
//! Without a focal length the stream uses the median estimate over the frames
//! so far, kept once `window` estimates are in.

use anyhow::{Result, bail, ensure};
use std::collections::VecDeque;

use crate::DepthPro2;
use crate::fov::median_focal_length_px;

/// How a [`DepthStream`] schedules frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoMode {
    /// Overlapping clips of `window` frames; a frame sees later frames too.
    Buffered,
    /// One frame at a time, attending the `window − 1` frames before it.
    Unbuffered,
}

/// One frame's result.
#[derive(Debug, Clone)]
pub struct FramePrediction {
    /// Focal-normalized inverse depth, `[height, width]`.
    pub inverse_depth: Vec<f32>,
    /// Depth in meters, `[height, width]` (infinite where the inverse depth
    /// is zero); `None` without a focal length.
    pub depth: Option<Vec<f32>>,
    /// The focal length used, in pixels.
    pub focal_px: Option<f32>,
}

/// A session over one video. Open one per video: its recent frames and focal
/// length carry over across [`Self::flush`].
pub struct DepthStream<'m> {
    model: &'m mut DepthPro2,
    window: usize,
    clip: usize,
    overlap: usize,
    f_px: Option<f32>,
    fovs: Vec<[f32; 2]>,
    /// The last `clip` frames, normalized CHW.
    frames: VecDeque<Vec<f32>>,
    /// Predicted, not yet returned.
    held: Vec<Vec<f32>>,
    /// Frames added since the last prediction.
    new: usize,
    size: Option<(usize, usize)>,
    ring: Option<KvRing>,
}

impl<'m> DepthStream<'m> {
    pub(crate) fn new(
        model: &'m mut DepthPro2,
        window: usize,
        overlap: usize,
        f_px: Option<f32>,
        mode: VideoMode,
    ) -> Result<Self> {
        ensure!(window >= 1, "window must be at least 1, got {window}");
        if mode == VideoMode::Buffered && overlap >= window {
            bail!(
                "overlap must be from 0 to window - 1 = {}, got {overlap}",
                window - 1
            );
        }
        let (clip, overlap, ring) = match mode {
            VideoMode::Buffered => (window, overlap, None),
            VideoMode::Unbuffered => (1, 0, Some(KvRing::new(window))),
        };
        Ok(Self {
            model,
            window,
            clip,
            overlap,
            f_px,
            fovs: Vec::new(),
            frames: VecDeque::with_capacity(clip),
            held: Vec::new(),
            new: 0,
            size: None,
            ring,
        })
    }

    /// Add the next normalized frame (CHW, `3 × height × width`); return the
    /// predictions it finishes.
    pub fn step(
        &mut self,
        frame: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<FramePrediction>> {
        ensure!(
            frame.len() == 3 * height * width,
            "step takes one frame 3×{height}×{width}"
        );
        match self.size {
            Some(s) if s != (height, width) => bail!(
                "step takes frames of one size, got {height}×{width} after {}×{}; \
                 open a new stream for frames of another size",
                s.0,
                s.1
            ),
            _ => self.size = Some((height, width)),
        }
        if self.frames.len() == self.clip {
            self.frames.pop_front();
        }
        self.frames.push_back(frame.to_vec());
        self.new += 1;
        if self.held.len() + self.new < self.clip {
            return Ok(Vec::new());
        }
        self.predict(self.frames.len(), self.overlap)
    }

    /// Where the unbuffered cache lives once a frame has gone in: `true` on
    /// the device, `false` round-tripped through the host. `None` for
    /// buffered streams, or before the first frame.
    pub fn cache_on_device(&self) -> Option<bool> {
        let ring = self.ring.as_ref()?;
        if ring.is_empty() && ring.window() > 1 {
            return None;
        }
        Some(ring.host.is_none())
    }

    /// End the video; return the predictions not yet returned.
    pub fn flush(&mut self) -> Result<Vec<FramePrediction>> {
        if self.new == 0 {
            // The frames held come from a full clip, so the focal length is set.
            return Ok(self.emit(self.held.len(), self.f_px));
        }
        // With overlap, the last clip is pulled back to a full window over
        // frames already returned.
        let length = if self.overlap > 0 {
            self.frames.len()
        } else {
            self.new
        };
        self.predict(length, 0)
    }

    /// Predict the last `length` frames; return those finished, all but the
    /// last `keep`.
    fn predict(&mut self, length: usize, keep: usize) -> Result<Vec<FramePrediction>> {
        let (h, w) = self.size.expect("a frame was added");
        let plane = h * w;
        let frames: Vec<&Vec<f32>> = self
            .frames
            .iter()
            .skip(self.frames.len() - length)
            .collect();
        let mut clip = Vec::with_capacity(length * 3 * plane);
        for f in &frames {
            clip.extend_from_slice(f);
        }
        let inverse_depth = match self.ring.as_mut() {
            Some(ring) => self.model.predict_cached(&clip, h, w, ring)?,
            None => self.model.predict_inverse_depth(&clip, length, h, w)?,
        };
        let f_px = self.focal_length(&clip, length, h, w)?;

        // Drop the frames already returned.
        let skip = length - self.held.len() - self.new;
        let mut fresh: Vec<Vec<f32>> = inverse_depth
            .chunks_exact(plane)
            .skip(skip)
            .map(<[f32]>::to_vec)
            .collect();
        let held = self.held.len();
        self.new = 0;
        if held > 0 {
            for (i, (prev, next)) in self.held.iter_mut().zip(&fresh).enumerate() {
                let r = blend_ramp(held, i);
                for (p, n) in prev.iter_mut().zip(next) {
                    *p = r * *p + (1.0 - r) * n;
                }
            }
        }
        self.held.extend(fresh.drain(held..));
        Ok(self.emit(self.held.len() - keep, f_px))
    }

    /// The focal length given, else the median estimate so far, kept once a
    /// window's worth of estimates is in.
    fn focal_length(
        &mut self,
        clip: &[f32],
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<Option<f32>> {
        if self.f_px.is_some() || !self.model.has_fov() {
            return Ok(self.f_px);
        }
        self.fovs
            .extend(self.model.fov_degrees(clip, frames, h, w)?);
        let f = median_focal_length_px(&self.fovs, h, w);
        if self.fovs.len() >= self.window {
            self.f_px = Some(f);
        }
        Ok(Some(f))
    }

    /// Return the first `count` held predictions, with depth from `f_px`.
    fn emit(&mut self, count: usize, f_px: Option<f32>) -> Vec<FramePrediction> {
        let width = self.size.map_or(1, |s| s.1) as f32;
        self.held
            .drain(..count)
            .map(|inverse_depth| FramePrediction {
                depth: f_px.map(|f| inverse_depth.iter().map(|&v| f / (width * v)).collect()),
                inverse_depth,
                focal_px: f_px,
            })
            .collect()
    }
}

/// `blend_ramp(len)[i]`: weights from 1 to 0 across `len` frames, endpoints
/// excluded so the seam has no step (`torch.linspace(1, 0, len + 2)[1:-1]`,
/// in torch's two-sided f32 fill).
fn blend_ramp(len: usize, i: usize) -> f32 {
    let steps = len + 2;
    let step = -1.0f32 / (steps - 1) as f32;
    let j = i + 1;
    if j < steps / 2 {
        1.0 + j as f32 * step
    } else {
        0.0 - (steps - 1 - j) as f32 * step
    }
}

/// The unbuffered key–value cache's bookkeeping. The cache itself is the
/// cached graph's rolling `ring_*` buffers (see
/// [`DepthModel::build_cached`](crate::depth::DepthModel::build_cached)),
/// bound as device-resident handles that each run refreshes in place; this
/// tracks how many slots are filled and, where a backend cannot hold
/// handles, the host copy fed in and read back every frame.
#[derive(Debug, Clone)]
pub struct KvRing {
    window: usize,
    /// Previous frames in the cache, at most `window − 1`.
    have: usize,
    /// The ring buffers, in [`crate::depth::ring_names`] order, when they
    /// live on the host.
    pub(crate) host: Option<Vec<Vec<f32>>>,
}

impl KvRing {
    /// An empty cache of `window` frames, the current one included.
    pub fn new(window: usize) -> Self {
        Self {
            window,
            have: 0,
            host: None,
        }
    }

    /// The window, the current frame included.
    pub fn window(&self) -> usize {
        self.window
    }

    /// Previous frames currently cached.
    pub fn len(&self) -> usize {
        self.have
    }

    /// Whether no frame is cached yet (a stream's start: the ring buffers
    /// must be zeroed).
    pub fn is_empty(&self) -> bool {
        self.have == 0
    }

    /// `"mask"` and `"inv_count"` for the next frame, given `np` prefix and
    /// `n` patch tokens: the empty slots are the first ones.
    pub(crate) fn step_inputs(&self, np: usize, n: usize) -> [(String, Vec<f32>); 2] {
        let empty = self.window - 1 - self.have;
        let mut mask = vec![1f32; np + self.window * n];
        for m in &mut mask[np..np + empty * n] {
            *m = 0.0;
        }
        [
            ("mask".to_string(), mask),
            ("inv_count".to_string(), vec![1.0 / (self.have + 1) as f32]),
        ]
    }

    /// Record that a frame went into the cache.
    pub(crate) fn advance(&mut self) {
        self.have = (self.have + 1).min(self.window - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_matches_torch_linspace() {
        // linspace(1, 0, 5)[1:-1] = [0.75, 0.5, 0.25]
        let r: Vec<f32> = (0..3).map(|i| blend_ramp(3, i)).collect();
        assert_eq!(r, vec![0.75, 0.5, 0.25]);
        assert_eq!(blend_ramp(1, 0), 0.5);
    }

    #[test]
    fn ring_masks_the_leading_empty_slots() {
        let (np, n) = (2, 3);
        let mut ring = KvRing::new(3);
        let step = |r: &KvRing| r.step_inputs(np, n);
        // No past: prefix, two empty slots, current.
        let [mask, count] = step(&ring);
        assert_eq!(mask.1, [1., 1., 0., 0., 0., 0., 0., 0., 1., 1., 1.]);
        assert_eq!(count.1, vec![1.0]);
        ring.advance();
        // One past frame: it is the newest, the last slot.
        assert_eq!(
            step(&ring)[0].1,
            [1., 1., 0., 0., 0., 1., 1., 1., 1., 1., 1.]
        );
        ring.advance();
        ring.advance();
        assert_eq!(ring.len(), 2, "capped at window − 1");
        let [mask, count] = step(&ring);
        assert_eq!(mask.1, vec![1.0; np + 3 * n]);
        assert_eq!(count.1, vec![1.0 / 3.0]);
    }
}
