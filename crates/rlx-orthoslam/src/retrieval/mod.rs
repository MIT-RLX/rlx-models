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

//! Prior-free localization of a frame in the orthophoto (`retrieval/`):
//! DINOv2 VLAD retrieval of map tiles over a range of heights and query
//! rotations, then RoMa v2 matches and a homography to verify the best
//! candidates. The result places the oriented map crop the first pose is
//! fitted in.

pub mod homography;
pub mod index;

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::flexglue::Rgb;
use crate::imgproc::{self, M3};
use crate::lie::{Mat3, Vec2};
use crate::romav2::{RomaV2, Setting};
use crate::scene::Orthophoto;
pub use index::{Candidate, DopDatabase, ValueExtractor};

/// `DopInitConfig` (the published square-tile VLAD index).
#[derive(Debug, Clone)]
pub struct DopInitConfig {
    pub layer: usize,
    pub input_side: usize,
    pub batch_size: usize,
    pub agl_range_m: (f64, f64),
    pub scale_ratio: f64,
    pub stride: f64,
    pub max_black: f64,
    pub k: usize,
    pub pca_dim: usize,
    pub vocab_tiles: usize,
    pub vocab_desc_per_tile: usize,
    pub vocab_iters: usize,
    pub rotations: usize,
    pub retrieve_k: usize,
    pub verify_k: usize,
    pub nms_iou: f64,
    pub verify_enlarge: f64,
    pub verify_crop_px: usize,
    pub frame_px: usize,
    pub n_matches: usize,
    pub min_certainty: f32,
    pub ransac_px: f64,
    pub ransac_iters: usize,
    pub min_inliers: usize,
    pub min_inlier_ratio: f64,
    pub crop_margin: f64,
    pub seed: u64,
}

impl Default for DopInitConfig {
    fn default() -> Self {
        Self {
            layer: 18,
            input_side: 448,
            batch_size: 16,
            agl_range_m: (100.0, 800.0),
            scale_ratio: 1.5,
            stride: 0.5,
            max_black: 0.3,
            k: 32,
            pca_dim: 512,
            vocab_tiles: 300,
            vocab_desc_per_tile: 300,
            vocab_iters: 50,
            rotations: 12,
            retrieve_k: 50,
            verify_k: 5,
            nms_iou: 0.3,
            verify_enlarge: 2.0,
            verify_crop_px: 640,
            frame_px: 1024,
            n_matches: 2000,
            min_certainty: 0.5,
            ransac_px: 3.0,
            ransac_iters: 5000,
            min_inliers: 100,
            min_inlier_ratio: 0.1,
            crop_margin: 0.15,
            seed: 0,
        }
    }
}

impl DopInitConfig {
    /// Tile sides in meters: the ground extent of the query's central square
    /// at near-nadir over the AGL range, a geometric series (`tile_sides_m`).
    pub fn tile_sides_m(&self, k: &Mat3, wh: (usize, usize)) -> Vec<f64> {
        let (lo, hi) = self.agl_range_m;
        let n = ((hi / lo).ln() / self.scale_ratio.ln()).ceil() as usize + 1;
        (0..n)
            .map(|i| lo * self.scale_ratio.powi(i as i32) * wh.0.min(wh.1) as f64 / k[(0, 0)])
            .collect()
    }

    /// Cache key of the index (map content, camera and configuration).
    pub fn db_key(&self, dop: &Orthophoto, k: &Mat3, wh: (usize, usize)) -> String {
        let mut h = Fnv::default();
        for y in (0..dop.rgb.h).step_by(64) {
            for x in (0..dop.rgb.w).step_by(64) {
                h.write(&dop.rgb.data[(y * dop.rgb.w + x) * 3..(y * dop.rgb.w + x) * 3 + 3]);
            }
        }
        let desc = format!(
            "{}x{} {} {} {} | {:?} {:?} | {} {} {:?} {} {} {} {} {} {} {} {}",
            dop.rgb.w,
            dop.rgb.h,
            dop.gsd,
            dop.left,
            dop.top,
            k.as_slice(),
            wh,
            self.layer,
            self.input_side,
            self.agl_range_m,
            self.scale_ratio,
            self.stride,
            self.max_black,
            self.k,
            self.pca_dim,
            self.vocab_tiles,
            self.vocab_desc_per_tile,
            self.seed
        );
        h.write(desc.as_bytes());
        format!("{:016x}", h.0)
    }
}

/// FNV-1a, a stable content hash for cache keys.
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn write(&mut self, b: &[u8]) {
        for v in b {
            self.0 = (self.0 ^ *v as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// Orthophoto pixel -> world `XY` (`DopRaster.to_world`).
pub fn to_world(dop: &Orthophoto, p: [f64; 2]) -> Vec2 {
    Vec2::new(
        dop.left + (p[0] + 0.5) * dop.gsd,
        dop.top - (p[1] + 0.5) * dop.gsd,
    )
}

/// A verified candidate.
#[derive(Debug, Clone)]
pub struct Verified {
    pub candidate: Candidate,
    pub rotation_deg: f64,
    /// Frame pixel -> orthophoto pixel.
    pub h: Option<M3>,
    pub inliers: usize,
    pub n_matches: usize,
    pub mean_certainty: f64,
}

impl Verified {
    pub fn inlier_ratio(&self) -> f64 {
        self.inliers as f64 / self.n_matches.max(1) as f64
    }
}

/// Outcome of the prior-free localization (`DopInitResult`).
#[derive(Debug, Clone)]
pub struct DopInitResult {
    pub success: bool,
    pub h_frame_to_dop: Option<M3>,
    pub score: f64,
}

impl DopInitResult {
    /// `(center XY, yaw, half_w, half_h)` of a heading-aligned crop
    /// (`oriented_crop`, margin 1.3, 10 m padding).
    pub fn oriented_crop(
        &self,
        dop: &Orthophoto,
        wh: (usize, usize),
    ) -> Option<(Vec2, f64, f64, f64)> {
        let h = self.h_frame_to_dop?;
        let (w, hh) = (wh.0 as f64, wh.1 as f64);
        let grid = [
            [0.0, 0.0],
            [w, 0.0],
            [w, hh],
            [0.0, hh],
            [w / 2.0, hh / 2.0],
            [w, hh / 2.0],
        ];
        let p: Vec<Vec2> = grid
            .iter()
            .map(|g| to_world(dop, imgproc::apply_h(&h, *g)))
            .collect();
        let fwd = p[5] - p[4];
        let yaw = fwd.y.atan2(fwd.x);
        let (c, s) = (yaw.cos(), yaw.sin());
        let ctr = (p[0] + p[1] + p[2] + p[3]) / 4.0;
        let (mut mx, mut my) = (0f64, 0f64);
        for q in &p[..4] {
            let d = q - ctr;
            mx = mx.max((c * d.x + s * d.y).abs());
            my = my.max((s * d.x - c * d.y).abs());
        }
        Some((ctr, yaw, 1.3 * mx + 10.0, 1.3 * my + 10.0))
    }
}

/// The frame scaled to `max_side` and rotated counter-clockwise on a canvas
/// that keeps every pixel; returns the image and frame pixel -> image pixel.
pub fn rotate_frame(frame: &Rgb, angle_deg: f64, max_side: usize) -> (Rgb, M3) {
    let (w, h) = (frame.w as f64, frame.h as f64);
    let s = (max_side as f64 / w.max(h)).min(1.0);
    let size = ((w * s).round() as usize, (h * s).round() as usize);
    let small = if s < 1.0 {
        imgproc::resize_area(frame, size.0, size.1)
    } else {
        frame.clone()
    };
    let sm = imgproc::scale_matrix(size.0 as f64 / w, size.1 as f64 / h);
    let (c, sn) = (angle_deg.to_radians().cos(), angle_deg.to_radians().sin());
    let cw = (size.0 as f64 * c.abs() + size.1 as f64 * sn.abs()).ceil() as usize;
    let ch = (size.0 as f64 * sn.abs() + size.1 as f64 * c.abs()).ceil() as usize;
    let mut a = imgproc::rotation_matrix_2d(
        ((size.0 as f64 - 1.0) / 2.0, (size.1 as f64 - 1.0) / 2.0),
        angle_deg,
        1.0,
    );
    a[0][2] += (cw as f64 - size.0 as f64) / 2.0;
    a[1][2] += (ch as f64 - size.1 as f64) / 2.0;
    (
        imgproc::warp_affine(&small, &a, cw, ch),
        imgproc::mat_mul(&a, &sm),
    )
}

/// Map crop around a tile, enlarged and clipped; returns the image and crop
/// pixel -> orthophoto pixel.
pub fn tile_crop(dop: &Rgb, tile: [usize; 3], enlarge: f64, out_px: usize) -> (Rgb, M3) {
    let (x, y, s) = (tile[0] as f64, tile[1] as f64, tile[2] as f64);
    let half = 0.5 * s * enlarge;
    let (cx, cy) = (x + 0.5 * s, y + 0.5 * s);
    let x0 = ((cx - half) as i64).max(0) as usize;
    let x1 = ((cx + half).ceil() as usize).min(dop.w);
    let y0 = ((cy - half) as i64).max(0) as usize;
    let y1 = ((cy + half).ceil() as usize).min(dop.h);
    let f = out_px as f64 / (x1 - x0).max(y1 - y0) as f64;
    let size = (
        (((x1 - x0) as f64 * f).round() as usize).max(1),
        (((y1 - y0) as f64 * f).round() as usize).max(1),
    );
    let crop = imgproc::resize_area(&imgproc::crop(dop, x0, y0, x1, y1), size.0, size.1);
    let down = imgproc::scale_matrix(
        size.0 as f64 / (x1 - x0) as f64,
        size.1 as f64 / (y1 - y0) as f64,
    );
    let t = imgproc::mat_mul(
        &imgproc::translation(x0 as f64, y0 as f64),
        &imgproc::mat_inv(&down).unwrap_or_else(imgproc::identity),
    );
    (crop, t)
}

/// The frame must map to a convex quadrilateral of the same orientation in
/// front of the plane (`valid_homography`).
pub fn valid_homography(h: &M3, (w, hh): (f64, f64)) -> bool {
    let corners = [[0.0, 0.0], [w, 0.0], [w, hh], [0.0, hh]];
    if !h.iter().flatten().all(|v| v.is_finite()) {
        return false;
    }
    let wz: Vec<f64> = corners
        .iter()
        .map(|c| h[2][0] * c[0] + h[2][1] * c[1] + h[2][2])
        .collect();
    if wz.iter().any(|z| *z <= 0.0) && wz.iter().any(|z| *z >= 0.0) {
        return false;
    }
    let q: Vec<[f64; 2]> = corners.iter().map(|c| imgproc::apply_h(h, *c)).collect();
    (0..4).all(|i| {
        let e0 = [q[(i + 1) % 4][0] - q[i][0], q[(i + 1) % 4][1] - q[i][1]];
        let e1 = [
            q[(i + 2) % 4][0] - q[(i + 1) % 4][0],
            q[(i + 2) % 4][1] - q[(i + 1) % 4][1],
        ];
        e0[0] * e1[1] - e0[1] * e1[0] > 0.0
    })
}

/// RoMa v2 matches of two images at the active setting: pixel positions
/// (integer-centred, as `RomaTurbo.__call__`) and the overlap certainty.
pub fn roma_matches(
    roma: &mut RomaV2,
    a: &Rgb,
    b: &Rgb,
    n: usize,
    rng: &mut StdRng,
) -> Result<RomaMatches> {
    let preds = roma.match_pair(a, b)?;
    let s = RomaV2::sample(&preds, n, rng);
    let mut out = RomaMatches::default();
    for (i, m) in s.matches.iter().enumerate() {
        let pa = RomaV2::to_pixel([m[0], m[1]], a.w, a.h);
        let pb = RomaV2::to_pixel([m[2], m[3]], b.w, b.h);
        out.a.push([pa[0] as f64 - 0.5, pa[1] as f64 - 0.5]);
        out.b.push([pb[0] as f64 - 0.5, pb[1] as f64 - 0.5]);
        out.certainty.push(s.confidence[i]);
        out.trace
            .push((s.precision0[i][0] + s.precision1[i][1]) as f64);
    }
    Ok(out)
}

#[derive(Debug, Clone, Default)]
pub struct RomaMatches {
    pub a: Vec<[f64; 2]>,
    pub b: Vec<[f64; 2]>,
    pub certainty: Vec<f32>,
    /// Trace of each match's precision matrix.
    pub trace: Vec<f64>,
}

/// One candidate: RoMa v2 between the rotated frame and the enlarged tile,
/// confident matches inside the frame, then a homography (`verify_rotation`).
pub fn verify_rotation(
    frame: &Rgb,
    dop: &Rgb,
    cand: &Candidate,
    angle: f64,
    roma: &mut RomaV2,
    cfg: &DopInitConfig,
) -> Result<Verified> {
    let (img, m) = rotate_frame(frame, angle, cfg.frame_px);
    let (crop, t) = tile_crop(dop, cand.tile, cfg.verify_enlarge, cfg.verify_crop_px);
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let r = roma_matches(roma, &img, &crop, cfg.n_matches, &mut rng)?;
    let minv = imgproc::mat_inv(&m).unwrap_or_else(imgproc::identity);
    let (w, h) = (frame.w as f64, frame.h as f64);
    let mut pa = Vec::new();
    let mut pb = Vec::new();
    let mut conf = Vec::new();
    for i in 0..r.a.len() {
        let back = imgproc::apply_h(&minv, r.a[i]);
        if back[0] >= 0.0
            && back[1] >= 0.0
            && back[0] < w
            && back[1] < h
            && r.certainty[i] >= cfg.min_certainty
        {
            pa.push(r.a[i]);
            pb.push(r.b[i]);
            conf.push(r.certainty[i] as f64);
        }
    }
    let mut out = Verified {
        candidate: *cand,
        rotation_deg: angle,
        h: None,
        inliers: 0,
        n_matches: pa.len(),
        mean_certainty: if conf.is_empty() {
            0.0
        } else {
            conf.iter().sum::<f64>() / conf.len() as f64
        },
    };
    if pa.len() < 8 {
        return Ok(out);
    }
    let Some((hm, mask)) =
        homography::find_homography(&pa, &pb, cfg.ransac_px, cfg.ransac_iters, 0.999, &mut rng)
    else {
        return Ok(out);
    };
    let full = imgproc::mat_mul(&imgproc::mat_mul(&t, &hm), &m);
    if !valid_homography(&full, (w, h)) {
        return Ok(out);
    }
    out.h = Some(full);
    out.inliers = mask.iter().filter(|v| **v).count();
    Ok(out)
}

/// Greedy suppression of overlapping tiles (`nms`).
pub fn nms(candidates: &[Candidate], iou: f64, k: usize) -> Vec<Candidate> {
    let mut kept: Vec<Candidate> = Vec::new();
    for c in candidates {
        let [x, y, s] = c.tile.map(|v| v as f64);
        let overlaps = kept.iter().any(|o| {
            let [ox, oy, os] = o.tile.map(|v| v as f64);
            let w = (x + s).min(ox + os) - x.max(ox);
            let h = (y + s).min(oy + os) - y.max(oy);
            let inter = w.max(0.0) * h.max(0.0);
            inter / (s * s + os * os - inter) > iou
        });
        if !overlaps {
            kept.push(*c);
            if kept.len() == k {
                break;
            }
        }
    }
    kept
}

/// Verified candidates ranked by inliers, then mean certainty.
pub fn verify_candidates(
    frame: &Rgb,
    dop: &Rgb,
    candidates: &[Candidate],
    roma: &mut RomaV2,
    cfg: &DopInitConfig,
) -> Result<Vec<Verified>> {
    let mut out = Vec::new();
    for c in nms(candidates, cfg.nms_iou, cfg.verify_k) {
        out.push(verify_rotation(
            frame,
            dop,
            &c,
            c.rotation_deg.rem_euclid(360.0),
            roma,
            cfg,
        )?);
    }
    out.sort_by(|a, b| {
        b.inliers
            .cmp(&a.inliers)
            .then(b.mean_certainty.total_cmp(&a.mean_certainty))
    });
    Ok(out)
}

/// End-to-end: (orthophoto, frame) -> the map region the frame sees, with
/// no pose prior (`DopLocalizer`).
pub struct DopLocalizer {
    pub cfg: DopInitConfig,
    pub dop: std::sync::Arc<Orthophoto>,
    pub k: Mat3,
    pub wh: (usize, usize),
    pub cache_dir: PathBuf,
    pub extractor: ValueExtractor,
    pub db: Option<DopDatabase>,
    /// Retrieval and verification of the last call.
    pub last: Vec<Verified>,
}

impl DopLocalizer {
    pub fn new(
        dop: std::sync::Arc<Orthophoto>,
        k: Mat3,
        wh: (usize, usize),
        cfg: DopInitConfig,
        dinov2: &Path,
        cache_dir: &Path,
        device: rlx_runtime::Device,
    ) -> Result<Self> {
        let extractor = ValueExtractor::load(dinov2, &cfg, device)?;
        Ok(Self {
            cfg,
            dop,
            k,
            wh,
            cache_dir: cache_dir.to_path_buf(),
            extractor,
            db: None,
            last: Vec::new(),
        })
    }

    /// Loads the database of this map and configuration, or builds and caches it.
    pub fn build(&mut self, log: &mut dyn FnMut(&str)) -> Result<()> {
        let path = self
            .cache_dir
            .join(self.cfg.db_key(&self.dop, &self.k, self.wh));
        if path.join("info.json").exists() {
            let db = DopDatabase::load(&path)?;
            log(&format!(
                "database loaded: {}, {} tiles",
                path.display(),
                db.tiles.len()
            ));
            self.db = Some(db);
            return Ok(());
        }
        let sides = self.cfg.tile_sides_m(&self.k, self.wh);
        let db = index::build_database(
            &self.dop.rgb,
            self.dop.gsd,
            &sides,
            &mut self.extractor,
            &self.cfg,
            log,
        )?;
        db.save(&path)?;
        log(&format!(
            "database built in {:.0} s: {}",
            db.info["build_s"].as_f64().unwrap_or(0.0),
            path.display()
        ));
        self.db = Some(db);
        Ok(())
    }

    pub fn retrieve(&mut self, frame: &Rgb) -> Result<Vec<Candidate>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| anyhow!("build() the database first"))?;
        Ok(index::retrieve(frame, db, &mut self.extractor, &self.cfg))
    }

    /// Verification with RoMa v2 (turbo) and the acceptance rules (`_result`).
    pub fn verify(
        &mut self,
        frame: &Rgb,
        candidates: &[Candidate],
        roma: &mut RomaV2,
    ) -> Result<DopInitResult> {
        let prev = roma.use_setting(Setting::Turbo);
        let verified = verify_candidates(frame, &self.dop.rgb, candidates, roma, &self.cfg);
        roma.use_setting(prev);
        self.last = verified?;
        let fail = DopInitResult {
            success: false,
            h_frame_to_dop: None,
            score: 0.0,
        };
        let Some(best) = self.last.first() else {
            return Ok(fail);
        };
        let Some(h) = best.h else { return Ok(fail) };
        let (fw, fh) = (frame.w as f64, frame.h as f64);
        let q: Vec<[f64; 2]> = [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]]
            .iter()
            .map(|c| imgproc::apply_h(&h, *c))
            .collect();
        let lo = [
            q.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
            q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
        ];
        let hi = [
            q.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
            q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
        ];
        let m = self.cfg.crop_margin;
        let (x0, y0) = (
            (lo[0] - m * (hi[0] - lo[0])).max(0.0).floor(),
            (lo[1] - m * (hi[1] - lo[1])).max(0.0).floor(),
        );
        let x1 = (hi[0] + m * (hi[0] - lo[0]))
            .min(self.dop.rgb.w as f64)
            .ceil();
        let y1 = (hi[1] + m * (hi[1] - lo[1]))
            .min(self.dop.rgb.h as f64)
            .ceil();
        let inside = x1 > x0 && y1 > y0;
        let ok = inside
            && best.inliers >= self.cfg.min_inliers
            && best.inlier_ratio() >= self.cfg.min_inlier_ratio;
        Ok(DopInitResult {
            success: ok,
            h_frame_to_dop: Some(h),
            score: best.inliers as f64,
        })
    }

    /// Retrieval then verification of one frame.
    pub fn localize(&mut self, frame: &Rgb, roma: &mut RomaV2) -> Result<DopInitResult> {
        let candidates = self.retrieve(frame)?;
        self.verify(frame, &candidates, roma)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_sides_cover_the_height_range() {
        let cfg = DopInitConfig::default();
        let k = Mat3::new(1000.0, 0.0, 640.0, 0.0, 1000.0, 360.0, 0.0, 0.0, 1.0);
        let s = cfg.tile_sides_m(&k, (1280, 720));
        assert_eq!(s.len(), 7);
        assert!((s[0] - 72.0).abs() < 1e-9);
        assert!(s.last().unwrap() / 0.72 >= 800.0);
    }

    #[test]
    fn homography_validity_and_nms() {
        let id = imgproc::identity();
        assert!(valid_homography(&id, (100.0, 50.0)));
        let flip = [[-1.0, 0.0, 100.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(!valid_homography(&flip, (100.0, 50.0)));
        let c = |x: usize| Candidate {
            tile: [x, 0, 100],
            score: 1.0,
            rotation_deg: 0.0,
        };
        let kept = nms(&[c(0), c(10), c(200), c(300)], 0.3, 5);
        assert_eq!(
            kept.iter().map(|k| k.tile[0]).collect::<Vec<_>>(),
            vec![0, 200, 300]
        );
    }

    #[test]
    fn rotated_frame_keeps_every_pixel() {
        let f = Rgb {
            w: 40,
            h: 20,
            data: vec![255; 40 * 20 * 3],
        };
        let (img, m) = rotate_frame(&f, 30.0, 1024);
        for c in [[0.0, 0.0], [39.0, 0.0], [39.0, 19.0], [0.0, 19.0]] {
            let p = imgproc::apply_h(&m, c);
            assert!(
                p[0] >= -0.5
                    && p[1] >= -0.5
                    && p[0] <= img.w as f64 - 0.5
                    && p[1] <= img.h as f64 - 0.5
            );
        }
    }
}
