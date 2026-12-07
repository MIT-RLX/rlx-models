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

//! RoMa v2 dense matching on RLX (pinned source
//! `Parskatt/RoMaV2@7151f38`, checkpoint `romav2.pt`), in the low-resolution,
//! one-directional presets OrthoSLAM's startup uses (`turbo`, `fast`, `base`).
//!
//! The networks (DINOv3 descriptor, multi-view matcher with its DPT head,
//! VGG19-BN fine features, convolutional refiners) run as compiled RLX graphs;
//! the warp-dependent steps between them (bilinear `grid_sample`, local
//! correlation, warp and confidence updates) and the balanced sampling run on
//! the host and mirror `romav2.py`, `refiner.py` and `local_correlation.py`.

pub mod graph;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, bail};
use rand::Rng;
use rayon::prelude::*;
use rlx_runtime::{CompiledGraph, Device};

use crate::flexglue::Rgb;
use crate::nn::{self, Weights};
use crate::vit;
use graph::{FEAT, MV_HEAD_DIM, REFINERS};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const ANCHOR: f32 = 512.0;
const REFINE_INIT: f32 = 4.0;
const DESCRIPTOR_LAYERS: [usize; 2] = [11, 17];

/// Inference preset (`RoMaV2.apply_setting`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Setting {
    Turbo,
    Fast,
    Base,
    /// 800 px, a second pass at 1280 px, both directions.
    Precise,
    /// The benchmark presets (`mega1500`, `scannet1500`, `wxbs`, `satast`):
    /// 800 px, 1024 px second pass, both directions, overlap threshold 0.05.
    Benchmark,
}

impl Setting {
    /// The low-resolution (matcher) side.
    pub fn side(self) -> usize {
        match self {
            Setting::Turbo => 320,
            Setting::Fast => 512,
            Setting::Base => 640,
            Setting::Precise | Setting::Benchmark => 800,
        }
    }

    /// The side of the high-resolution refinement pass.
    pub fn hr_side(self) -> Option<usize> {
        match self {
            Setting::Precise => Some(1280),
            Setting::Benchmark => Some(1024),
            _ => None,
        }
    }

    pub fn bidirectional(self) -> bool {
        matches!(self, Setting::Precise | Setting::Benchmark)
    }

    /// Overlaps above this are set to 1.
    pub fn threshold(self) -> Option<f32> {
        (self == Setting::Benchmark).then_some(0.05)
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "turbo" => Setting::Turbo,
            "fast" => Setting::Fast,
            "base" => Setting::Base,
            "precise" => Setting::Precise,
            "mega1500" | "scannet1500" | "wxbs" | "satast" => Setting::Benchmark,
            other => bail!("RoMa v2 setting {other:?}"),
        })
    }
}

/// Dense prediction A -> B on the `h x w` matching grid.
#[derive(Debug, Clone)]
pub struct Preds {
    pub h: usize,
    pub w: usize,
    /// Normalized position in B per cell of A.
    pub warp: Vec<[f32; 2]>,
    /// `sigmoid` of the overlap logit.
    pub overlap: Vec<f32>,
    /// Precision matrix entries `(p00, p10, p11)` in normalized coordinates.
    pub precision: Vec<[f32; 3]>,
    /// B -> A on the same grid when the setting is bidirectional.
    pub backward: Option<Box<Preds>>,
}

/// Balanced samples of [`RomaV2::sample`].
#[derive(Debug, Clone, Default)]
pub struct Sampled {
    /// `(xA, yA, xB, yB)` normalized.
    pub matches: Vec<[f32; 4]>,
    pub confidence: Vec<f32>,
    /// One direction: the rows of the precision matrix, `(p00, p10)` and
    /// `(p10, p11)`. Both directions: the precision in A and in B as
    /// `(p00, p01, p10, p11)` (`sample`'s two returned halves).
    pub precision0: Vec<[f32; 2]>,
    pub precision1: Vec<[f32; 2]>,
    pub precision_a: Vec<[f32; 4]>,
    pub precision_b: Vec<[f32; 4]>,
}

/// Descriptor and matcher of one low resolution.
struct Coarse {
    descriptor: CompiledGraph,
    matcher: CompiledGraph,
}

/// Fine features and refiners of one stage resolution.
struct Fine {
    features: CompiledGraph,
    refiners: Vec<CompiledGraph>,
}

pub struct RomaV2 {
    w: Weights,
    device: Device,
    pub setting: Setting,
    coarse: HashMap<usize, Coarse>,
    fine: HashMap<usize, Fine>,
    /// Per-stage wall time (ms) of the last [`RomaV2::match_pair`].
    pub last_timing_ms: Vec<(&'static str, f64)>,
    /// With `capture`, intermediate tensors of the last match (parity tests).
    pub capture: bool,
    pub captured: HashMap<&'static str, Vec<f32>>,
}

impl RomaV2 {
    pub fn new(w: Weights, setting: Setting, device: Device) -> Result<Self> {
        for key in [
            "f.patch_embed.proj.weight",
            "matcher.mv_vit.projector.weight",
            "matcher.head.scratch.output_conv2.2.weight",
            "refiners.1.warp_head.weight",
            "refiner_features.layers.23.weight",
        ] {
            nn::require(&w, key, "RoMa v2")?;
        }
        Ok(Self {
            w,
            device,
            setting,
            coarse: HashMap::new(),
            fine: HashMap::new(),
            last_timing_ms: Vec::new(),
            capture: false,
            captured: HashMap::new(),
        })
    }

    pub fn load(path: &Path, setting: Setting, device: Device) -> Result<Self> {
        Self::new(Weights::load(path)?, setting, device)
    }

    /// Selects a preset; returns the previous one (`RomaTurbo.use_setting`).
    pub fn use_setting(&mut self, setting: Setting) -> Setting {
        std::mem::replace(&mut self.setting, setting)
    }

    fn coarse(&mut self, s: usize) -> Result<&mut Coarse> {
        if !self.coarse.contains_key(&s) {
            let t = s / 16;
            let (g, p) = vit::dinov3_graph(&self.w, "f.", (s, s), &DESCRIPTOR_LAYERS)?;
            let descriptor = nn::compile(g, p, self.device);
            let (g, p) = graph::matcher_graph(&self.w, (t, t))?;
            let matcher = nn::compile(g, p, self.device);
            self.coarse.insert(
                s,
                Coarse {
                    descriptor,
                    matcher,
                },
            );
        }
        Ok(self.coarse.get_mut(&s).unwrap())
    }

    fn fine(&mut self, s: usize) -> Result<&mut Fine> {
        if !self.fine.contains_key(&s) {
            let (g, p) = graph::features_graph(&self.w, (s, s))?;
            let features = nn::compile(g, p, self.device);
            let mut refiners = Vec::new();
            for spec in &REFINERS {
                let n = s / spec.patch;
                let (g, p) = graph::refiner_graph(&self.w, spec, (n, n))?;
                refiners.push(nn::compile(g, p, self.device));
            }
            self.fine.insert(s, Fine { features, refiners });
        }
        Ok(self.fine.get_mut(&s).unwrap())
    }

    /// `[3, s, s]` input in `[0, 1]`: antialiased bicubic resize
    /// (`F.interpolate(..., mode="bicubic", antialias=True)`).
    pub fn resize_input(img: &Rgb, s: usize) -> Vec<f32> {
        let mx = aa_matrix(img.w, s, true);
        let my = aa_matrix(img.h, s, true);
        let mut out = vec![0f32; 3 * s * s];
        // rows of the source resampled along x, then along y
        let mut tmp = vec![0f32; 3 * img.h * s];
        tmp.par_chunks_mut(s).enumerate().for_each(|(r, row)| {
            let (c, y) = (r / img.h, r % img.h);
            for (x, o) in row.iter_mut().enumerate() {
                *o = mx[x]
                    .iter()
                    .map(|&(i, wt)| wt * img.data[(y * img.w + i) * 3 + c] as f32 / 255.0)
                    .sum();
            }
        });
        out.par_chunks_mut(s).enumerate().for_each(|(r, row)| {
            let (c, y) = (r / s, r % s);
            for (x, o) in row.iter_mut().enumerate() {
                *o = my[y]
                    .iter()
                    .map(|&(i, wt)| wt * tmp[(c * img.h + i) * s + x])
                    .sum();
            }
        });
        out
    }

    fn normalize(x: &[f32], n: usize) -> Vec<f32> {
        x.iter()
            .enumerate()
            .map(|(i, v)| (v - MEAN[i / n]) / STD[i / n])
            .collect()
    }

    /// Fourier embedding of view B's normalized grid, `[hw, 1024]`.
    fn pos_embedding(&self, h: usize, w: usize) -> Result<Vec<f32>> {
        let (omega, rows, _) = self.w.matrix("matcher.omega")?;
        let scale = self.w.scalar("matcher.scale")?;
        let mut out = vec![0f32; h * w * FEAT];
        for y in 0..h {
            for x in 0..w {
                let g = norm_grid(x, y, w, h);
                let t = y * w + x;
                for k in 0..rows {
                    let e = g[0] * scale * omega[2 * k] + g[1] * scale * omega[2 * k + 1];
                    out[t * FEAT + k] = e.sin();
                    out[t * FEAT + rows + k] = e.cos();
                }
            }
        }
        Ok(out)
    }

    /// The DPT head output `[3, 4t, 4t]` (and the multi-view features) of
    /// A -> B from descriptor layers.
    fn match_head(
        &mut self,
        s: usize,
        fa: &[Vec<f32>],
        fb: &[Vec<f32>],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let tok = s / 16;
        let (mcos, msin) = vit::rope_tables(
            &self.w.get("matcher.mv_vit.rope_embed.periods")?.0,
            tok,
            tok,
            MV_HEAD_DIM,
            true,
        );
        let (mcos, msin) = ([mcos.clone(), mcos].concat(), [msin.clone(), msin].concat());
        let pos = self.pos_embedding(tok, tok)?;
        let mut mout = self.coarse(s)?.matcher.run(&[
            ("a11", &fa[0]),
            ("a17", &fa[1]),
            ("b11", &fb[0]),
            ("b17", &fb[1]),
            ("cos", &mcos),
            ("sin", &msin),
            ("pos", &pos),
        ]);
        let mv = mout.pop().unwrap();
        Ok((mout.pop().unwrap(), mv))
    }

    /// One refinement stage at `side` (`patch` 4, 2, 1): updates the warp and
    /// confidence of A against B from their projected fine features.
    #[allow(clippy::too_many_arguments)]
    fn refine_stage(
        &mut self,
        side: usize,
        pa: &[Vec<f32>],
        pb: &[Vec<f32>],
        mut warp: Vec<[f32; 2]>,
        mut conf: Vec<Vec<f32>>,
        (mut h, mut w): (usize, usize),
        zero_first: bool,
    ) -> Result<(Vec<[f32; 2]>, Vec<Vec<f32>>, (usize, usize))> {
        let scale = [side as f32 / ANCHOR, side as f32 / ANCHOR];
        for (k, spec) in REFINERS.iter().enumerate() {
            let (nh, nw) = (side / spec.patch, side / spec.patch);
            if zero_first && k == 0 {
                // the first pass's precision is in its own pixels
                for c in &mut conf {
                    for v in c.iter_mut().skip(1) {
                        *v = 0.0;
                    }
                }
            }
            warp = resize_bhwc(&warp, (h, w), (nh, nw));
            conf = resize_bhwc_vec(&conf, (h, w), (nh, nw));
            (h, w) = (nh, nw);
            let n = h * w;
            let (fa, fb) = (&pa[k], &pb[k]);
            let p = spec.proj;
            let fba: Vec<f32> = (0..n)
                .into_par_iter()
                .flat_map_iter(|i| grid_sample_zeros(fb, p, h, w, warp[i]))
                .collect();
            let disp: Vec<f32> = (0..n)
                .flat_map(|i| {
                    let g = norm_grid(i % w, i / w, w, h);
                    [
                        scale[0] * (warp[i][0] - g[0]),
                        scale[1] * (warp[i][1] - g[1]),
                    ]
                })
                .collect();
            let mut inputs: Vec<(&str, &[f32])> = vec![("fa", fa), ("fba", &fba), ("disp", &disp)];
            let corr;
            if let Some(r) = spec.radius {
                corr = local_correlation(fa, &fba, p, (h, w), &warp, r);
                inputs.push(("corr", &corr));
            }
            let out = self.fine(side)?.refiners[k].run(&inputs).remove(0);
            let norm = [REFINE_INIT * w as f32, REFINE_INIT * h as f32];
            for i in 0..n {
                warp[i][0] += out[i] / norm[0];
                warp[i][1] += out[n + i] / norm[1];
                let d: Vec<f32> = (0..4).map(|ch| out[(2 + ch) * n + i]).collect();
                let l00 = softplus(d[1]) + 1e-6;
                let l10 = d[2];
                let l11 = softplus(d[3]) + 1e-6;
                let delta = [d[0], l00 * l00, l00 * l10, l10 * l10 + l11 * l11];
                let prev = &mut conf[i];
                prev.resize(4, 0.0);
                for (pv, dv) in prev.iter_mut().zip(delta) {
                    *pv += dv;
                }
            }
        }
        Ok((warp, conf, (h, w)))
    }

    /// Dense warp A -> B of two images (`RoMaV2.match`), with B -> A in
    /// `backward` for bidirectional settings.
    pub fn match_pair(&mut self, a: &Rgb, b: &Rgb) -> Result<Preds> {
        let mut timing = Vec::new();
        let mut t = std::time::Instant::now();
        let mut lap = |name: &'static str, t: &mut std::time::Instant| {
            timing.push((name, t.elapsed().as_secs_f64() * 1e3));
            *t = std::time::Instant::now();
        };
        let setting = self.setting;
        let s = setting.side();
        let tok = s / 16;
        let (ia, ib) = (Self::resize_input(a, s), Self::resize_input(b, s));
        let (na, nb) = (Self::normalize(&ia, s * s), Self::normalize(&ib, s * s));
        lap("preprocess", &mut t);
        let (dcos, dsin) = vit::rope_tables(
            &self.w.get("f.rope_embed.periods")?.0,
            tok,
            tok,
            vit::HEAD_DIM,
            false,
        );
        let c = self.coarse(s)?;
        let fa = c
            .descriptor
            .run(&[("image", &na), ("cos", &dcos), ("sin", &dsin)]);
        let fb = c
            .descriptor
            .run(&[("image", &nb), ("cos", &dcos), ("sin", &dsin)]);
        lap("descriptor", &mut t);
        let (head, mv) = self.match_head(s, &fa, &fb)?;
        // the multi-view ViT treats its two views symmetrically: B -> A is
        // the same graph with the views swapped
        let head_ba = if setting.bidirectional() {
            Some(self.match_head(s, &fb, &fa)?.0)
        } else {
            None
        };
        lap("matcher", &mut t);
        if self.capture {
            self.captured.insert("fa11", fa[0].clone());
            self.captured.insert("fa17", fa[1].clone());
            self.captured.insert("head", head.clone());
            self.captured.insert("mv", mv);
        }
        let start = |hd: &[f32]| {
            let n = 16 * tok * tok;
            (
                (0..n).map(|i| [hd[i], hd[n + i]]).collect::<Vec<_>>(),
                (0..n).map(|i| vec![hd[2 * n + i]]).collect::<Vec<_>>(),
            )
        };
        let mut fwd = start(&head);
        let mut bwd = head_ba.as_deref().map(start);
        let mut hw = (4 * tok, 4 * tok);
        let mut stages = vec![(s, na, nb)];
        if let Some(hr) = setting.hr_side() {
            let (ha, hb) = (Self::resize_input(a, hr), Self::resize_input(b, hr));
            stages.push((
                hr,
                Self::normalize(&ha, hr * hr),
                Self::normalize(&hb, hr * hr),
            ));
        }
        let mut hw_bwd = hw;
        for (stage, (side, xa, xb)) in stages.iter().enumerate() {
            let fine = self.fine(*side)?;
            let pa = fine.features.run(&[("image", xa)]);
            let pb = fine.features.run(&[("image", xb)]);
            lap("fine features", &mut t);
            let zero = setting.hr_side().is_some() && stage == 1;
            let (w1, c1, h1) = self.refine_stage(*side, &pa, &pb, fwd.0, fwd.1, hw, zero)?;
            fwd = (w1, c1);
            hw = h1;
            if let Some((wb, cb)) = bwd.take() {
                let (w2, c2, h2) = self.refine_stage(*side, &pb, &pa, wb, cb, hw_bwd, zero)?;
                bwd = Some((w2, c2));
                hw_bwd = h2;
            }
            lap("refiners", &mut t);
        }
        self.last_timing_ms = timing;
        let thr = setting.threshold();
        let finish = |(warp, conf): (Vec<[f32; 2]>, Vec<Vec<f32>>), (h, w): (usize, usize)| Preds {
            h,
            w,
            overlap: conf
                .iter()
                .map(|c| {
                    let o = 1.0 / (1.0 + (-c[0]).exp());
                    if thr.is_some_and(|t| o > t) { 1.0 } else { o }
                })
                .collect(),
            precision: conf.iter().map(|c| [c[1], c[2], c[3]]).collect(),
            warp,
            backward: None,
        };
        let mut out = finish(fwd, hw);
        out.backward = bwd.map(|b| Box::new(finish(b, hw_bwd)));
        Ok(out)
    }

    /// Balanced sampling (`RoMaV2.sample`): `4 n` candidates by overlap,
    /// then `n` of them by inverse KDE density. Bidirectional predictions
    /// sample from both directions and carry both precisions.
    pub fn sample(preds: &Preds, num: usize, rng: &mut impl Rng) -> Sampled {
        let (h, w) = (preds.h, preds.w);
        let lim = 1.0 - 1.0 / h as f32;
        let mut matches = Vec::with_capacity(2 * h * w);
        let mut conf = Vec::with_capacity(2 * h * w);
        let mut prec: Vec<[[f32; 4]; 2]> = Vec::new();
        let full = |p: [f32; 3]| [p[0], p[1], p[1], p[2]];
        let sample4 = |field: &[[f32; 3]], at: [f32; 2]| -> [f32; 4] {
            let flat: Vec<f32> = field.iter().flat_map(|p| full(*p)).collect();
            let v = grid_sample_zeros(&flat, 4, h, w, at);
            [v[0], v[1], v[2], v[3]]
        };
        for i in 0..h * w {
            let g = norm_grid(i % w, i / w, w, h);
            matches.push([g[0], g[1], preds.warp[i][0], preds.warp[i][1]]);
            conf.push(preds.overlap[i]);
        }
        if let Some(bw) = &preds.backward {
            for i in 0..h * w {
                prec.push([
                    sample4(&bw.precision, preds.warp[i]),
                    full(preds.precision[i]),
                ]);
            }
            for i in 0..h * w {
                let g = norm_grid(i % w, i / w, w, h);
                matches.push([bw.warp[i][0], bw.warp[i][1], g[0], g[1]]);
                conf.push(bw.overlap[i]);
                prec.push([full(bw.precision[i]), sample4(&preds.precision, bw.warp[i])]);
            }
        }
        for (m, c) in matches.iter().zip(conf.iter_mut()) {
            if !m.iter().all(|v| v.abs() <= lim) {
                *c = 0.0;
            }
        }
        let nonzero = conf.iter().filter(|c| **c > 0.0).count();
        let cand = sample_without_replacement(&conf, (4 * num).min(nonzero), rng);
        let pts: Vec<[f32; 4]> = cand.iter().map(|&i| matches[i]).collect();
        let density = kde(&pts, 0.1);
        let p: Vec<f32> = density
            .iter()
            .map(|d| if *d < 10.0 { 1e-7 } else { 1.0 / (d + 1.0) })
            .collect();
        let pick = sample_without_replacement(&p, num.min(pts.len()), rng);
        let mut out = Sampled::default();
        for j in pick {
            let i = cand[j];
            out.matches.push(matches[i]);
            out.confidence.push(conf[i]);
            if preds.backward.is_some() {
                out.precision_a.push(prec[i][0]);
                out.precision_b.push(prec[i][1]);
            } else {
                let pr = preds.precision[i];
                out.precision0.push([pr[0], pr[1]]);
                out.precision1.push([pr[1], pr[2]]);
            }
        }
        out
    }

    /// Normalized `(x, y)` -> pixels of a `w x h` image (`to_pixel`).
    pub fn to_pixel(p: [f32; 2], w: usize, h: usize) -> [f32; 2] {
        [(p[0] + 1.0) / 2.0 * w as f32, (p[1] + 1.0) / 2.0 * h as f32]
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Cell centre of `(x, y)` on a `w x h` grid in `[-1, 1]` (`get_normalized_grid`).
fn norm_grid(x: usize, y: usize, w: usize, h: usize) -> [f32; 2] {
    [
        (2 * x + 1) as f32 / w as f32 - 1.0,
        (2 * y + 1) as f32 / h as f32 - 1.0,
    ]
}

/// PyTorch's separable antialiased resize taps (`_upsample_*_aa`): per output
/// index the source indices and normalized weights.
pub fn aa_matrix(input: usize, output: usize, cubic: bool) -> Vec<Vec<(usize, f32)>> {
    let scale = input as f64 / output as f64;
    let half = if cubic { 2.0 } else { 1.0 };
    let (support, invscale) = if scale >= 1.0 {
        (half * scale, 1.0 / scale)
    } else {
        (half, 1.0)
    };
    let filt = |x: f64| {
        let a = x.abs();
        if cubic {
            const A: f64 = -0.5;
            if a < 1.0 {
                ((A + 2.0) * a - (A + 3.0)) * a * a + 1.0
            } else if a < 2.0 {
                ((A * a - 5.0 * A) * a + 8.0 * A) * a - 4.0 * A
            } else {
                0.0
            }
        } else if a < 1.0 {
            1.0 - a
        } else {
            0.0
        }
    };
    (0..output)
        .map(|j| {
            let center = scale * (j as f64 + 0.5);
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let ws: Vec<f64> = (xmin..xmax)
                .map(|i| filt((i as f64 - center + 0.5) * invscale))
                .collect();
            let total: f64 = ws.iter().sum();
            ws.iter()
                .enumerate()
                .map(|(k, wv)| {
                    (
                        xmin + k,
                        if total != 0.0 {
                            (wv / total) as f32
                        } else {
                            0.0
                        },
                    )
                })
                .collect()
        })
        .collect()
}

/// `bhwc_interpolate` (bilinear, `align_corners=False`) of a 2-channel grid.
fn resize_bhwc(x: &[[f32; 2]], (h, w): (usize, usize), (oh, ow): (usize, usize)) -> Vec<[f32; 2]> {
    if (h, w) == (oh, ow) {
        return x.to_vec();
    }
    let v: Vec<Vec<f32>> = x.iter().map(|p| p.to_vec()).collect();
    resize_bhwc_vec(&v, (h, w), (oh, ow))
        .into_iter()
        .map(|p| [p[0], p[1]])
        .collect()
}

fn resize_bhwc_vec(
    x: &[Vec<f32>],
    (h, w): (usize, usize),
    (oh, ow): (usize, usize),
) -> Vec<Vec<f32>> {
    if (h, w) == (oh, ow) {
        return x.to_vec();
    }
    let mx = nn::interp_matrix(w, ow);
    let my = nn::interp_matrix(h, oh);
    let c = x[0].len();
    (0..oh * ow)
        .into_par_iter()
        .map(|o| {
            let (oy, ox) = (o / ow, o % ow);
            let mut v = vec![0f32; c];
            for iy in 0..h {
                let wy = my[oy * h + iy];
                if wy == 0.0 {
                    continue;
                }
                for ix in 0..w {
                    let wx = mx[ox * w + ix];
                    if wx == 0.0 {
                        continue;
                    }
                    for (k, vk) in v.iter_mut().enumerate() {
                        *vk += wy * wx * x[iy * w + ix][k];
                    }
                }
            }
            v
        })
        .collect()
}

/// `grid_sample` (bilinear, zero padding, `align_corners=False`) of token
/// features `[h * w, c]` at a normalized point.
fn grid_sample_zeros(f: &[f32], c: usize, h: usize, w: usize, p: [f32; 2]) -> Vec<f32> {
    let mut out = vec![0f32; c];
    let x = ((p[0] + 1.0) * w as f32 - 1.0) / 2.0;
    let y = ((p[1] + 1.0) * h as f32 - 1.0) / 2.0;
    if !x.is_finite() || !y.is_finite() {
        return out;
    }
    let (x0, y0) = (x.floor(), y.floor());
    let (ax, ay) = (x - x0, y - y0);
    for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
        for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
            let (xi, yi) = (x0 as i64 + dx, y0 as i64 + dy);
            if xi < 0 || yi < 0 || xi >= w as i64 || yi >= h as i64 {
                continue;
            }
            let base = (yi as usize * w + xi as usize) * c;
            let wt = wy * wx;
            for (o, v) in out.iter_mut().zip(&f[base..base + c]) {
                *o += wt * v;
            }
        }
    }
    out
}

/// `local_correlation` (native path): for each cell, the scaled dot product
/// of `f0` with `f1` sampled at the warp plus a `(2r+1)^2` window of offsets
/// `±2r/h, ±2r/w` (row-major, y outer).
fn local_correlation(
    f0: &[f32],
    f1: &[f32],
    c: usize,
    (h, w): (usize, usize),
    warp: &[[f32; 2]],
    r: usize,
) -> Vec<f32> {
    let k = 2 * r + 1;
    let lin = |n: usize| -> Vec<f32> {
        let lo = -2.0 * r as f32 / n as f32;
        (0..k)
            .map(|i| lo + (2.0 * -lo) * i as f32 / (k - 1) as f32)
            .collect()
    };
    let (ly, lx) = (lin(h), lin(w));
    let inv = 1.0 / (c as f32).sqrt();
    (0..h * w)
        .into_par_iter()
        .flat_map_iter(|i| {
            let a = &f0[i * c..(i + 1) * c];
            let mut row = Vec::with_capacity(k * k);
            for dy in &ly {
                for dx in &lx {
                    let s = grid_sample_zeros(f1, c, h, w, [warp[i][0] + dx, warp[i][1] + dy]);
                    row.push(a.iter().zip(&s).map(|(u, v)| u * inv * v).sum());
                }
            }
            row
        })
        .collect()
}

/// Gaussian KDE of 4D points at themselves (`kde`, std 0.1).
fn kde(x: &[[f32; 4]], std: f32) -> Vec<f32> {
    let k = -1.0 / (2.0 * std * std);
    x.par_iter()
        .map(|a| {
            x.iter()
                .map(|b| {
                    let d: f32 = a.iter().zip(b).map(|(u, v)| (u - v) * (u - v)).sum();
                    (k * d).exp()
                })
                .sum()
        })
        .collect()
}

/// `torch.multinomial(weights, n, replacement=False)` via exponential keys,
/// returned in draw order.
pub fn sample_without_replacement(weights: &[f32], n: usize, rng: &mut impl Rng) -> Vec<usize> {
    let mut keys: Vec<(f64, usize)> = weights
        .iter()
        .enumerate()
        .filter(|(_, w)| **w > 0.0)
        .map(|(i, w)| {
            let u: f64 = rng.r#gen::<f64>().max(f64::MIN_POSITIVE);
            (-u.ln() / *w as f64, i)
        })
        .collect();
    ensure_sorted_prefix(&mut keys, n);
    keys.into_iter().take(n).map(|(_, i)| i).collect()
}

fn ensure_sorted_prefix(keys: &mut Vec<(f64, usize)>, n: usize) {
    if n < keys.len() {
        keys.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0));
        keys.truncate(n);
    }
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aa_taps_sum_to_one() {
        for (i, o) in [(1920, 512), (300, 512), (640, 320), (7, 7)] {
            for taps in aa_matrix(i, o, true) {
                let s: f32 = taps.iter().map(|t| t.1).sum();
                assert!((s - 1.0).abs() < 1e-5, "{i}->{o}: {s}");
            }
        }
    }

    #[test]
    fn grid_sample_reads_cell_centres() {
        let (h, w) = (3, 4);
        let f: Vec<f32> = (0..h * w).map(|i| i as f32).collect();
        for i in 0..h * w {
            let g = norm_grid(i % w, i / w, w, h);
            let v = grid_sample_zeros(&f, 1, h, w, g)[0];
            assert!((v - i as f32).abs() < 1e-5);
        }
    }
}
