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

//! SIFT keypoints and descriptors with OpenCV's conventions
//! (`cv2.SIFT_create`: 3 layers per octave, contrast 0.04, edge 10,
//! sigma 1.6, a doubled first octave; descriptors scaled to 0..255) and
//! nearest-neighbour descriptor matching.

use rayon::prelude::*;

use crate::image::Gray;

const LAYERS: usize = 3;
const CONTRAST: f32 = 0.04;
const EDGE: f32 = 10.0;
const SIGMA: f32 = 1.6;
const BORDER: usize = 5;
const MAX_INTERP: usize = 5;
const ORI_BINS: usize = 36;
const ORI_SIG: f32 = 1.5;
const ORI_RADIUS: f32 = 3.0 * ORI_SIG;
const ORI_PEAK: f32 = 0.8;
const D: usize = 4;
const N: usize = 8;
const DESCR_SCL: f32 = 3.0;
const DESCR_MAG: f32 = 0.2;
const INT_DESCR: f32 = 512.0;

/// `cv::KeyPoint`: position, diameter, angle (degrees) and packed octave.
#[derive(Debug, Clone, Copy, Default)]
pub struct KeyPoint {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub angle: f32,
    pub response: f32,
    pub octave: i32,
}

impl KeyPoint {
    /// A keypoint at `(x, y)` with `size` and `angle` on octave 0.
    pub fn at(x: f32, y: f32, size: f32, angle: f32) -> Self {
        Self {
            x,
            y,
            size,
            angle,
            ..Default::default()
        }
    }

    /// `unpackOctave`: octave, layer and scale.
    fn unpack(&self) -> (i32, usize, f32) {
        let mut o = self.octave & 255;
        if o >= 128 {
            o |= -128;
        }
        let layer = ((self.octave >> 8) & 255) as usize;
        let scale = if o >= 0 {
            1.0 / (1 << o) as f32
        } else {
            (1 << -o) as f32
        };
        (o, layer, scale)
    }
}

pub type Descriptor = [f32; 128];

#[derive(Clone)]
struct Img {
    w: usize,
    h: usize,
    d: Vec<f32>,
}

impl Img {
    #[inline]
    fn at(&self, r: usize, c: usize) -> f32 {
        self.d[r * self.w + c]
    }
}

fn reflect101(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut i = i;
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * n - 2 - i };
    }
    i as usize
}

/// `GaussianBlur(src, (0, 0), sigma)` of a float image.
fn blur(src: &Img, sigma: f32) -> Img {
    let ks = ((sigma as f64 * 8.0 + 1.0).round() as usize) | 1;
    let r = ks / 2;
    let mut k: Vec<f64> = (0..ks)
        .map(|i| {
            let x = i as f64 - r as f64;
            (-x * x / (2.0 * sigma as f64 * sigma as f64)).exp()
        })
        .collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let k: Vec<f32> = k.iter().map(|v| *v as f32).collect();
    let (w, h) = (src.w, src.h);
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut a = 0f32;
            for (t, kv) in k.iter().enumerate() {
                a += kv * src.d[y * w + reflect101(x as isize + t as isize - r as isize, w)];
            }
            *o = a;
        }
    });
    let mut d = vec![0f32; w * h];
    d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut a = 0f32;
            for (t, kv) in k.iter().enumerate() {
                a += kv * tmp[reflect101(y as isize + t as isize - r as isize, h) * w + x];
            }
            *o = a;
        }
    });
    Img { w, h, d }
}

/// Bilinear 2x upsampling with OpenCV's pixel-centre mapping.
fn upsample(src: &Img) -> Img {
    let (w, h) = (src.w * 2, src.h * 2);
    let mut d = vec![0f32; w * h];
    for y in 0..h {
        let sy = ((y as f32 + 0.5) * 0.5 - 0.5).max(0.0);
        let y0 = (sy.floor() as usize).min(src.h - 1);
        let y1 = (y0 + 1).min(src.h - 1);
        let fy = sy - y0 as f32;
        for x in 0..w {
            let sx = ((x as f32 + 0.5) * 0.5 - 0.5).max(0.0);
            let x0 = (sx.floor() as usize).min(src.w - 1);
            let x1 = (x0 + 1).min(src.w - 1);
            let fx = sx - x0 as f32;
            d[y * w + x] = (1.0 - fy) * ((1.0 - fx) * src.at(y0, x0) + fx * src.at(y0, x1))
                + fy * ((1.0 - fx) * src.at(y1, x0) + fx * src.at(y1, x1));
        }
    }
    Img { w, h, d }
}

fn downsample(src: &Img) -> Img {
    let (w, h) = (src.w / 2, src.h / 2);
    let d = (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| src.at(2 * y, 2 * x))
        .collect();
    Img { w, h, d }
}

/// OpenCV's SIFT with `nfeatures` best keypoints (0 keeps all).
pub struct Sift {
    pub nfeatures: usize,
}

struct Pyramid {
    gauss: Vec<Img>,
    dog: Vec<Img>,
    octaves: usize,
    first: i32,
}

impl Sift {
    pub fn new(nfeatures: usize) -> Self {
        Self { nfeatures }
    }

    /// Gaussian (and with `with_dog` difference) pyramid; without differences
    /// only the layers up to `max_layer` of the last octave are blurred.
    fn pyramid(
        gray: &Gray,
        first: i32,
        octaves: Option<usize>,
        with_dog: bool,
        max_layer: usize,
    ) -> Pyramid {
        let img = Img {
            w: gray.w,
            h: gray.h,
            d: gray.data.iter().map(|v| *v as f32).collect(),
        };
        let base = if first < 0 {
            let sig = (SIGMA * SIGMA - 4.0 * 0.25).max(0.01).sqrt();
            blur(&upsample(&img), sig)
        } else {
            let sig = (SIGMA * SIGMA - 0.25).max(0.01).sqrt();
            blur(&img, sig)
        };
        let octaves = octaves.unwrap_or_else(|| {
            (((base.w.min(base.h)) as f64).log2() - 2.0).round() as usize - first.min(0) as usize
        });
        let k = 2f64.powf(1.0 / LAYERS as f64);
        let mut sig = [SIGMA as f64; LAYERS + 3];
        for (i, s) in sig.iter_mut().enumerate().skip(1) {
            let prev = k.powi(i as i32 - 1) * SIGMA as f64;
            let total = prev * k;
            *s = (total * total - prev * prev).sqrt();
        }
        let mut gauss: Vec<Img> = Vec::with_capacity(octaves * (LAYERS + 3));
        for o in 0..octaves {
            for i in 0..LAYERS + 3 {
                let last = with_dog || o + 1 < octaves || i <= max_layer;
                let im = if !last {
                    Img {
                        w: 0,
                        h: 0,
                        d: Vec::new(),
                    }
                } else if o == 0 && i == 0 {
                    base.clone()
                } else if i == 0 {
                    downsample(&gauss[(o - 1) * (LAYERS + 3) + LAYERS])
                } else {
                    blur(&gauss[o * (LAYERS + 3) + i - 1], sig[i] as f32)
                };
                gauss.push(im);
            }
        }
        let mut dog = Vec::new();
        if with_dog {
            for o in 0..octaves {
                for i in 0..LAYERS + 2 {
                    let (a, b) = (
                        &gauss[o * (LAYERS + 3) + i],
                        &gauss[o * (LAYERS + 3) + i + 1],
                    );
                    dog.push(Img {
                        w: a.w,
                        h: a.h,
                        d: b.d.iter().zip(&a.d).map(|(x, y)| x - y).collect(),
                    });
                }
            }
        }
        Pyramid {
            gauss,
            dog,
            octaves,
            first,
        }
    }

    /// `detectAndCompute(gray, mask)`.
    pub fn detect_and_compute(
        &self,
        gray: &Gray,
        mask: Option<&Gray>,
    ) -> (Vec<KeyPoint>, Vec<Descriptor>) {
        let p = Self::pyramid(gray, -1, None, true, LAYERS + 2);
        let mut kps = find_extrema(&p);
        kps.sort_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.size.total_cmp(&b.size))
                .then(a.angle.total_cmp(&b.angle))
        });
        kps.dedup_by(|a, b| a.x == b.x && a.y == b.y && a.size == b.size && a.angle == b.angle);
        if self.nfeatures > 0 && kps.len() > self.nfeatures {
            kps.sort_by(|a, b| b.response.total_cmp(&a.response));
            let cut = kps[self.nfeatures - 1].response;
            kps.retain(|k| k.response >= cut);
        }
        for k in kps.iter_mut() {
            k.octave = (k.octave & !255) | ((k.octave + p.first) & 255);
            k.x *= 0.5;
            k.y *= 0.5;
            k.size *= 0.5;
        }
        if let Some(m) = mask {
            kps.retain(|k| {
                let (x, y) = (k.x.round() as isize, k.y.round() as isize);
                x >= 0
                    && y >= 0
                    && (x as usize) < m.w
                    && (y as usize) < m.h
                    && m.at(x as usize, y as usize) != 0
            });
        }
        let desc = describe(&p, &kps);
        (kps, desc)
    }

    /// `compute(gray, keypoints)` for given keypoints.
    pub fn compute(&self, gray: &Gray, kps: &[KeyPoint]) -> Vec<Descriptor> {
        let (mut first, mut last, mut layers) = (0i32, i32::MIN, 0usize);
        for k in kps {
            let (o, l, _) = k.unpack();
            first = first.min(o);
            last = last.max(o);
            layers = layers.max(l);
        }
        let octaves = (last.max(first) - first + 1) as usize;
        let p = Self::pyramid(gray, first, Some(octaves), false, layers);
        describe(&p, kps)
    }
}

fn find_extrema(p: &Pyramid) -> Vec<KeyPoint> {
    let threshold = (0.5 * CONTRAST / LAYERS as f32 * 255.0).floor();
    let jobs: Vec<(usize, usize)> = (0..p.octaves)
        .flat_map(|o| (1..=LAYERS).map(move |l| (o, l)))
        .collect();
    jobs.par_iter()
        .flat_map_iter(|&(o, layer)| {
            let idx = o * (LAYERS + 2) + layer;
            let (img, prev, next) = (&p.dog[idx], &p.dog[idx - 1], &p.dog[idx + 1]);
            let mut out = Vec::new();
            if img.w <= 2 * BORDER || img.h <= 2 * BORDER {
                return out.into_iter();
            }
            for r in BORDER..img.h - BORDER {
                for c in BORDER..img.w - BORDER {
                    let v = img.at(r, c);
                    if v.abs() <= threshold {
                        continue;
                    }
                    let mut is_max = v > 0.0;
                    let mut is_min = v < 0.0;
                    for (m, src) in [prev, img, next].iter().enumerate() {
                        for dr in 0..3 {
                            for dc in 0..3 {
                                if m == 1 && dr == 1 && dc == 1 {
                                    continue;
                                }
                                let n = src.at(r + dr - 1, c + dc - 1);
                                is_max &= v >= n;
                                is_min &= v <= n;
                            }
                        }
                    }
                    if !(is_max || is_min) {
                        continue;
                    }
                    if let Some((kp, r1, c1, l1)) = adjust(p, o, layer, r, c) {
                        let scl = kp.size * 0.5 / (1 << o) as f32;
                        let g = &p.gauss[o * (LAYERS + 3) + l1];
                        let hist = orientation_hist(
                            g,
                            c1,
                            r1,
                            (ORI_RADIUS * scl).round() as isize,
                            ORI_SIG * scl,
                        );
                        let omax = hist.iter().cloned().fold(f32::MIN, f32::max);
                        let thr = omax * ORI_PEAK;
                        for j in 0..ORI_BINS {
                            let l = if j > 0 { j - 1 } else { ORI_BINS - 1 };
                            let r2 = if j < ORI_BINS - 1 { j + 1 } else { 0 };
                            if hist[j] > hist[l] && hist[j] > hist[r2] && hist[j] >= thr {
                                let mut bin = j as f32
                                    + 0.5 * (hist[l] - hist[r2])
                                        / (hist[l] - 2.0 * hist[j] + hist[r2]);
                                if bin < 0.0 {
                                    bin += ORI_BINS as f32;
                                } else if bin >= ORI_BINS as f32 {
                                    bin -= ORI_BINS as f32;
                                }
                                let mut k = kp;
                                k.angle = 360.0 - (360.0 / ORI_BINS as f32) * bin;
                                if (k.angle - 360.0).abs() < f32::EPSILON {
                                    k.angle = 0.0;
                                }
                                out.push(k);
                            }
                        }
                    }
                }
            }
            out.into_iter()
        })
        .collect()
}

/// `adjustLocalExtrema`: the keypoint and its integer location and layer.
fn adjust(
    p: &Pyramid,
    o: usize,
    layer0: usize,
    r0: usize,
    c0: usize,
) -> Option<(KeyPoint, usize, usize, usize)> {
    let img_scale = 1.0 / 255.0;
    let (ds, sds, cds) = (img_scale * 0.5, img_scale, img_scale * 0.25);
    let (mut r, mut c, mut layer) = (r0 as isize, c0 as isize, layer0 as isize);
    let (mut xi, mut xr, mut xc) = (0f32, 0f32, 0f32);
    let derivs = |r: usize, c: usize, layer: usize| {
        let idx = o * (LAYERS + 2) + layer;
        let (img, prev, next) = (&p.dog[idx], &p.dog[idx - 1], &p.dog[idx + 1]);
        let dd = [
            (img.at(r, c + 1) - img.at(r, c - 1)) * ds,
            (img.at(r + 1, c) - img.at(r - 1, c)) * ds,
            (next.at(r, c) - prev.at(r, c)) * ds,
        ];
        let v2 = img.at(r, c) * 2.0;
        let dxx = (img.at(r, c + 1) + img.at(r, c - 1) - v2) * sds;
        let dyy = (img.at(r + 1, c) + img.at(r - 1, c) - v2) * sds;
        let dss = (next.at(r, c) + prev.at(r, c) - v2) * sds;
        let dxy = (img.at(r + 1, c + 1) - img.at(r + 1, c - 1) - img.at(r - 1, c + 1)
            + img.at(r - 1, c - 1))
            * cds;
        let dxs =
            (next.at(r, c + 1) - next.at(r, c - 1) - prev.at(r, c + 1) + prev.at(r, c - 1)) * cds;
        let dys =
            (next.at(r + 1, c) - next.at(r - 1, c) - prev.at(r + 1, c) + prev.at(r - 1, c)) * cds;
        (
            dd,
            [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]],
            img.at(r, c),
        )
    };
    let mut i = 0;
    while i < MAX_INTERP {
        let (dd, h, _) = derivs(r as usize, c as usize, layer as usize);
        let hm = nalgebra::Matrix3::from_fn(|a, b| h[a][b] as f64);
        let x = hm
            .lu()
            .solve(&nalgebra::Vector3::new(
                dd[0] as f64,
                dd[1] as f64,
                dd[2] as f64,
            ))
            .unwrap_or_else(nalgebra::Vector3::zeros);
        xi = -x[2] as f32;
        xr = -x[1] as f32;
        xc = -x[0] as f32;
        if xi.abs() < 0.5 && xr.abs() < 0.5 && xc.abs() < 0.5 {
            break;
        }
        let big = (i32::MAX / 3) as f32;
        if xi.abs() > big || xr.abs() > big || xc.abs() > big {
            return None;
        }
        c += xc.round() as isize;
        r += xr.round() as isize;
        layer += xi.round() as isize;
        let img = &p.dog[o * (LAYERS + 2)];
        if layer < 1
            || layer > LAYERS as isize
            || c < BORDER as isize
            || c >= (img.w - BORDER) as isize
            || r < BORDER as isize
            || r >= (img.h - BORDER) as isize
        {
            return None;
        }
        i += 1;
    }
    if i >= MAX_INTERP {
        return None;
    }
    let (ru, cu, lu) = (r as usize, c as usize, layer as usize);
    let (dd, h, v) = derivs(ru, cu, lu);
    let t = dd[0] * xc + dd[1] * xr + dd[2] * xi;
    let contr = v * img_scale + t * 0.5;
    if contr.abs() * (LAYERS as f32) < CONTRAST {
        return None;
    }
    let (tr, det) = (h[0][0] + h[1][1], h[0][0] * h[1][1] - h[0][1] * h[0][1]);
    if det <= 0.0 || tr * tr * EDGE >= (EDGE + 1.0) * (EDGE + 1.0) * det {
        return None;
    }
    let s = (1 << o) as f32;
    let kp = KeyPoint {
        x: (c as f32 + xc) * s,
        y: (r as f32 + xr) * s,
        octave: o as i32 + ((lu as i32) << 8) + ((((xi + 0.5) * 255.0).round() as i32) << 16),
        size: SIGMA * 2f32.powf((lu as f32 + xi) / LAYERS as f32) * s * 2.0,
        response: contr.abs(),
        angle: 0.0,
    };
    Some((kp, ru, cu, lu))
}

/// OpenCV's `fastAtan2` in degrees `[0, 360)`.
fn atan2_deg(y: f32, x: f32) -> f32 {
    let a = y.atan2(x).to_degrees();
    if a < 0.0 { a + 360.0 } else { a }
}

fn orientation_hist(img: &Img, c0: usize, r0: usize, radius: isize, sigma: f32) -> [f32; ORI_BINS] {
    let scale = -1.0 / (2.0 * sigma * sigma);
    let mut temp = [0f32; ORI_BINS + 4];
    for i in -radius..=radius {
        let y = r0 as isize + i;
        if y <= 0 || y >= img.h as isize - 1 {
            continue;
        }
        for j in -radius..=radius {
            let x = c0 as isize + j;
            if x <= 0 || x >= img.w as isize - 1 {
                continue;
            }
            let (y, x) = (y as usize, x as usize);
            let dx = img.at(y, x + 1) - img.at(y, x - 1);
            let dy = img.at(y - 1, x) - img.at(y + 1, x);
            let w = (((i * i + j * j) as f32) * scale).exp();
            let ori = atan2_deg(dy, dx);
            let mag = (dx * dx + dy * dy).sqrt();
            let mut bin = ((ORI_BINS as f32 / 360.0) * ori).round() as isize;
            if bin >= ORI_BINS as isize {
                bin -= ORI_BINS as isize;
            }
            if bin < 0 {
                bin += ORI_BINS as isize;
            }
            temp[bin as usize + 2] += w * mag;
        }
    }
    temp[1] = temp[ORI_BINS + 1];
    temp[0] = temp[ORI_BINS];
    temp[ORI_BINS + 2] = temp[2];
    temp[ORI_BINS + 3] = temp[3];
    let mut hist = [0f32; ORI_BINS];
    for (i, h) in hist.iter_mut().enumerate() {
        let t = |k: usize| temp[k];
        *h = (t(i) + t(i + 4)) * (1.0 / 16.0)
            + (t(i + 1) + t(i + 3)) * (4.0 / 16.0)
            + t(i + 2) * (6.0 / 16.0);
    }
    hist
}

fn describe(p: &Pyramid, kps: &[KeyPoint]) -> Vec<Descriptor> {
    kps.par_iter()
        .map(|k| {
            let (o, layer, scale) = k.unpack();
            let img = &p.gauss[(o - p.first) as usize * (LAYERS + 3) + layer];
            let mut angle = 360.0 - k.angle;
            if (angle - 360.0).abs() < f32::EPSILON {
                angle = 0.0;
            }
            descriptor(img, k.x * scale, k.y * scale, angle, k.size * scale * 0.5)
        })
        .collect()
}

/// `calcSIFTDescriptor`.
fn descriptor(img: &Img, px: f32, py: f32, ori: f32, scl: f32) -> Descriptor {
    let (ptx, pty) = (px.round() as isize, py.round() as isize);
    let rad = ori.to_radians();
    let (mut cos_t, mut sin_t) = (rad.cos(), rad.sin());
    let bins_per_deg = N as f32 / 360.0;
    let exp_scale = -1.0 / (D as f32 * D as f32 * 0.5);
    let hist_width = DESCR_SCL * scl;
    let radius = ((hist_width * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round()
        as isize)
        .min(((img.w * img.w + img.h * img.h) as f64).sqrt() as isize);
    cos_t /= hist_width;
    sin_t /= hist_width;
    let mut hist = vec![0f32; (D + 2) * (D + 2) * (N + 2)];
    for i in -radius..=radius {
        for j in -radius..=radius {
            let c_rot = j as f32 * cos_t - i as f32 * sin_t;
            let r_rot = j as f32 * sin_t + i as f32 * cos_t;
            let rbin = r_rot + (D / 2) as f32 - 0.5;
            let cbin = c_rot + (D / 2) as f32 - 0.5;
            let (r, c) = (pty + i, ptx + j);
            if !(rbin > -1.0
                && rbin < D as f32
                && cbin > -1.0
                && cbin < D as f32
                && r > 0
                && r < img.h as isize - 1
                && c > 0
                && c < img.w as isize - 1)
            {
                continue;
            }
            let (r, c) = (r as usize, c as usize);
            let dx = img.at(r, c + 1) - img.at(r, c - 1);
            let dy = img.at(r - 1, c) - img.at(r + 1, c);
            let w = ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let obin = (atan2_deg(dy, dx) - ori) * bins_per_deg;
            let mag = (dx * dx + dy * dy).sqrt() * w;
            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (rb, cb, ob) = (rbin - r0, cbin - c0, obin - o0);
            let mut o0 = o0 as isize;
            if o0 < 0 {
                o0 += N as isize;
            }
            if o0 >= N as isize {
                o0 -= N as isize;
            }
            let v_r1 = mag * rb;
            let v_r0 = mag - v_r1;
            let v_rc11 = v_r1 * cb;
            let v_rc10 = v_r1 - v_rc11;
            let v_rc01 = v_r0 * cb;
            let v_rc00 = v_r0 - v_rc01;
            let v_rco111 = v_rc11 * ob;
            let v_rco110 = v_rc11 - v_rco111;
            let v_rco101 = v_rc10 * ob;
            let v_rco100 = v_rc10 - v_rco101;
            let v_rco011 = v_rc01 * ob;
            let v_rco010 = v_rc01 - v_rco011;
            let v_rco001 = v_rc00 * ob;
            let v_rco000 = v_rc00 - v_rco001;
            let idx = (((r0 as isize + 1) * (D as isize + 2) + c0 as isize + 1) * (N as isize + 2)
                + o0) as usize;
            let (rs, n2) = ((D + 2) * (N + 2), N + 2);
            hist[idx] += v_rco000;
            hist[idx + 1] += v_rco001;
            hist[idx + n2] += v_rco010;
            hist[idx + n2 + 1] += v_rco011;
            hist[idx + rs] += v_rco100;
            hist[idx + rs + 1] += v_rco101;
            hist[idx + rs + n2] += v_rco110;
            hist[idx + rs + n2 + 1] += v_rco111;
        }
    }
    let mut dst = [0f32; 128];
    for i in 0..D {
        for j in 0..D {
            let idx = ((i + 1) * (D + 2) + (j + 1)) * (N + 2);
            hist[idx] += hist[idx + N];
            hist[idx + 1] += hist[idx + N + 1];
            for k in 0..N {
                dst[(i * D + j) * N + k] = hist[idx + k];
            }
        }
    }
    let nrm: f32 = dst.iter().map(|v| v * v).sum();
    let thr = nrm.sqrt() * DESCR_MAG;
    let mut nrm2 = 0f32;
    for v in dst.iter_mut() {
        *v = v.min(thr);
        nrm2 += *v * *v;
    }
    let f = INT_DESCR / nrm2.sqrt().max(f32::EPSILON);
    for v in dst.iter_mut() {
        *v = (*v * f).round().clamp(0.0, 255.0);
    }
    dst
}

fn dist2(a: &Descriptor, b: &Descriptor) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// The two nearest train descriptors of each query, `(index, L2 distance)`
/// (`BFMatcher().knnMatch(k=2)`).
pub fn knn2(query: &[Descriptor], train: &[Descriptor]) -> Vec<[(usize, f32); 2]> {
    query
        .par_iter()
        .map(|q| {
            let mut best = [(usize::MAX, f32::INFINITY); 2];
            for (i, t) in train.iter().enumerate() {
                let d = dist2(q, t);
                if d < best[0].1 {
                    best[1] = best[0];
                    best[0] = (i, d);
                } else if d < best[1].1 {
                    best[1] = (i, d);
                }
            }
            best.map(|(i, d)| (i, d.sqrt()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: usize, h: usize, shift: usize) -> Gray {
        let data = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let (fx, fy) = ((x + shift) as f64, y as f64);
                    let v = 128.0
                        + 60.0 * (fx * 0.11).sin() * (fy * 0.07).cos()
                        + 50.0 * ((fx * 0.031 + fy * 0.047).sin() * 3.0).tanh();
                    v.clamp(0.0, 255.0) as u8
                })
            })
            .collect();
        Gray::new(w, h, data)
    }

    /// `cv2.SIFT_create(nfeatures=500).detectAndCompute` on the same
    /// pattern (OpenCV 4.x): the strongest keypoints and descriptor heads.
    #[test]
    fn matches_opencv() {
        let g = pattern(160, 120, 0);
        let (mut k, _) = Sift::new(500).detect_and_compute(&g, None);
        assert_eq!(k.len(), 9);
        assert_eq!(
            Sift::new(500)
                .detect_and_compute(&pattern(160, 120, 6), None)
                .0
                .len(),
            8
        );
        k.sort_by(|a, b| b.response.total_cmp(&a.response));
        let expected = [
            (
                43.38252639770508,
                89.3484878540039,
                19.72722816467285,
                35.342063903808594,
                6226434,
            ),
            (
                71.22500610351562,
                43.983665466308594,
                23.268573760986328,
                229.61683654785156,
                1442562,
            ),
            (
                127.36766815185547,
                40.58308029174805,
                18.75870132446289,
                38.113365173339844,
                2556418,
            ),
        ];
        for (p, e) in k.iter().zip(expected) {
            assert!(
                (p.x as f64 - e.0).abs() < 1e-3 && (p.y as f64 - e.1).abs() < 1e-3,
                "{p:?}"
            );
            assert!((p.size as f64 - e.2).abs() < 1e-3 && (p.angle as f64 - e.3).abs() < 1e-2);
            assert_eq!(p.octave, e.4);
        }
        let d = Sift::new(0).compute(&g, &k[..1]);
        let head = [
            1, 1, 43, 81, 74, 22, 7, 1, 10, 9, 12, 87, 138, 49, 7, 14, 130, 41, 4, 6, 12, 12, 17,
            138,
        ];
        assert_eq!(
            d[0][..24].iter().map(|v| *v as i32).collect::<Vec<_>>(),
            head
        );
        // a provided keypoint on octave 0 (`compute` of the Mao grid)
        let d = Sift::new(0).compute(&g, &[KeyPoint::at(50.0, 60.0, 10.0, 0.0)]);
        let head = [
            48, 83, 46, 4, 0, 0, 1, 4, 7, 15, 48, 121, 61, 4, 6, 4, 0, 0, 7, 121, 121, 2, 0, 0,
        ];
        assert_eq!(
            d[0][..24].iter().map(|v| *v as i32).collect::<Vec<_>>(),
            head
        );
    }
}
