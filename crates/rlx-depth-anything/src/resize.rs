// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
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

//! PyTorch's plain (not antialiased) bicubic resize, for the position table and for
//! depth maps at the size of the photo.

/// `torch.nn.functional.interpolate(mode="bicubic", align_corners=False)` of a
/// `[h, w, channels]` array. The arithmetic is `f32`, as PyTorch's is.
pub fn bicubic(src: &[f32], from: [usize; 2], to: [usize; 2], channels: usize) -> Vec<f32> {
    assert_eq!(src.len(), from[0] * from[1] * channels);
    let (rows, cols) = (taps(from[0], to[0]), taps(from[1], to[1]));
    let mut out = vec![0f32; to[0] * to[1] * channels];
    let mut pixels = out.chunks_exact_mut(channels);
    for (ys, wy) in &rows {
        for (xs, wx) in &cols {
            let Some(px) = pixels.next() else { return out };
            for (c, v) in px.iter_mut().enumerate() {
                for (y, wy) in ys.iter().zip(wy) {
                    let mut row = 0f32;
                    for (x, wx) in xs.iter().zip(wx) {
                        row += src[(y * from[1] + x) * channels + c] * wx;
                    }
                    *v += row * wy;
                }
            }
        }
    }
    out
}

/// Four source positions and weights per output position (Keys' kernel, a = -0.75).
fn taps(from: usize, to: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let scale = from as f32 / to as f32;
    (0..to)
        .map(|i| {
            // PyTorch's scale is an f32, its product here an f64
            let at = (f64::from(scale) * (i as f64 + 0.5) - 0.5) as f32;
            let base = at.floor();
            let t = at - base;
            let index = [-1, 0, 1, 2].map(|k| (base as i64 + k).clamp(0, from as i64 - 1) as usize);
            (index, [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)])
        })
        .collect()
}
