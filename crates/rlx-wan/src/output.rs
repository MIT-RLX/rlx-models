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

//! Frames to disk: numbered PNG files, or an AVI of uncompressed RGB frames.

use anyhow::{Context, Result, ensure};
use std::io::Write;
use std::path::Path;

/// 8-bit RGB frames, one after another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Video {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    /// `[frames, height, width, 3]`.
    pub rgb: Vec<u8>,
}

/// `[3, T, H, W]` in -1..1 to interleaved 8-bit frames, rounded half to even.
pub fn to_rgb8(x: &[f32], frames: usize) -> Vec<u8> {
    let plane = x.len() / 3;
    let per = plane / frames.max(1);
    let mut out = Vec::with_capacity(x.len());
    for f in 0..frames {
        for i in f * per..(f + 1) * per {
            for c in 0..3 {
                let v = (x[c * plane + i] / 2.0 + 0.5).clamp(0.0, 1.0);
                out.push((v * 255.0).round_ties_even() as u8);
            }
        }
    }
    out
}

/// Largest file a plain RIFF header can describe with room for its index.
const MAX_AVI: u64 = (1 << 32) - (1 << 20);

/// Fails when so many frames do not fit an AVI file.
pub fn check_avi(width: usize, height: usize, frames: usize) -> Result<()> {
    let stride = (width * 3).next_multiple_of(4) as u64;
    let total = (stride * height as u64 + 8) * frames as u64;
    ensure!(
        total < MAX_AVI,
        "{total} bytes of frames do not fit an AVI file (4 GB); write PNG files"
    );
    Ok(())
}

/// Create the directory of `frames` PNG files. Fails when it holds frames of a
/// longer clip, which would be taken for the end of this one.
pub fn frame_dir(dir: &Path, frames: usize) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let name = e?.file_name().to_string_lossy().into_owned();
        let number = name
            .strip_prefix("frame_")
            .and_then(|n| n.strip_suffix(".png")?.parse::<usize>().ok());
        ensure!(
            number.is_none_or(|n| n < frames),
            "{} holds {name} of a longer clip; remove its frames or give another directory",
            dir.display()
        );
    }
    Ok(())
}

impl Video {
    fn frame_bytes(&self) -> usize {
        self.width * self.height * 3
    }

    pub fn frames(&self) -> usize {
        self.rgb.len() / self.frame_bytes().max(1)
    }

    pub fn frame(&self, i: usize) -> &[u8] {
        &self.rgb[i * self.frame_bytes()..][..self.frame_bytes()]
    }

    /// Write frame `i` as a PNG.
    pub fn save_png(&self, i: usize, path: &Path) -> Result<()> {
        ensure!(i < self.frames(), "frame {i} of {}", self.frames());
        let (w, h) = (self.width as u32, self.height as u32);
        image::save_buffer_with_format(
            path,
            self.frame(i),
            w,
            h,
            image::ExtendedColorType::Rgb8,
            image::ImageFormat::Png,
        )
        .with_context(|| format!("writing {}", path.display()))
    }

    /// Write every frame as `frame_0000.png`, ... into `dir`, which must not hold
    /// frames of a longer clip ([`frame_dir`]).
    pub fn save_frames(&self, dir: &Path) -> Result<()> {
        frame_dir(dir, self.frames())?;
        for i in 0..self.frames() {
            self.save_png(i, &dir.join(format!("frame_{i:04}.png")))?;
        }
        Ok(())
    }

    /// Write an AVI with uncompressed 24-bit frames.
    pub fn save_avi(&self, path: &Path) -> Result<()> {
        check_avi(self.width, self.height, self.frames())?;
        ensure!(self.fps > 0, "0 frames per second");
        let f =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut out = std::io::BufWriter::new(f);
        self.write_avi(&mut out)
            .and_then(|()| out.flush())
            .with_context(|| format!("writing {}", path.display()))
    }

    fn write_avi<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        let (w, h, n) = (self.width as u32, self.height as u32, self.frames() as u32);
        let stride = (self.width * 3).next_multiple_of(4);
        let size = (stride * self.height) as u32;
        let put = |out: &mut W, v: &[u32]| -> std::io::Result<()> {
            v.iter().try_for_each(|x| out.write_all(&x.to_le_bytes()))
        };
        // avih 56, strh 56, strf 40 bytes, each with an 8-byte header.
        let strl = 4 + 64 + 48;
        let hdrl = 4 + 64 + 8 + strl;
        let movi = 4 + n * (size + 8);
        out.write_all(b"RIFF")?;
        put(out, &[4 + 8 + hdrl + 8 + movi + 8 + 16 * n])?;
        out.write_all(b"AVI LIST")?;
        put(out, &[hdrl])?;
        out.write_all(b"hdrlavih")?;
        let rate = size.saturating_mul(self.fps);
        // 0x10: the file has an index.
        put(
            out,
            &[
                56,
                1_000_000 / self.fps,
                rate,
                0,
                0x10,
                n,
                0,
                1,
                size,
                w,
                h,
                0,
                0,
                0,
                0,
            ],
        )?;
        out.write_all(b"LIST")?;
        put(out, &[strl])?;
        out.write_all(b"strlstrh")?;
        put(out, &[56])?;
        out.write_all(b"vidsDIB ")?;
        put(out, &[0, 0, 0, 1, self.fps, 0, n, size, u32::MAX, 0, 0])?;
        out.write_all(&(w as u16).to_le_bytes())?;
        out.write_all(&(h as u16).to_le_bytes())?;
        out.write_all(b"strf")?;
        // BITMAPINFOHEADER: one plane of 24 bits, bottom row first.
        put(out, &[40, 40, w, h, 1 | 24 << 16, 0, size, 0, 0, 0, 0])?;
        out.write_all(b"LIST")?;
        put(out, &[movi])?;
        out.write_all(b"movi")?;
        let mut row = vec![0u8; stride];
        for i in 0..self.frames() {
            out.write_all(b"00db")?;
            put(out, &[size])?;
            for line in self.frame(i).chunks(self.width * 3).rev() {
                for (to, from) in row.chunks_mut(3).zip(line.chunks(3)) {
                    to.copy_from_slice(&[from[2], from[1], from[0]]);
                }
                out.write_all(&row)?;
            }
        }
        out.write_all(b"idx1")?;
        put(out, &[16 * n])?;
        for i in 0..n {
            out.write_all(b"00db")?;
            put(out, &[0x10, 4 + i * (size + 8), size])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video() -> Video {
        Video {
            width: 3,
            height: 2,
            fps: 16,
            rgb: (0..36).collect(),
        }
    }

    #[test]
    fn avi_sizes_and_index_agree_with_the_data() {
        let mut c = std::io::Cursor::new(Vec::new());
        video().write_avi(&mut c).unwrap();
        let b = c.into_inner();
        let u = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(u(4) + 8, b.len());
        // Walk the top-level chunks: they must tile the file.
        let mut at = 12;
        let mut seen = Vec::new();
        while at < b.len() {
            seen.push((b[at..at + 4].to_vec(), at));
            at += 8 + u(at + 4);
        }
        assert_eq!(at, b.len());
        let names: Vec<_> = seen.iter().map(|(n, _)| n.as_slice()).collect();
        assert_eq!(names, [b"LIST".as_slice(), b"LIST", b"idx1"]);
        let (movi, idx) = (seen[1].1 + 8, seen[2].1 + 8);
        for i in 0..2 {
            let at = movi + u(idx + 16 * i + 8);
            assert_eq!(&b[at..at + 4], b"00db");
            // Bottom row first, blue first.
            let first = 18 * i as u8 + 9;
            assert_eq!(b[at + 8..at + 11], [first + 2, first + 1, first]);
        }
        // The stream header list ends where the frames' list starts.
        assert_eq!(&b[seen[0].1 + 8..seen[0].1 + 12], b"hdrl");
    }

    #[test]
    fn pixels_are_rounded_half_to_even() {
        // 0.5 / 255 sits between 0 and 1 and goes to 0.
        let x = |v: f32| v * 2.0 - 1.0;
        let px = to_rgb8(&[x(0.0), x(1.0), x(0.5), 3.0, -3.0, x(0.2)], 1);
        assert_eq!(px, [0, 128, 0, 255, 255, 51]);
    }
}
