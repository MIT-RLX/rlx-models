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

//! Rectification and video decoding against OpenCV. Env-gated:
//! `MEDIA_REF` with `raw.u8`, `rect.u8` and `rectification.json` (a 320x240
//! frame through `initUndistortRectifyMap(CV_16SC2)` + `remap`), and
//! `clip.mp4` with `frameN.u8` decoded by `cv2.VideoCapture`.

use std::path::PathBuf;

use rlx_orthoslam::flexglue::Rgb;
use rlx_orthoslam::lie::Mat3;
use rlx_orthoslam::rectify::Rectifier;
use rlx_orthoslam::video::VideoSource;

fn diff(a: &[u8], b: &[u8]) -> (f64, u8) {
    let mut sum = 0u64;
    let mut max = 0u8;
    for (x, y) in a.iter().zip(b) {
        let d = x.abs_diff(*y);
        sum += d as u64;
        max = max.max(d);
    }
    (sum as f64 / a.len() as f64, max)
}

#[test]
fn rectification_and_video_match_opencv() {
    let Some(dir) = rlx_ir::env::read_os("MEDIA_REF") else {
        eprintln!("skipped: set MEDIA_REF");
        return;
    };
    let dir = PathBuf::from(dir);
    let k = Mat3::new(280.0, 0.0, 159.5, 0.0, 280.0, 119.5, 0.0, 0.0, 1.0);
    let r = Rectifier::load(&dir.join("rectification.json"), &k, (320, 240)).unwrap();
    let raw = Rgb {
        w: 320,
        h: 240,
        data: std::fs::read(dir.join("raw.u8")).unwrap(),
    };
    let ours = r.apply(&raw).unwrap();
    let (mean, max) = diff(&ours.data, &std::fs::read(dir.join("rect.u8")).unwrap());
    eprintln!("rectification vs cv2.remap: mean abs {mean:.4}, max {max}");
    assert!(max <= 1, "{max}");

    let mut v = VideoSource::open(&dir.join("clip.mp4")).unwrap();
    assert_eq!((v.info.count, v.info.size), (50, (320, 240)));
    assert!((v.info.fps - 25.0).abs() < 1e-9);
    // sequential, a short hop, a long seek forward, and a seek back
    for i in [0usize, 1, 7, 30, 49, 1] {
        let f = v.frame(i).unwrap();
        let (mean, max) = diff(
            &f.data,
            &std::fs::read(dir.join(format!("frame{i}.u8"))).unwrap(),
        );
        eprintln!("frame {i} vs cv2.VideoCapture: mean abs {mean:.3}, max {max}");
        assert!(mean < 2.0, "frame {i}: {mean}");
    }
}
