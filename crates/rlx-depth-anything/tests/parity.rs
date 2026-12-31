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

//! Real checkpoints against transformers. `$RLX_DEPTH_ANYTHING_MODELS`: a folder with
//! one folder per checkpoint, each holding its `reference.safetensors`
//! (`scripts/depth_anything_dump_reference.py real`). Prints SKIP when unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Reference, relative};
use rlx_depth_anything::DepthAnything;

const TOLERANCE: f32 = 1e-5;

#[test]
fn real_checkpoints() {
    let Some(root) = rlx_ir::env::var_os("RLX_DEPTH_ANYTHING_MODELS").map(PathBuf::from) else {
        eprintln!("SKIP: RLX_DEPTH_ANYTHING_MODELS unset");
        return;
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("RLX_DEPTH_ANYTHING_MODELS")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("reference.safetensors").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no reference under {}", root.display());
    let mut failed = vec![];
    for dir in dirs {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let r = Reference::open(&dir.join("reference.safetensors"));
        let noise = r.meta("noise");
        let mut m = DepthAnything::builder()
            .model_dir(&dir)
            .build()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let mut i = 0;
        while r.has(&format!("rgb_{i}")) {
            let (rgb, h, w) = r.rgb(&format!("rgb_{i}"));
            let (got, size) = m.preprocess().apply(&rgb, h, w).expect("image");
            let pixels = relative(&got, &r.floats(&format!("pixels_{i}")));
            let y = m.run_pixels(&got, size).expect("run").remove(0);
            let key = format!("depth_{i}");
            assert_eq!(vec![y.height, y.width], r.shape(&key), "{name} {i}");
            let want = r.floats(&key);
            let depth = relative(&y.data, &want);
            let post = relative(&y.resized(h, w).data, &r.floats(&format!("post_{i}")));
            let mut ms: Vec<f64> = (0..5)
                .map(|_| {
                    let t = Instant::now();
                    m.run_pixels(&got, size).expect("run");
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            eprintln!(
                "{name} {w}x{h} at {}x{}: pixels {pixels:.1e}, depth {depth:.1e} (torch {:.1e}), \
                 at the photo's size {post:.1e}; {:.0} ms, best {:.0}",
                size[1],
                size[0],
                noise[i].as_f64().unwrap_or(0.0),
                ms[2],
                ms[0]
            );
            if pixels >= 1e-6 || depth >= TOLERANCE || post >= TOLERANCE {
                failed.push(format!("{name} {i}"));
            }
            i += 1;
        }
        assert!(i > 0, "{name}: empty reference");
    }
    assert!(failed.is_empty(), "out of tolerance: {failed:?}");
}
