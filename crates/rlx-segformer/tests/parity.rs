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

//! Command line.
//! Real checkpoints against transformers. `$RLX_SEGFORMER_MODELS`: a folder with one
//! folder per checkpoint, each holding its `reference.safetensors`
//! (`scripts/segformer_dump_reference.py real`). Prints SKIP when unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Reference, relative};
use rlx_segformer::{Head, Resize, Segformer, Segmentation};

/// Logits, relative to the largest one.
const TOLERANCE: f32 = 1e-5;
/// Share of a map's pixels that may differ: those on the border of two classes.
const PIXELS: f64 = 1e-4;

#[test]
fn real_checkpoints() {
    let Some(root) = rlx_ir::env::var_os("RLX_SEGFORMER_MODELS").map(PathBuf::from) else {
        eprintln!("SKIP: RLX_SEGFORMER_MODELS unset");
        return;
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("RLX_SEGFORMER_MODELS")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("reference.safetensors").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no reference under {}", root.display());
    let mut failed = vec![];
    for dir in dirs {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let r = Reference::open(&dir.join("reference.safetensors"));
        let (noise, torch_ms, sizes) = (r.meta("noise"), r.meta("ms"), r.meta("sizes"));
        let mut m = Segformer::builder()
            .model_dir(&dir)
            .build()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        for i in (0..).take_while(|i| r.has(&format!("rgb_{i}"))) {
            let (rgb, s) = r.bytes(&format!("rgb_{i}"));
            let mut pre = m.preprocess().clone();
            if let Ok(size) = serde_json::from_value(sizes[i].clone()) {
                pre.resize = Resize::Exact(size);
            }
            let (pixels, size) = pre.apply(&rgb, s[0], s[1]).expect("image");
            let want = r.floats(&format!("pixels_{i}"));
            let e_px = relative(&pixels, &want);
            let y = m.run_pixels(&want, size).expect("run");
            let shape = r.shape(&format!("logits_{i}"));
            assert_eq!(shape[0], y.classes, "{name}");
            assert!(shape.len() == 1 || shape[1..] == y.grid, "{name}");
            let e = relative(&y.data, &r.floats(&format!("logits_{i}")));
            // from our own pixels and logits, as a user gets it
            let mut off = 0.0;
            if m.config().head != Head::Classification {
                let y = m.run_pixels(&pixels, size).expect("run");
                let map = Segmentation::from_logits(&y.data, y.classes, y.grid, [s[0], s[1]]);
                let (want, _) = r.bytes(&format!("map_{i}"));
                let map = map.expect("map").classes;
                let n = map.iter().zip(&want).filter(|(a, b)| **a != u32::from(**b));
                off = n.count() as f64 / want.len() as f64;
            }
            let mut ms: Vec<f64> = (0..5)
                .map(|_| {
                    let t = Instant::now();
                    m.run_pixels(&want, size).expect("run");
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            eprintln!(
                "{name} {}x{} at {}x{}: pixels {e_px:.1e}, logits {e:.1e} (torch {:.1e}), \
                 map {off:.1e} (torch {:.1e}); {:.0} ms, best {:.0} (torch {:.0})",
                s[0],
                s[1],
                size[0],
                size[1],
                noise[i][0].as_f64().unwrap_or(0.0),
                noise[i][1].as_f64().unwrap_or(0.0),
                ms[2],
                ms[0],
                torch_ms[i].as_f64().unwrap_or(0.0)
            );
            if e_px >= 1e-6 || e >= TOLERANCE || off >= PIXELS {
                failed.push(format!("{name} {i}"));
            }
        }
    }
    assert!(failed.is_empty(), "out of tolerance: {failed:?}");
}
