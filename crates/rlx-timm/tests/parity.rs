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

//! Real checkpoints against transformers / timm. `$RLX_TIMM_MODELS`: a folder with
//! one folder per checkpoint, each holding its `reference.safetensors`
//! (`scripts/timm_dump_reference.py real`). Prints SKIP when unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Reference, relative};
use rlx_timm::ImageClassifier;

#[test]
fn real_checkpoints() {
    let Some(root) = rlx_ir::env::var_os("RLX_TIMM_MODELS").map(PathBuf::from) else {
        eprintln!("SKIP: RLX_TIMM_MODELS unset");
        return;
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("RLX_TIMM_MODELS")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("reference.safetensors").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no reference under {}", root.display());
    let mut failed = vec![];
    for dir in dirs {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let r = Reference::open(&dir.join("reference.safetensors"));
        let mut m = ImageClassifier::builder()
            .model_dir(&dir)
            .build()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let n = (0..).take_while(|i| r.has(&format!("rgb_{i}"))).count();
        let (mut pixels, mut worst) = (vec![], 0f32);
        for i in 0..n {
            let (rgb, w, h) = r.rgb(&format!("rgb_{i}"));
            let want = r.floats(&format!("pixels_{i}"));
            let got = m.config().preprocess.apply(&rgb, w, h).expect("image");
            worst = worst.max(relative(&got, &want));
            pixels.extend(want);
        }
        let y = m.run_pixels(&pixels).expect("run");
        let noise = r.meta("noise");
        let mut line = format!("{name}: {n} images, pixels {worst:.1e}");
        let mut bad = worst >= 1e-6;
        for (key, got) in [
            ("features", &y.features),
            ("logits", &y.logits),
            ("pooled", &y.pooled),
        ] {
            if !r.has(key) {
                assert!(got.is_empty(), "{name} {key}");
                continue;
            }
            let e = relative(got, &r.floats(key));
            line += &format!(
                ", {key} {e:.1e} (torch {:.1e})",
                noise[key].as_f64().unwrap_or(0.0)
            );
            bad |= e >= TOLERANCE;
        }
        let one = &pixels[..pixels.len() / n];
        let mut ms: Vec<f64> = (0..9)
            .map(|_| {
                let t = Instant::now();
                m.run_pixels(one).expect("run");
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        eprintln!("{line}; {:.1} ms per image, best {:.1}", ms[4], ms[0]);
        if bad {
            failed.push(name.into_owned());
        }
    }
    assert!(failed.is_empty(), "out of tolerance: {failed:?}");
}

const TOLERANCE: f32 = 1e-5;
