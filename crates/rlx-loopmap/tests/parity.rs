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

//! Parity against the released PyTorch LoopMap, per pass.
//!
//! Fixtures come from `scripts/loopmap_reference.py` (`tiny` builds a small
//! random model with the released modules; `real` runs the gated
//! checkpoint). Set `LOOPMAP_FIXTURE_DIR` to its output directory
//! (`model.safetensors`, `config.json`, `fixture.safetensors`) and
//! optionally `LOOPMAP_DEVICE` (default cpu).

use rlx_depth_pro2::Weights;
use rlx_loopmap::{Geometry, LoopMap, Stopping};
use rlx_runtime::Device;
use std::path::PathBuf;

fn fixture_dir() -> Option<PathBuf> {
    rlx_ir::env::read("LOOPMAP_FIXTURE_DIR")
        .ok()
        .map(PathBuf::from)
}

fn device() -> Device {
    let name = rlx_ir::env::read("LOOPMAP_DEVICE").unwrap_or_else(|_| "cpu".into());
    rlx_cli::parse_standard_device("loopmap", &name).expect("LOOPMAP_DEVICE")
}

/// Largest absolute difference relative to the reference's largest magnitude.
fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn passes_match_reference() {
    let Some(dir) = fixture_dir() else {
        eprintln!("LOOPMAP_FIXTURE_DIR unset; skipping");
        return;
    };
    let fx = Weights::open(dir.join("fixture.safetensors")).unwrap();
    let (images, shape) = fx.get("images").unwrap();
    let g = Geometry {
        frames: shape[0],
        height: shape[2],
        width: shape[3],
    };
    let mut lm = LoopMap::open(&dir, device()).unwrap();
    let unused = rlx_loopmap::runner::unused_tensors(lm.model(), lm.weights(), g).unwrap();
    assert!(unused.is_empty(), "unused checkpoint tensors: {unused:?}");

    let mut state = lm.encode(images, g).unwrap();
    let e = rel_err(&state.x0, &fx.get("x0").unwrap().0);
    eprintln!("x0 rel err {e:.2e}");
    assert!(e < 1e-4, "x0 rel err {e}");

    let signals = &fx.get("signals").unwrap().0;
    let mut k = 1;
    while fx.has(&format!("z{k}")) {
        let delta = lm.step(&mut state).unwrap();
        let ez = rel_err(&state.z, &fx.get(&format!("z{k}")).unwrap().0);
        let d = lm.decode(&state).unwrap();
        let ep = rel_err(&d.pose_enc, &fx.get(&format!("pose{k}")).unwrap().0);
        let ed = rel_err(&d.depth, &fx.get(&format!("depth{k}")).unwrap().0);
        let es = match delta {
            Some(v) => ((v - signals[k - 2]) / signals[k - 2]).abs(),
            None => 0.0,
        };
        eprintln!(
            "pass {k}: z {ez:.2e}  pose {ep:.2e}  depth {ed:.2e}  delta {delta:?} vs {:?} ({es:.2e})",
            signals.get(k.wrapping_sub(2))
        );
        assert_eq!(delta.is_some(), k > 1);
        assert!(
            ez < 1e-3 && ep < 1e-3 && ed < 1e-3 && es < 1e-3,
            "pass {k} mismatch"
        );
        k += 1;
    }

    let cutoff = fx.get("stop_cutoff").unwrap().0[0];
    let want = fx.get("stop_step").unwrap().0[0] as usize;
    let out = lm
        .run(
            images,
            g,
            Stopping {
                cutoff,
                max_steps: k - 1,
                patience: 1,
            },
            &[],
        )
        .unwrap();
    assert_eq!(out.stop_step, want, "stop step");
    let ep = rel_err(
        &out.endpoint.pose_enc,
        &fx.get(&format!("pose{want}")).unwrap().0,
    );
    assert!(ep < 1e-3, "endpoint pose {ep}");
    let cams = out.cameras().unwrap();
    assert_eq!(cams.points.len(), g.frames * g.height * g.width * 3);
}

/// `load_images` against the reference's `loopmap.load_images` (Pillow
/// bicubic, EXIF). Needs a `real`-mode fixture and the same files in
/// `LOOPMAP_FIXTURE_IMAGES` (comma-separated) plus `LOOPMAP_LONG_SIDE`.
#[test]
fn images_load_like_reference() {
    let (Some(dir), Ok(list)) = (fixture_dir(), rlx_ir::env::read("LOOPMAP_FIXTURE_IMAGES")) else {
        eprintln!("LOOPMAP_FIXTURE_DIR / LOOPMAP_FIXTURE_IMAGES unset; skipping");
        return;
    };
    let long: usize = rlx_ir::env::read("LOOPMAP_LONG_SIDE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let paths: Vec<&str> = list.split(',').collect();
    let (px, h, w) = rlx_loopmap::preprocess::load_images(&paths, long, 16).unwrap();
    let fx = Weights::open(dir.join("fixture.safetensors")).unwrap();
    let (want, shape) = fx.get("images").unwrap();
    assert_eq!((h, w), (shape[2], shape[3]), "inference size");
    let diff = px
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("{} views {h}×{w}: max |Δ| {diff:.2e}", paths.len());
    assert!(diff < 0.5 / 255.0, "resized pixels differ by {diff}");
}
