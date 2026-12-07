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

//! DINOv2 value facet (block 18, 448 px, batch 2) against PyTorch fp32
//! (`scripts/dinov2_reference.py`). Env-gated: `DINOV2_PTH`, `DINOV2_REF`;
//! `DINOV2_DEVICE` selects the backend.

use std::path::PathBuf;

use rlx_orthoslam::flexglue::Rgb;
use rlx_orthoslam::nn::Weights;
use rlx_orthoslam::retrieval::ValueExtractor;

#[test]
fn dinov2_value_facet_matches_pytorch() {
    let (Some(pth), Some(refdir)) = (
        rlx_ir::env::read_os("DINOV2_PTH"),
        rlx_ir::env::read_os("DINOV2_REF"),
    ) else {
        eprintln!("skipped: set DINOV2_PTH and DINOV2_REF");
        return;
    };
    let device = rlx_ir::env::read_os("DINOV2_DEVICE")
        .and_then(|s| rlx_cli::parse_device(s.to_str()?).ok())
        .unwrap_or(rlx_runtime::Device::Cpu);
    let dir = PathBuf::from(refdir);
    let side = 448;
    let raw = std::fs::read(dir.join("tiles.u8")).unwrap();
    let tiles: Vec<Rgb> = raw
        .chunks(side * side * 3)
        .map(|d| Rgb {
            w: side,
            h: side,
            data: d.to_vec(),
        })
        .collect();
    let w = Weights::load(&PathBuf::from(pth)).unwrap();
    let mut ex = ValueExtractor::new(&w, side, 18, 2, device).unwrap();
    let t = std::time::Instant::now();
    let ours: Vec<f32> = ex.extract(&tiles).concat();
    eprintln!("batch of 2: {:.2} s", t.elapsed().as_secs_f64());
    let b = std::fs::read(dir.join("values.f32")).unwrap();
    let r: Vec<f32> = b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(ours.len(), r.len());
    // per-token cosine (both sides are unit vectors)
    let mut worst = 1f32;
    let mut err = 0f32;
    for (a, q) in ours.chunks(1024).zip(r.chunks(1024)) {
        worst = worst.min(a.iter().zip(q).map(|(x, y)| x * y).sum());
        err = err.max(
            a.iter()
                .zip(q)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max),
        );
    }
    eprintln!("worst token cosine {worst:.7}, max abs error {err:.2e}");
    assert!(worst > 0.99999, "{worst}");
}
