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

//! Parity of the RLX FlexGlue against the PyTorch reference (fp32, CPU).
//!
//! Env-gated: `FLEXGLUE_PTH` (the `flexglue.pth` checkpoint) and
//! `FLEXGLUE_REF` (a directory written by `scripts/flexglue_reference.py`).
//! `FLEXGLUE_SIZE` selects the descriptor size (default 256),
//! `FLEXGLUE_DEVICE` the backend (default `cpu`; the crate must be built with
//! the matching feature).

use std::path::PathBuf;

use rlx_orthoslam::flexglue::{FlexGlue, MatchOptions, Rgb, Weights};
use rlx_runtime::Device;

fn env_path(key: &str) -> Option<PathBuf> {
    rlx_ir::env::read_os(key).map(PathBuf::from)
}

fn read_f32(dir: &std::path::Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn image(dir: &std::path::Path, name: &str, meta: &serde_json::Value) -> Rgb {
    let shape = &meta[name];
    let (h, w) = (
        shape[0].as_u64().unwrap() as usize,
        shape[1].as_u64().unwrap() as usize,
    );
    Rgb {
        w,
        h,
        data: std::fs::read(dir.join(format!("{name}.u8"))).unwrap(),
    }
}

/// Cosine similarity and max abs error.
fn compare(name: &str, got: &[f32], want: &[f32]) -> (f64, f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let (mut dot, mut ng, mut nw, mut maxe) = (0f64, 0f64, 0f64, 0f32);
    for (a, b) in got.iter().zip(want) {
        dot += (*a as f64) * (*b as f64);
        ng += (*a as f64).powi(2);
        nw += (*b as f64).powi(2);
        maxe = maxe.max((a - b).abs());
    }
    let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-30);
    eprintln!("{name:>14}: cosine {cos:.7}  max|diff| {maxe:.3e}");
    (cos, maxe)
}

#[test]
fn flexglue_matches_pytorch() {
    let (Some(pth), Some(dir)) = (env_path("FLEXGLUE_PTH"), env_path("FLEXGLUE_REF")) else {
        eprintln!("skipped: set FLEXGLUE_PTH and FLEXGLUE_REF");
        return;
    };
    let size: usize = rlx_ir::env::read_os("FLEXGLUE_SIZE")
        .and_then(|s| s.to_str()?.parse().ok())
        .unwrap_or(256);
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    let device = rlx_ir::env::read_os("FLEXGLUE_DEVICE")
        .and_then(|s| rlx_cli::parse_device(s.to_str()?).ok())
        .unwrap_or(Device::Cpu);
    eprintln!("device {device:?}, size {size}");
    let mut fg = FlexGlue::new(Weights::load(&pth).unwrap(), size, device).unwrap();
    let (img0, img1) = (image(&dir, "image0", &meta), image(&dir, "image1", &meta));
    let p = |s: &str| format!("s{size}_{s}");

    let x0 = fg.preprocess(&img0);
    let (c, _) = compare("input", &x0, &read_f32(&dir, &p("input0")));
    assert!(c > 0.99999);

    // Each stage from the reference's own inputs, so errors do not compound.
    let f0 = fg.describe(&x0);
    let f1 = fg.describe(&fg.preprocess(&img1));
    let (c, _) = compare("features0", &f0, &read_f32(&dir, &p("features0")));
    assert!(c > 0.9999);
    let (c, _) = compare("features1", &f1, &read_f32(&dir, &p("features1")));
    assert!(c > 0.9999);

    let (rf0, rf1) = (
        read_f32(&dir, &p("features0")),
        read_f32(&dir, &p("features1")),
    );
    let (t0, t1) = fg.decode_pair(&rf0, &rf1).unwrap();
    // The reference stores cross features as [512, h, w].
    let chw = |t: &[f32]| {
        let n = t.len() / 512;
        let mut o = vec![0f32; t.len()];
        for i in 0..n {
            for c in 0..512 {
                o[c * n + i] = t[i * 512 + c];
            }
        }
        o
    };
    let (c, _) = compare("cf0", &chw(&t0), &read_f32(&dir, &p("cf0")));
    assert!(c > 0.9999);
    let (c, _) = compare("cf1", &chw(&t1), &read_f32(&dir, &p("cf1")));
    assert!(c > 0.9999);
    let covis = fg.covisibility(&t0, &t1);
    let want = meta[p("covisibility")].as_f64().unwrap() as f32;
    eprintln!("  covisibility {covis:.5} vs {want:.5}");
    assert!((covis - want).abs() < 1e-3);

    // Dense correspondences from the reference cross features.
    let tok = |v: &[f32]| {
        let n = v.len() / 512;
        let mut o = vec![0f32; v.len()];
        for c in 0..512 {
            for i in 0..n {
                o[i * 512 + c] = v[c * n + i];
            }
        }
        o
    };
    let (r0, r1) = (
        tok(&read_f32(&dir, &p("cf0"))),
        tok(&read_f32(&dir, &p("cf1"))),
    );
    let d01 = fg.grid_correspondences(&r0, &r1);
    let d10 = fg.grid_correspondences(&r1, &r0);
    let flat = |d: &[[f32; 2]]| {
        d.iter()
            .flat_map(|v| v.iter().copied())
            .collect::<Vec<f32>>()
    };
    let want01 = read_f32(&dir, &p("dense_p2d0_n1"));
    let got01 = flat(&d01.p2d);
    // Positions: fraction of cells within 0.5 px of the descriptor input.
    let px = size as f32 / 2.0;
    let close = got01
        .chunks(2)
        .zip(want01.chunks(2))
        .filter(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() * px < 0.5)
        .count();
    eprintln!("  dense 0->1 within 0.5 px: {close} / {}", got01.len() / 2);
    assert!(close as f32 >= 0.99 * (got01.len() / 2) as f32);
    let (c, _) = compare(
        "dense_conf0",
        &d01.confidence,
        &read_f32(&dir, &p("dense_conf0")),
    );
    assert!(c > 0.999);
    let (c, _) = compare(
        "dense_conf1",
        &d10.confidence,
        &read_f32(&dir, &p("dense_conf1")),
    );
    assert!(c > 0.999);
    let (g0, g1) = fg.gate_dense(&d01, &d10, &MatchOptions::default());
    let (c, _) = compare("gated_conf0", &g0, &read_f32(&dir, &p("gated_conf0")));
    assert!(c > 0.99);
    let (c, _) = compare("gated_conf1", &g1, &read_f32(&dir, &p("gated_conf1")));
    assert!(c > 0.99);

    // End to end: the number of sampled matches is close to the reference's.
    let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0);
    let m = fg
        .match_pair(&img0, &img1, &MatchOptions::default(), &mut rng)
        .unwrap();
    let want = meta[p("num_matches")].as_u64().unwrap() as f32;
    eprintln!("  matches {} vs reference {want}", m.scores.len());
    assert!((m.scores.len() as f32 - want).abs() < 0.1 * want + 20.0);
}

#[test]
fn flexglue_transformer_layer0() {
    let (Some(pth), Some(dir)) = (env_path("FLEXGLUE_PTH"), env_path("FLEXGLUE_REF")) else {
        return;
    };
    use rlx_orthoslam::flexglue::{compile, graph};
    let w = Weights::load(&pth).unwrap();
    let n = 32 * 32;
    let tok = |v: &[f32]| {
        let mut o = vec![0f32; v.len()];
        for c in 0..256 {
            for i in 0..n {
                o[i * 256 + c] = v[c * n + i];
            }
        }
        o
    };
    let (f0, f1) = (
        tok(&read_f32(&dir, "s256_features0")),
        tok(&read_f32(&dir, "s256_features1")),
    );
    let fg = FlexGlue::new(Weights::load(&pth).unwrap(), 256, Device::Cpu).unwrap();
    let (cos, sin) = fg.rotary_tables().unwrap();
    for (layers, self_only, name) in [
        (0, false, "proj0"),
        (1, true, "self0"),
        (1, false, "cross0"),
    ] {
        let (g, p) = graph::transformer_graph_partial(&w, n, n, layers, self_only).unwrap();
        let mut c = compile(g, p, Device::Cpu);
        let out = c.run(&[
            ("f0", &f0),
            ("f1", &f1),
            ("cos0", &cos),
            ("sin0", &sin),
            ("cos1", &cos),
            ("sin1", &sin),
        ]);
        compare(name, &out[0], &read_f32(&dir, &format!("l0_{name}")));
    }
}
