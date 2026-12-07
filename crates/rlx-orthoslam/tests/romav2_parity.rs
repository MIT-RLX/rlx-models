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

//! RoMa v2 against PyTorch fp32 intermediates written by
//! `scripts/romav2_reference.py`. Env-gated: `ROMAV2_PT` (checkpoint),
//! `ROMAV2_REF` (dump directory); `ROMAV2_DEVICE` selects the backend.

use std::path::{Path, PathBuf};

use rlx_orthoslam::flexglue::Rgb;
use rlx_orthoslam::romav2::{RomaV2, Setting};

fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn image(dir: &Path, name: &str, meta: &serde_json::Value) -> Rgb {
    let s = meta[name].as_array().unwrap();
    Rgb {
        h: s[0].as_u64().unwrap() as usize,
        w: s[1].as_u64().unwrap() as usize,
        data: std::fs::read(dir.join(format!("{name}.u8"))).unwrap(),
    }
}

/// (cosine, max abs error, max abs reference)
fn compare(a: &[f32], b: &[f32]) -> (f64, f32, f32) {
    assert_eq!(a.len(), b.len());
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    let mut err = 0f32;
    let mut mx = 0f32;
    for (x, y) in a.iter().zip(b) {
        ab += (*x as f64) * (*y as f64);
        aa += (*x as f64).powi(2);
        bb += (*y as f64).powi(2);
        err = err.max((x - y).abs());
        mx = mx.max(y.abs());
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-30), err, mx)
}

/// Channel-first `[c, h, w]` -> channel-last `[h, w, c]`.
fn hwc(x: &[f32], c: usize) -> Vec<f32> {
    let n = x.len() / c;
    (0..n * c).map(|i| x[(i % c) * n + i / c]).collect()
}

#[test]
fn romav2_matches_pytorch() {
    let (Some(pt), Some(refdir)) = (
        rlx_ir::env::read_os("ROMAV2_PT"),
        rlx_ir::env::read_os("ROMAV2_REF"),
    ) else {
        eprintln!("skipped: set ROMAV2_PT and ROMAV2_REF");
        return;
    };
    let device = rlx_ir::env::read_os("ROMAV2_DEVICE")
        .and_then(|s| rlx_cli::parse_device(s.to_str()?).ok())
        .unwrap_or(rlx_runtime::Device::Cpu);
    let dir = PathBuf::from(refdir);
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    let (a, b) = (image(&dir, "image0", &meta), image(&dir, "image1", &meta));
    let mut roma = RomaV2::load(&PathBuf::from(pt), Setting::Turbo, device).unwrap();
    roma.capture = true;
    for (name, setting) in [
        ("turbo", Setting::Turbo),
        ("fast", Setting::Fast),
        ("precise", Setting::Precise),
    ] {
        if !dir.join(format!("{name}_warp.f32")).exists() {
            eprintln!("{name}: no reference dump");
            continue;
        }
        roma.use_setting(setting);
        let t = std::time::Instant::now();
        let preds = roma.match_pair(&a, &b).unwrap();
        eprintln!(
            "{name}: {:.2} s, {:?}",
            t.elapsed().as_secs_f64(),
            roma.last_timing_ms
        );
        let report = |what: &str, ours: &[f32], key: &str| {
            let r = read_f32(&dir, &format!("{name}_{key}"));
            let (cos, err, mx) = compare(ours, &r);
            eprintln!("  {what:<12} cosine {cos:.7}  max err {err:.2e}  (max |ref| {mx:.2e})");
            cos
        };
        let c11 = report("layer 11", &roma.captured["fa11"], "fa11");
        let c17 = report("layer 17", &roma.captured["fa17"], "fa17");
        report("mv features", &roma.captured["mv"], "mv");
        if dir.join(format!("{name}_mv_f32rope.f32")).exists() {
            report("mv f32 rope", &roma.captured["mv"], "mv_f32rope");
        }
        let head = roma.captured["head"].clone();
        let n = head.len() / 3;
        let hw: Vec<f32> = hwc(&head[..2 * n], 2);
        let ch = report("head warp", &hw, "head_warp");
        report("head logit", &head[2 * n..], "head_confidence");
        let warp: Vec<f32> = preds.warp.iter().flatten().copied().collect();
        let cw = report("warp", &warp, "warp");
        let co = report("overlap", &preds.overlap, "overlap");
        let conf = read_f32(&dir, &format!("{name}_confidence"));
        let prec_ref: Vec<f32> = conf.chunks(4).flat_map(|c| [c[1], c[2], c[3]]).collect();
        let prec: Vec<f32> = preds.precision.iter().flatten().copied().collect();
        let (cp, _, _) = compare(&prec, &prec_ref);
        let ro_all = read_f32(&dir, &format!("{name}_overlap"));
        let keep: Vec<bool> = ro_all.iter().map(|o| *o > 0.5).collect();
        let sel = |v: &[f32]| -> Vec<f32> {
            v.chunks(3)
                .zip(&keep)
                .filter(|(_, k)| **k)
                .flat_map(|(c, _)| c.to_vec())
                .collect()
        };
        let (cpc, _, _) = compare(&sel(&prec), &sel(&prec_ref));
        eprintln!("  precision    cosine {cp:.7} (overlap > 0.5: {cpc:.7})");
        // warp in pixels of B
        let rw = read_f32(&dir, &format!("{name}_warp"));
        let ro = read_f32(&dir, &format!("{name}_overlap"));
        let px = |p: &[f32], q: &[f32]| {
            (((p[0] - q[0]) * b.w as f32 / 2.0).powi(2)
                + ((p[1] - q[1]) * b.h as f32 / 2.0).powi(2))
            .sqrt()
        };
        let mut confident_max = 0f32;
        for (label, min_overlap) in [("all", -1.0), ("overlap > 0.5", 0.5)] {
            let mut d: Vec<f32> = warp
                .chunks(2)
                .zip(rw.chunks(2))
                .zip(&ro)
                .filter(|(_, o)| **o > min_overlap)
                .map(|((p, q), _)| px(p, q))
                .collect();
            d.sort_by(|x, y| x.total_cmp(y));
            eprintln!(
                "  warp px error ({label}, {} cells): median {:.4}, p99 {:.4}, max {:.4}",
                d.len(),
                d[d.len() / 2],
                d[d.len() * 99 / 100],
                d[d.len() - 1]
            );
            confident_max = d[d.len() - 1];
        }
        if let Some(bw) = &preds.backward {
            let rw = read_f32(&dir, &format!("{name}_warp_ba"));
            let ro = read_f32(&dir, &format!("{name}_overlap_ba"));
            let warp: Vec<f32> = bw.warp.iter().flatten().copied().collect();
            let mut d: Vec<f32> = warp
                .chunks(2)
                .zip(rw.chunks(2))
                .zip(&ro)
                .filter(|(_, o)| **o > 0.5)
                .map(|((p, q), _)| {
                    (((p[0] - q[0]) * a.w as f32 / 2.0).powi(2)
                        + ((p[1] - q[1]) * a.h as f32 / 2.0).powi(2))
                    .sqrt()
                })
                .collect();
            d.sort_by(|x, y| x.total_cmp(y));
            let (co_ba, _, _) = compare(&bw.overlap, &ro);
            eprintln!(
                "  backward: overlap cosine {co_ba:.7}; warp px error (overlap > 0.5, {} cells): median {:.4}, max {:.4}",
                d.len(),
                d[d.len() / 2],
                d[d.len() - 1]
            );
            assert!(co_ba > 0.9999 && d[d.len() - 1] < 0.5);
        }
        assert!(c11 > 0.99999 && c17 > 0.99999 && ch > 0.9999 && cw > 0.999 && co > 0.9999);
        // where RoMa sees overlap (the cells sampling draws from): sub-0.1 px
        // on the low-resolution grids, sub-0.5 px on the 1280 px grid
        let bound = if setting.hr_side().is_some() {
            0.5
        } else {
            0.1
        };
        assert!(confident_max < bound, "{confident_max}");
    }
}

#[test]
fn bf16_rope_tables_match_pytorch() {
    let (Some(pt), Some(refdir)) = (
        rlx_ir::env::read_os("ROMAV2_PT"),
        rlx_ir::env::read_os("ROMAV2_REF"),
    ) else {
        return;
    };
    let w = rlx_orthoslam::nn::Weights::load(&PathBuf::from(pt)).unwrap();
    let periods = &w.get("matcher.mv_vit.rope_embed.periods").unwrap().0;
    for n in [20usize, 32, 40] {
        let f = PathBuf::from(&refdir).join(format!("rope{n}"));
        if !f.with_extension("f32").exists() {
            continue;
        }
        let r = read_f32(f.parent().unwrap(), &format!("rope{n}"));
        let (c, s) = rlx_orthoslam::vit::rope_tables(periods, n, n, 64, true);
        let half = r.len() / 2;
        let bad_c = c.iter().zip(&r[..half]).filter(|(a, b)| a != b).count();
        let bad_s = s.iter().zip(&r[half..]).filter(|(a, b)| a != b).count();
        eprintln!("rope {n}x{n}: {bad_c} cos and {bad_s} sin entries differ of {half}");
    }
}
