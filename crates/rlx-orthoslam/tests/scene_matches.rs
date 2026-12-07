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

//! Orthophoto matches of a prepared scene's first frame, scored against its
//! known first pose (ortho-epipolar residuals and the fitted single-frame
//! pose). Env-gated: `ORTHOSLAM_SCENE` (with `first_pose.json`) and
//! `FLEXGLUE_PTH`; `FLEXGLUE_DEVICE` selects the backend (default `cpu`).

use std::path::PathBuf;
use std::sync::Arc;

use rand::SeedableRng;
use rlx_orthoslam::flexglue::{FlexGlue, MatchOptions};
use rlx_orthoslam::lie::{Mat3, Vec3};
use rlx_orthoslam::ortho::{epi_residual, ortho_f, ransac_ortho};
use rlx_orthoslam::pipeline::MapMatcher;
use rlx_orthoslam::scene::Scene;

#[test]
fn first_frame_matches_agree_with_the_known_pose() {
    let (Some(scene), Some(pth)) = (
        rlx_ir::env::read_os("ORTHOSLAM_SCENE"),
        rlx_ir::env::read_os("FLEXGLUE_PTH"),
    ) else {
        eprintln!("skipped: set ORTHOSLAM_SCENE and FLEXGLUE_PTH");
        return;
    };
    let device = rlx_ir::env::read_os("FLEXGLUE_DEVICE")
        .and_then(|s| rlx_cli::parse_device(s.to_str()?).ok())
        .unwrap_or(rlx_runtime::Device::Cpu);
    let root = PathBuf::from(scene);
    let s = Scene::open(&root).unwrap();
    let pose: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("first_pose.json")).unwrap())
            .unwrap();
    let rv: Vec<f64> = pose["R"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
        .collect();
    let r = Mat3::from_row_slice(&rv);
    let c: Vec<f64> = pose["C"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let c = Vec3::new(c[0], c[1], c[2]);
    let agl = pose["agl"].as_f64().unwrap();
    let mut m = MapMatcher {
        model: FlexGlue::load(&PathBuf::from(pth), 640, device).unwrap(),
        ortho: Arc::new(s.orthophoto().unwrap()),
        k: s.k,
        size: s.size,
        options: MatchOptions::default(),
        rng: rand::rngs::StdRng::seed_from_u64(0),
        surface: None,
        durations_s: Vec::new(),
    };
    let img = s.frames().unwrap().frame(0).unwrap();
    let res = m.match_image(0, &img, &r, &c, agl, 10.0).unwrap();
    // Second call: steady-state timing per stage.
    let res = m.match_image(0, &img, &r, &c, agl, 10.0).unwrap_or(res);
    eprintln!("stage ms: {:?}", m.model.last_timing_ms);
    let f = ortho_f(&s.k, &r, &c);
    let mut e: Vec<f64> = res
        .x
        .iter()
        .zip(&res.xy)
        .map(|(x, xy)| epi_residual(&f, x, xy))
        .collect();
    let n = e.len();
    let mean = e.iter().sum::<f64>() / n as f64;
    e.iter_mut().for_each(|v| *v = v.abs());
    e.sort_by(|a, b| a.total_cmp(b));
    eprintln!(
        "{n} matches: |epipolar| median {:.3} px, p90 {:.3} px, signed mean {mean:.3} px",
        e[n / 2],
        e[n * 9 / 10]
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let p = ransac_ortho(&s.k, &res.x, &res.xy, 4.0, 1000, &mut rng).unwrap();
    let rot = rlx_orthoslam::lie::SO3::from_matrix(&(p.r * r.transpose()))
        .log()
        .norm()
        .to_degrees();
    eprintln!(
        "single-frame pose: {} inliers, xy error {:.3} m, rotation error {rot:.3} deg",
        p.num_inliers(),
        (p.cxy - c.xy()).norm()
    );
    assert!(e[n / 2] < 2.0);
}

/// Success rate of the 8-point ortho RANSAC over 50 seeds on a dumped case
/// (`ORTHOSLAM_RANSAC_CASE`: JSON with K, x, XY, R, C), for comparison with
/// the C++ `ransac_ortho` on the same correspondences.
#[test]
fn ransac_success_rate_on_a_dumped_case() {
    let Some(path) = rlx_ir::env::read_os("ORTHOSLAM_RANSAC_CASE") else {
        return;
    };
    let j: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rows = |v: &serde_json::Value| -> Vec<Vec<f64>> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect()
    };
    let k = Mat3::from_row_slice(&rows(&j["K"]).concat());
    let pts = |key: &str| -> Vec<rlx_orthoslam::lie::Vec2> {
        rows(&j[key])
            .iter()
            .map(|r| rlx_orthoslam::lie::Vec2::new(r[0], r[1]))
            .collect()
    };
    let (x, xy) = (pts("x"), pts("XY"));
    let c: Vec<f64> = j["C"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let mut errs = Vec::new();
    for seed in 0..50 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let e = ransac_ortho(&k, &x, &xy, 4.0, 1000, &mut rng).map_or(f64::INFINITY, |p| {
            ((p.cxy.x - c[0]).powi(2) + (p.cxy.y - c[1]).powi(2)).sqrt()
        });
        errs.push(e);
    }
    let good = errs.iter().filter(|e| **e < 1.0).count();
    errs.sort_by(|a, b| a.total_cmp(b));
    eprintln!("port: {good}/50 within 1 m; median error {:.3} m", errs[25]);
}
