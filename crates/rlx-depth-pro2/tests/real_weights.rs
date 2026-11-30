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

//! Tests on the released weights; each skips when its inputs are absent.
//!
//! - `DEPTH_PRO2_DIR` (default `weights/depth/depthpro2-s`, `just fetch-depth-pro2`)
//! - `DEPTH_PRO2_FOV_DIR` (default `weights/depth/depthpro2-focal`)
//! - `DEPTH_PRO2_REF` — a directory written by `scripts/depth_pro2_reference.py`
//!   for the same size; enables the PyTorch parity tests
//! - `DEPTH_PRO2_DEVICE` (default `cpu`)

use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::attach_built_params;
use rlx_depth_pro2::config::VitDims;
use rlx_depth_pro2::nn::Builder;
use rlx_depth_pro2::vit::{BlockMode, BlockSpec, Trunk, block};
use rlx_depth_pro2::{DepthPro2, DepthPro2Config, VideoMode, Weights};
use rlx_flow::CompileProfile;
use rlx_runtime::{Device, Session};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn dir(var: &str, default: &str) -> Option<PathBuf> {
    // Relative paths are taken from the repo root: `cargo test` runs in the
    // crate directory, where `weights/…` does not exist and the test would
    // quietly skip.
    let p = root().join(std::env::var(var).unwrap_or_else(|_| default.to_string()));
    p.join("model.safetensors").is_file().then_some(p)
}

fn device() -> Device {
    let name = std::env::var("DEPTH_PRO2_DEVICE").unwrap_or_else(|_| "cpu".into());
    rlx_cli::parse_standard_device("depth-pro2", &name).expect("DEPTH_PRO2_DEVICE")
}

fn open() -> Option<DepthPro2> {
    let Some(d) = dir("DEPTH_PRO2_DIR", "weights/depth/depthpro2-s") else {
        eprintln!("skip: no Depth Pro 2 weights (just fetch-depth-pro2)");
        return None;
    };
    let mut m = DepthPro2::open(d, device()).unwrap();
    if let Some(f) = dir("DEPTH_PRO2_FOV_DIR", "weights/depth/depthpro2-focal") {
        m = m.with_fov(f).unwrap();
    }
    Some(m)
}

/// A smooth synthetic normalized frame (no fixture needed).
fn frame(h: usize, w: usize, phase: f32) -> Vec<f32> {
    let mut x = vec![0f32; 3 * h * w];
    for c in 0..3 {
        for y in 0..h {
            for xx in 0..w {
                let v = ((y as f32 * 0.07 + phase).sin()
                    + (xx as f32 * 0.05 * (c + 1) as f32).cos())
                    * 0.8;
                x[(c * h + y) * w + xx] = v;
            }
        }
    }
    x
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
        / scale
}

/// The depth checkpoint's weights, trunk dimensions and config, for the
/// block-level tests (any size: everything is read from the checkpoint).
fn open_trunk() -> Option<(Weights, VitDims, DepthPro2Config)> {
    let Some(d) = dir("DEPTH_PRO2_DIR", "weights/depth/depthpro2-s") else {
        eprintln!("skip: no Depth Pro 2 weights (just fetch-depth-pro2)");
        return None;
    };
    let cfg = DepthPro2Config::from_file(&d.join("config.json")).unwrap();
    let w = Weights::open(&d).unwrap();
    let dims = VitDims::from_weights(&w, "encoder", &cfg.backbone_preset).unwrap();
    Some((w, dims, cfg))
}

/// Run trunk block `idx` of `w` once, in `mode`, over tokens `[t, l, c]`.
fn run_block(
    w: &Weights,
    dims: &VitDims,
    idx: usize,
    x: &[f32],
    t: usize,
    grid: [usize; 2],
    mode: Option<BlockMode>,
) -> Vec<f32> {
    let (np, c) = (dims.num_prefix(), dims.embed_dim);
    let trunk = Trunk::new("encoder", dims.clone());
    let n = grid[0] * grid[1];
    let mut b = Builder::new("block", w);
    let out = match mode {
        Some(mode) => {
            let i = b.input("x", &[t, np + n, c]);
            let rope = trunk.rope(&mut b, grid, 1);
            let joint = if t > 1 {
                trunk.rope(&mut b, grid, t)
            } else {
                rope
            };
            trunk.run_block(&mut b, idx, i, mode, rope, joint).unwrap()
        }
        // A plain block over one host-assembled sequence of `t` frames.
        None => {
            let i = b.input("x", &[1, np + t * n, c]);
            let rope = trunk.rope(&mut b, grid, t);
            let spec = BlockSpec {
                heads: dims.num_heads,
                eps: dims.ln_eps,
                mlp: dims.mlp,
            };
            block(
                &mut b,
                &format!("encoder.blocks.{idx}"),
                i,
                spec,
                Some(rope),
            )
            .unwrap()
        }
    };
    let (graph, params, _) = b.finish(vec![out]).unwrap();
    let opts = compile_options_for_profile(&CompileProfile::encoder(), device());
    let mut g = Session::new(device()).compile_with(graph, &opts);
    attach_built_params(&mut g, params, &[]);
    g.run(&[("x", x)]).remove(0)
}

/// The in-graph cross-frame block (prefix mean, patch concatenation,
/// repeated RoPE rows, split back) against the same block run over a
/// sequence assembled on the host the way `cross_frame_attention` does it.
#[test]
fn joint_block_equals_host_assembled_sequence() {
    let Some((w, dims, cfg)) = open_trunk() else {
        return;
    };
    let (np, c, grid, t) = (dims.num_prefix(), dims.embed_dim, [4, 6], 3);
    // The checkpoint's first cross-frame block.
    let jb = cfg.cross_frame_blocks[0];
    let n = grid[0] * grid[1];
    let l = np + n;
    // Different frames, so the pooled prefix is a genuine mean.
    let x: Vec<f32> = (0..t * l * c).map(|i| (i as f32 * 0.37).sin()).collect();

    let joint = run_block(&w, &dims, jb, &x, t, grid, Some(BlockMode::Joint));

    let mut seq = vec![0f32; np * c];
    for f in 0..t {
        for (i, v) in x[f * l * c..][..np * c].iter().enumerate() {
            seq[i] += v / t as f32;
        }
    }
    for f in 0..t {
        seq.extend_from_slice(&x[(f * l + np) * c..][..n * c]);
    }
    let host = run_block(&w, &dims, jb, &seq, t, grid, None);

    let mut worst = 0f32;
    for f in 0..t {
        // Prefix rows: the frame's own input, unchanged.
        assert_eq!(&joint[f * l * c..][..np * c], &x[f * l * c..][..np * c]);
        let got = &joint[(f * l + np) * c..][..n * c];
        let want = &host[(np + f * n) * c..][..n * c];
        worst = worst.max(max_rel(got, want));
    }
    eprintln!("joint vs host-assembled: max rel {worst:.3e}");
    assert!(worst < 1e-5, "{worst:.3e}");

    // One frame: the mean of one prefix is that prefix, so Joint is exactly
    // FrozenPrefix (what the focal estimator runs).
    let alone = run_block(&w, &dims, jb, &x[..l * c], 1, grid, Some(BlockMode::Joint));
    let frozen = run_block(
        &w,
        &dims,
        jb,
        &x[..l * c],
        1,
        grid,
        Some(BlockMode::FrozenPrefix),
    );
    let err = max_rel(&alone, &frozen);
    eprintln!("one-frame joint vs frozen prefix: {err:.3e}");
    assert!(err < 1e-6, "{err:.3e}");

    // Frames of a clip interact: frame 0 alone is not frame 0 of the clip.
    let err = max_rel(&alone[np * c..], &joint[np * c..l * c]);
    eprintln!("frame 0 alone vs in the clip: {err:.3e}");
    assert!(err > 1e-2, "frames of a clip do not interact ({err:.3e})");
}

/// Per-frame blocks are per frame: one frame alone equals frame 0 of a
/// three-frame batch. This caught an rlx-cpu fusion (`FusedAttnBlock`) that
/// fired only for small `batch·seq` and dropped the attention output bias of
/// bias-free-qkv blocks, so a 1-frame, 29-token run was wrong while 3 frames
/// were right (any block taking that path will do; this uses the first
/// per-frame one).
#[test]
fn one_frame_equals_frame_zero_of_a_batch() {
    let Some((w, dims, cfg)) = open_trunk() else {
        return;
    };
    let grid = [4, 6];
    let (l, c) = (dims.num_prefix() + grid[0] * grid[1], dims.embed_dim);
    // The checkpoint's first per-frame block.
    let fb = (0..dims.depth)
        .find(|i| !cfg.cross_frame_blocks.contains(i))
        .unwrap();
    let x: Vec<f32> = (0..3 * l * c).map(|i| (i as f32 * 0.37).sin()).collect();
    let one = run_block(&w, &dims, fb, &x[..l * c], 1, grid, Some(BlockMode::Frame));
    let three = run_block(&w, &dims, fb, &x, 3, grid, Some(BlockMode::Frame));
    let err = max_rel(&one, &three[..l * c]);
    eprintln!("one frame vs frame 0 of three: {err:.3e}");
    // Different row counts pick different matmul blockings, so the two differ
    // by reduction order: up to 2.4e-5 on L's 1024-wide CPU blocks. The bias
    // this test was written for moved outputs by ~1e-1.
    assert!(err < 2e-4, "{err:.3e}");
}

/// Unbuffered frame 0 has nothing cached: the pooled prefix is its own and
/// its patches attend to themselves plus that prefix, which is the one-frame
/// clip graph. Exact with no cache slots (`window = 1`); with masked empty
/// slots only reduction order differs. This caught the cached block's second
/// read of `norm1` / `attn.qkv` becoming a second, unfilled param.
#[test]
fn unbuffered_first_frame_equals_one_frame() {
    let Some(mut m) = open() else { return };
    let (h, w) = (64, 96);
    let x = frame(h, w, 0.3);
    let single = m.predict_inverse_depth(&x, 1, h, w).unwrap();
    for window in [1, 3] {
        let mut s = m
            .stream(window, 0, Some(500.0), VideoMode::Unbuffered)
            .unwrap();
        let p = s.step(&x, h, w).unwrap();
        let err = max_rel(&p[0].inverse_depth, &single);
        eprintln!("unbuffered window {window}, frame 0 vs one frame: {err:.3e}");
        assert!(err < 1e-5, "window {window}: {err:.3e}");
    }
}

/// The device-resident cache and the host round trip run the same graph on
/// the same values, so every frame must come out bit-identical — through the
/// fill-up and once the ring wraps (6 frames, window 3).
#[test]
fn resident_cache_equals_host_cache() {
    let Some(mut m) = open() else { return };
    let (h, w) = (64, 96);
    let frames: Vec<Vec<f32>> = (0..6).map(|i| frame(h, w, 0.4 * i as f32)).collect();
    let mut run = |resident: bool| {
        m.set_resident_cache(resident);
        let mut s = m.stream(3, 0, Some(500.0), VideoMode::Unbuffered).unwrap();
        let mut out = Vec::new();
        for f in &frames {
            out.extend(s.step(f, h, w).unwrap());
        }
        assert_eq!(s.cache_on_device(), Some(resident), "where the cache lives");
        out.extend(s.flush().unwrap());
        out
    };
    let host = run(false);
    let resident = run(true);
    // And a second stream on the same compiled graph starts from an empty
    // cache, not from the first stream's frames.
    let again = run(true);
    assert_eq!(host.len(), 6);
    for (i, ((a, b), c)) in host.iter().zip(&resident).zip(&again).enumerate() {
        assert_eq!(
            a.inverse_depth, b.inverse_depth,
            "frame {i}: resident vs host"
        );
        assert_eq!(b.inverse_depth, c.inverse_depth, "frame {i}: second stream");
    }
    // The cache matters: frame 5 depends on frames 3 and 4.
    let alone = m.predict_inverse_depth(&frames[5], 1, h, w).unwrap();
    let err = max_rel(&host[5].inverse_depth, &alone);
    eprintln!("frame 5 with its cache vs alone: {err:.3e}");
    assert!(err > 1e-3, "the cache had no effect ({err:.3e})");
}

/// Depth and inverse depth agree through the focal length, and depth is
/// finite and positive wherever inverse depth is.
#[test]
fn depth_is_focal_over_width_times_inverse_depth() {
    let Some(mut m) = open() else { return };
    let (h, w) = (64, 96);
    let x = frame(h, w, 0.0);
    let p = m.infer(&x, 1, h, w, Some(500.0)).unwrap();
    let d = p.depth.unwrap();
    for (inv, dep) in p.inverse_depth.iter().zip(&d) {
        if *inv > 0.0 {
            let want = 500.0 / (w as f32 * inv);
            assert!((dep - want).abs() <= 1e-6 * want.abs(), "{dep} vs {want}");
        } else {
            assert!(dep.is_infinite());
        }
    }
}

// ── parity vs the PyTorch reference ─────────────────────────────────────
//
// Tolerances sit about 10× above the worst gap measured on CPU, Metal, MLX and
// wgpu against Apple's f32 CPU code over all four sizes (2026-11-20: taps
// 4.0e-5 (S), inverse depth 2.3e-5 (B), FoV 2.3e-4°, focal 1.9e-6) and far
// below a real defect: RoPE coordinates normalized per axis instead of by the
// longer side puts the taps 8e-2 and the FoV 0.4–2.7° off.
const TAP_TOL: f32 = 4e-4;
const DEPTH_TOL: f32 = 2e-4;
const FOV_TOL_DEG: f32 = 2e-3;
const FOCAL_TOL: f32 = 2e-5;

struct Fixture {
    tensors: std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Fixture {
    fn open(name: &str) -> Option<Self> {
        let dir = std::env::var("DEPTH_PRO2_REF").ok()?;
        let path = Path::new(&dir).join(format!("{name}.safetensors"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let tensors = st
            .tensors()
            .into_iter()
            .map(|(k, v)| {
                let data = v
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                (k, (v.shape().to_vec(), data))
            })
            .collect();
        Some(Self { tensors })
    }

    fn get(&self, k: &str) -> &(Vec<usize>, Vec<f32>) {
        self.tensors
            .get(k)
            .unwrap_or_else(|| panic!("fixture has no {k}"))
    }
}

fn depth_parity(case: &str) {
    let Some(fx) = Fixture::open(case) else {
        eprintln!("skip: DEPTH_PRO2_REF not set");
        return;
    };
    let Some(mut m) = open() else { return };
    let (shape, image) = fx.get("image");
    let (t, h, w) = (shape[0], shape[2], shape[3]);
    let out = m.predict_with_taps(image, t, h, w).unwrap();
    for i in 0..4 {
        let (_, want) = fx.get(&format!("tap{i}"));
        let err = max_rel(&out[1 + i], want);
        eprintln!("{case} tap{i}: max rel {err:.3e}");
        assert!(err < TAP_TOL, "{case} tap{i}: {err:.3e}");
    }
    let (_, want) = fx.get("inverse_depth");
    let err = max_rel(&out[0], want);
    eprintln!("{case} inverse depth: max rel {err:.3e}");
    assert!(err < DEPTH_TOL, "{case} inverse depth: {err:.3e}");
}

#[test]
fn parity_single_frame() {
    depth_parity("single");
}

#[test]
fn parity_two_frame_clip() {
    depth_parity("clip2");
}

fn fov_parity(case: &str) {
    let Some(fx) = Fixture::open(case) else {
        eprintln!("skip: DEPTH_PRO2_REF not set");
        return;
    };
    let Some(mut m) = open() else { return };
    if !m.has_fov() {
        eprintln!("skip: no focal estimator weights");
        return;
    }
    let (shape, image) = fx.get("image");
    let (t, h, w) = (shape[0], shape[2], shape[3]);
    let deg = m.fov_degrees(image, t, h, w).unwrap();
    let (_, want) = fx.get("fov_deg");
    for (f, d) in deg.iter().enumerate() {
        for a in 0..2 {
            let diff = (d[a] - want[2 * f + a]).abs();
            eprintln!(
                "{case} frame {f} axis {a}: {} vs {} (Δ {diff:.2e}°)",
                d[a],
                want[2 * f + a]
            );
            assert!(diff < FOV_TOL_DEG, "{case}: {diff}°");
        }
    }
    let f_px = rlx_depth_pro2::fov::median_focal_length_px(&deg, h, w);
    let (_, want) = fx.get("focal_px");
    let rel = (f_px - want[0]).abs() / want[0];
    eprintln!("{case} focal {f_px} vs {} (rel {rel:.2e})", want[0]);
    assert!(rel < FOCAL_TOL, "{case} focal: {rel:.2e}");
}

#[test]
fn parity_fov_plain() {
    fov_parity("fov_plain");
}

#[test]
fn parity_fov_wide_crop() {
    fov_parity("fov_wide");
}

#[test]
fn parity_fov_clip_median() {
    fov_parity("fov_clip3");
}

// ── video streaming vs the reference ────────────────────────────────────

/// One video fixture: `infer_video` (focal estimated once from the first
/// window), or with `live` a bare `stream` (running-median focal length).
fn video_parity(case: &str, window: usize, overlap: usize, mode: VideoMode, live: bool) {
    let Some(fx) = Fixture::open(case) else {
        eprintln!("skip: DEPTH_PRO2_REF not set");
        return;
    };
    let Some(mut m) = open() else { return };
    if !m.has_fov() {
        eprintln!("skip: no focal estimator weights");
        return;
    }
    let (shape, image) = fx.get("image");
    let (t, h, w) = (shape[0], shape[2], shape[3]);
    let preds = if live {
        let mut s = m.stream(window, overlap, None, mode).unwrap();
        let mut out = Vec::new();
        for f in image.chunks_exact(3 * h * w) {
            out.extend(s.step(f, h, w).unwrap());
        }
        out.extend(s.flush().unwrap());
        out
    } else {
        m.infer_video(image, t, h, w, window, overlap, None, mode)
            .unwrap()
    };
    assert_eq!(preds.len(), t, "{case}: one prediction per frame");

    let got: Vec<f32> = preds.iter().flat_map(|p| p.inverse_depth.clone()).collect();
    let (_, want) = fx.get("inverse_depth");
    let err = max_rel(&got, want);
    eprintln!("{case} inverse depth: max rel {err:.3e}");
    assert!(err < DEPTH_TOL, "{case} inverse depth: {err:.3e}");

    let (_, want_f) = fx.get("focal_px");
    let (_, want_d) = fx.get("depth");
    let plane = h * w;
    for (i, p) in preds.iter().enumerate() {
        let f = p.focal_px.unwrap();
        let rel = (f - want_f[i]).abs() / want_f[i];
        assert!(
            rel < FOCAL_TOL,
            "{case} frame {i} focal {f} vs {}",
            want_f[i]
        );
        let d = p.depth.as_ref().unwrap();
        let wd = &want_d[i * plane..(i + 1) * plane];
        // Compared as inverse depth (1/∞ = 0): depth is unbounded near the
        // sky, where the head's ReLU puts a pixel at exactly 0 on one backend
        // and at 1e-9 on another.
        let inv = |v: &[f32]| v.iter().map(|x| 1.0 / x).collect::<Vec<f32>>();
        let e = max_rel(&inv(d), &inv(wd));
        assert!(e < DEPTH_TOL, "{case} frame {i} depth: {e:.3e}");
    }
    eprintln!(
        "{case} focal: {:?}",
        preds
            .iter()
            .map(|p| p.focal_px.unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn parity_video_buffered_overlap() {
    video_parity("video_buffered", 4, 1, VideoMode::Buffered, false);
}

#[test]
fn parity_video_buffered_overlap_two() {
    video_parity("video_buffered_overlap2", 4, 2, VideoMode::Buffered, false);
}

#[test]
fn parity_video_buffered_no_overlap() {
    video_parity("video_buffered_nooverlap", 3, 0, VideoMode::Buffered, false);
}

#[test]
fn parity_video_unbuffered() {
    video_parity("video_unbuffered", 3, 0, VideoMode::Unbuffered, false);
}

#[test]
fn parity_video_live_buffered() {
    video_parity("video_live_buffered", 3, 1, VideoMode::Buffered, true);
}

#[test]
fn parity_video_live_unbuffered() {
    video_parity("video_live_unbuffered", 3, 0, VideoMode::Unbuffered, true);
}
