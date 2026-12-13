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

//! The streaming depthformer (one frame per step, 50-frame K/V caches, one
//! RVQ level per depth step), teacher-forced, against Google's whole-clip
//! MLX reference (`scripts/mrt3_reference.py`): temporal outputs and every
//! level's logits over its codebook, frame by frame past the windows.
//! Same variables as `depthformer_reference`.

use rlx_magenta_rt::{Depthformer, Sampling};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

fn f32s(st: &SafeTensors, k: &str) -> Vec<f32> {
    let t = st.tensor(k).unwrap();
    t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn u32s(st: &SafeTensors, k: &str) -> Vec<u32> {
    let t = st.tensor(k).unwrap();
    t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b) as u32)
        .collect()
}

#[test]
fn streaming_matches_the_whole_clip_reference() {
    let (Some(ckpt), Some(r)) = (
        rlx_ir::env::var("RLX_MRT3_CHECKPOINT").map(PathBuf::from),
        rlx_ir::env::var("RLX_MRT3_REF").map(PathBuf::from),
    ) else {
        eprintln!("RLX_MRT3_CHECKPOINT / RLX_MRT3_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_MRT3_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_MRT3_DEVICE"),
    };
    let bytes = std::fs::read(r).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let inputs = u32s(&st, "inputs");
    let targets = u32s(&st, "targets");
    let temporal = f32s(&st, "temporal");
    let logits = f32s(&st, "logits");
    let mut m = Depthformer::open(&ckpt, device).unwrap();
    let mut s = m.stream(Sampling::default()).unwrap();
    let frames = targets.len() / 12;
    let (mut worst_t, mut worst_l) = (0f32, 0f32);
    let t0 = std::time::Instant::now();
    for f in 0..frames {
        let (h, lg) = m
            .step_teacher(
                &mut s,
                &inputs[f * 24..(f + 1) * 24],
                &targets[f * 12..(f + 1) * 12],
            )
            .unwrap();
        let et = rel(&h, &temporal[f * 3072..(f + 1) * 3072]);
        let mut want = Vec::with_capacity(12 * 1024);
        for k in 0..12 {
            let lo = (f * 12 + k) * 12294 + 6 + k * 1024;
            want.extend_from_slice(&logits[lo..lo + 1024]);
        }
        let el = rel(&lg, &want);
        if f % 10 == 0 || f == frames - 1 {
            eprintln!("frame {f}: temporal {et:.2e}, logits {el:.2e}");
        }
        worst_t = worst_t.max(et);
        worst_l = worst_l.max(el);
    }
    eprintln!(
        "{frames} frames in {:.1?}; worst temporal {worst_t:.2e}, logits {worst_l:.2e}",
        t0.elapsed()
    );
    assert!(
        worst_t < 1e-4 && worst_l < 1e-4,
        "{worst_t:.2e} {worst_l:.2e}"
    );
}
