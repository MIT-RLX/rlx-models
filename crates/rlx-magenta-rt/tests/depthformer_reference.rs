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

//! The depthformer against Google's own MLX Magenta RT3 in float32
//! (`scripts/mrt3_reference.py`), stage by stage, each stage fed the
//! reference's own input. `RLX_MRT3_CHECKPOINT` names `mrt3_base.safetensors`,
//! `RLX_MRT3_REF` the reference, `RLX_MRT3_DEVICE` the device (default `cpu`).

use rlx_magenta_rt::Depthformer;
use rlx_runtime::Device;
use safetensors::SafeTensors;
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "lengths");
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

fn f32s(st: &SafeTensors, k: &str) -> Vec<f32> {
    st.tensor(k)
        .unwrap()
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn u32s(st: &SafeTensors, k: &str) -> Vec<u32> {
    st.tensor(k)
        .unwrap()
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b) as u32)
        .collect()
}

#[test]
fn depthformer_matches_the_reference() {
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
    let mut m = Depthformer::open(&ckpt, device).unwrap();

    let rows = m.embed_inputs(&u32s(&st, "inputs")).unwrap();
    let enc = m.encode(&rows).unwrap();
    let e = rel(&enc, &f32s(&st, "encoded"));
    eprintln!("encoder {e:.2e}");

    let targets = u32s(&st, "targets");
    let tem = m.temporal(&targets, &f32s(&st, "encoded")).unwrap();
    let e2 = rel(&tem, &f32s(&st, "temporal"));
    eprintln!("temporal {e2:.2e}");

    let logits = m.depth(&f32s(&st, "temporal"), &targets).unwrap();
    let e3 = rel(&logits, &f32s(&st, "logits"));
    eprintln!("depth logits {e3:.2e}");
    assert!(
        e < 1e-3 && e2 < 1e-3 && e3 < 1e-3,
        "{e:.2e} {e2:.2e} {e3:.2e}"
    );
}
