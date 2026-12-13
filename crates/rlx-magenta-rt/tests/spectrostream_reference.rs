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

//! SpectroStream against Google's own MLX implementation, stage by stage
//! (`scripts/spectrostream_reference.py`). `RLX_SPECTROSTREAM_WEIGHTS` names
//! `resources/spectrostream`, `RLX_SPECTROSTREAM_REF` the reference file,
//! `RLX_SPECTROSTREAM_DEVICE` the device (default `cpu`).

use rlx_magenta_rt::SpectroStream;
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
    let t = st.tensor(k).unwrap();
    t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
fn spectrostream_matches_the_reference() {
    let (Some(w), Some(r)) = (
        rlx_ir::env::var("RLX_SPECTROSTREAM_WEIGHTS").map(PathBuf::from),
        rlx_ir::env::var("RLX_SPECTROSTREAM_REF").map(PathBuf::from),
    ) else {
        eprintln!("RLX_SPECTROSTREAM_WEIGHTS / RLX_SPECTROSTREAM_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_SPECTROSTREAM_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_SPECTROSTREAM_DEVICE"),
    };
    let bytes = std::fs::read(r).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let mut ss = SpectroStream::open(&w, device).unwrap();
    let wave = f32s(&st, "wave");

    let spec = SpectroStream::stft(&wave);
    let e = rel(&spec, &f32s(&st, "stft"));
    eprintln!("stft {e:.2e}");
    assert!(e < 1e-5, "stft {e:.2e}");

    let emb = ss.embed(&wave).unwrap();
    let e = rel(&emb, &f32s(&st, "embeddings"));
    eprintln!("embeddings {e:.2e}");
    // The encoder is deep: MLX's own GPU and CPU runs differ by 1.6e-4 here.
    assert!(e < 5e-4, "embeddings {e:.2e}");

    // Codes from the reference's own embeddings, so encoder rounding cannot
    // flip a near-tie.
    let want_codes: Vec<u32> = st
        .tensor("codes")
        .unwrap()
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32)
        .collect();
    let levels = want_codes.len() / (emb.len() / 256);
    let codes = ss.quantize(&f32s(&st, "embeddings"), levels);
    let same = codes
        .iter()
        .zip(&want_codes)
        .filter(|(a, b)| a == b)
        .count();
    eprintln!("codes {same}/{} equal", codes.len());
    assert_eq!(codes, want_codes);

    let q = ss.dequantize(&want_codes, levels);
    let e = rel(&q, &f32s(&st, "quantized"));
    eprintln!("quantized {e:.2e}");
    assert!(e < 1e-6, "quantized {e:.2e}");

    let spec = ss.decode_spectrum(&f32s(&st, "quantized")).unwrap();
    let e = rel(&spec, &f32s(&st, "spectrum"));
    eprintln!("spectrum {e:.2e}");
    assert!(e < 1e-4, "spectrum {e:.2e}");

    let out = SpectroStream::istft(&f32s(&st, "spectrum"));
    let e = rel(&out, &f32s(&st, "decoded"));
    eprintln!("istft {e:.2e}");
    assert!(e < 1e-5, "istft {e:.2e}");
}
