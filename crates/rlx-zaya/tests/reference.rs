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

//! Against `scripts/zaya_reference.py` (transformers' own `ZayaForCausalLM`,
//! tiny and random). `RLX_ZAYA_REF` names its `--out`; `RLX_ZAYA_DEVICE` the
//! device (default `cpu`).
//!
//! Checked: logits at every position of a prompt in one graph; the same
//! positions fed as a 5-token prompt then one token at a time (the K/V,
//! convolution and delayed-value state carried between steps); the greedy
//! continuation.

use rlx_runtime::Device;
use rlx_zaya::Zaya;
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

fn u32s(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn zaya_matches_the_reference() {
    let Some(dir) = rlx_ir::env::var("RLX_ZAYA_REF").map(PathBuf::from) else {
        eprintln!("RLX_ZAYA_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_ZAYA_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_ZAYA_DEVICE"),
    };
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let ids = u32s(&r["ids"]);
    let want: Vec<Vec<f32>> = r["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    let mut m = Zaya::open(&dir.join("model"), device).unwrap();
    let v = m.config().vocab;

    let all = m.logits_all(&ids).unwrap();
    let worst = (0..ids.len())
        .map(|t| rel(&all[t * v..(t + 1) * v], &want[t]))
        .fold(0f32, f32::max);
    eprintln!("one graph: worst relative error {worst:.2e}");
    assert!(worst < 1e-4, "one graph: {worst:.2e}");

    m.reset();
    let mut worst = rel(&m.feed(&ids[..5]).unwrap(), &want[4]);
    for (t, &id) in ids.iter().enumerate().skip(5) {
        worst = worst.max(rel(&m.feed(&[id]).unwrap(), &want[t]));
    }
    eprintln!("prompt + steps: worst relative error {worst:.2e}");
    assert!(worst < 1e-4, "prompt + steps: {worst:.2e}");

    let greedy = u32s(&r["greedy"]);
    assert_eq!(m.generate_greedy(&ids, greedy.len()).unwrap(), greedy);
}
