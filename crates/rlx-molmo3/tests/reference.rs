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

//! The text path against `scripts/molmo3_reference.py`: transformers' own
//! `Molmo3ForConditionalGeneration` (tiny, random), its LM written back in the
//! release's OLMo layout. `RLX_MOLMO3_REF` names the script's `--out`;
//! `RLX_MOLMO3_DEVICE` the device (default `cpu`).
//!
//! Checked: the logits after every prefix (prefill), then the same positions
//! decoded one token at a time on the cached path, and the greedy reply.

use rlx_molmo3::Molmo3Text;
use rlx_runtime::Device;
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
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
fn text_path_matches_the_reference() {
    let Some(dir) = rlx_ir::env::var("RLX_MOLMO3_REF").map(PathBuf::from) else {
        eprintln!("RLX_MOLMO3_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_MOLMO3_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_MOLMO3_DEVICE"),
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
    let mut m = Molmo3Text::open(&dir.join("model"), device).unwrap();

    let mut worst = 0f32;
    for k in 1..=ids.len() {
        let got = m.lm_mut().prefill_get_last_logits(&ids[..k]).unwrap();
        worst = worst.max(rel(&got, &want[k - 1]));
    }
    eprintln!("prefill: worst relative error {worst:.2e}");
    assert!(worst < 1e-4, "prefill: {worst:.2e}");

    m.lm_mut().prefill_get_last_logits(&ids[..1]).unwrap();
    let mut worst = 0f32;
    for (k, &id) in ids.iter().enumerate().skip(1) {
        let got = m.lm_mut().decode_get_logits(id).unwrap();
        worst = worst.max(rel(&got, &want[k]));
    }
    eprintln!("decode: worst relative error {worst:.2e}");
    assert!(worst < 1e-4, "decode: {worst:.2e}");

    let greedy = u32s(&r["greedy"]);
    let got = m.generate(&ids, greedy.len()).unwrap();
    assert_eq!(got, greedy, "greedy reply");
}
