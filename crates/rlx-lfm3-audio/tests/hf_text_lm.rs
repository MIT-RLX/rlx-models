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

//! An HF LFM3 text model ([`Lfm3Lm::open_hf`]) against a torch transcription of
//! `Lfm3ForCausalLM`, on a tiny random checkpoint (CPU).
//!
//! `RLX_LFM3_HF_REF` names the directory `scripts/voltron_reference.py --out`
//! writes (its `model/` is a plain LFM3 checkpoint; `logits_backbone` is the
//! model without the n-gram memory). Logits are compared at every position,
//! fed one position at a time and as a chunked prompt — the two step graphs
//! and the caches carried between them.

use rlx_lfm3_audio::Lfm3Lm;
use rlx_runtime::Device;
use std::path::PathBuf;

fn reference() -> Option<(PathBuf, Vec<u32>, Vec<Vec<f32>>)> {
    let dir = PathBuf::from(rlx_ir::env::var("RLX_LFM3_HF_REF")?);
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let ids = v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    // The tiny reference records every position.
    assert_eq!(
        v["positions"].as_array().map(Vec::len),
        v["ids"].as_array().map(Vec::len)
    );
    let logits = v["logits_backbone"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    Some((dir.join("model"), ids, logits))
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    let n: f32 = b.iter().map(|y| y * y).sum();
    (d / n).sqrt()
}

#[test]
fn hf_lfm3_matches_the_reference_at_every_position() {
    let Some((model, ids, want)) = reference() else {
        eprintln!("RLX_LFM3_HF_REF unset — skipping");
        return;
    };
    let mut lm = Lfm3Lm::open_hf(&model, Device::Cpu).unwrap();
    lm.reserve(ids.len()).unwrap();

    // One position at a time.
    let mut worst = 0f32;
    for (t, &id) in ids.iter().enumerate() {
        let got = lm.feed(&[id]).unwrap();
        worst = worst.max(rel(&got, &want[t]));
    }
    assert!(
        worst < 1e-4,
        "one at a time: worst relative error {worst:.2e}"
    );

    // A 16-row chunk, then one at a time.
    lm.reset();
    let got = lm.feed(&ids[..16]).unwrap();
    let mut worst = rel(&got, &want[15]);
    for (t, &id) in ids.iter().enumerate().skip(16) {
        worst = worst.max(rel(&lm.feed(&[id]).unwrap(), &want[t]));
    }
    assert!(worst < 1e-4, "chunked: worst relative error {worst:.2e}");
}
