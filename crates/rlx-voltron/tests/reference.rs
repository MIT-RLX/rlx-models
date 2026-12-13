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

//! Voltron with its n-gram memory against a torch transcription of
//! `Lfm3ForCausalLM` + `VoltronNgramPLE` (`scripts/voltron_reference.py`), CPU.
//!
//! `RLX_VOLTRON_REF` names the directory the script writes. Without
//! `--weights` it is a tiny random model in the published layouts (HF
//! safetensors and `ngram_mmap/*.pt`) with logits at every position of a
//! sequence holding an end-of-sequence and a pad token; with `--weights` it
//! holds the logits of the real release at the last positions of a prompt, and
//! `RLX_VOLTRON_WEIGHTS` names that release. Compared fed one position at a
//! time (the decode path: token history on the host, convolution window in
//! the graph) and as a chunked prompt; the memory must move the logits off the
//! bare backbone's, so skipping it cannot pass.

use rlx_runtime::Device;
use rlx_voltron::Voltron;
use std::collections::HashMap;
use std::path::PathBuf;

struct Reference {
    model: PathBuf,
    ids: Vec<u32>,
    /// position → (with the memory, backbone only)
    logits: HashMap<usize, (Vec<f32>, Vec<f32>)>,
}

fn reference() -> Option<Reference> {
    let dir = PathBuf::from(rlx_ir::env::var("RLX_VOLTRON_REF")?);
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let rows = |k: &str| -> Vec<Vec<f32>> {
        v[k].as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect()
    };
    let ids = v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let positions = v["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize);
    let logits = positions
        .zip(rows("logits").into_iter().zip(rows("logits_backbone")))
        .collect();
    let model =
        rlx_ir::env::var("RLX_VOLTRON_WEIGHTS").map_or_else(|| dir.join("model"), PathBuf::from);
    Some(Reference { model, ids, logits })
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    (d / b.iter().map(|y| y * y).sum::<f32>()).sqrt()
}

#[test]
fn voltron_matches_the_reference() {
    let Some(r) = reference() else {
        eprintln!("RLX_VOLTRON_REF unset — skipping");
        return;
    };
    let mut v = Voltron::open(&r.model, Device::Cpu).unwrap();
    v.lm.reserve(r.ids.len()).unwrap();

    let (mut worst, mut off_backbone) = (0f32, 0f32);
    for (t, &id) in r.ids.iter().enumerate() {
        let got = v.lm.feed(&[id]).unwrap();
        if let Some((want, bare)) = r.logits.get(&t) {
            worst = worst.max(rel(&got, want));
            off_backbone = off_backbone.max(rel(want, bare));
        }
    }
    eprintln!(
        "one at a time: worst {worst:.2e}; the memory moves the logits by {off_backbone:.2e}"
    );
    assert!(
        worst < 1e-4,
        "one at a time: worst relative error {worst:.2e}"
    );
    assert!(
        off_backbone > 10.0 * worst.max(1e-6),
        "the n-gram memory is not measurable here"
    );

    v.lm.reset();
    let chunk = rlx_lfm3_audio::lm::CHUNK;
    let mut worst = 0f32;
    let got = v.lm.feed(&r.ids[..chunk]).unwrap();
    if let Some((want, _)) = r.logits.get(&(chunk - 1)) {
        worst = rel(&got, want);
    }
    for (t, &id) in r.ids.iter().enumerate().skip(chunk) {
        let got = v.lm.feed(&[id]).unwrap();
        if let Some((want, _)) = r.logits.get(&t) {
            worst = worst.max(rel(&got, want));
        }
    }
    eprintln!("chunked: worst {worst:.2e}");
    assert!(worst < 1e-4, "chunked: worst relative error {worst:.2e}");
}
