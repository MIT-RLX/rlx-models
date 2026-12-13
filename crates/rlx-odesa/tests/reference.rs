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

//! Parity against `scripts/odesa_reference.py` (transformers' `WhisperEncoder`,
//! `Gemma4TextModel` and `WhisperFeatureExtractor` on a tiny random odesa
//! checkpoint: MoE, k_eq_v, sliding + full layers, two audio windows).
//!
//! `RLX_ODESA_REF` names the script's `--out` directory; `RLX_ODESA_DEVICE`
//! picks the device (default `cpu`). Checked: the log-mel of the first window,
//! every projected audio row, the logits after the prompt and after each
//! reference greedy token (teacher-forced prefill), and the cached greedy
//! decode.

use rlx_odesa::Odesa;
use rlx_runtime::Device;
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|x| match x.as_array() {
            Some(row) => row.iter().map(|y| y.as_f64().unwrap() as f32).collect(),
            None => vec![x.as_f64().unwrap() as f32],
        })
        .collect()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn odesa_matches_the_reference() {
    let Some(dir) = rlx_ir::env::var("RLX_ODESA_REF").map(PathBuf::from) else {
        eprintln!("RLX_ODESA_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_ODESA_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_ODESA_DEVICE"),
    };
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let bytes = std::fs::read(dir.join("audio.f32")).unwrap();
    let pcm: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let mut m = Odesa::open(&dir.join("model"), device).unwrap();

    let mel = m.log_mel(&pcm);
    assert_eq!(mel.len() as u64, r["n_windows"].as_u64().unwrap());
    let head: Vec<f32> = (0..m.config().audio.num_mel_bins)
        .flat_map(|b| mel[0][b * rlx_odesa::WINDOW_FRAMES..][..8].to_vec())
        .collect();
    let e = rel(&head, &floats(&r["mel_first_window_head"]));
    assert!(e < 1e-5, "log-mel: relative error {e:.2e}");

    let audio = m.audio_rows(&pcm).unwrap();
    let e = rel(&audio, &floats(&r["audio_rows"]));
    eprintln!("audio rows: relative error {e:.2e}");
    assert!(e < 1e-4, "audio rows: relative error {e:.2e}");

    // The LM is checked on the reference's rows, so its error is its own.
    let audio = floats(&r["audio_rows"]);
    let prompt = ids(&r["prompt_ids"]);
    let greedy = ids(&r["greedy"]);
    let logits = r["logits"].as_array().unwrap();
    let mut worst = 0f32;
    for (k, want) in logits.iter().enumerate() {
        let mut ctx = prompt.clone();
        ctx.extend_from_slice(&greedy[..k]);
        let got = m.last_logits(&ctx, &audio).unwrap();
        worst = worst.max(rel(&got, &floats(want)));
    }
    eprintln!("teacher-forced logits: worst relative error {worst:.2e}");
    assert!(worst < 1e-4, "logits: worst relative error {worst:.2e}");

    let got = m.generate(&prompt, &audio, greedy.len()).unwrap();
    assert_eq!(got, greedy, "cached greedy decode");
}
