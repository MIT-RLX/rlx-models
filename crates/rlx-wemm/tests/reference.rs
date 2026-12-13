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

//! Text embeddings against `scripts/wemm_reference.py` (transformers'
//! `Qwen3_5TextModel` in float32 on the release's tensors).
//!
//! `RLX_WEMM_WEIGHTS` names the checkpoint, `RLX_WEMM_REF` the script's JSON,
//! `RLX_WEMM_DEVICE` the device (default `cpu`). Checked per text: the ids
//! (the prompt format and the tokenizer's `<embedding>`), the final-norm
//! hidden row, and the pooled vector at every Matryoshka width.

use rlx_runtime::Device;
use rlx_wemm::{Wemm, pool, text_prompt};
use std::path::PathBuf;

fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

#[test]
fn text_embeddings_match_the_reference() {
    let (Some(weights), Some(reference)) = (
        rlx_ir::env::var("RLX_WEMM_WEIGHTS").map(PathBuf::from),
        rlx_ir::env::var("RLX_WEMM_REF").map(PathBuf::from),
    ) else {
        eprintln!("RLX_WEMM_WEIGHTS / RLX_WEMM_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_WEMM_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_WEMM_DEVICE"),
    };
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json")).unwrap();
    let mut m = Wemm::open(&weights, device).unwrap();

    for item in r["items"].as_array().unwrap() {
        let prompt = text_prompt(
            item["instruction"].as_str().unwrap(),
            item["text"].as_str().unwrap(),
        );
        let ids = tok.encode(prompt, true).unwrap().get_ids().to_vec();
        let want: Vec<u32> = item["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(ids, want, "ids");

        let hidden = m.hidden(&ids).unwrap();
        let e = rel(&hidden, &floats(&item["hidden"]));
        eprintln!("{:<45} hidden rel {e:.2e}", item["text"].as_str().unwrap());
        assert!(e < 1e-4, "hidden: relative error {e:.2e}");

        for (dim, want) in item["pooled"].as_object().unwrap() {
            let dim: usize = dim.parse().unwrap();
            let got = pool(m.config(), &hidden, Some(dim)).unwrap();
            let want = floats(want);
            let cos: f32 = got.iter().zip(&want).map(|(a, b)| a * b).sum::<f32>()
                / (got.iter().map(|a| a * a).sum::<f32>()
                    * want.iter().map(|b| b * b).sum::<f32>())
                .sqrt();
            assert!(cos > 0.9999, "dim {dim}: cosine {cos}");
        }
    }
}
