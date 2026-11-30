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

//! Parity vs HF `transformers` `DebertaV2Model` (f32).
//!
//! ```sh
//! .venv-trocr/bin/python scripts/deberta_reference.py \
//!     weights/embed/edgecoder-multilingual-61m /tmp/edgecoder-61m.ref.json
//! RLX_DEBERTA_DIR=$PWD/weights/embed/edgecoder-multilingual-61m \
//! RLX_DEBERTA_REF=/tmp/edgecoder-61m.ref.json \
//!     cargo test -p rlx-deberta --release --test hf_parity_live -- --nocapture
//! ```
//! `RLX_TEST_DEVICE=metal` (with the matching feature) runs it on a GPU.
//! CUDA runs with TF32 off (`RLX_CUDA_NO_TF32`) unless that is set
//! explicitly: TF32 matmuls give max |d| 4.5e-3 / 6.6e-3 here, past the
//! tolerance (and the size of a real defect), against ≤ 1.9e-5 without.

use rlx_deberta::{Deberta, relative_position};

fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

#[test]
fn matches_transformers() {
    let (Ok(dir), Ok(path)) = (
        rlx_ir::env::var_result("RLX_DEBERTA_DIR"),
        rlx_ir::env::var_result("RLX_DEBERTA_REF"),
    ) else {
        eprintln!("skip: set RLX_DEBERTA_DIR and RLX_DEBERTA_REF");
        return;
    };
    if rlx_ir::env::var("RLX_CUDA_NO_TF32").is_none() {
        rlx_ir::env::set("RLX_CUDA_NO_TF32", "1");
    }
    let device = rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .map(|d| rlx_cli::parse_device(&d).expect("RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu);
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read reference")).unwrap();
    let mut model = Deberta::open(&dir, device).expect("open");
    let h = model.dim();

    // HF's own bucket table, every distance it was dumped for.
    let start = r["bucket_rel_start"].as_i64().unwrap();
    for (k, b) in r["buckets"].as_array().unwrap().iter().enumerate() {
        let rel = start + k as i64;
        assert_eq!(
            relative_position(model.config(), rel),
            b.as_i64().unwrap(),
            "bucket of distance {rel}"
        );
    }

    let rows = r["rows"].as_array().unwrap();
    let mut singles = Vec::new();
    for row in rows {
        let text = row["text"].as_str().unwrap();
        let want_ids: Vec<u32> = row["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want = floats(&row["hidden"]);

        let ids = model.tokenize(text).expect("tokenize");
        assert_eq!(ids, want_ids, "token ids for {text:?}");
        let got = model.hidden_states(&ids).expect("forward");
        assert_eq!(got.len(), want.len());

        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let min_cos = got
            .chunks(h)
            .zip(want.chunks(h))
            .map(|(a, b)| {
                let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
                dot / (na * nb)
            })
            .fold(1f32, f32::min);
        eprintln!(
            "{:4} tokens {:?}: min token cosine {min_cos:.7}, max |d| {max_abs:.2e}",
            ids.len(),
            text.chars().take(40).collect::<String>()
        );
        // Measured on CPU, both EdgeCoder checkpoints: max |d| ≤ 1.1e-5, min
        // cosine ≥ 0.9999996. Defects, on EdgeCoder-31M: tanh instead of erf
        // GELU 3.0e-3 (cosine 0.999999, so the cosine bound alone misses it);
        // relative index one row off 5.4; p2c dropped 4.8.
        assert!(max_abs < 1e-4, "{text:?}: max |d| {max_abs}");
        assert!(min_cos > 0.99999, "{text:?}: min token cosine {min_cos}");
        singles.push((ids, got, want));
    }

    // Every text in one call: grouped by length, several per forward pass.
    let ids: Vec<&[u32]> = singles.iter().map(|(ids, _, _)| ids.as_slice()).collect();
    let batched = model.hidden_states_batch(&ids).expect("batch");
    for ((ids, single, want), got) in singles.iter().zip(&batched) {
        let vs_hf = max_abs_diff(got, want);
        let vs_single = max_abs_diff(got, single);
        eprintln!(
            "batched {:4} tokens: vs HF {vs_hf:.2e}, vs one-by-one {vs_single:.2e}",
            ids.len()
        );
        assert!(vs_hf < 1e-4, "batched, {} tokens: vs HF {vs_hf}", ids.len());
    }

    // The replaced-token-detection head, when the checkpoint has one.
    if rows[0].get("rtd_logits").is_some() {
        assert!(model.has_rtd_head());
        let got = model.replaced_token_logits_batch(&ids).expect("rtd");
        for (row, got) in rows.iter().zip(&got) {
            let d = max_abs_diff(got, &floats(&row["rtd_logits"]));
            eprintln!("rtd {:4} tokens: vs reference {d:.2e}", got.len());
            assert!(d < 1e-3, "rtd logits: {d}");
        }
    } else {
        assert!(!model.has_rtd_head());
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}
