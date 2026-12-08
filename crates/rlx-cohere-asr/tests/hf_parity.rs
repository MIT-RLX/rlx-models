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

//! Parity vs transformers' `CohereAsrV2ForConditionalGeneration` (float32,
//! no dither), stage by stage: features, encoder output and the two blocks
//! the alignment heads read, greedy tokens, teacher-forced logits through
//! both decoder spellings, and the alignment logits.
//!
//! ```sh
//! .venv-cohere-asr/bin/python scripts/cohere_asr_reference.py \
//!     --model weights/asr/cohere-transcribe-2.0-nano --out .cache/cohere-asr-ref/cohere-transcribe-2.0-nano \
//!     --language en weights/asr/cohere-transcribe-2.0-nano/tests/audio/en_us-*.wav
//! RLX_COHERE_ASR_DIR=$PWD/weights/asr/cohere-transcribe-2.0-nano \
//! RLX_COHERE_ASR_REF=$PWD/.cache/cohere-asr-ref/cohere-transcribe-2.0-nano \
//!     cargo test -p rlx-cohere-asr --release --test hf_parity -- --nocapture
//! ```
//! `RLX_TEST_DEVICE=metal` (with the matching feature) runs it on a GPU.

use std::collections::HashMap;
use std::path::Path;

use rlx_cohere_asr::CohereAsr;

fn load(path: &Path) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
    let bytes = std::fs::read(path).expect("read fixture");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("parse fixture");
    st.tensors()
        .into_iter()
        .filter(|(_, v)| v.dtype() == safetensors::Dtype::F32)
        .map(|(k, v)| {
            let data = v
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            (k, (data, v.shape().to_vec()))
        })
        .collect()
}

/// `max |a − b| / max |b|`.
fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length");
    let scale = want.iter().map(|x| x.abs()).fold(0f32, f32::max).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
        / scale
}

fn logits_rows(model: &CohereAsr, hidden: &[f32]) -> Vec<f32> {
    let d = model.config().decoder.hidden_size;
    hidden
        .chunks_exact(d)
        .flat_map(|h| model.logits(h))
        .collect()
}

#[test]
fn matches_transformers() {
    let (Ok(dir), Ok(refs)) = (
        rlx_ir::env::var_result("RLX_COHERE_ASR_DIR"),
        rlx_ir::env::var_result("RLX_COHERE_ASR_REF"),
    ) else {
        eprintln!("skip: set RLX_COHERE_ASR_DIR and RLX_COHERE_ASR_REF");
        return;
    };
    let device = rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .map(|d| rlx_cli::parse_device(&d).expect("RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu);
    let mut model = CohereAsr::open(&dir, device).expect("open");
    let gpu = device != rlx_runtime::Device::Cpu;

    let mut metas: Vec<_> = std::fs::read_dir(&refs)
        .expect("read reference dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    metas.sort();
    assert!(!metas.is_empty(), "no reference fixtures in {refs}");
    for meta_path in metas {
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        let t = load(&meta_path.with_extension("safetensors"));
        let name = meta_path.file_stem().unwrap().to_string_lossy().to_string();
        let ids = |k: &str| -> Vec<u32> {
            meta[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect()
        };
        let (pcm, rate) =
            rlx_core::asr_bench::read_wav_mono(Path::new(meta["wav"].as_str().unwrap())).unwrap();
        assert_eq!(rate, 16_000);

        let features = model.features(&pcm);
        let feat = max_rel(&features.data, &t["input_features"].0);
        assert_eq!(
            features.valid as u64,
            meta["valid_frames"].as_u64().unwrap()
        );

        // The encoder on transformers' own features isolates it from the frontend.
        let mut ref_features = features.clone();
        ref_features.data = t["input_features"].0.clone();
        let enc_ref = model
            .encode_features(ref_features)
            .expect("encode reference features");
        let hidden_on_ref = max_rel(&enc_ref.hidden, &t["encoder_hidden"].0);
        let enc = model.encode(&pcm).expect("encode");
        assert_eq!(enc.frames as u64, meta["encoder_frames"].as_u64().unwrap());
        let hidden = max_rel(&enc.hidden, &t["encoder_hidden"].0);
        eprintln!("{name}: encoder on transformers' features {hidden_on_ref:.1e}");
        let ts = max_rel(&enc.timestamp_hidden, &t["timestamp_hidden"].0);
        let wb = max_rel(&enc.boundary_hidden, &t["boundary_hidden"].0);

        let seq = ids("sequence");
        let prompt = ids("prompt_ids");
        let fed = &seq[..seq.len() - 1];
        let want_logits = &t["logits"].0;
        let full = model.decode_full(&enc, fed).expect("decode_full");
        let steps = model.decode_steps(&enc, fed).expect("decode_steps");
        let full_logits = logits_rows(&model, &full);
        let full_l = max_rel(&full_logits, want_logits);
        // The step graph applies the LM head itself.
        let step_l = max_rel(&steps, want_logits);
        let step_vs_full = max_rel(&steps, &full_logits);

        let got = model.generate(&enc, &prompt, 512).expect("generate");
        // The heads on the reference-feature encoding: the boundary head reads
        // the features themselves too, so from PCM it carries their rounding.
        let align = model.alignment_logits(&enc_ref).expect("alignment");
        let ctc = max_rel(&align.word_timestamp, &t["word_timestamp_logits"].0);
        let bnd = max_rel(&align.word_boundary, &t["word_boundary_logits"].0);
        let align_pcm = model.alignment_logits(&enc).expect("alignment");
        let bnd_pcm = max_rel(&align_pcm.word_boundary, &t["word_boundary_logits"].0);

        eprintln!(
            "{name}: features {feat:.1e} | encoder {hidden:.1e} tap{ts:.1e}/{wb:.1e} | \
             logits full {full_l:.1e} step {step_l:.1e} (step vs full {step_vs_full:.1e}) | \
             ctc {ctc:.1e} boundary {bnd:.1e} (from PCM {bnd_pcm:.1e}) | tokens {}/{}",
            got.len(),
            seq.len()
        );
        let text = model.decode_text(&got).unwrap();
        assert_eq!(
            text,
            meta["transcript"].as_str().unwrap(),
            "{name}: transcript"
        );
        assert_eq!(got, seq, "{name}: greedy tokens");

        // Tolerances. On transformers' features every stage measured ≤ 3e-5
        // on CPU (nano and 2.0). From PCM the features differ by ≤ 3.3e-5
        // (torch's f32 STFT; an f64 STFT here does not move it), which the
        // encoder amplifies to ≤ 1.3e-4 (nano, 24 layers) / 8.8e-4 (2.0, 48)
        // and the boundary head, reading the features directly, to 2.6e-4.
        // A dropped padding mask measured 0.98.
        let tol = if gpu { 1e-3 } else { 1e-4 };
        assert!(feat < 1e-4, "{name}: features {feat}");
        for (what, v) in [
            ("encoder from PCM", hidden),
            ("boundary logits from PCM", bnd_pcm),
        ] {
            assert!(v < 3e-3, "{name}: {what} max rel {v:.2e}");
        }
        for (what, v) in [
            ("encoder on reference features", hidden_on_ref),
            ("timestamp tap", ts),
            ("boundary tap", wb),
            ("full-decoder logits", full_l),
            ("step-decoder logits", step_l),
            ("step vs full", step_vs_full),
            ("ctc logits", ctc),
            ("boundary logits", bnd),
        ] {
            assert!(v < tol, "{name}: {what} max rel {v:.2e} ≥ {tol:.0e}");
        }
    }
}
