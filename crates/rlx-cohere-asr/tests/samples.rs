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

//! The checkpoint's own `tests/samples.json`: two FLEURS clips per language,
//! transcribed in both modes with the published decoder prompts, against
//! `nemo_transcript` (NeMo, the model's origin, which does not dither — as
//! this port does not; transformers' `transcript` adds dither and differs on
//! a few clips).
//!
//! ```sh
//! RLX_COHERE_ASR_DIR=$PWD/weights/asr/cohere-transcribe-2.0-nano \
//!     cargo test -p rlx-cohere-asr --release --test samples -- --nocapture
//! ```

use std::path::Path;

use rlx_cohere_asr::{CohereAsr, DEFAULT_MAX_LENGTH};

#[test]
fn published_samples() {
    let Ok(dir) = rlx_ir::env::var_result("RLX_COHERE_ASR_DIR") else {
        eprintln!("skip: set RLX_COHERE_ASR_DIR");
        return;
    };
    let dir = Path::new(&dir);
    let device = rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .map(|d| rlx_cli::parse_device(&d).expect("RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu);
    let raw = std::fs::read_to_string(dir.join("tests/samples.json")).expect("samples.json");
    let samples: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut model = CohereAsr::open(dir, device).expect("open");

    let (mut total, mut same) = (0, 0);
    let mut mismatches = Vec::new();
    for s in samples["samples"].as_array().unwrap() {
        let id = s["sample_id"].as_str().unwrap();
        let (pcm, rate) = rlx_core::asr_bench::read_wav_mono(
            &dir.join("tests").join(s["audio"].as_str().unwrap()),
        )
        .unwrap();
        assert_eq!(rate, 16_000);
        let enc = model.encode(&pcm).expect("encode");
        for (mode, out) in s["outputs"].as_object().unwrap() {
            let prompt: Vec<u32> = out["decoder_prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            // The prompt this crate builds is the published one.
            let lang = s["language"].as_str().unwrap();
            assert_eq!(
                model.prompt().unwrap().ids(Some(lang), mode).unwrap(),
                prompt,
                "{id} {mode}: prompt"
            );
            let ids = model.generate(&enc, &prompt, DEFAULT_MAX_LENGTH).unwrap();
            let got = model.decode_text(&ids).unwrap();
            let want = out["nemo_transcript"].as_str().unwrap();
            total += 1;
            if got == want {
                same += 1;
            } else {
                eprintln!("{id} {mode}:\n  rlx  {got}\n  nemo {want}");
                mismatches.push(format!("{id} {mode}"));
            }
        }
    }
    eprintln!("{same}/{total} transcripts identical to NeMo's");
    assert!(mismatches.is_empty(), "differ from NeMo: {mismatches:?}");
}
