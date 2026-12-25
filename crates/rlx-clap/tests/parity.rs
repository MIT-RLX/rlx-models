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

//! Real checkpoints against `transformers`. `$RLX_CLAP_MODELS`: a folder with one folder
//! per checkpoint, each holding its `reference.safetensors`
//! (`scripts/clap_dump_reference.py real`). Prints SKIP when unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Dump, error};
use rlx_clap::{Clap, Crop, Features, load_wav};

const TOLERANCE: f32 = 1e-5;
/// Against logits computed in float32 from the WAV files on. Rounding while resampling
/// moves nearly silent bins; measured: up to 2.6e-3 (`larger_clap_general`).
const SHIPPED: f32 = 5e-3;

#[test]
fn real_checkpoints() {
    let Some(root) = rlx_ir::env::var_os("RLX_CLAP_MODELS").map(PathBuf::from) else {
        eprintln!("SKIP: RLX_CLAP_MODELS unset");
        return;
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("RLX_CLAP_MODELS")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("reference.safetensors").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no reference under {}", root.display());
    let mut failed = vec![];
    for dir in dirs {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let d = Dump::open(&dir.join("reference.safetensors"));
        let list = |k: &str| -> Vec<String> { serde_json::from_str(d.meta(k)).expect(k) };
        let (wavs, labels) = (list("wavs"), list("labels"));
        let t = Instant::now();
        let mut m = Clap::builder()
            .model_dir(&dir)
            .text_len(16)
            .build()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let load = t.elapsed();

        let ids: Vec<Vec<u32>> = serde_json::from_str(d.meta("ids")).expect("ids");
        for (text, want) in list("texts").iter().zip(&ids) {
            assert_eq!(&m.tokenize(text).expect("tokens"), want, "{name}: {text:?}");
        }
        let captions: Vec<String> = (labels.iter())
            .map(|l| rlx_clap::cli::TEMPLATE.replace("{}", l))
            .collect();
        let t = Instant::now();
        let text = m.encode_texts(&captions).expect("texts");
        let per_text = t.elapsed() / captions.len() as u32;
        let mut worst = error(&text.data, &d.floats("text_embeds"));
        eprintln!("{name}: load {load:.1?}, text {worst:.1e}, {per_text:.1?} per text");

        let rate = m.sampling_rate().expect("rate");
        let pcm: Vec<Vec<f32>> = (wavs.iter())
            .map(|w| load_wav(w, rate).expect("wav"))
            .collect();
        for crop in ["0.0", "0.6"] {
            let at = Crop::Fraction(crop.parse().expect("crop"));
            let t = Instant::now();
            let fe = m.feature_extractor().expect("features");
            let x: Vec<Features> = (pcm.iter())
                .map(|p| fe.extract(p, at).expect("features"))
                .collect();
            let extract = t.elapsed() / wavs.len() as u32;
            let all: Vec<f32> = x.iter().flat_map(|f| f.mel.iter().copied()).collect();
            let want = d.floats(&format!("features_{crop}"));
            let features = error(&all, &want);

            // the network alone, then from the files on
            let given: Vec<Features> = (want.chunks_exact(want.len() / wavs.len()))
                .map(|m| Features {
                    mel: m.to_vec(),
                    longer: true,
                })
                .collect();
            let given = m.encode_features(&given).expect("audio");
            let embeds = d.floats(&format!("audio_embeds_{crop}"));
            let network = error(&given.data, &embeds);
            let t = Instant::now();
            let audio = m.encode_features(&x).expect("audio");
            let run = t.elapsed() / wavs.len() as u32;
            let whole = error(&audio.data, &embeds);
            let z = m.classify(&audio, &text).expect("classify");
            let logits = z.logits.concat();
            let shipped = error(&logits, &d.floats(&format!("shipped_logits_{crop}")));
            let logits = error(&logits, &d.floats(&format!("logits_per_audio_{crop}")));
            eprintln!(
                "{name}, crop {crop}: {} files, features {features:.1e}, network {network:.1e}, \
                 from WAV: embeddings {whole:.1e}, logits {logits:.1e}, against the \
                 float32 reference {shipped:.1e}; features {extract:.1?}, network {run:.1?} per clip",
                wavs.len()
            );
            worst = [features, network, whole, logits]
                .into_iter()
                .fold(worst, f32::max);
            if shipped >= SHIPPED {
                worst = f32::INFINITY;
            }
        }
        if worst >= TOLERANCE {
            failed.push(name.into_owned());
        }
    }
    assert!(failed.is_empty(), "out of tolerance: {failed:?}");
}
