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

//! Real checkpoints against `transformers`. `$RLX_AST_MODELS`: a folder with one folder
//! per checkpoint, each holding its `reference.safetensors`
//! (`scripts/ast_dump_reference.py real`). Prints SKIP when unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Dump, error};
use rlx_ast::{AudioClassifier, load_wav};

const TOLERANCE: f32 = 1e-5;
/// Against logits whose features torchaudio made in float32. Its rounding, in the
/// resampling kernel most of all, moves nearly silent bins; measured: 2.7e-4.
const SHIPPED: f32 = 1e-3;

#[test]
fn real_checkpoints() {
    let Some(root) = rlx_ir::env::var_os("RLX_AST_MODELS").map(PathBuf::from) else {
        eprintln!("SKIP: RLX_AST_MODELS unset");
        return;
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("RLX_AST_MODELS")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("reference.safetensors").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no reference under {}", root.display());
    let mut failed = vec![];
    for dir in dirs {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let d = Dump::open(&dir.join("reference.safetensors"));
        let t = Instant::now();
        let mut m = AudioClassifier::builder()
            .model_dir(&dir)
            .build()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let load = t.elapsed();
        let wavs: Vec<String> = serde_json::from_str(d.meta("wavs")).expect("wavs");
        let mut x = vec![];
        let t = Instant::now();
        for w in &wavs {
            let pcm = load_wav(w, m.sampling_rate()).expect("wav");
            x.extend(m.feature_extractor().extract(&pcm).expect("features"));
        }
        let extract = t.elapsed() / wavs.len() as u32;
        let features = error(&x, &d.floats("features_f64"));
        // the network alone, then from the files on
        let logits = m.logits_from_features(&d.floats("features")).expect("run");
        let logits = error(&logits.concat(), &d.floats("logits"));
        let t = Instant::now();
        let all = m.logits_from_features(&x).expect("run").concat();
        let run = t.elapsed() / wavs.len() as u32;
        let shipped = error(&all, &d.floats("logits"));
        let all = error(&all, &d.floats("logits_f64"));
        let noise: f64 = d.meta("noise").parse().expect("noise");
        eprintln!(
            "{name}: {} files, features {features:.1e}, logits {logits:.1e}, from WAV {all:.1e}, \
             against the float32 front end {shipped:.1e} (torch float32 against float64 \
             {noise:.1e}); load {load:.1?}, features {extract:.1?}, network {run:.1?} per clip",
            wavs.len()
        );
        let bad = [features, logits, all].iter().any(|e| *e >= TOLERANCE);
        if bad || shipped >= SHIPPED {
            failed.push(name.into_owned());
        }
    }
    assert!(failed.is_empty(), "out of tolerance: {failed:?}");
}
