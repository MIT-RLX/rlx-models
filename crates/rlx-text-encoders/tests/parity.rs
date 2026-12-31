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

//! Real checkpoints against `transformers`. `$RLX_TEST_TEXT_ENCODERS` is a folder of
//! checkpoint folders, each with the `rlx_reference.safetensors` that
//! `scripts/text_encoders_dump_reference.py real` writes. Prints SKIP when unset.

use std::path::Path;
use std::time::Instant;

use rlx_core::weight_map::WeightMap;
use rlx_text_encoders::{Task, TextEncoder, Tokens};

/// Relative L2 error of each row of `width`, where `keep` holds: (median, worst).
fn errors(got: &[f32], want: &[f32], width: usize, keep: impl Fn(usize) -> bool) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let mut e: Vec<f32> = got
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .enumerate()
        .filter(|(i, _)| keep(*i))
        .map(|(_, (a, b))| {
            let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
            (d / b.iter().map(|v| v * v).sum::<f32>()).sqrt()
        })
        .collect();
    assert!(e.iter().all(|v| v.is_finite()));
    e.sort_by(f32::total_cmp);
    (e[e.len() / 2], e[e.len() - 1])
}

fn check(dir: &Path) {
    let name = dir.file_name().unwrap().to_string_lossy();
    let path = dir.join("rlx_reference.safetensors");
    let r = WeightMap::from_file(path.to_str().unwrap()).unwrap();
    let ints = |k: &str| -> Vec<u32> { r.get(k).unwrap().0.iter().map(|&v| v as u32).collect() };
    let (ids, mask) = (ints("input_ids"), ints("attention_mask"));
    let (hidden, shape) = r.get("hidden_states").unwrap();
    let (rows, seq, width) = (shape[0], shape[1], shape[2]);
    let x = Tokens {
        ids: &ids,
        mask: &mask,
        types: None,
        seq,
    };

    let open = |t: Option<Task>| {
        let b = TextEncoder::builder().weights(dir);
        t.map_or(b.clone(), |t| b.task(t)).build().unwrap()
    };
    let mut m = open(Some(Task::HiddenStates));
    let t = Instant::now();
    let y = m.run(x).unwrap();
    let first = t.elapsed();
    let t = Instant::now();
    m.run(x).unwrap();
    let again = t.elapsed();
    let (median, worst) = errors(&y, hidden, width, |i| mask[i] == 1);
    eprintln!(
        "{name}: hidden states {rows}x{seq}, per token: median {median:.1e}, worst {worst:.1e}; {again:.2?} (with compile {first:.2?})"
    );
    // float32 rounding through up to 24 layers
    assert!(median < 1e-5 && worst < 2e-4, "{name}: {median}, {worst}");

    // each text alone, unpadded, against the padded reference
    for row in 0..rows {
        let n = mask[row * seq..][..seq].iter().sum::<u32>() as usize;
        let ids = &ids[row * seq..][..n];
        let y = m
            .run(Tokens {
                ids,
                mask: &vec![1; n],
                types: None,
                seq: n,
            })
            .unwrap();
        let (median, worst) = errors(&y, &hidden[row * seq * width..][..n * width], width, |_| {
            true
        });
        assert!(
            median < 1e-5 && worst < 2e-4,
            "{name} row {row} alone: {median}, {worst}"
        );
    }
    drop(m);

    if let Some((want, _)) = r.get("logits") {
        let mut m = open(None);
        let y = m.run(x).unwrap();
        let e = y
            .iter()
            .zip(want)
            .fold(0f32, |e, (a, b)| e.max((a - b).abs()));
        eprintln!("{name}: logits {want:?}, largest difference {e:.1e}");
        assert!(e < 1e-4, "{name}: logits {y:?}, expected {want:?}");
    }
    if let Some((want, shape)) = r.get("mlm_logits") {
        let ids = ints("mlm_input_ids");
        let mut m = open(None);
        assert_eq!(m.task(), Task::MaskedLm);
        let y = m.run(Tokens {
            ids: &ids,
            mask: &vec![1; ids.len()],
            types: None,
            seq: ids.len(),
        });
        let (median, worst) = errors(&y.unwrap(), want, shape[2], |_| true);
        eprintln!("{name}: masked-LM logits, per token: median {median:.1e}, worst {worst:.1e}");
        assert!(worst < 2e-5, "{name}: {worst}");
    }
}

#[test]
fn checkpoints_match_transformers() {
    let Some(root) = rlx_ir::env::var_os("RLX_TEST_TEXT_ENCODERS") else {
        eprintln!("SKIP: RLX_TEST_TEXT_ENCODERS unset");
        return;
    };
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .expect("RLX_TEST_TEXT_ENCODERS")
        .map(|d| d.unwrap().path())
        .filter(|d| d.join("rlx_reference.safetensors").exists())
        // rlx-bert's, tested in rlx-embed
        .filter(|d| {
            let c = std::fs::read_to_string(d.join("config.json")).unwrap();
            !c.contains("\"xlm-roberta\"") && !c.contains("\"bert\"")
        })
        .collect();
    dirs.sort();
    assert!(
        !dirs.is_empty(),
        "no rlx_reference.safetensors below {root:?}"
    );
    for d in &dirs {
        check(d);
    }
}
