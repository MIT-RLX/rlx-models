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

//! Dory 2.0 against a float64 reference on a tiny random checkpoint.
//!
//! `fixtures/dory2_tiny` is NVIDIA NeMo Automodel's Dory2 test fixture
//! (Apache-2.0, `tests/unit_tests/models/dory2/fixtures`): a token-by-token
//! float64 transcription of vLLM's Dory2, 9 layers, three sequences (11, 3
//! and 1 tokens), 1 and 3 loops. The gradient arrays are left out.
//!
//! `RLX_MARLIN_DEVICE` picks the device (default cpu).

use std::path::{Path, PathBuf};

use rlx_marlin::marlin::argmax;
use rlx_marlin::{
    CommitOptions, Dory2, Dory2Runner, Marlin, Precision, Projection, SilentOptions, ops,
};
use rlx_runtime::{Device, LmRunner};
use safetensors::SafeTensors;

const LENGTHS: [usize; 3] = [11, 3, 1];
const VOCAB: usize = 64;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dory2_tiny")
}

fn device() -> Device {
    rlx_ir::env::var("RLX_MARLIN_DEVICE")
        .unwrap_or_else(|| "cpu".into())
        .parse()
        .unwrap()
}

fn open() -> Dory2 {
    Dory2::open(dir(), device()).unwrap()
}

/// The three sequences and their logits for `loops`.
fn reference(loops: usize) -> Vec<(Vec<u32>, Vec<f32>)> {
    let bytes = std::fs::read(dir().join("reference.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let ids: Vec<u32> = st
        .tensor("input_ids")
        .unwrap()
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b) as u32)
        .collect();
    let logits: Vec<f32> = st
        .tensor(&format!("logits.{loops}"))
        .unwrap()
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let mut at = 0;
    LENGTHS
        .iter()
        .map(|&n| {
            let r = at..at + n;
            at += n;
            (
                ids[r.clone()].to_vec(),
                logits[r.start * VOCAB..r.end * VOCAB].to_vec(),
            )
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) })
}

#[track_caller]
fn close(what: &str, a: &[f32], b: &[f32], tol: f32) {
    let d = max_diff(a, b);
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs()));
    eprintln!("{what}: max |Δ| {d:.2e} (largest logit {scale:.2})");
    assert!(d <= tol * scale, "{what}: {d} over {tol} × {scale}");
}

#[test]
fn logits_match_the_reference_in_one_chunk() {
    let mut m = open();
    for loops in [1, 3] {
        m.set_loops(loops).unwrap();
        for (ids, want) in reference(loops) {
            m.reset();
            let got = m.feed_all_logits(&ids).unwrap();
            close(
                &format!("{loops} loops, {} ids", ids.len()),
                &got,
                &want,
                1e-5,
            );
        }
    }
}

/// Every split of the prompt gives the same logits, so a padded chunk leaves
/// the K/V, convolution and delta state exactly where one-row steps do.
#[test]
fn steps_and_splits_match_the_reference() {
    let mut m = open();
    for resident in [true, false] {
        m.set_resident(resident).unwrap();
        for loops in [1, 3] {
            m.set_loops(loops).unwrap();
            let (ids, want) = reference(loops).swap_remove(0);
            for split in [0, 2, 5] {
                m.reset();
                let mut got = Vec::new();
                if split > 0 {
                    got.extend(m.feed_all_logits(&ids[..split]).unwrap());
                }
                for &id in &ids[split..8] {
                    got.extend(m.feed(&[id]).unwrap());
                }
                // And back to a chunk after single rows.
                got.extend(m.feed_all_logits(&ids[8..]).unwrap());
                close(
                    &format!("{loops} loops, split {split}, resident {resident}"),
                    &got,
                    &want,
                    1e-5,
                );
            }
        }
    }
}

/// Longer than one chunk, across a K/V capacity growth.
#[test]
fn chunks_match_steps_past_a_capacity_growth() {
    let ids: Vec<u32> = (0..300u32).map(|i| (i * 37 + i / 7) % 64).collect();
    let mut m = open();
    m.set_loops(2).unwrap();
    let whole = m.feed_all_logits(&ids).unwrap();
    m.reset();
    let mut steps = Vec::new();
    for &id in &ids {
        steps.extend(m.feed(&[id]).unwrap());
    }
    close("300 ids", &steps, &whole, 1e-4);
}

#[test]
fn the_shared_runner_continues_and_restarts() {
    let (ids, want) = reference(3).swap_remove(0);
    let mut r = Dory2Runner::new(open());
    let last = |n: usize| &want[(n - 1) * VOCAB..n * VOCAB];
    for n in [4, 5, 11, 11, 3] {
        close(
            &format!("prefix {n}"),
            &r.predict_logits(&ids[..n]).unwrap(),
            last(n),
            1e-5,
        );
    }
}

/// The two phases, spelled out with whole-sequence runs.
#[test]
fn committed_slots_match_the_definition() {
    let ids: Vec<u32> = reference(1)[0].0.clone();
    let mut m = Marlin::new(open());
    let o = CommitOptions {
        slots: 3,
        projection: Projection { k: 5, tau: 0.7 },
        loops: (1, 1),
    };
    let (slots, logits) = m.commit_slots(&ids, &o).unwrap();

    let mut d = open();
    d.set_loops(1).unwrap();
    let dim = d.config().hidden;
    let prompt = d.embeddings(&ids).unwrap();
    let rms = d.embedding_rms().unwrap();
    let mut seq = prompt.clone();
    for _ in 0..o.slots {
        d.reset();
        let l = d.feed_embeddings(&seq).unwrap();
        let z = ops::soft_decode_topk(&l, 5, 0.7, Some(rms), |id| d.embedding(id)).unwrap();
        seq.extend(z);
    }
    close("slots", &slots.embeddings, &seq[prompt.len()..], 1e-4);
    let mut second = prompt[..dim].to_vec();
    second.extend_from_slice(&slots.embeddings);
    second.extend_from_slice(&prompt[dim..]);
    d.reset();
    close(
        "phase 2",
        &logits,
        &d.feed_embeddings(&second).unwrap(),
        1e-5,
    );
}

/// With `k = 1` silent reasoning feeds tokens: it equals plain decoding that
/// is closed after the budget.
#[test]
fn discrete_silent_slots_equal_plain_decoding() {
    let ids: Vec<u32> = reference(1)[0].0.clone();
    let mut d = open();
    d.set_loops(2).unwrap();
    let mut l = d.feed(&ids).unwrap();
    let mut plain = Vec::new();
    for _ in 0..6 {
        plain.push(argmax(&l));
        l = d.feed(&[argmax(&l)]).unwrap();
    }
    let think_end = (0..64).find(|t| !plain.contains(t)).unwrap();
    let mut answer = Vec::new();
    let mut l = d.feed(&[think_end]).unwrap();
    for _ in 0..4 {
        answer.push(argmax(&l));
        l = d.feed(&[argmax(&l)]).unwrap();
    }
    let mut m = Marlin::new(open());
    let mut o = SilentOptions::new(think_end);
    o.budget = 6;
    o.projection.k = 1;
    let out = m.generate_silent(&ids, &o, 4, &mut |_| true).unwrap();
    assert_eq!((&out.reasoning, out.self_halted), (&plain, false));
    assert_eq!(out.answer, answer);

    // Closing on the model's own choice: no slot past it.
    o.think_end = plain[0];
    let out = m.generate_silent(&ids, &o, 4, &mut |_| true).unwrap();
    assert!(out.self_halted && out.reasoning.is_empty());
}

/// The checkpoint in `from` with every packed matrix widened to f32, in `to`.
fn unpack(from: &Path, to: &Path) -> usize {
    use rlx_gguf::GgmlType::{Q4_0, Q8_0};
    use safetensors::Dtype;
    let source = std::fs::read(dir().join("model.safetensors")).unwrap();
    let source = SafeTensors::deserialize(&source).unwrap();
    let bytes = std::fs::read(from.join("model.safetensors")).unwrap();
    let mut packed = 0;
    let tensors: Vec<(String, Vec<u8>, Dtype, Vec<usize>)> = SafeTensors::deserialize(&bytes)
        .unwrap()
        .iter()
        .map(|(name, t)| {
            let Some((base, kind)) = name.split_once(':') else {
                return (name.into(), t.data().into(), t.dtype(), t.shape().into());
            };
            packed += 1;
            let kind = match kind {
                "Q4_0" => Q4_0,
                "Q8_0" => Q8_0,
                k => panic!("{name}: {k}"),
            };
            let shape = source.tensor(base).unwrap().shape().to_vec();
            let v = rlx_gguf::dequant_typed(kind, t.data(), shape.iter().product(), name).unwrap();
            let v = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            (base.into(), v, Dtype::F32, shape)
        })
        .collect();
    std::fs::create_dir_all(to).unwrap();
    std::fs::copy(from.join("config.json"), to.join("config.json")).unwrap();
    let views = tensors.iter().map(|(name, bytes, dtype, shape)| {
        let view = safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, &to.join("model.safetensors")).unwrap();
    packed
}

/// Packed weights give the logits of a dense model holding the values their
/// blocks decode to, in chunks and in steps, and a saved directory gives those
/// of packing while loading.
#[test]
fn packed_weights_run_and_reopen() {
    let (ids, want) = reference(3).swap_remove(0);
    for precision in [Precision::Q8, Precision::Q4] {
        let mut m = Dory2::open_with(dir(), device(), precision).unwrap();
        let chunk = m.feed_all_logits(&ids).unwrap();
        assert!(max_diff(&chunk, &want) > 1e-3, "nothing was packed");
        m.reset();
        let mut steps = Vec::new();
        for &id in &ids {
            steps.extend(m.feed(&[id]).unwrap());
        }
        close(&format!("{precision:?} steps"), &steps, &chunk, 1e-4);

        let tmp = std::env::temp_dir().join(format!(
            "rlx-marlin-{precision:?}-{:?}-{}",
            device(),
            std::process::id()
        ));
        let (out, dense) = (tmp.join("packed"), tmp.join("dense"));
        m.save(&out).unwrap();
        assert!(unpack(&out, &dense) > 10);
        let logits = |d: &Path| {
            let mut m = Dory2::open(d, device()).unwrap();
            m.feed_all_logits(&ids).unwrap()
        };
        let (again, dense) = (logits(&out), logits(&dense));
        std::fs::remove_dir_all(&tmp).unwrap();
        assert_eq!(max_diff(&again, &chunk), 0.0);
        close(&format!("{precision:?} vs dense"), &chunk, &dense, 1e-4);
    }
}
