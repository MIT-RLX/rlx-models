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

//! Inkling 2 on tiny random checkpoints (raw `model.llm.*` names) vs the
//! plain-torch reference `scripts/inkling2_reference.py` (f64): 8 layers,
//! looped core [2, 6) × 3, 14 tokens past a 5-token window and a 6-token
//! relative extent, log scaling from position 4, clips active.
//!
//! Regenerate: `python3 -I scripts/inkling2_reference.py make-tiny DIR
//! [--quant-experts | --varloop]` then `run DIR --ids 3,17,42,5,88,0,61,9,23,77,14,50,31,2
//! [--passes N --out DIR/reference_passesN.json]`. The float checkpoint is
//! marked variable-pass (`is_varloop`, 3 passes stored); the quantized one is a
//! fixed loop like the released Mini.

use rlx_inkling::inkling2::{Inkling2Model, Inkling2Options, Inkling2Source, Mxfp8Banks};
use std::path::{Path, PathBuf};

/// `RLX_TEST_DEVICE` (default CPU).
fn dev() -> rlx_runtime::Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu)
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

struct Reference {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

fn reference(dir: &Path) -> Reference {
    reference_file(&dir.join("reference.json"))
}

fn reference_file(path: &Path) -> Reference {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ids = v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let logits = v["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    Reference { ids, logits }
}

/// Largest |a − b| over all rows, relative to the largest |b|.
/// f32 reduction order alone moves logits by ~2e-5 relative (t = 14 vs t = 1
/// with nothing cached); the smallest defect measured — τ left off the
/// relative states — is 0.55.
const TOL: f32 = 1e-4;

fn rel_err(got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
    assert_eq!(got.len(), want.len());
    let (mut d, mut m) = (0f32, 0f32);
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len());
        for (a, b) in g.iter().zip(w) {
            d = d.max((a - b).abs());
            m = m.max(b.abs());
        }
    }
    d / m
}

fn model(dir: &Path, opts: Inkling2Options) -> Inkling2Model {
    Inkling2Model::from_source(Inkling2Source::open(dir).unwrap(), opts).unwrap()
}

fn opts() -> Inkling2Options {
    Inkling2Options {
        context: 32,
        prefill_chunk: 4,
        device: dev(),
        ..Default::default()
    }
}

#[test]
fn float_checkpoint_matches_reference() {
    let dir = fixture("inkling2_tiny");
    let r = reference(&dir);
    let got = model(&dir, opts()).forward_all(&r.ids).unwrap();
    let e = rel_err(&got, &r.logits);
    assert!(e < TOL, "relative error {e}");
}

#[test]
fn quantized_experts_match_reference() {
    // NVFP4 banks (layers 0–5) rewritten into ggml blocks, MXFP8 (6–7) kept as
    // FP8 codes with decoded group scales — both packed.
    let dir = fixture("inkling2_tiny_quant");
    let r = reference(&dir);
    let got = model(&dir, opts()).forward_all(&r.ids).unwrap();
    let e = rel_err(&got, &r.logits);
    assert!(e < TOL, "relative error {e}");
}

#[test]
fn chunked_and_stepped_decode_match_one_run() {
    // Chunks of 4 (the last padded), then one token at a time: every row must
    // equal the single 14-token run, through ring wrap-around of the 5-row
    // sliding-window cache. f32 reduction order alone (t = 14 vs t = 1, no
    // cache involved at row 0) differs by ~2e-5; a ring slot or a
    // convolution tail off by one measures 1.2–1.6.
    let dir = fixture("inkling2_tiny");
    let r = reference(&dir);
    let mut m = model(&dir, opts());
    let all = m.forward_all(&r.ids).unwrap();
    m.reset();
    let split = 7;
    let mut got = vec![m.feed(&r.ids[..split]).unwrap()];
    for &id in &r.ids[split..] {
        got.push(m.feed(&[id]).unwrap());
    }
    let e = rel_err(&got, &all[split - 1..]);
    assert!(e < 2e-4, "relative error {e}");
    let e = rel_err(&got, &r.logits[split - 1..]);
    assert!(e < 2e-4, "relative error vs reference {e}");
}

#[test]
fn quantized_experts_dense_match_reference() {
    let dir = fixture("inkling2_tiny_quant");
    let r = reference(&dir);
    let src = Inkling2Source::open(&dir)
        .unwrap()
        .with_mxfp8(Mxfp8Banks::Dense)
        .with_dense_banks(true);
    let got = Inkling2Model::from_source(src, opts())
        .unwrap()
        .forward_all(&r.ids)
        .unwrap();
    let e = rel_err(&got, &r.logits);
    assert!(e < TOL, "relative error {e}");
}

/// A variable-pass loop run at 1 and 2 passes instead of the stored 3
/// (`Inkling2Options::passes`); one pass is the plain layer stack.
#[test]
fn variable_loop_runs_any_pass_count() {
    let dir = fixture("inkling2_tiny");
    let three = reference(&dir);
    for n in [1usize, 2] {
        let r = reference_file(&dir.join(format!("reference_passes{n}.json")));
        assert_eq!(r.ids, three.ids);
        // The pass count must matter, or this test would prove nothing.
        assert!(
            rel_err(&r.logits, &three.logits) > 0.05,
            "passes {n} == passes 3"
        );
        let mut m = Inkling2Model::open(
            &dir,
            Inkling2Options {
                passes: Some(n),
                ..opts()
            },
        )
        .unwrap();
        assert_eq!(m.cfg.applications().len(), 8 + (n - 1) * 4);
        let got = m.forward_all(&r.ids).unwrap();
        let e = rel_err(&got, &r.logits);
        eprintln!("{n} passes: relative error {e:e}");
        assert!(e < TOL, "{n} passes: relative error {e}");
        // decode == prefill at this pass count too
        m.reset();
        m.feed(&r.ids[..r.ids.len() - 1]).unwrap();
        let last = m.feed(&r.ids[r.ids.len() - 1..]).unwrap();
        let e = rel_err(&[last], &r.logits[r.logits.len() - 1..]);
        assert!(e < TOL, "{n} passes, stepped: relative error {e}");
    }
}

#[test]
fn fixed_loop_refuses_another_pass_count() {
    let dir = fixture("inkling2_tiny_quant");
    let err = Inkling2Model::open(
        &dir,
        Inkling2Options {
            passes: Some(2),
            ..opts()
        },
    )
    .err()
    .expect("a fixed loop must not take another pass count");
    assert!(err.to_string().contains("fixed at 3 passes"), "{err}");
    // the stored count is accepted
    Inkling2Model::open(
        &dir,
        Inkling2Options {
            passes: Some(3),
            ..opts()
        },
    )
    .unwrap();
}

/// Resident K/V (`feed_kv_row` into the executable) against the host path
/// over a conversation that switches between the prefill and decode
/// executables four times and wraps the 5-row ring: same logits at every
/// step. Skips the residency assertion where the backend keeps no handles.
#[test]
fn resident_kv_matches_host_kv() {
    let dir = fixture("inkling2_tiny");
    let r = reference(&dir);
    let run = |resident: bool| -> (Vec<Vec<f32>>, bool) {
        let mut m = Inkling2Model::open(
            &dir,
            Inkling2Options {
                resident_kv: resident,
                ..opts()
            },
        )
        .unwrap();
        let ids = &r.ids;
        let mut got = vec![m.feed(&ids[..5]).unwrap()];
        for &id in &ids[5..8] {
            got.push(m.feed(&[id]).unwrap());
        }
        got.push(m.feed(&ids[8..12]).unwrap());
        for &id in &ids[12..] {
            got.push(m.feed(&[id]).unwrap());
        }
        (got, m.kv_resident())
    };
    let (host, host_res) = run(false);
    assert!(!host_res);
    let (res, is_res) = run(true);
    if rlx_core::gpu_kv::device_supports_resident_kv_row_feed(dev()) {
        assert!(
            is_res,
            "{:?} keeps handles but the cache stayed on the host",
            dev()
        );
    }
    let e = rel_err(&res, &host);
    eprintln!("resident ({is_res}) vs host: relative error {e:e}");
    assert!(e < 1e-5, "resident K/V differs from host K/V: {e}");
    // and both still match the reference's last row
    let e = rel_err(&res[res.len() - 1..], &r.logits[r.logits.len() - 1..]);
    assert!(e < TOL, "resident K/V vs reference: {e}");
}

#[test]
fn skip_logits_intermediate_prefill_matches_full_feed() {
    use rlx_inkling::inkling2::flow::{ChunkShape, build_chunk_graph};

    let dir = fixture("inkling2_tiny");
    let src = Inkling2Source::open(&dir).unwrap();
    let cfg = model(&dir, opts()).cfg;
    assert!(
        build_chunk_graph(
            &cfg,
            &src,
            ChunkShape {
                t: 4,
                cap_swa: cfg.window,
                cap_full: 32,
                all_logits: true,
                skip_logits: true,
            },
        )
        .is_err()
    );
    let cg = build_chunk_graph(
        &cfg,
        &src,
        ChunkShape {
            t: 4,
            cap_swa: cfg.window,
            cap_full: 32,
            all_logits: false,
            skip_logits: true,
        },
    )
    .unwrap();
    assert_eq!(cg.layout.logit_rows, 0);
    assert!(
        !cg.graph
            .nodes()
            .iter()
            .any(|n| matches!(&n.op, rlx_ir::Op::Param { name } if name.starts_with("output.")))
    );

    let r = reference(&dir);
    let full = model(&dir, opts()).feed(&r.ids).unwrap();
    let skipped = model(&dir, opts()).feed_prompt_only(&r.ids, &[]).unwrap();
    let e = rel_err(&[skipped], &[full]);
    assert!(
        e < 1e-6,
        "skip_logits multi-chunk prefill differs from full feed: {e}"
    );
}
