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

//! The compiled step graph + host cache against the eager reference
//! transcription (`common`), on synthetic weights with a 4-token chunk.
//!
//! 15 tokens at `max_ctx = 16` cross three chunk boundaries, so the last chunk
//! reads two chunks of history (one old, one blended) and the deep buffer is
//! exactly full. Every logit row is compared, not just the last.

mod common;

use common::{Sabotage, max_diff, reference_logits};
use rlx_lastkv::synth::{synth_tensors, synth_weights, tiny_config};
use rlx_lastkv::{LastKvRunner, RunnerOptions};
use rlx_runtime::Device;

const IDS: [u32; 15] = [3, 17, 42, 8, 0, 49, 21, 21, 5, 33, 12, 40, 7, 1, 28];
const SEED: u64 = 7;
/// Legitimate f32-vs-f64 noise here is ~1e-6 on logits of magnitude ~3; the
/// defects below move them by ≥ 1e-2.
const TOL: f32 = 1e-4;

/// `RLX_LASTKV_TEST_DEVICE=metal` (etc.) runs the suite on another backend.
fn device() -> Device {
    std::env::var("RLX_LASTKV_TEST_DEVICE")
        .ok()
        .map(|d| d.parse().expect("RLX_LASTKV_TEST_DEVICE"))
        .unwrap_or(Device::Cpu)
}

fn runner_with(prefill_step: usize, single_graph: bool) -> LastKvRunner {
    let cfg = tiny_config();
    let c = cfg.clone();
    LastKvRunner::from_loader(
        cfg,
        move || Ok(synth_weights(&c, SEED)),
        RunnerOptions::new(device())
            .max_ctx(16)
            .prefill_step(prefill_step)
            .single_graph(single_graph),
    )
    .expect("build runner")
}

fn runner(prefill_step: usize) -> LastKvRunner {
    runner_with(prefill_step, false)
}

fn reference(sab: Sabotage) -> Vec<Vec<f32>> {
    let cfg = tiny_config();
    reference_logits(&cfg, &synth_tensors(&cfg, SEED), &IDS, sab)
}

#[test]
fn token_by_token_matches_reference() {
    let mut r = runner(1);
    let got = r.feed_all(&IDS).unwrap();
    let (d, m) = max_diff(&got, &reference(Sabotage::default()));
    eprintln!("token-by-token: max |Δ| = {d:.3e} (max |logit| {m:.2})");
    assert!(d < TOL, "max |Δ| = {d:e}");
    // CPU and Metal keep the cache in the graph; the match above is then
    // the resident path's, row updates and boundary rebinds included.
    assert!(r.cache_on_device(), "the cache was fed on every run");
}

#[test]
fn chunked_prefill_matches_reference() {
    // 3 does not divide the chunk of 4, so steps are right-padded and split
    // at every boundary.
    let mut r = runner(3);
    let got = r.feed_all(&IDS).unwrap();
    let (d, _) = max_diff(&got, &reference(Sabotage::default()));
    eprintln!("chunked prefill (3): max |Δ| = {d:.3e}");
    assert!(d < TOL, "max |Δ| = {d:e}");
}

#[test]
fn single_graph_decodes_through_the_prefill_graph() {
    // Prefill in steps of 4, then decode one token at a time, right-padded
    // to 4 through the same graph.
    let mut r = runner_with(4, true);
    let mut got = r.feed_all(&IDS[..6]).unwrap();
    for &t in &IDS[6..] {
        got.push(r.feed(&[t]).unwrap());
    }
    let (d, _) = max_diff(&got, &reference(Sabotage::default()));
    eprintln!("single graph: max |Δ| = {d:.3e}");
    assert!(d < TOL, "max |Δ| = {d:e}");
    assert!(r.cache_on_device(), "the cache was fed on every run");
}

#[test]
fn segmented_calls_match_reference() {
    // Calls ending mid-chunk, on a boundary, and a long call spanning two.
    let mut r = runner(4);
    let mut got = Vec::new();
    for seg in [&IDS[..2], &IDS[2..4], &IDS[4..5], &IDS[5..13], &IDS[13..]] {
        got.extend(r.feed_all(seg).unwrap());
    }
    let (d, _) = max_diff(&got, &reference(Sabotage::default()));
    eprintln!("segmented: max |Δ| = {d:.3e}");
    assert!(d < TOL, "max |Δ| = {d:e}");
    // The one-token call ran on the decode graph between prefill-graph
    // calls, so each graph caught up on rows the other had added.
    assert!(r.cache_on_device(), "the cache was fed on every run");
}

#[test]
fn reset_starts_a_fresh_sequence() {
    let mut r = runner(1);
    r.feed(&IDS[..9]).unwrap();
    let a = r.prefill_logits(&IDS[..6]).unwrap();
    let b = reference(Sabotage::default())[5].clone();
    let (d, _) = max_diff(&[a], &[b]);
    assert!(d < TOL, "after reset: max |Δ| = {d:e}");
}

/// Each piece of the recurrence moves the logits far outside `TOL`, so the
/// tests above would catch it missing.
#[test]
fn reference_detects_each_recurrence_piece() {
    let base = reference(Sabotage::default());
    for (name, sab) in [
        (
            "deep_v_scale",
            Sabotage {
                no_v_scale: true,
                ..Default::default()
            },
        ),
        (
            "previous-chunk blend",
            Sabotage {
                no_blend: true,
                ..Default::default()
            },
        ),
        (
            "norm after RoPE",
            Sabotage {
                norm_before_rope: true,
                ..Default::default()
            },
        ),
    ] {
        let (d, _) = max_diff(&reference(sab), &base);
        eprintln!("{name}: moves logits by {d:.3e}");
        assert!(d > 100.0 * TOL, "{name} is invisible to the tests ({d:e})");
    }
}

#[test]
fn rows_before_the_first_boundary_ignore_the_recurrence() {
    // The first chunk has no history, so the recurrence parameters cannot
    // affect it — a check on the reference's sabotage switches themselves.
    let base = reference(Sabotage::default());
    let sab = reference(Sabotage {
        no_v_scale: true,
        no_blend: true,
        ..Default::default()
    });
    let (d, _) = max_diff(&sab[..4], &base[..4]);
    assert!(d < 1e-6, "first chunk changed by {d:e}");
}

#[test]
fn context_capacity_is_enforced() {
    let mut r = runner(1);
    r.feed(&IDS).unwrap();
    r.feed(&[1]).unwrap(); // 16 == max_ctx
    let err = r.feed(&[2]).unwrap_err().to_string();
    assert!(err.contains("capacity"), "{err}");
}

#[test]
fn state_bytes_scale_with_one_layer_of_history() {
    let r = runner(1);
    let cfg = r.config();
    // deep (old) + last: one layer; prev + cur: every layer, one chunk each.
    let kvw = cfg.kv_width();
    let deep_cap = 8;
    let want = 2 * kvw * (deep_cap + cfg.chunk_size + 2 * cfg.layers() * cfg.chunk_size) * 4;
    assert_eq!(r.state_bytes(), want);
}
