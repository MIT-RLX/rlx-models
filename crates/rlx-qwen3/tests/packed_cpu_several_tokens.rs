// RLX models — Qwen3.
// Copyright (C) 2026 Eugene Hauptmann.
// SPDX-License-Identifier: GPL-3.0-only

//! A packed GGUF on the CPU takes several tokens a decode step where it can
//! guess them or knows them. Tokens and logits must be those of one a step.

mod common;

use common::{VOCAB, write_gguf};
use rlx_gguf::GgmlType;
use rlx_qwen3::{Qwen3Generator, SampleOpts};

fn generator(path: &std::path::Path) -> Qwen3Generator {
    rlx_qwen3::Qwen3Runner::builder()
        .weights(path)
        .device(rlx_runtime::Device::Cpu)
        .packed_weights(true)
        .max_seq(256)
        .build()
        .unwrap()
        .into_generator()
        .unwrap()
}

fn text(n: u32, step: u32) -> Vec<u32> {
    (0..n).map(|i| (i * step + 11) % VOCAB as u32).collect()
}

struct Run {
    tokens: Vec<u32>,
    logits: Vec<f32>,
    steps: usize,
}

/// Generate, stop in the middle, go on, then a second turn: over the ends of
/// two decode buckets.
fn run(path: &std::path::Path, opts: SampleOpts) -> Run {
    let mut g = generator(path);
    // Text that repeats, so that there is something to guess.
    let prompt = text(12, 37).repeat(2);
    g.prefill(&prompt);
    let mut tokens = g.generate_cached(60, opts).unwrap();
    let mut left = 9;
    tokens.extend(
        g.generate_cached_until(
            30,
            opts,
            |_| {
                left -= 1;
                left > 0
            },
            |_| {},
        )
        .unwrap(),
    );
    g.feed_continuation(&text(23, 91)).unwrap();
    tokens.extend(g.generate_cached(40, opts).unwrap());
    Run {
        tokens,
        logits: g.step_cached_logits().unwrap(),
        steps: g.steps_of_several(),
    }
}

// One test: the switch is process-wide.
#[test]
fn several_tokens_a_step_match_one() {
    let dir = tempfile::tempdir().unwrap();
    let mut sampled = SampleOpts::greedy();
    (sampled.greedy, sampled.temperature) = (false, 0.7);
    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
        let path = dir.path().join(format!("{ty:?}.gguf"));
        write_gguf(&path, ty, ty == GgmlType::Q4K);
        for opts in [SampleOpts::greedy(), sampled] {
            rlx_ir::env::set("RLX_QWEN3_LOOKUP", "0");
            let want = run(&path, opts);
            rlx_ir::env::unset("RLX_QWEN3_LOOKUP");
            let got = run(&path, opts);
            assert_eq!(want.steps, 0);
            if rlx_runtime::cpu_few_rows_match_one() {
                // The second turn takes six; guesses may add some.
                assert!(got.steps >= 6, "{ty:?}: {} steps", got.steps);
            }
            assert_eq!(got.tokens, want.tokens, "{ty:?}");
            assert_eq!(got.logits, want.logits, "{ty:?}: to the bit");
        }
    }
}
