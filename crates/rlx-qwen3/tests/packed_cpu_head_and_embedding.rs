// RLX models — Qwen3.
// Copyright (C) 2026 Eugene Hauptmann.
// SPDX-License-Identifier: GPL-3.0-only

//! A packed GGUF on the CPU reads its token rows and LM head from the packed
//! bytes by default. The tokens must be those of the f32 table and head, for
//! every common scheme, tied and untied, below and above a prefill bucket.

mod common;

use common::{VOCAB, write_gguf};
use rlx_gguf::GgmlType;

const SWITCHES: [&str; 2] = ["RLX_QWEN3_HOST_EMBED", "RLX_PACKED_LM_HEAD"];

fn generate(path: &std::path::Path, prompt: &[u32]) -> Vec<u32> {
    generate_each(path, &[prompt]).remove(0)
}

/// Tokens for each prompt in turn, from one runner.
fn generate_each(path: &std::path::Path, prompts: &[&[u32]]) -> Vec<Vec<u32>> {
    let mut runner = rlx_qwen3::Qwen3Runner::builder()
        .weights(path)
        .device(rlx_runtime::Device::Cpu)
        .packed_weights(true)
        .max_seq(256)
        .build()
        .unwrap();
    prompts
        .iter()
        .map(|p| runner.generate(p, 12, |_| {}).unwrap())
        .collect()
}

// One test: the switches are process-wide.
#[test]
fn packed_head_and_embedding_match_the_f32_ones() {
    let dir = tempfile::tempdir().unwrap();
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
    ] {
        for tied in [true, false] {
            let path = dir.path().join(format!("{ty:?}-{tied}.gguf"));
            write_gguf(&path, ty, tied);
            for n in [5u32, 45] {
                let prompt: Vec<u32> = (0..n).map(|i| (i * 37 + 11) % VOCAB as u32).collect();
                for key in SWITCHES {
                    rlx_ir::env::set(key, "0");
                }
                let want = generate(&path, &prompt);
                for key in SWITCHES {
                    rlx_ir::env::unset(key);
                }
                let got = generate(&path, &prompt);
                for key in SWITCHES {
                    assert!(rlx_ir::env::flag(key), "{key} is not on by default");
                }
                assert_eq!(got, want, "{ty:?}, tied {tied}, {n} prompt tokens");
            }
        }
    }

    // Graphs after a runner's first are built without the weights' bytes, which
    // they share. Where they cannot, the bytes must still get there.
    let path = dir.path().join("Q4K-true.gguf");
    let prompts: Vec<Vec<u32>> = [5u32, 45, 80]
        .iter()
        .map(|n| (0..*n).map(|i| (i * 37 + 11) % VOCAB as u32).collect())
        .collect();
    let prompts: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let want: Vec<_> = prompts.iter().map(|p| generate(&path, p)).collect();
    assert_eq!(generate_each(&path, &prompts), want, "shared weights");
    rlx_ir::env::set("RLX_CPU_SHARED_WEIGHTS", "0");
    let private = generate_each(&path, &prompts);
    rlx_ir::env::unset("RLX_CPU_SHARED_WEIGHTS");
    assert_eq!(private, want, "a copy per graph");

    // Longer prompts run padded, in graphs of which only the last few are kept.
    // The tokens are those of a graph as wide as the prompt.
    let prompts: Vec<Vec<u32>> = [130u32, 150, 170, 200, 130]
        .iter()
        .map(|n| (0..*n).map(|i| (i * 37 + 11) % VOCAB as u32).collect())
        .collect();
    let prompts: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let padded = generate_each(&path, &prompts);
    rlx_ir::env::set("RLX_QWEN3_NO_PREFILL_BUCKET", "1");
    let exact = generate_each(&path, &prompts);
    rlx_ir::env::unset("RLX_QWEN3_NO_PREFILL_BUCKET");
    assert_eq!(padded, exact, "padded prompts");
}
