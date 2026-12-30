// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! `serve::KimiRunner` through the `LmRunner` interface: greedy generation
//! equals llama.cpp's continuation (the `llama_reference*.json` fixtures, K3 and
//! K3.1 with DSA), and a prompt extending the previous one reuses the state —
//! same logits as a fresh runner.

mod common;
use common::TempDir;
use rlx_kimi_k3::serve::KimiRunner;
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_runtime::Device;
use rlx_runtime::lm::LmRunner;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    spec: Option<SynthSpec>,
    prompt: Vec<u32>,
    tokens: Vec<u32>,
}

/// Made by a script (README) and not in the repository: tests pass without it.
fn fixture(name: &str) -> Option<Fixture> {
    let p = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let Ok(text) = std::fs::read_to_string(&p) else {
        eprintln!("skip: no {p}");
        return None;
    };
    Some(serde_json::from_str(&text).unwrap())
}

fn check(name: &str) {
    let Some(fx) = fixture(name) else {
        return;
    };
    let dir = TempDir::new("rlx-kimi-serve");
    write_synthetic_checkpoint(&dir, &fx.spec.unwrap_or_default()).unwrap();

    let mut r = KimiRunner::open(&dir, Device::Cpu).unwrap();
    let toks = r
        .generate(&fx.prompt, fx.tokens.len(), &mut |_| true)
        .unwrap();
    assert_eq!(
        toks, fx.tokens,
        "{name}: greedy tokens differ from llama.cpp"
    );

    // prefix reuse: the runner now holds prompt + all but the last token
    let mut longer = fx.prompt.clone();
    longer.extend(&toks);
    let reused = r.predict_logits(&longer).unwrap();
    let fresh = KimiRunner::open(&dir, Device::Cpu)
        .unwrap()
        .predict_logits(&longer)
        .unwrap();
    let d = reused
        .iter()
        .zip(&fresh)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(d < 1e-4, "{name}: reused-state logits differ by {d:.3e}");
}

#[test]
fn kimi_k3_runner_matches_llama_cpp() {
    check("llama_reference.json");
}

#[test]
fn kimi_k31_runner_matches_llama_cpp() {
    check("llama_reference_k31.json");
}

/// K3.1 (DSA) through two tensor-parallel ranks with decode context
/// parallelism: llama.cpp's tokens, while each rank keeps half the context.
#[test]
fn kimi_k31_context_parallel_matches_llama_cpp() {
    let Some(fx) = fixture("llama_reference_k31.json") else {
        return;
    };
    let dir = TempDir::new("rlx-kimi-k31-dcp");
    write_synthetic_checkpoint(&dir, &fx.spec.unwrap_or_default()).unwrap();
    let path = dir.to_path_buf();
    let (prompt, n) = (fx.prompt.clone(), fx.tokens.len());
    let outs = rlx_kimi_k3::tp::run_local_ranks(2, move |tp| {
        rlx_kimi_k3::tp::generate_opts(&path, &prompt, n, tp, true, Device::Cpu).unwrap()
    });
    for (r, toks) in outs.iter().enumerate() {
        assert_eq!(toks, &fx.tokens, "rank {r}");
    }
}
