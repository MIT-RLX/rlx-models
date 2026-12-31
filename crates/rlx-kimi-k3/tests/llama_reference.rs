// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Parity vs an independent Kimi-K3 implementation: llama.cpp's port, on
//! synthetic checkpoints in Kimi-K3's real tensor layout (MXFP4 experts):
//!
//! * `llama_reference.json` — Kimi-K3 (`src/models/kimi-k3.cpp`), `SynthSpec::default()`;
//! * `llama_reference_k31.json` — Kimi-K3.1 (`kimi-k31.cpp`): a DSA lightning
//!   indexer with `index_topk = 2` on the MLA layer, so the 5-token prompt and
//!   every decode step run the sparse selection.
//!
//! Each fixture holds llama.cpp's logits at every prompt position, its greedy
//! continuation and the synthetic spec; regenerate with
//! `scripts/kimi_k3_llama_reference.py` (header there).

mod common;
use common::TempDir;
use rlx_kimi_k3::loader::CheckpointLoader;
use rlx_kimi_k3::runner::{
    DecodeState, LayerCache, apply_head, decode_forward_range, run_generate,
};
use rlx_kimi_k3::source::{CheckpointSource, EMBED};
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_runtime::Device;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    /// The synthetic checkpoint the reference ran on (`synth_spec.json`).
    spec: Option<SynthSpec>,
    reference: String,
    prompt: Vec<u32>,
    n_vocab: usize,
    prefill: Vec<Vec<f32>>,
    tokens: Vec<u32>,
}

/// `RLX_KIMI_LLAMA_FIXTURE=path` checks another fixture instead (e.g. a smaller spec).
/// The default fixtures are made by a script (README) and not in the repository: tests pass
/// without them.
fn fixture(name: &str) -> Option<Fixture> {
    let given = rlx_ir::env::var_result("RLX_KIMI_LLAMA_FIXTURE").ok();
    let p = given
        .clone()
        .unwrap_or_else(|| format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR")));
    if given.is_none() && !std::path::Path::new(&p).exists() {
        eprintln!("skip: no {p}");
        return None;
    }
    Some(
        serde_json::from_str(&std::fs::read_to_string(&p).expect("fixture")).expect("fixture json"),
    )
}

fn device() -> Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .and_then(|d| rlx_cli::parse_device(&d).ok())
        .unwrap_or(Device::Cpu)
}

#[test]
fn kimi_k3_matches_llama_cpp() {
    if let Some(fx) = fixture("llama_reference.json") {
        check(fx);
    }
}

#[test]
fn kimi_k31_dsa_matches_llama_cpp() {
    if let Some(fx) = fixture("llama_reference_k31.json") {
        check(fx);
    }
}

fn check(fx: Fixture) {
    let dev = device();
    let dir = TempDir::new("rlx-kimi-llama-ref");
    write_synthetic_checkpoint(&dir, &fx.spec.clone().unwrap_or_default()).unwrap();
    let tc = CheckpointSource::open(&dir).unwrap().text_config().clone();
    let n = tc.num_hidden_layers;
    let mut ck = CheckpointLoader::open(&dir).unwrap();
    let cfg = tc.flow_config(1, fx.prompt.len());
    let cfg1 = tc.flow_config(1, 1);
    assert_eq!(cfg.vocab, fx.n_vocab);

    let mut state = DecodeState::zeros(&tc, &cfg1);
    let h0 = ck.gather_embed(EMBED, &fx.prompt, cfg.hidden).unwrap();
    let (h, snaps) = decode_forward_range(
        &mut ck,
        &tc,
        &cfg,
        h0,
        Vec::new(),
        &mut state,
        0,
        n,
        &mut LayerCache::disabled(),
        dev,
    )
    .unwrap();
    let hd = cfg.hidden;
    let mut worst = 0f32;
    for (p, want) in fx.prefill.iter().enumerate() {
        let sp: Vec<Vec<f32>> = snaps
            .iter()
            .map(|s| s[p * hd..(p + 1) * hd].to_vec())
            .collect();
        let got = apply_head(&mut ck, &cfg1, &h[p * hd..(p + 1) * hd], &sp, dev).unwrap();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("position {p}: max |Δlogit| = {d:.3e} (max |logit| {scale:.3})");
        worst = worst.max(d / scale.max(1e-6));
    }
    let toks = run_generate(
        &mut ck,
        &tc,
        |s| tc.flow_config(1, s),
        &fx.prompt,
        fx.tokens.len(),
        n,
        dev,
    )
    .unwrap();
    eprintln!("rlx {toks:?} vs {} {:?}", fx.reference, fx.tokens);
    assert!(
        worst < 1e-3,
        "prefill logits differ from llama.cpp by {worst:.3e} (relative)"
    );
    assert_eq!(
        toks, fx.tokens,
        "greedy continuation differs from llama.cpp"
    );
}
