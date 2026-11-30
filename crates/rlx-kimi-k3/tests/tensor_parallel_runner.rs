// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Tensor parallelism through the checkpoint runner: on a synthetic checkpoint
//! with Kimi-K3's real tensor layout (MXFP4 experts, sharded safetensors), two
//! in-process ranks — each loading and slicing its own shard, paging half the
//! fired experts — produce the single-rank prefill hidden state and the same
//! greedy tokens.

mod common;
use common::TempDir;
use rlx_kimi_k3::loader::CheckpointLoader;
use rlx_kimi_k3::runner::{DecodeState, LayerCache, decode_forward_range, run_generate};
use rlx_kimi_k3::source::{CheckpointSource, EMBED};
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_kimi_k3::tp::{TpGroup, TpScope, local_config, run_local_ranks};
use rlx_runtime::Device;
use std::path::PathBuf;

const PROMPT: [u32; 5] = [3, 17, 40, 8, 22];

/// `(prefill hidden, generated tokens)` on this rank.
fn run(dir: &PathBuf, tp: TpGroup) -> (Vec<f32>, Vec<u32>) {
    let tc = CheckpointSource::open(dir).unwrap().text_config().clone();
    let n = tc.num_hidden_layers;
    let _scope = TpScope::new(tp);
    let make = |seq: usize| local_config(&tc.flow_config(1, seq), &tp).unwrap();
    let mut ck = CheckpointLoader::open(dir).unwrap();

    let cfg = make(PROMPT.len());
    let mut state = DecodeState::zeros(&tc, &make(1));
    let h0 = ck.gather_embed(EMBED, &PROMPT, cfg.hidden).unwrap();
    let mut cache = LayerCache::disabled();
    let (h, _) = decode_forward_range(
        &mut ck,
        &tc,
        &cfg,
        h0,
        Vec::new(),
        &mut state,
        0,
        n,
        &mut cache,
        Device::Cpu,
    )
    .unwrap();
    let toks = run_generate(&mut ck, &tc, make, &PROMPT, 4, n, Device::Cpu).unwrap();
    (h, toks)
}

#[test]
fn two_ranks_match_one_through_the_runner() {
    let dir = TempDir::new("rlx-kimi-tp-runner");
    write_synthetic_checkpoint(&dir, &SynthSpec::default()).unwrap();
    let path: PathBuf = dir.to_path_buf();
    let (h_ref, toks_ref) = run(&path, TpGroup::single());
    let outs = run_local_ranks(2, move |tp| run(&path, tp));
    for (r, (h, toks)) in outs.iter().enumerate() {
        let worst = h
            .iter()
            .zip(&h_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("rank {r}: prefill worst |Δ| = {worst:.3e}, tokens {toks:?}");
        assert!(
            worst < 1e-4,
            "rank {r}: prefill hidden differs by {worst:.3e}"
        );
        assert_eq!(toks, &toks_ref, "rank {r}: greedy tokens differ");
    }
}

/// The same with decode context parallelism: each rank keeps half the MLA
/// cache, the tokens are the single-rank ones.
#[test]
fn two_ranks_with_context_parallel_decode() {
    let dir = TempDir::new("rlx-kimi-tp-dcp");
    write_synthetic_checkpoint(&dir, &SynthSpec::default()).unwrap();
    let path: PathBuf = dir.to_path_buf();
    let (_, toks_ref) = run(&path, TpGroup::single());
    let p2 = path.clone();
    let outs = run_local_ranks(2, move |tp| {
        rlx_kimi_k3::tp::generate_opts(&p2, &PROMPT, 4, tp, true, Device::Cpu).unwrap()
    });
    for (r, toks) in outs.iter().enumerate() {
        assert_eq!(toks, &toks_ref, "rank {r}: DCP tokens differ");
    }
}

/// Ranks of different speeds: shares 1 : 2 : 3 over three ranks give each a
/// proportional, uneven part of every split (heads 1 / 2 / 3 of 6, latent
/// 5 / 11 / 16 of 32, fired experts by the same ratio), with and without
/// decode context parallelism (whose gathers pad to the largest head count),
/// K3 and K3.1. Tokens are the single-rank ones.
#[test]
fn uneven_shares_match_one_rank() {
    for dsa in [None, Some(2)] {
        let dir = TempDir::new("rlx-kimi-tp-shares");
        let spec = SynthSpec {
            kda_heads: 6,
            mla_heads: 6,
            dsa_topk: dsa,
            ..SynthSpec::default()
        };
        write_synthetic_checkpoint(&dir, &spec).unwrap();
        let path: PathBuf = dir.to_path_buf();
        let (h_ref, toks_ref) = run(&path, TpGroup::single());
        for dcp in [false, true] {
            let p = path.clone();
            let outs = run_local_ranks(3, move |tp| {
                tp.agree_shares(f64::from(tp.rank() + 1)).unwrap();
                let heads = tp.local(6).unwrap();
                let (h, toks) = if dcp {
                    let toks =
                        rlx_kimi_k3::tp::generate_opts(&p, &PROMPT, 4, tp, true, Device::Cpu)
                            .unwrap();
                    (Vec::new(), toks)
                } else {
                    run(&p, tp)
                };
                tp.release();
                (heads, h, toks)
            });
            for (r, (heads, h, toks)) in outs.iter().enumerate() {
                assert_eq!(*heads, r + 1, "rank {r} heads");
                if !h.is_empty() {
                    let worst = h
                        .iter()
                        .zip(&h_ref)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!("dsa={dsa:?} rank {r}: prefill worst |Δ| = {worst:.3e}");
                    assert!(worst < 1e-4, "rank {r}: prefill differs by {worst:.3e}");
                }
                assert_eq!(
                    toks, &toks_ref,
                    "dsa={dsa:?} dcp={dcp} rank {r}: tokens differ"
                );
            }
        }
    }
}

/// Sequence-parallel prefill: with it (the default) each rank routes and
/// finishes only its rows of every MoE layer; without it every rank computes
/// them for all rows. Both give the single-rank prefill and tokens, on 2
/// ranks and on 3 at shares 1 : 2 : 3 (5 prompt rows split 1 / 2 / 2), and
/// only the first runs the sequence-parallel layers.
#[test]
fn sequence_parallel_prefill_matches_replicated() {
    let dir = TempDir::new("rlx-kimi-tp-sp");
    let spec = SynthSpec {
        kda_heads: 6,
        mla_heads: 6,
        ..SynthSpec::default()
    };
    write_synthetic_checkpoint(&dir, &spec).unwrap();
    let path: PathBuf = dir.to_path_buf();
    let (h_ref, toks_ref) = run(&path, TpGroup::single());
    for (world, shares) in [(2u32, None), (3, Some(vec![1.0, 2.0, 3.0]))] {
        for sp in [true, false] {
            let (p, shares) = (path.clone(), shares.clone());
            let outs = run_local_ranks(world, move |tp| {
                if let Some(s) = &shares {
                    tp.set_shares(s).unwrap();
                }
                rlx_kimi_k3::tp::set_seq_parallel(sp);
                let before = rlx_kimi_k3::tp::seq_parallel_layers();
                let out = run(&p, tp);
                (out, rlx_kimi_k3::tp::seq_parallel_layers() - before)
            });
            for (r, ((h, toks), n_sp)) in outs.iter().enumerate() {
                let worst = h
                    .iter()
                    .zip(&h_ref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "world {world} sp={sp} rank {r}: {n_sp} sequence-parallel MoE layers, \
                     prefill worst |Δ| = {worst:.3e}"
                );
                assert!(
                    worst < 1e-4,
                    "world {world} sp={sp} rank {r}: prefill {worst:.3e}"
                );
                assert_eq!(toks, &toks_ref, "world {world} sp={sp} rank {r}: tokens");
                assert_eq!(*n_sp > 0, sp, "world {world} sp={sp} rank {r}: path taken");
            }
        }
    }
}

/// A cap on the expert bank one graph holds (`runner::set_expert_bank_bytes`;
/// what keeps a long prompt's fired experts under a GPU arena's 16 GiB): at
/// one expert per graph, the chunked partial latents add up to the whole —
/// one rank (the paged path falls back to the chunked one), and 2 ranks with
/// sequence parallelism on and off. Prefill and tokens as uncapped.
#[test]
fn chunked_expert_banks_match_one_bank() {
    use rlx_kimi_k3::runner::set_expert_bank_bytes;
    let dir = TempDir::new("rlx-kimi-tp-chunks");
    write_synthetic_checkpoint(&dir, &SynthSpec::default()).unwrap();
    let path: PathBuf = dir.to_path_buf();
    let (h_ref, toks_ref) = run(&path, TpGroup::single());
    let check = |tag: &str, h: &[f32], toks: &[u32]| {
        let worst = h
            .iter()
            .zip(&h_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("{tag}: prefill worst |Δ| = {worst:.3e}");
        assert!(worst < 1e-4, "{tag}: prefill differs by {worst:.3e}");
        assert_eq!(toks, toks_ref.as_slice(), "{tag}: tokens");
    };
    set_expert_bank_bytes(1);
    let (h, toks) = run(&path, TpGroup::single());
    set_expert_bank_bytes(8 << 30);
    check("1 rank", &h, &toks);
    for sp in [true, false] {
        let p = path.clone();
        let outs = run_local_ranks(2, move |tp| {
            set_expert_bank_bytes(1);
            rlx_kimi_k3::tp::set_seq_parallel(sp);
            run(&p, tp)
        });
        for (r, (h, toks)) in outs.iter().enumerate() {
            check(&format!("2 ranks sp={sp} rank {r}"), h, toks);
        }
    }
}
