// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! The latent-cache MLA decode step (`kv_b_proj` absorbed, one `kvl + rope`
//! row cached per token) equals the per-head K/V decode step token by token —
//! dense, and with a DSA indexer whose top-k is smaller than the context, so the
//! sparse selection runs on most steps.

use rlx_core::flow_util::{built_from_hir, compile_built};
use rlx_ir::hir::{HirModule, HirMut};
use rlx_ir::{DType, Shape};
use rlx_kimi_k3::mla::{
    IndexerWeights, MlaDims, MlaWeights, build_mla_decode_step, build_mla_decode_step_latent,
    latent_width, v_cache_width,
};
use rlx_runtime::Device;
use std::collections::HashMap;

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.6
        })
        .collect()
}

fn dims() -> MlaDims {
    MlaDims {
        hidden: 24,
        num_heads: 3,
        q_lora_rank: 8,
        kv_lora_rank: 10,
        qk_nope_head_dim: 4,
        qk_rope_head_dim: 2,
        v_head_dim: 5,
        eps: 1e-5,
        batch: 1,
        seq: 1,
    }
}

fn weights(d: MlaDims, dsa: bool) -> MlaWeights {
    let (h, qk, kvl, rope, nope, vd) = (
        d.num_heads,
        d.qk(),
        d.kv_lora_rank,
        d.qk_rope_head_dim,
        d.qk_nope_head_dim,
        d.v_head_dim,
    );
    MlaWeights {
        q_a_proj: fill(d.hidden * d.q_lora_rank, 1),
        q_a_layernorm: fill(d.q_lora_rank, 2).iter().map(|v| 1.0 + v).collect(),
        q_b_proj: fill(d.q_lora_rank * h * qk, 3),
        kv_a_proj_with_mqa: fill(d.hidden * (kvl + rope), 4),
        kv_a_layernorm: fill(kvl, 5).iter().map(|v| 1.0 + v).collect(),
        kv_b_proj: fill(kvl * h * (nope + vd), 6),
        g_proj: fill(d.hidden * h * vd, 7),
        o_proj: fill(h * vd * d.hidden, 8),
        indexer: dsa.then(|| {
            Box::new(IndexerWeights {
                wq_b: fill(d.q_lora_rank * 2 * 4, 9),
                wk: fill(d.hidden * 4, 10),
                k_norm: vec![1.0; 4],
                k_norm_bias: vec![0.0; 4],
                weights_proj: fill(d.hidden * 2, 11),
                n_heads: 2,
                head_dim: 4,
                topk: 2,
                eps: 1e-5,
            })
        }),
    }
}

/// Decode `steps` tokens with either cache; returns each step's output.
fn run(w: &MlaWeights, latent: bool, steps: usize) -> Vec<Vec<f32>> {
    let d = dims();
    let (hq, hv, dl) = (
        d.num_heads * d.qk(),
        v_cache_width(d, w.indexer.is_some()),
        latent_width(d),
    );
    let (mut ck, mut cv, mut ik) = (Vec::<f32>::new(), Vec::<f32>::new(), Vec::<f32>::new());
    let mut outs = Vec::new();
    for t in 0..steps {
        let mut hir = HirModule::new("mla_step");
        let mut g = HirMut::new(&mut hir);
        let f = DType::F32;
        let h = g.input("h", Shape::new(&[1, 1, d.hidden], f));
        let ik_in = w
            .indexer
            .as_ref()
            .map(|iw| g.input("ik", Shape::new(&[1, t, iw.head_dim], f)));
        let mut params = HashMap::new();
        let mut feeds: Vec<(&str, Vec<f32>)> = vec![("h", fill(d.hidden, 100 + t as u64))];
        let mut outputs;
        if latent {
            let c = g.input("ck", Shape::new(&[1, t, dl], f));
            let (out, nc, nik) =
                build_mla_decode_step_latent(&mut g, &mut params, "mla", h, c, ik_in, t, w, d)
                    .unwrap();
            outputs = vec![out, nc];
            outputs.extend(nik);
            feeds.push(("ck", ck.clone()));
        } else {
            let k = g.input("ck", Shape::new(&[1, t, hq], f));
            let v = g.input("cv", Shape::new(&[1, t, hv], f));
            let (out, nk, nv, nik) =
                build_mla_decode_step(&mut g, &mut params, "mla", h, k, v, ik_in, t, w, d).unwrap();
            outputs = vec![out, nk, nv];
            outputs.extend(nik);
            feeds.push(("ck", ck.clone()));
            feeds.push(("cv", cv.clone()));
        }
        if w.indexer.is_some() {
            feeds.push(("ik", ik.clone()));
        }
        g.set_outputs(outputs);
        let mut m = compile_built(built_from_hir(hir, params).unwrap(), Device::Cpu).unwrap();
        let refs: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (*n, v.as_slice())).collect();
        let mut r = m.run(&refs);
        outs.push(r.remove(0));
        ck = r.remove(0);
        if !latent {
            cv = r.remove(0);
        }
        if w.indexer.is_some() {
            ik = r.remove(0);
        }
    }
    outs
}

fn compare(dsa: bool) {
    let w = weights(dims(), dsa);
    let full = run(&w, false, 6);
    let lat = run(&w, true, 6);
    for (t, (a, b)) in full.iter().zip(&lat).enumerate() {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let m = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        eprintln!("dsa={dsa} step {t}: max |Δ| = {d:.3e} (max |out| {m:.3})");
        assert!(d < 1e-5 * m.max(1.0), "step {t} differs by {d:.3e}");
    }
}

#[test]
fn latent_cache_matches_per_head_cache() {
    compare(false);
}

#[test]
fn latent_cache_matches_per_head_cache_with_dsa() {
    compare(true);
}

/// Decode with the latent cache inside a TP group, optionally context-parallel
/// (each rank keeps every `world`-th token). `plan` = tokens per step.
fn run_group_dims(
    w: &MlaWeights,
    tp: rlx_kimi_k3::tp::TpGroup,
    dcp: bool,
    plan: &[usize],
    gd: MlaDims,
) -> (Vec<Vec<f32>>, usize) {
    use rlx_kimi_k3::tp::{self, TpScope};
    let lw = tp::shard_mla(w, gd, &tp).unwrap();
    let ld = tp::local_mla(gd, &tp).unwrap();
    let _scope = if dcp {
        TpScope::with_dcp(tp)
    } else {
        TpScope::new(tp)
    };
    let dl = latent_width(gd);
    let ikw = w.indexer.as_ref().map(|iw| iw.head_dim);
    let mut ik_cache = Vec::<f32>::new();
    let mut cache = Vec::<f32>::new();
    let mut outs = Vec::new();
    let mut past = 0;
    for (step, &s) in plan.iter().enumerate() {
        let d = MlaDims { seq: s, ..ld };
        let mut hir = HirModule::new("mla_step");
        let mut g = HirMut::new(&mut hir);
        let f = DType::F32;
        let h = g.input("h", Shape::new(&[1, s, d.hidden], f));
        let rows = cache.len() / dl;
        let c = g.input("ck", Shape::new(&[1, rows, dl], f));
        let ik = ikw.map(|hd| g.input("ik", Shape::new(&[1, ik_cache.len() / hd, hd], f)));
        let mut params = HashMap::new();
        let (out, nc, nik) =
            build_mla_decode_step_latent(&mut g, &mut params, "mla", h, c, ik, past, &lw, d)
                .unwrap();
        // the row-parallel o_proj leaves a partial; `flow` sums it like this
        let out = rlx_kimi_k3::tp::HirTpExt::tp_all_reduce(&mut g, out, &tp);
        let mut outputs = vec![out, nc];
        outputs.extend(nik);
        g.set_outputs(outputs);
        let mut m = compile_built(built_from_hir(hir, params).unwrap(), Device::Cpu).unwrap();
        let x = fill(s * d.hidden, 200 + step as u64);
        let mut feeds: Vec<(&str, &[f32])> = vec![("h", x.as_slice()), ("ck", cache.as_slice())];
        if ikw.is_some() {
            feeds.push(("ik", ik_cache.as_slice()));
        }
        let mut r = m.run(&feeds);
        outs.push(r.remove(0));
        cache = r.remove(0);
        if ikw.is_some() {
            ik_cache = r.remove(0);
        }
        past += s;
    }
    (outs, cache.len() / dl)
}

#[test]
fn context_parallel_matches_one_rank() {
    context_parallel(false, &[3, 1, 1, 1, 1]);
}

/// With a DSA indexer (top-2): the selection runs over keys spread across the
/// ranks; the first step has one token, so rank 1 owns no key yet.
#[test]
fn context_parallel_dsa_matches_one_rank() {
    context_parallel(true, &[1, 1, 3, 1, 1]);
}

fn context_parallel(dsa: bool, plan: &[usize]) {
    use rlx_kimi_k3::tp::{TpGroup, run_local_ranks};
    // heads must split over the group: 4 heads, 2 ranks
    let d = MlaDims {
        num_heads: 4,
        ..dims()
    };
    let w = std::sync::Arc::new(weights(d, dsa));
    let plan = plan.to_vec();
    let total: usize = plan.iter().sum();
    let (reference, _) = run_group_dims(&w, TpGroup::single(), false, &plan, d);
    for dcp in [false, true] {
        let (w2, plan2) = (w.clone(), plan.clone());
        let outs = run_local_ranks(2, move |tp| run_group_dims(&w2, tp, dcp, &plan2, d));
        for (r, (o, kept)) in outs.iter().enumerate() {
            // a context-parallel rank: its tokens plus the masked row 0
            let want_kept = if dcp {
                1 + (r..total).step_by(2).count()
            } else {
                total
            };
            assert_eq!(*kept, want_kept, "dcp={dcp} rank {r} cache rows");
            for (t, (a, b)) in o.iter().zip(&reference).enumerate() {
                let e = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                eprintln!("dcp={dcp} rank {r} step {t}: max |Δ| = {e:.3e}");
                assert!(e < 1e-5, "dcp={dcp} rank {r} step {t} differs by {e:.3e}");
            }
        }
    }
}
