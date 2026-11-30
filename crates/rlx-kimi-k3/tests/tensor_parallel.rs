// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Tensor parallelism: the text decoder sharded over 2 and 4 in-process ranks
//! gives the unsharded logits on every rank — prefill over the whole hybrid
//! stack (KDA + MLA + dense + LatentMoE + AttnRes + head), and a KDA and an MLA
//! decode step whose per-head state stays on its rank.

use rlx_core::flow_util::{built_from_hir, compile_built};
use rlx_ir::hir::{HirModule, HirMut};
use rlx_ir::{DType, Shape};
use rlx_kimi_k3::flow::{
    AttnDecodeIn, AttnWeights, FfnWeights, FlowConfig, FlowWeights, LayerWeights,
    build_kimi_text_flow, build_layer_decode_step,
};
use rlx_kimi_k3::kda::{KdaDims, KdaWeights};
use rlx_kimi_k3::mla::{MlaDims, MlaWeights, mla_vdim};
use rlx_kimi_k3::moe::{DenseMlpWeights, MoeDims, MoeWeights};
use rlx_kimi_k3::tp::{self, TpGroup, TpScope, run_local_ranks};
use rlx_runtime::Device;
use std::collections::HashMap;
use std::sync::Arc;

const B: usize = 1;
const HIDDEN: usize = 16;
const VOCAB: usize = 20;

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.3
        })
        .collect()
}

fn cfg(seq: usize) -> FlowConfig {
    let kda = KdaDims {
        hidden: HIDDEN,
        num_heads: 4,
        head_dim: 4,
        conv_kernel: 4,
        gate_lower_bound: Some(-5.0),
        eps: 1e-5,
        batch: B,
        seq,
    };
    let mla = MlaDims {
        hidden: HIDDEN,
        num_heads: 4,
        q_lora_rank: 8,
        kv_lora_rank: 6,
        qk_nope_head_dim: 4,
        qk_rope_head_dim: 2,
        v_head_dim: 4,
        eps: 1e-5,
        batch: B,
        seq,
    };
    let moe = MoeDims {
        hidden: HIDDEN,
        latent: 12,
        moe_inter: 8,
        num_experts: 4,
        top_k: 2,
        num_shared: 1,
        routed_scaling: 1.0,
        eps: 1e-5,
        situ_beta: 4.0,
        situ_linear_beta: Some(25.0),
        batch: B,
        seq,
    };
    FlowConfig {
        hidden: HIDDEN,
        vocab: VOCAB,
        attn_res_block_size: 2,
        eps: 1e-5,
        kda,
        mla,
        moe,
        dense_inter: 24,
        situ_beta: 4.0,
        situ_linear_beta: Some(25.0),
        batch: B,
        seq,
    }
}

fn kda_w(d: KdaDims, sd: u64) -> KdaWeights {
    let (hidden, h, hd, proj, k) = (d.hidden, d.num_heads, d.head_dim, d.proj(), d.conv_kernel);
    KdaWeights {
        q_proj: fill(hidden * proj, sd + 1),
        k_proj: fill(hidden * proj, sd + 2),
        v_proj: fill(hidden * proj, sd + 3),
        q_conv: fill(proj * k, sd + 4),
        k_conv: fill(proj * k, sd + 5),
        v_conv: fill(proj * k, sd + 6),
        f_a: fill(hidden * hd, sd + 7),
        f_b: fill(hd * proj, sd + 8),
        dt_bias: fill(proj, sd + 9),
        a_log: fill(h, sd + 10),
        b_proj: fill(hidden * h, sd + 11),
        g_proj: fill(hidden * proj, sd + 12),
        o_norm: fill(hd, sd + 14).iter().map(|v| 1.0 + v).collect(),
        o_proj: fill(proj * hidden, sd + 13),
    }
}

fn mla_w(d: MlaDims, sd: u64) -> MlaWeights {
    let (hidden, h, ql, kvl, nope, rope, vd, qk) = (
        d.hidden,
        d.num_heads,
        d.q_lora_rank,
        d.kv_lora_rank,
        d.qk_nope_head_dim,
        d.qk_rope_head_dim,
        d.v_head_dim,
        d.qk(),
    );
    MlaWeights {
        q_a_proj: fill(hidden * ql, sd + 1),
        q_a_layernorm: vec![1.0; ql],
        q_b_proj: fill(ql * h * qk, sd + 2),
        kv_a_proj_with_mqa: fill(hidden * (kvl + rope), sd + 3),
        kv_a_layernorm: vec![1.0; kvl],
        kv_b_proj: fill(kvl * h * (nope + vd), sd + 4),
        g_proj: fill(hidden * h * vd, sd + 5),
        o_proj: fill(h * vd * hidden, sd + 6),
        indexer: None,
    }
}

fn moe_w(d: MoeDims, sd: u64) -> MoeWeights {
    let (hidden, l, mi, e, si) = (
        d.hidden,
        d.latent,
        d.moe_inter,
        d.num_experts,
        d.num_shared * d.moe_inter,
    );
    MoeWeights {
        router: fill(hidden * e, sd + 1),
        e_score_bias: fill(e, sd + 2),
        down_latent: fill(hidden * l, sd + 3),
        up_latent: fill(l * hidden, sd + 4),
        routed_norm: vec![1.0; l],
        experts_gate_up: fill(e * l * 2 * mi, sd + 5),
        experts_down: fill(e * mi * l, sd + 6),
        shared_gate: fill(hidden * si, sd + 7),
        shared_up: fill(hidden * si, sd + 8),
        shared_down: fill(si * hidden, sd + 9),
    }
}

fn layer(attn: AttnWeights, ffn: FfnWeights, sd: u64) -> LayerWeights {
    LayerWeights {
        input_ln: vec![1.0; HIDDEN],
        post_ln: vec![1.0; HIDDEN],
        sa_res_norm: vec![1.0; HIDDEN],
        sa_res_proj: fill(HIDDEN, sd + 1),
        mlp_res_norm: vec![1.0; HIDDEN],
        mlp_res_proj: fill(HIDDEN, sd + 2),
        attn,
        ffn,
    }
}

/// L0 KDA + dense, L1 KDA + MoE, L2 MLA + MoE, L3 KDA + MoE.
fn weights(c: &FlowConfig) -> FlowWeights {
    let dense = DenseMlpWeights {
        gate: fill(HIDDEN * c.dense_inter, 900),
        up: fill(HIDDEN * c.dense_inter, 901),
        down: fill(c.dense_inter * HIDDEN, 902),
    };
    FlowWeights {
        layers: vec![
            layer(
                AttnWeights::Kda(Box::new(kda_w(c.kda, 100))),
                FfnWeights::Dense(Box::new(dense)),
                10,
            ),
            layer(
                AttnWeights::Kda(Box::new(kda_w(c.kda, 200))),
                FfnWeights::Moe(Box::new(moe_w(c.moe, 200))),
                20,
            ),
            layer(
                AttnWeights::Mla(Box::new(mla_w(c.mla, 300))),
                FfnWeights::Moe(Box::new(moe_w(c.moe, 300))),
                30,
            ),
            layer(
                AttnWeights::Kda(Box::new(kda_w(c.kda, 400))),
                FfnWeights::Moe(Box::new(moe_w(c.moe, 400))),
                40,
            ),
        ],
        final_norm: vec![1.0; HIDDEN],
        out_res_norm: vec![1.0; HIDDEN],
        out_res_proj: fill(HIDDEN, 800),
        lm_head: fill(HIDDEN * VOCAB, 801),
    }
}

/// Prefill logits of `w` (global weights) on this rank's shard.
fn prefill_logits(w: &FlowWeights, c: &FlowConfig, tp: TpGroup) -> Vec<f32> {
    let local_w = tp::shard_flow(w, c, &tp).expect("shard");
    let local_c = tp::local_config(c, &tp).expect("local config");
    let _scope = TpScope::new(tp);
    let mut hir = HirModule::new("kimi_tp");
    let mut g = HirMut::new(&mut hir);
    let h_in = g.input("h", Shape::new(&[B, c.seq, HIDDEN], DType::F32));
    let mut params = HashMap::new();
    let logits =
        build_kimi_text_flow(&mut g, &mut params, h_in, &local_w, &local_c).expect("build");
    g.set_outputs(vec![logits]);
    let mut m = compile_built(built_from_hir(hir, params).unwrap(), Device::Cpu).unwrap();
    let x = fill(B * c.seq * HIDDEN, 7);
    m.run(&[("h", x.as_slice())]).into_iter().next().unwrap()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn prefill_matches_unsharded_on_2_and_4_ranks() {
    let c = cfg(5);
    let w = Arc::new(weights(&c));
    let reference = prefill_logits(&w, &c, TpGroup::single());
    assert!(reference.iter().all(|v| v.is_finite()));
    for world in [2u32, 4] {
        let (w, c2) = (w.clone(), c.clone());
        let outs = run_local_ranks(world, move |tp| prefill_logits(&w, &c2, tp));
        for (r, o) in outs.iter().enumerate() {
            let d = worst(o, &reference);
            eprintln!("world {world} rank {r}: worst |Δ| = {d:.3e}");
            assert!(d < 1e-4, "world {world} rank {r} differs by {d:.3e}");
        }
    }
}

/// One decode step of `layer` for a single token over a cached prefix of
/// `past` tokens (state values synthetic, sharded like the weights).
fn decode_step(lw: &LayerWeights, c: &FlowConfig, past: usize, tp: TpGroup) -> Vec<f32> {
    let lc = tp::local_config(c, &tp).unwrap();
    let local = tp::shard_layer(lw, c, &tp).unwrap();
    let _scope = TpScope::new(tp);
    let mut hir = HirModule::new("kimi_tp_decode");
    let mut g = HirMut::new(&mut hir);
    let f = DType::F32;
    let h = g.input("h", Shape::new(&[B, 1, HIDDEN], f));
    let mut feeds: Vec<(String, Vec<f32>)> = vec![("h".into(), fill(B * HIDDEN, 3))];
    // A global state tensor `[outer, heads·unit]` (or `[heads, …]`) sliced to
    // this rank's heads, so every world size sees the same state.
    let mut input = |g: &mut HirMut, name: &str, shape: &[usize], global: Vec<f32>| {
        feeds.push((name.to_string(), global));
        g.input(name, Shape::new(shape, f))
    };
    let attn_in = match &local.attn {
        AttnWeights::Kda(_) => {
            let (heads, hd, k) = (c.kda.num_heads, c.kda.head_dim, c.kda.conv_kernel);
            let ch = tp.shard_units(heads, hd).unwrap();
            let proj = c.kda.proj();
            let conv = |sd| {
                let gl = fill(B * (k - 1) * proj, sd);
                rlx_collectives::tp::shard_cols(&gl, B * (k - 1), proj, ch.clone())
            };
            let lp = lc.kda.proj();
            let scan_g = fill(B * heads * hd * hd, 55);
            let hs = tp.shard(heads).unwrap();
            let scan = rlx_collectives::tp::shard_rows(&scan_g, B * heads, hd * hd, hs);
            AttnDecodeIn::Kda {
                csq: input(&mut g, "csq", &[B, k - 1, lp], conv(51)),
                csk: input(&mut g, "csk", &[B, k - 1, lp], conv(52)),
                csv: input(&mut g, "csv", &[B, k - 1, lp], conv(53)),
                scan: input(&mut g, "scan", &[B, lc.kda.num_heads, hd, hd], scan),
            }
        }
        AttnWeights::Mla(_) => {
            let (heads, qk, vd) = (c.mla.num_heads, c.mla.qk(), c.mla.v_head_dim);
            let vw = if mla_vdim() { vd } else { qk };
            let kc = tp.shard_units(heads, qk).unwrap();
            let vc = tp.shard_units(heads, vw).unwrap();
            let kg = fill(B * past * heads * qk, 61);
            let vg = fill(B * past * heads * vw, 62);
            let lh = lc.mla.num_heads;
            AttnDecodeIn::Mla {
                ck: input(
                    &mut g,
                    "ck",
                    &[B, past, lh * qk],
                    rlx_collectives::tp::shard_cols(&kg, B * past, heads * qk, kc),
                ),
                cv: Some(input(
                    &mut g,
                    "cv",
                    &[B, past, lh * vw],
                    rlx_collectives::tp::shard_cols(&vg, B * past, heads * vw, vc),
                )),
                ik: None,
                s_past: past,
            }
        }
    };
    let mut params = HashMap::new();
    // `stream` = incoming + attention output (after the cross-rank sum).
    let (_mn, stream, _snaps, _state) =
        build_layer_decode_step(&mut g, &mut params, 1, h, Vec::new(), attn_in, &local, &lc)
            .unwrap();
    g.set_outputs(vec![stream]);
    let mut m = compile_built(built_from_hir(hir, params).unwrap(), Device::Cpu).unwrap();
    let refs: Vec<(&str, &[f32])> = feeds
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    m.run(&refs).into_iter().next().unwrap()
}

#[test]
fn decode_step_matches_unsharded() {
    let mut c = cfg(1);
    c.attn_res_block_size = 4; // layer 1: not a block boundary
    c.kda.seq = 1;
    c.mla.seq = 1;
    let kda_layer = Arc::new(layer(
        AttnWeights::Kda(Box::new(kda_w(c.kda, 500))),
        FfnWeights::Moe(Box::new(moe_w(c.moe, 500))),
        50,
    ));
    let mla_layer = Arc::new(layer(
        AttnWeights::Mla(Box::new(mla_w(c.mla, 600))),
        FfnWeights::Moe(Box::new(moe_w(c.moe, 600))),
        60,
    ));
    for (name, lw) in [("kda", kda_layer), ("mla", mla_layer)] {
        let reference = decode_step(&lw, &c, 3, TpGroup::single());
        let c2 = c.clone();
        let outs = run_local_ranks(2, move |tp| decode_step(&lw, &c2, 3, tp));
        for (r, o) in outs.iter().enumerate() {
            let d = worst(o, &reference);
            eprintln!("{name} decode rank {r}: worst |Δ| = {d:.3e}");
            assert!(d < 1e-4, "{name} decode rank {r} differs by {d:.3e}");
        }
    }
}
