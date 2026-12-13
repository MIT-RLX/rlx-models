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

//! Gemma 4 MoE layers (`enable_moe_block`, e.g. Gemma 4 26B-A4B and
//! MedGemma 2 26B-A4B) through `GemmaFlow`, on a tiny synthetic model (CPU).
//!
//! The FFN itself is checked against transformers' formula in `rlx-flow`
//! (`tests/gemma4_moe_ffn.rs`). This is the wiring: the MoE stage used to be a
//! stub that ran the dense `mlp` alone, which builds, runs and produces
//! finite logits. So the checks are that every tensor is read (including each
//! sliding layer's `v_proj`: only full-attention layers alias V to K), that the
//! routed branch moves the logits, that the cached decode graph agrees with
//! full recompute, and that the packed builders refuse rather than skip it.

use rlx_core::weight_loader::WeightLoader;
use rlx_core::weight_map::WeightMap;
use rlx_gemma::GemmaGenerator;
use rlx_gemma::config::{
    GemmaArch, GemmaConfig, GemmaLayerType, GemmaRopeKind, GemmaRopeMap, GemmaRopeParameters,
};
use rlx_qwen3::sampling::SampleOpts;
use rlx_runtime::{Device, Session};
use std::collections::HashMap;

const LAYERS: usize = 3;
const E: usize = 4;
const K: usize = 2;
const I: usize = 12;

fn cfg() -> GemmaConfig {
    GemmaConfig {
        arch: GemmaArch::Gemma4,
        vocab_size: 32,
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: LAYERS,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        tie_word_embeddings: true,
        attention_bias: false,
        head_dim: Some(8),
        attn_logit_softcapping: None,
        final_logit_softcapping: Some(30.0),
        sliding_window: Some(4),
        query_pre_attn_scalar: None,
        effective_num_layers: None,
        num_experts: E,
        num_experts_used: K,
        expert_ffn_size: I,
        expert_weights_scale: 1.0,
        layer_types: (0..LAYERS)
            .map(|i| {
                if i + 1 == LAYERS {
                    GemmaLayerType::FullAttention
                } else {
                    GemmaLayerType::SlidingAttention
                }
            })
            .collect(),
        rope_parameters: GemmaRopeMap {
            sliding_attention: Some(GemmaRopeParameters {
                rope_theta: Some(10_000.0),
                rope_type: Some(GemmaRopeKind::Default),
                partial_rotary_factor: None,
            }),
            full_attention: Some(GemmaRopeParameters {
                rope_theta: Some(1_000_000.0),
                rope_type: Some(GemmaRopeKind::Proportional),
                partial_rotary_factor: Some(0.25),
            }),
        },
        global_head_dim: Some(16),
        num_global_key_value_heads: Some(1),
        attention_k_eq_v: true,
        use_bidirectional_attention: None,
        hidden_size_per_layer_input: 0,
        vocab_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        use_double_wide_mlp: false,
        enable_moe_block: true,
        eog_token_ids: Vec::new(),
        activation_sparsity_pattern: Vec::new(),
        altup_num_inputs: 0,
        altup_active_idx: 0,
        altup_coef_clip: None,
        altup_correct_scale: false,
        laurel_rank: 0,
        rope_local_base_freq: 10_000.0,
    }
}

fn ramp(n: usize, scale: f32, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt.wrapping_mul(40_503)))
                >> 8;
            (x as f32 / (1u32 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

/// HF-named weights; norm gains published as `w − 1` (Gemma 4's convention
/// once loaded), so small values mean gains near 1.
fn weights(c: &GemmaConfig) -> Tensors {
    let (h, f, nh) = (c.hidden_size, c.intermediate_size, c.num_attention_heads);
    let mut t: Tensors = HashMap::new();
    let mut put = |k: String, shape: Vec<usize>, scale: f32, salt: u32| {
        let n = shape.iter().product();
        t.insert(k, (ramp(n, scale, salt), shape));
    };
    put(
        "model.embed_tokens.weight".into(),
        vec![c.vocab_size, h],
        1.0,
        1,
    );
    put("model.norm.weight".into(), vec![h], 0.2, 2);
    for l in 0..LAYERS {
        let lp = format!("model.layers.{l}");
        let s = 100 * (l as u32 + 1);
        let (dh, kv) = (c.layer_head_dim(l), c.layer_num_kv_heads(l));
        for (i, n) in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_1",
            "post_feedforward_layernorm_2",
        ]
        .iter()
        .enumerate()
        {
            put(format!("{lp}.{n}.weight"), vec![h], 0.2, s + i as u32);
        }
        put(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![dh],
            0.2,
            s + 10,
        );
        put(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![dh],
            0.2,
            s + 11,
        );
        put(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![nh * dh, h],
            0.3,
            s + 12,
        );
        put(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![kv * dh, h],
            0.3,
            s + 13,
        );
        // Full-attention layers alias V to K and ship no `v_proj`, as the
        // real 26B-A4B does (layers 5, 11, …).
        if !c.layer_k_eq_v(l) {
            put(
                format!("{lp}.self_attn.v_proj.weight"),
                vec![kv * dh, h],
                0.3,
                s + 14,
            );
        }
        put(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![h, nh * dh],
            0.3,
            s + 15,
        );
        put(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![f, h],
            0.3,
            s + 16,
        );
        put(format!("{lp}.mlp.up_proj.weight"), vec![f, h], 0.3, s + 17);
        put(
            format!("{lp}.mlp.down_proj.weight"),
            vec![h, f],
            0.3,
            s + 18,
        );
        put(format!("{lp}.router.proj.weight"), vec![E, h], 2.0, s + 19);
        put(format!("{lp}.router.scale"), vec![h], 0.5, s + 20);
        put(
            format!("{lp}.router.per_expert_scale"),
            vec![E],
            0.5,
            s + 21,
        );
        put(
            format!("{lp}.experts.gate_up_proj"),
            vec![E, 2 * I, h],
            0.6,
            s + 22,
        );
        put(
            format!("{lp}.experts.down_proj"),
            vec![E, h, I],
            0.6,
            s + 23,
        );
    }
    for l in 0..LAYERS {
        // Gains of 1 ± 0.25 for the router scales, not ± 0.25 around 0.
        for k in ["router.scale", "router.per_expert_scale"] {
            let v = &mut t.get_mut(&format!("model.layers.{l}.{k}")).unwrap().0;
            v.iter_mut().for_each(|x| *x += 1.0);
        }
    }
    t
}

const PROMPT: [u32; 5] = [3, 17, 8, 29, 11];

fn last_logits(c: &GemmaConfig, t: Tensors) -> Vec<f32> {
    let mut wm = WeightMap::from_tensors(t);
    let (g, params) =
        rlx_gemma::build_gemma_graph_sized_last_logits(c, &mut wm, 1, PROMPT.len(), false)
            .expect("prefill graph");
    let mut compiled = Session::new(Device::Cpu).compile(g);
    for (k, v) in &params {
        compiled.set_param(k, v);
    }
    let ids: Vec<f32> = PROMPT.iter().map(|&i| i as f32).collect();
    compiled.run(&[("input_ids", &ids)]).swap_remove(0)
}

#[test]
fn every_expert_tensor_is_read_by_prefill_and_decode() {
    let c = cfg();
    assert!(c.is_moe());
    let mut wm = WeightMap::from_tensors(weights(&c));
    rlx_gemma::build_gemma_graph_sized_last_logits(&c, &mut wm, 1, PROMPT.len(), false)
        .expect("prefill graph");
    let left: Vec<String> = wm.remaining_keys();
    assert!(left.is_empty(), "prefill never read: {left:?}");

    let mut wm = WeightMap::from_tensors(weights(&c));
    rlx_gemma::build_gemma_decode_graph_sized(&c, &mut wm, 1, 4).expect("decode graph");
    let left: Vec<String> = wm.remaining_keys();
    assert!(left.is_empty(), "decode never read: {left:?}");
}

/// Silencing the experts (`per_expert_scale = 0`) must change the logits —
/// the old stub ignored them, and passed every check above but this one.
#[test]
fn the_routed_branch_reaches_the_logits() {
    let c = cfg();
    let full = last_logits(&c, weights(&c));
    let mut silent = weights(&c);
    for l in 0..LAYERS {
        let v = &mut silent
            .get_mut(&format!("model.layers.{l}.router.per_expert_scale"))
            .unwrap()
            .0;
        v.iter_mut().for_each(|x| *x = 0.0);
    }
    let without = last_logits(&c, silent);
    assert!(full.iter().all(|v| v.is_finite()));
    let diff: f32 = full.iter().zip(&without).map(|(a, b)| (a - b).abs()).sum();
    assert!(
        diff > 1e-2,
        "experts made no difference to the logits ({diff})"
    );
}

/// Greedy tokens from the KV-cached decode graph equal those from full
/// recompute through the prefill graph: the MoE layer is the same in both.
#[test]
fn cached_decode_matches_full_recompute() {
    let c = cfg();
    let run = |cached: bool| {
        let mut wm = WeightMap::from_tensors(weights(&c));
        let mut g = GemmaGenerator::from_loader(c.clone(), &mut wm, Device::Cpu).unwrap();
        g.prefill(&PROMPT);
        if cached {
            g.generate_cached(6, SampleOpts::greedy()).unwrap()
        } else {
            g.generate(6, SampleOpts::greedy()).unwrap()
        }
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn the_packed_builders_refuse_moe() {
    let c = cfg();
    let mut wm = WeightMap::from_tensors(weights(&c));
    let mut packed = Default::default();
    let err = rlx_gemma::builder::build_gemma_graph_sized_packed_ext(
        &c,
        &mut wm,
        1,
        4,
        true,
        false,
        false,
        &mut packed,
        None,
        None,
    )
    .expect_err("packed prefill must refuse an MoE config");
    assert!(format!("{err:#}").contains("MoE"), "{err:#}");
}
