// RLX models — Qwen3.
// Copyright (C) 2026 Eugene Hauptmann.
// SPDX-License-Identifier: GPL-3.0-only

//! A small packed Qwen3 checkpoint.

use rlx_gguf::{GgmlType, GgufWriter, MetaValue};

const HIDDEN: usize = 256;
pub const VOCAB: usize = 512;
const LAYERS: usize = 2;

/// Two layers of pseudo-random weights in `ty`, the LM head tied or not.
pub fn write_gguf(path: &std::path::Path, ty: GgmlType, tied: bool) {
    let mut w = GgufWriter::new();
    w.set_arch("qwen3");
    for (key, v) in [
        ("block_count", LAYERS),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", 512),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("context_length", 256),
        ("vocab_size", VOCAB),
    ] {
        w.set_meta(format!("qwen3.{key}"), MetaValue::U32(v as u32));
    }
    w.set_meta(
        "qwen3.attention.layer_norm_rms_epsilon",
        MetaValue::F32(1e-6),
    );
    w.set_meta("qwen3.rope.freq_base", MetaValue::F32(1e6));
    let mut state = 1u32;
    let mut put = |name: String, shape: &[usize], packed: bool| {
        let data: Vec<f32> = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let r = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                if packed { 0.2 * r } else { 1.0 + 0.1 * r }
            })
            .collect();
        let ty = if packed { ty } else { GgmlType::F32 };
        let bytes = rlx_gguf::quantize(&data, ty).unwrap();
        w.add_tensor_bytes(name, shape.to_vec(), ty, bytes).unwrap();
    };
    put("token_embd.weight".into(), &[HIDDEN, VOCAB], true);
    if !tied {
        put("output.weight".into(), &[HIDDEN, VOCAB], true);
    }
    put("output_norm.weight".into(), &[HIDDEN], false);
    for i in 0..LAYERS {
        for (name, shape) in [
            ("attn_norm", vec![HIDDEN]),
            ("ffn_norm", vec![HIDDEN]),
            ("attn_q_norm", vec![64]),
            ("attn_k_norm", vec![64]),
            ("attn_q", vec![HIDDEN, 256]),
            ("attn_k", vec![HIDDEN, 128]),
            ("attn_v", vec![HIDDEN, 128]),
            ("attn_output", vec![256, HIDDEN]),
            ("ffn_gate", vec![HIDDEN, 512]),
            ("ffn_up", vec![HIDDEN, 512]),
            ("ffn_down", vec![512, HIDDEN]),
        ] {
            put(format!("blk.{i}.{name}.weight"), &shape, shape.len() == 2);
        }
    }
    w.write_to_path(path).unwrap();
}
