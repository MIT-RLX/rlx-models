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

//! `inclusionAI/Ling-3.2-flash` (572 B, FP8, vision-language) against this
//! crate's config reader, no weights.
//!
//! Its `config.json` is a `bailing_moe_v3_vl` wrapper whose `text_config` is
//! the `bailing_hybrid` model this crate runs. The released modeling code's
//! text path is Ling 3.0's: the M-RoPE it adds reduces to plain RoPE for text
//! (one position id per token, repeated for T/H/W), and
//! `expert_swiglu_limit_list` is in the config but never applied. Read from
//! the checkpoint's index (by HTTP), every trunk layer kind has exactly Ling
//! 3.0-tiny's tensor names; layer 72 is the MTP block, which the trunk does not
//! read. The weights are FP8 with 128 × 128 block scales (`fp8_load.rs`).

use rlx_ling::{AttnKind, LingConfig};

const CONFIG: &str = include_str!("fixtures/ling_3_2_flash/config.json");

#[test]
fn the_vl_wrapper_yields_the_text_model() {
    let c = LingConfig::from_json_str(CONFIG).expect("text_config");
    c.validate().expect("supported");
    assert_eq!(
        (c.hidden_size, c.num_hidden_layers, c.vocab_size),
        (4096, 72, 157_184)
    );
    assert_eq!(
        (
            c.num_experts,
            c.num_experts_per_tok,
            c.moe_intermediate_size
        ),
        (512, 8, 1280)
    );
    assert_eq!(
        (c.n_group, c.topk_group, c.first_k_dense_replace),
        (8, 4, 4)
    );
    assert_eq!((c.q_lora_rank, c.kv_lora_rank), (Some(1536), 512));
    assert_eq!(
        (c.qk_nope_head_dim, c.qk_rope_head_dim, c.v_head_dim),
        (128, 64, 128)
    );
    let mla: Vec<usize> = (0..72)
        .filter(|&l| c.attn_kind(l) == AttnKind::Mla)
        .collect();
    assert_eq!(mla, (0..9).map(|g| 8 * g + 7).collect::<Vec<_>>());
    assert!((0..4).all(|l| !c.is_moe_layer(l)) && (4..72).all(|l| c.is_moe_layer(l)));
}
