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

//! `antdigital-ai/LingDT-Decision-Fast-1.0` against this crate's config reader.
//!
//! LingDT is a fine-tune of Ling-3.0-tiny that labels itself
//! `model_type = bailing_moe_v3` rather than `bailing_hybrid` — it ships the
//! same `configuration_bailing_moe_v3.py` / `modeling_bailing_moe_v3.py`. Its
//! 9283 tensors have Ling-3.0-tiny's names and shapes (only `gate.expert_bias`
//! is stored BF16 instead of F32), and its config differs in the label,
//! `use_cache` and `partial_rotary_factor` (1.0 vs 0.5), which the reference's
//! rotary module overrides anyway. The fixture is the published `config.json`.

use rlx_ling::{AttnKind, LingConfig};

const LINGDT: &str = include_str!("fixtures/lingdt/config.json");

#[test]
fn lingdt_parses_as_ling_3_0_tiny() {
    let c = LingConfig::from_json_str(LINGDT).expect("LingDT config");
    c.validate().expect("supported");
    assert_eq!(
        (c.hidden_size, c.num_hidden_layers, c.vocab_size),
        (1536, 24, 157_184)
    );
    assert_eq!(
        (
            c.num_experts,
            c.num_experts_per_tok,
            c.moe_intermediate_size
        ),
        (128, 8, 512)
    );
    assert_eq!(
        (c.n_group, c.topk_group, c.first_k_dense_replace),
        (8, 4, 1)
    );
    // MLA every `layer_group_size` = 4 layers (3, 7, …, 23); KDA elsewhere.
    let mla: Vec<usize> = (0..24)
        .filter(|&l| c.attn_kind(l) == AttnKind::Mla)
        .collect();
    assert_eq!(mla, vec![3, 7, 11, 15, 19, 23]);
    assert!(!c.is_moe_layer(0) && (1..24).all(|l| c.is_moe_layer(l)));
}

/// `partial_rotary_factor = 1.0` here (0.5 in Ling-3.0-tiny) changes nothing:
/// the rotary width is always the full `qk_rope_head_dim` slice.
#[test]
fn the_rotary_width_ignores_partial_rotary_factor() {
    let c = LingConfig::from_json_str(LINGDT).unwrap();
    let (cos, _) = c.rope_tables(3);
    assert_eq!(cos.len(), 3 * c.qk_rope_head_dim / 2);
    assert_eq!(c.qk_rope_head_dim, 64);
}
