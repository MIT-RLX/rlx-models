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

//! `Nanbeige/Nanbeige4.3-3B` against this crate, no weights.
//!
//! 4.3 is a retrain of the 4.2 Looped Transformer: the published `config.json`
//! moves `rope_theta` from 7e7 to 1.2e8 and doubles `max_position_embeddings`,
//! and its 201 tensors have the same names, shapes and dtypes as 4.2's. The
//! fixtures under `tests/fixtures/nanbeige43/` are that `config.json` and the
//! tensor list read from the shard headers by HTTP range.
//!
//! What has to hold is that the dimensions come from the file — a reader that
//! fell back to [`nanbeige42_3b_preset`] would run 4.3 with 4.2's RoPE base and
//! produce finite, wrong logits.

use rlx_nanbeige::{llama_config_from_hf, nanbeige42_3b_preset};
use std::path::{Path, PathBuf};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige43")
}

#[test]
fn the_published_config_is_a_nanbeige_checkpoint() {
    rlx_nanbeige::config::validate_hf_config(&fixture_dir()).expect("nanbeige model_type");
}

#[test]
fn rope_theta_and_context_come_from_the_file() {
    let c = llama_config_from_hf(&fixture_dir()).unwrap();
    assert_eq!(c.rope_theta, 120_000_000.0);
    assert_eq!(c.max_position_embeddings, 524_288);
}

/// Everything else that shapes the graph is 4.2's.
#[test]
fn the_rest_of_the_geometry_is_the_42_trunk() {
    let c = llama_config_from_hf(&fixture_dir()).unwrap();
    let p = nanbeige42_3b_preset();
    assert_eq!(
        (c.vocab_size, c.hidden_size, c.intermediate_size),
        (p.vocab_size, p.hidden_size, p.intermediate_size)
    );
    assert_eq!(
        (c.num_hidden_layers, c.num_loops, c.kv_layers()),
        (p.num_hidden_layers, p.num_loops, p.kv_layers())
    );
    assert_eq!(
        (c.num_attention_heads, c.num_key_value_heads, c.head_dim()),
        (p.num_attention_heads, p.num_key_value_heads, p.head_dim())
    );
    assert_eq!(c.rms_norm_eps, p.rms_norm_eps);
    assert_eq!(c.tie_word_embeddings, p.tie_word_embeddings);
    assert_eq!(c.skip_loop_final_norm, p.skip_loop_final_norm);
}

/// The 201 stored tensors are one embedding, one head, one final norm and
/// nine per weight layer — the Llama layout the shared decoder reads, with the
/// loop reusing layers rather than storing more of them.
#[test]
fn the_tensor_list_is_the_looped_llama_layout() {
    let text = std::fs::read_to_string(fixture_dir().join("tensors.tsv")).unwrap();
    let rows: Vec<(&str, &str)> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split('\t');
            (f.next().unwrap(), f.next().unwrap())
        })
        .collect();
    let c = llama_config_from_hf(&fixture_dir()).unwrap();
    let (h, i, kv) = (
        c.hidden_size,
        c.intermediate_size,
        c.num_key_value_heads * c.head_dim(),
    );
    let mut want: Vec<(String, String)> = vec![
        ("lm_head.weight".into(), format!("{}x{h}", c.vocab_size)),
        (
            "model.embed_tokens.weight".into(),
            format!("{}x{h}", c.vocab_size),
        ),
        ("model.norm.weight".into(), format!("{h}")),
    ];
    let q = c.num_attention_heads * c.head_dim();
    for l in 0..c.num_hidden_layers {
        let p = format!("model.layers.{l}");
        for (n, s) in [
            ("input_layernorm.weight", format!("{h}")),
            ("post_attention_layernorm.weight", format!("{h}")),
            ("self_attn.q_proj.weight", format!("{q}x{h}")),
            ("self_attn.k_proj.weight", format!("{kv}x{h}")),
            ("self_attn.v_proj.weight", format!("{kv}x{h}")),
            ("self_attn.o_proj.weight", format!("{h}x{q}")),
            ("mlp.gate_proj.weight", format!("{i}x{h}")),
            ("mlp.up_proj.weight", format!("{i}x{h}")),
            ("mlp.down_proj.weight", format!("{h}x{i}")),
        ] {
            want.push((format!("{p}.{n}"), s));
        }
    }
    want.sort();
    let got: Vec<(String, String)> = rows
        .iter()
        .map(|(n, s)| (n.to_string(), s.to_string()))
        .collect();
    assert_eq!(got, want);
}
