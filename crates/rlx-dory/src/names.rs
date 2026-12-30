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

//! Names of the tensors. Those of the Dory 2.0 repository without `model.` are used inside; the
//! other files are mapped to them. The GGUF names are those of llama.cpp's converters, pull requests
//! 32766 (Dory 2.0) and 30306 (Dory 1.0).

use crate::config::{Config, Family};

/// The function that maps the names in a file to the ones used here.
pub fn mapping(cfg: &Config, gguf: bool) -> fn(&str) -> String {
    match (&cfg.family, gguf) {
        (Family::Dory2(_), false) => dory2,
        (Family::Dory2(_), true) => dory2_gguf,
        (Family::Dory1(_), false) => dory1,
        (Family::Dory1(_), true) => dory1_gguf,
    }
}

fn dory2(name: &str) -> String {
    name.strip_prefix("model.").unwrap_or(name).to_string()
}

fn dory1(name: &str) -> String {
    let name = name.strip_prefix("backbone.").unwrap_or(name);
    if let Some(rest) = name.strip_prefix("embeddings.") {
        return format!("embed_tokens.{rest}");
    }
    name.replace(".attn_alpha", ".alpha")
        .replace(".mlp_alpha", ".alpha")
}

/// `stem.suffix` with the stem looked up in `table`; others stay as they are.
fn lookup(name: &str, model: &[(&str, &str)], layer: &[(&str, &str)]) -> String {
    let find = |table: &[(&str, &str)], name: &str| {
        table.iter().find_map(|(from, to)| {
            let rest = name.strip_prefix(from)?;
            (rest.is_empty() || rest.starts_with('.')).then(|| format!("{to}{rest}"))
        })
    };
    let block = name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
    let found = match block {
        Some((i, rest)) => find(layer, rest).map(|n| format!("layers.{i}.{n}")),
        None => find(model, name),
    };
    found.unwrap_or_else(|| name.to_string())
}

fn dory2_gguf(name: &str) -> String {
    let model = [
        ("token_embd", "embed_tokens"),
        ("output", "lm_head"),
        ("output_norm", "norm_f"),
        ("loop_cond_up", "loop_conditioner.mlp.0"),
        ("loop_cond_down", "loop_conditioner.mlp.2"),
        ("loop_entry_norm", "loop_seam.entry_norm"),
        ("loop_entry_gamma", "loop_seam.entry_gamma"),
        ("loop_entry_beta", "loop_seam.entry_beta"),
        ("loop_exit_gate", "loop_seam.exit_gate"),
        ("loop_input_mix", "loop_seam.input_mix"),
        ("state_update", "state_update.proj"),
        ("state_alpha.weight", "state_update.base_alpha_raw"),
    ];
    let layer = [
        ("attn_norm", "norm"),
        ("ssm_a", "mixer.ssm_a"),
        ("ssm_alpha", "mixer.a_proj"),
        ("ssm_beta", "mixer.b_proj"),
        ("ssm_conv1d", "mixer.conv1d"),
        ("ssm_dt.bias", "mixer.dt_bias"),
        ("ssm_norm", "mixer.norm"),
        ("ssm_out", "mixer.out_proj"),
        ("attn_q", "mixer.q_proj"),
        ("attn_k", "mixer.k_proj"),
        ("attn_v", "mixer.v_proj"),
        ("attn_gate", "mixer.z_proj"),
        ("attn_output", "mixer.o_proj"),
        ("ffn_up", "mixer.up_proj"),
        ("ffn_down", "mixer.down_proj"),
        ("loop_gamma", "loop_conditioning.gamma_head"),
        ("loop_beta", "loop_conditioning.beta_head"),
        ("loop_gate", "loop_conditioning.gate_head"),
        ("loop_adapter_gate", "loop_conditioning.adapter_gate"),
        ("loop_adapter_up", "loop_conditioning.up_proj"),
        ("loop_adapter_down", "loop_conditioning.down_proj"),
    ];
    lookup(name, &model, &layer)
}

fn dory1_gguf(name: &str) -> String {
    let model = [
        ("token_embd", "embed_tokens"),
        ("output", "lm_head"),
        ("output_scale.weight", "lm_head.logit_scale"),
    ];
    let layer = [
        ("residual_alpha.weight", "alpha"),
        ("attn_q", "mixer.q_proj"),
        ("attn_k", "mixer.k_proj"),
        ("attn_v", "mixer.v_proj"),
        ("attn_gate", "mixer.g_proj"),
        ("attn_output", "mixer.o_proj"),
        ("attn_qk_scale.weight", "mixer.sqk"),
        ("attn_gate_scale.weight", "mixer.s_gate"),
        ("ffn_gate", "mixer.gate_proj"),
        ("ffn_up", "mixer.up_proj"),
        ("ffn_down", "mixer.down_proj"),
        ("ffn_gate_scale.weight", "mixer.suv_gate"),
        ("ffn_up_scale.weight", "mixer.suv_up"),
    ];
    lookup(name, &model, &layer)
}
