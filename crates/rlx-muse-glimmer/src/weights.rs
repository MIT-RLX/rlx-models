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

//! Tensor names. Tensors are looked up by the names of the published safetensors files without
//! `model.`; those of GGUF files are mapped to them.

use std::path::Path;

use anyhow::Result;
use rlx_z_image::Checkpoint;

/// Open the weights of the language model, the encoder or both.
pub(crate) fn open(path: &Path) -> Result<Checkpoint> {
    Checkpoint::open(path, &[], rename)
}

fn rename(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.") {
        return rest.to_string();
    }
    let known = match name {
        "token_embd.weight" => "language_model.embed_tokens.weight",
        "output_norm.weight" => "language_model.norm.weight",
        "output.weight" => "lm_head.weight",
        "v.position_embd.weight" => "vision_tower.patch_embedder.position_embedding_table.weight",
        "v.pre_ln.weight" => "vision_tower.ln_pre.weight",
        "v.pre_ln.bias" => "vision_tower.ln_pre.bias",
        "v.post_ln.weight" => "vision_tower.ln_post.weight",
        "v.post_ln.bias" => "vision_tower.ln_post.bias",
        "mm.0.weight" => "vision_adapter.fc1.weight",
        "mm.1.weight" => "vision_adapter.fc2.weight",
        "mm.2.weight" => "vision_projection.weight",
        _ => "",
    };
    if !known.is_empty() {
        return known.to_string();
    }
    in_layer(name).unwrap_or_else(|| name.to_string())
}

/// A name inside a layer of a GGUF file.
fn in_layer(name: &str) -> Option<String> {
    let vision = name.starts_with("v.blk.");
    let rest = name.strip_prefix(if vision { "v.blk." } else { "blk." })?;
    let (layer, rest) = rest.split_once('.')?;
    let (part, kind) = rest.rsplit_once('.')?;
    let (tower, part) = if vision {
        let part = match part {
            "attn_q" => "attn.q_proj",
            "attn_k" => "attn.k_proj",
            "attn_v" => "attn.v_proj",
            "attn_out" => "attn.proj",
            "ffn_up" => "mlp.fc1",
            "ffn_down" => "mlp.fc2",
            "ln1" => "norm1",
            "ln2" => "norm2",
            _ => return None,
        };
        ("vision_tower", part)
    } else {
        let part = match part {
            "attn_norm" => "input_layernorm",
            "post_attention_norm" => "post_attention_layernorm",
            "ffn_norm" => "pre_feedforward_layernorm",
            "post_ffw_norm" => "post_feedforward_layernorm",
            "attn_q" => "self_attn.q_proj",
            "attn_k" => "self_attn.k_proj",
            "attn_v" => "self_attn.v_proj",
            "attn_gate" => "self_attn.gate_proj",
            "attn_output" => "self_attn.o_proj",
            "attn_q_norm" => "self_attn.q_norm",
            "attn_k_norm" => "self_attn.k_norm",
            "ffn_gate" => "mlp.gate_proj",
            "ffn_up" => "mlp.up_proj",
            "ffn_down" => "mlp.down_proj",
            _ => return None,
        };
        ("language_model", part)
    };
    Some(format!("{tower}.layers.{layer}.{part}.{kind}"))
}

/// Whether `path` is a GGUF file.
pub(crate) fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    let file = std::fs::File::open(path);
    path.is_file() && file.is_ok_and(|mut f| f.read_exact(&mut magic).is_ok()) && &magic == b"GGUF"
}
