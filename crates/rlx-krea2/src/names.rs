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

//! Tensor names of the original code, which ComfyUI, GGUF and LoRA files use, to those of
//! diffusers.

/// Prefixes of a transformer in a file with other models.
pub const PREFIXES: [&str; 2] = ["model.diffusion_model.", "diffusion_model."];

const STARTS: [(&str, &str); 14] = [
    ("blocks.", "transformer_blocks."),
    ("first.", "img_in."),
    ("tmlp.0.", "time_embed.linear_1."),
    ("tmlp.2.", "time_embed.linear_2."),
    ("tproj.1.", "time_mod_proj."),
    ("txtfusion.", "text_fusion."),
    ("txtmlp.0.scale", "txt_in.norm.weight"),
    ("txtmlp.1.", "txt_in.linear_1."),
    ("txtmlp.3.", "txt_in.linear_2."),
    ("last.norm.scale", "final_layer.norm.weight"),
    ("last.linear.", "final_layer.linear."),
    ("last.modulation.lin", "final_layer.scale_shift_table"),
    ("last.down.", "last.down."),
    ("last.up.", "last.up."),
];

const INSIDE: [(&str, &str); 11] = [
    (".attn.qknorm.qnorm.scale", ".attn.norm_q.weight"),
    (".attn.qknorm.knorm.scale", ".attn.norm_k.weight"),
    (".attn.wq.", ".attn.to_q."),
    (".attn.wk.", ".attn.to_k."),
    (".attn.wv.", ".attn.to_v."),
    (".attn.wo.", ".attn.to_out.0."),
    (".attn.gate.", ".attn.to_gate."),
    (".prenorm.scale", ".norm1.weight"),
    (".postnorm.scale", ".norm2.weight"),
    (".mlp.", ".ff."),
    (".mod.lin", ".scale_shift_table"),
];

/// The name in diffusers; one that is already of diffusers stays.
pub fn rename(name: &str) -> String {
    let Some((from, to)) = STARTS.iter().find(|(from, _)| name.starts_with(from)) else {
        return name.to_string();
    };
    let mut out = format!("{to}{}", &name[from.len()..]);
    for (from, to) in INSIDE {
        out = out.replace(from, to);
    }
    out
}

/// The name of a tensor of a LoRA: the module in diffusers, then `.A`, `.B`, `.alpha` or
/// `.diff_b`.
pub fn rename_lora(name: &str) -> String {
    let mut name = name;
    for prefix in ["base_model.model.", "diffusion_model.", "transformer."] {
        name = name.strip_prefix(prefix).unwrap_or(name);
    }
    for (from, to) in [
        (".lora_A.weight", ".A"),
        (".lora_B.weight", ".B"),
        (".lora_A.default.weight", ".A"),
        (".lora_B.default.weight", ".B"),
        (".lora_down.weight", ".A"),
        (".lora_up.weight", ".B"),
        (".alpha", ".alpha"),
        (".diff_b", ".diff_b"),
    ] {
        if let Some(module) = name.strip_suffix(from) {
            // The dot at the end is part of the patterns.
            let module = rename(&format!("{module}."));
            return format!("{}{to}", module.trim_end_matches('.'));
        }
    }
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_names() {
        for (from, to) in [
            ("first.bias", "img_in.bias"),
            (
                "blocks.3.attn.wo.weight",
                "transformer_blocks.3.attn.to_out.0.weight",
            ),
            (
                "txtfusion.refiner_blocks.1.attn.gate.weight",
                "text_fusion.refiner_blocks.1.attn.to_gate.weight",
            ),
            (
                "blocks.27.mlp.gate.weight_scale",
                "transformer_blocks.27.ff.gate.weight_scale",
            ),
            ("blocks.0.mod.lin", "transformer_blocks.0.scale_shift_table"),
            (
                "transformer_blocks.0.attn.to_q.weight",
                "transformer_blocks.0.attn.to_q.weight",
            ),
        ] {
            assert_eq!(rename(from), to);
        }
        for (from, to) in [
            (
                "diffusion_model.blocks.0.attn.wq.lora_down.weight",
                "transformer_blocks.0.attn.to_q.A",
            ),
            ("diffusion_model.tproj.1.diff_b", "time_mod_proj.diff_b"),
            (
                "transformer.transformer_blocks.0.attn.to_out.0.lora_B.weight",
                "transformer_blocks.0.attn.to_out.0.B",
            ),
            (
                "base_model.model.txtfusion.projector.lora_A.weight",
                "text_fusion.projector.A",
            ),
            ("blocks.1.mlp.up.alpha", "transformer_blocks.1.ff.up.alpha"),
            ("blocks.1.mlp.up.dora_scale", "blocks.1.mlp.up.dora_scale"),
        ] {
            assert_eq!(rename_lora(from), to);
        }
    }
}
