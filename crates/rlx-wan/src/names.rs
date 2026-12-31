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

//! Tensor names: the original Wan single-file layout and GGUF layouts to the
//! diffusers (transformer, autoencoder) and transformers (UMT5) names.

use anyhow::{Result, bail};

/// Stop on the Wan variants whose networks differ from the ones here.
pub fn reject_variants<'a>(names: impl Iterator<Item = &'a str>) -> Result<()> {
    const MARKS: [(&str, &str); 13] = [
        ("vace_blocks.", "a VACE"),
        ("vace_patch_embedding.", "a VACE"),
        ("face_adapter.", "an Animate"),
        ("face_encoder.", "an Animate"),
        ("motion_encoder.", "an Animate"),
        ("pose_patch_embedding.", "an Animate"),
        ("audio_injector.", "a speech-to-video (S2V)"),
        ("casual_audio_encoder.", "a speech-to-video (S2V)"),
        ("frame_packer.", "a speech-to-video (S2V)"),
        ("control_adapter.", "a Fun camera-control"),
        ("ref_conv.", "a Fun control"),
        ("img_emb.", "a Wan 2.1 image-to-video (CLIP image encoder)"),
        (
            "condition_embedder.image_embedder.",
            "a Wan 2.1 image-to-video (CLIP image encoder)",
        ),
    ];
    for name in names {
        if let Some((_, what)) = MARKS.iter().find(|(m, _)| name.starts_with(m)) {
            bail!(
                "`{name}` makes this {what} checkpoint, which rlx-wan does not run \
                 (text-to-video, Wan 2.2 image-to-video and TI2V-5B are supported)"
            );
        }
    }
    Ok(())
}

/// `rest` with its longest matching `(from, to)` prefix replaced.
fn replace(rest: &str, table: &[(&str, &str)]) -> Option<String> {
    table
        .iter()
        .find_map(|(from, to)| rest.strip_prefix(from).map(|tail| format!("{to}{tail}")))
}

/// `12.rest` to `(12, "rest")`.
fn numbered(s: &str) -> Option<(usize, &str)> {
    let (n, rest) = s.split_once('.')?;
    Some((n.parse().ok()?, rest))
}

pub fn transformer(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("blocks.") {
        let (n, rest) = numbered(rest)?;
        const SAME: [&str; 7] = [
            "attn1.",
            "attn2.",
            "ffn.net.",
            "norm1.",
            "norm2.",
            "norm3.",
            "scale_shift_table",
        ];
        const ATTN: [(&str, &str); 6] = [
            ("q.", "to_q."),
            ("k.", "to_k."),
            ("v.", "to_v."),
            ("o.", "to_out.0."),
            ("norm_q.", "norm_q."),
            ("norm_k.", "norm_k."),
        ];
        let new = if let Some(r) = rest.strip_prefix("self_attn.") {
            format!("attn1.{}", replace(r, &ATTN)?)
        } else if let Some(r) = rest.strip_prefix("cross_attn.") {
            format!("attn2.{}", replace(r, &ATTN)?)
        } else if rest == "modulation" {
            "scale_shift_table".into()
        } else if let Some(r) = replace(
            rest,
            &[
                ("ffn.0.", "ffn.net.0.proj."),
                ("ffn.2.", "ffn.net.2."),
                // The one affine norm is norm3 in the original, norm2 in diffusers.
                ("norm3.", "norm2."),
            ],
        ) {
            r
        } else if SAME.iter().any(|p| rest.starts_with(p)) {
            rest.to_string()
        } else {
            return None;
        };
        return Some(format!("blocks.{n}.{new}"));
    }
    if name == "head.modulation" {
        return Some("scale_shift_table".into());
    }
    if let Some(r) = replace(
        name,
        &[
            ("head.head.", "proj_out."),
            (
                "time_embedding.0.",
                "condition_embedder.time_embedder.linear_1.",
            ),
            (
                "time_embedding.2.",
                "condition_embedder.time_embedder.linear_2.",
            ),
            ("time_projection.1.", "condition_embedder.time_proj."),
            (
                "text_embedding.0.",
                "condition_embedder.text_embedder.linear_1.",
            ),
            (
                "text_embedding.2.",
                "condition_embedder.text_embedder.linear_2.",
            ),
        ],
    ) {
        return Some(r);
    }
    [
        "patch_embedding.",
        "condition_embedder.",
        "proj_out.",
        "scale_shift_table",
    ]
    .iter()
    .any(|p| name.starts_with(p))
    .then(|| name.to_string())
}

/// Residual blocks per level in the published autoencoders; the single-file
/// layout numbers blocks through, so the mapping needs it.
const VAE_RES_BLOCKS: usize = 2;

pub fn vae(name: &str) -> Option<String> {
    const RES: [(&str, &str); 5] = [
        ("residual.0.", "norm1."),
        ("residual.2.", "conv1."),
        ("residual.3.", "norm2."),
        ("residual.6.", "conv2."),
        ("shortcut.", "conv_shortcut."),
    ];
    for (from, to) in [("conv1.", "quant_conv."), ("conv2.", "post_quant_conv.")] {
        if let Some(r) = name.strip_prefix(from) {
            return Some(format!("{to}{r}"));
        }
    }
    if name.starts_with("quant_conv.") || name.starts_with("post_quant_conv.") {
        return Some(name.to_string());
    }
    let (side, rest) = name.split_once('.')?;
    if side != "encoder" && side != "decoder" {
        return None;
    }
    let sampler = |r: &str| r.starts_with("resample.") || r.starts_with("time_conv.");
    let new = if let Some(r) = replace(
        rest,
        &[
            ("conv1.", "conv_in."),
            ("head.0.", "norm_out."),
            ("head.2.", "conv_out."),
            ("middle.1.", "mid_block.attentions.0."),
        ],
    ) {
        r
    } else if let Some(r) = rest.strip_prefix("middle.0.") {
        format!("mid_block.resnets.0.{}", replace(r, &RES)?)
    } else if let Some(r) = rest.strip_prefix("middle.2.") {
        format!("mid_block.resnets.1.{}", replace(r, &RES)?)
    } else if let Some(r) = rest.strip_prefix("downsamples.") {
        let (n, r) = numbered(r)?;
        if let Some(r) = r.strip_prefix("downsamples.") {
            // Wan 2.2: levels of blocks.
            let (k, r) = numbered(r)?;
            if sampler(r) {
                format!("down_blocks.{n}.downsampler.{r}")
            } else {
                format!("down_blocks.{n}.resnets.{k}.{}", replace(r, &RES)?)
            }
        } else if sampler(r) {
            format!("down_blocks.{n}.{r}")
        } else {
            format!("down_blocks.{n}.{}", replace(r, &RES)?)
        }
    } else if let Some(r) = rest.strip_prefix("upsamples.") {
        let (n, r) = numbered(r)?;
        if let Some(r) = r.strip_prefix("upsamples.") {
            let (k, r) = numbered(r)?;
            if sampler(r) {
                format!("up_blocks.{n}.upsampler.{r}")
            } else {
                format!("up_blocks.{n}.resnets.{k}.{}", replace(r, &RES)?)
            }
        } else {
            // Wan 2.1: `res + 1` blocks and a resampler per level, numbered through.
            let per = VAE_RES_BLOCKS + 2;
            let (level, k) = (n / per, n % per);
            if sampler(r) {
                format!("up_blocks.{level}.upsamplers.0.{r}")
            } else {
                format!("up_blocks.{level}.resnets.{k}.{}", replace(r, &RES)?)
            }
        }
    } else if [
        "conv_in.",
        "conv_out.",
        "norm_out.",
        "mid_block.",
        "down_blocks.",
        "up_blocks.",
    ]
    .iter()
    .any(|p| rest.starts_with(p))
    {
        rest.to_string()
    } else {
        return None;
    };
    Some(format!("{side}.{new}"))
}

pub fn umt5(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" | "encoder.embed_tokens.weight" => return Some("shared.weight".into()),
        "enc.output_norm.weight" => return Some("encoder.final_layer_norm.weight".into()),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("enc.blk.") {
        let (n, rest) = numbered(rest)?;
        let new = replace(
            rest,
            &[
                ("attn_q.", "0.SelfAttention.q."),
                ("attn_k.", "0.SelfAttention.k."),
                ("attn_v.", "0.SelfAttention.v."),
                ("attn_o.", "0.SelfAttention.o."),
                ("attn_rel_b.", "0.SelfAttention.relative_attention_bias."),
                ("attn_norm.", "0.layer_norm."),
                ("ffn_gate.", "1.DenseReluDense.wi_0."),
                ("ffn_up.", "1.DenseReluDense.wi_1."),
                ("ffn_down.", "1.DenseReluDense.wo."),
                ("ffn_norm.", "1.layer_norm."),
            ],
        )?;
        return Some(format!("encoder.block.{n}.layer.{new}"));
    }
    ["shared.", "encoder.block.", "encoder.final_layer_norm."]
        .iter()
        .any(|p| name.starts_with(p))
        .then(|| name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_names_become_diffusers_names() {
        for (from, to) in [
            (
                "blocks.3.self_attn.o.weight",
                "blocks.3.attn1.to_out.0.weight",
            ),
            (
                "blocks.3.cross_attn.norm_k.weight",
                "blocks.3.attn2.norm_k.weight",
            ),
            ("blocks.3.norm3.bias", "blocks.3.norm2.bias"),
            ("blocks.3.modulation", "blocks.3.scale_shift_table"),
            ("head.modulation", "scale_shift_table"),
        ] {
            assert_eq!(transformer(from).as_deref(), Some(to));
        }
        for (from, to) in [
            (
                "decoder.upsamples.4.shortcut.weight",
                "decoder.up_blocks.1.resnets.0.conv_shortcut.weight",
            ),
            (
                "decoder.upsamples.7.time_conv.bias",
                "decoder.up_blocks.1.upsamplers.0.time_conv.bias",
            ),
            (
                "decoder.upsamples.1.upsamples.3.resample.1.bias",
                "decoder.up_blocks.1.upsampler.resample.1.bias",
            ),
            (
                "encoder.downsamples.5.time_conv.weight",
                "encoder.down_blocks.5.time_conv.weight",
            ),
            ("conv2.bias", "post_quant_conv.bias"),
        ] {
            assert_eq!(vae(from).as_deref(), Some(to));
        }
        assert_eq!(
            umt5("enc.blk.2.ffn_up.weight").as_deref(),
            Some("encoder.block.2.layer.1.DenseReluDense.wi_1.weight")
        );
        assert_eq!(transformer("lora_te.weight"), None);
        assert_eq!(vae("loss.logvar"), None);
    }
}
