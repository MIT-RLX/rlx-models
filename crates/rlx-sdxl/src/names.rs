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

//! Tensor names. The model is written with the names of diffusers and transformers; the single
//! files keep those of the original code.

/// Where a tensor is stored.
#[derive(Clone, Debug, PartialEq)]
pub struct Stored {
    pub name: String,
    /// The part of `(part, of)` equal ones along the first axis.
    pub part: Option<(usize, usize)>,
    /// A matrix stored the other way round.
    pub transposed: bool,
}

impl Stored {
    pub fn whole(name: String) -> Self {
        Self {
            name,
            part: None,
            transposed: false,
        }
    }
}

/// What the numbers of the original UNet's blocks depend on.
#[derive(Clone, Debug, PartialEq)]
pub struct UnetShape {
    /// Residual blocks per level on the way down.
    pub layers: usize,
    /// Which levels on the way up have attention.
    pub up_attention: Vec<bool>,
}

/// The names in one part of a file.
#[derive(Clone, Debug)]
pub enum Naming {
    /// As in the code here.
    Same,
    /// The original UNet, whose blocks are counted through.
    Unet(UnetShape),
    /// The original autoencoder with this many levels.
    Vae { levels: usize },
    /// The text encoder of OpenCLIP.
    OpenClip,
}

impl Naming {
    /// The stored name of `name`, without the prefix of the part.
    pub fn stored(&self, name: &str) -> Stored {
        match self {
            Self::Same => Stored::whole(name.to_string()),
            Self::Unet(shape) => Stored::whole(unet(name, shape)),
            Self::Vae { levels } => Stored::whole(vae(name, *levels)),
            Self::OpenClip => open_clip(name),
        }
    }
}

fn number(s: &str) -> usize {
    s.parse().unwrap_or(0)
}

/// The original name of a tensor, or module, of the UNet.
pub fn unet(name: &str, shape: &UnetShape) -> String {
    let layers = shape.layers;
    let parts: Vec<&str> = name.split('.').collect();
    let block = |rest: &[&str]| {
        let layer = match rest[0] {
            "norm1" => "in_layers.0",
            "conv1" => "in_layers.2",
            "time_emb_proj" => "emb_layers.1",
            "norm2" => "out_layers.0",
            "conv2" => "out_layers.3",
            "conv_shortcut" => "skip_connection",
            other => other,
        };
        [&[layer], &rest[1..]].concat().join(".")
    };
    match parts[..] {
        ["time_embedding", "linear_1", ref end @ ..] => join("time_embed.0", end),
        ["time_embedding", "linear_2", ref end @ ..] => join("time_embed.2", end),
        ["add_embedding", "linear_1", ref end @ ..] => join("label_emb.0.0", end),
        ["add_embedding", "linear_2", ref end @ ..] => join("label_emb.0.2", end),
        ["conv_in", ref end @ ..] => join("input_blocks.0.0", end),
        ["conv_norm_out", ref end @ ..] => join("out.0", end),
        ["conv_out", ref end @ ..] => join("out.2", end),
        ["down_blocks", i, kind, j, ref rest @ ..] => {
            let first = 1 + number(i) * (layers + 1);
            match kind {
                "resnets" => format!("input_blocks.{}.0.{}", first + number(j), block(rest)),
                "attentions" => {
                    format!("input_blocks.{}.1.{}", first + number(j), rest.join("."))
                }
                _ => join(&format!("input_blocks.{}.0.op", first + layers), &rest[1..]),
            }
        }
        ["mid_block", "resnets", j, ref rest @ ..] => {
            format!("middle_block.{}.{}", 2 * number(j), block(rest))
        }
        ["mid_block", "attentions", _, ref rest @ ..] => {
            format!("middle_block.1.{}", rest.join("."))
        }
        ["up_blocks", i, kind, j, ref rest @ ..] => {
            let first = number(i) * (layers + 1);
            match kind {
                "resnets" => format!("output_blocks.{}.0.{}", first + number(j), block(rest)),
                "attentions" => {
                    format!("output_blocks.{}.1.{}", first + number(j), rest.join("."))
                }
                _ => {
                    // It comes after the attention if the level has one.
                    let attention = shape.up_attention.get(number(i)) == Some(&true);
                    let at = 1 + usize::from(attention);
                    format!("output_blocks.{}.{at}.{}", first + layers, rest.join("."))
                }
            }
        }
        _ => name.to_string(),
    }
}

fn join(head: &str, end: &[&str]) -> String {
    [&[head], end].concat().join(".")
}

fn vae(name: &str, levels: usize) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    let [side @ ("encoder" | "decoder"), ref rest @ ..] = parts[..] else {
        return name.to_string();
    };
    let block = |rest: &[&str]| {
        let rest = rest.join(".");
        rest.replace("conv_shortcut", "nin_shortcut")
    };
    let out = match rest {
        ["down_blocks", i, "resnets", j, rest @ ..] => {
            format!("down.{i}.block.{j}.{}", block(rest))
        }
        ["down_blocks", i, "downsamplers", _, rest @ ..] => {
            format!("down.{i}.downsample.{}", rest.join("."))
        }
        // The original counts the levels of the decoder from the picture.
        ["up_blocks", i, "resnets", j, rest @ ..] => {
            let i = levels.saturating_sub(1 + number(i));
            format!("up.{i}.block.{j}.{}", block(rest))
        }
        ["up_blocks", i, "upsamplers", _, rest @ ..] => {
            let i = levels.saturating_sub(1 + number(i));
            format!("up.{i}.upsample.{}", rest.join("."))
        }
        ["mid_block", "resnets", j, rest @ ..] => {
            format!("mid.block_{}.{}", number(j) + 1, block(rest))
        }
        ["mid_block", "attentions", _, layer, rest @ ..] => {
            let layer = match *layer {
                "group_norm" => "norm",
                "to_q" => "q",
                "to_k" => "k",
                "to_v" => "v",
                _ => "proj_out",
            };
            let end = rest.last().copied().unwrap_or_default();
            format!("mid.attn_1.{layer}.{end}")
        }
        ["conv_norm_out", end] => format!("norm_out.{end}"),
        _ => rest.join("."),
    };
    format!("{side}.{out}")
}

fn open_clip(name: &str) -> Stored {
    let parts: Vec<&str> = name.split('.').collect();
    let whole = |s: &str| Stored::whole(s.to_string());
    let ["text_model", "encoder", "layers", i, ref rest @ ..] = parts[..] else {
        return match name {
            "text_model.embeddings.token_embedding.weight" => whole("token_embedding.weight"),
            "text_model.embeddings.position_embedding.weight" => whole("positional_embedding"),
            "text_projection.weight" => Stored {
                transposed: true,
                ..whole("text_projection")
            },
            _ => Stored::whole(name.replace("text_model.final_layer_norm", "ln_final")),
        };
    };
    let mut part = None;
    let rest = match rest {
        ["layer_norm1", end] => format!("ln_1.{end}"),
        ["layer_norm2", end] => format!("ln_2.{end}"),
        ["mlp", "fc1", end] => format!("mlp.c_fc.{end}"),
        ["mlp", "fc2", end] => format!("mlp.c_proj.{end}"),
        ["self_attn", layer @ ("q_proj" | "k_proj" | "v_proj"), end] => {
            let i = ["q_proj", "k_proj", "v_proj"]
                .iter()
                .position(|l| l == layer);
            part = i.map(|i| (i, 3));
            format!("attn.in_proj_{end}")
        }
        ["self_attn", rest @ ..] => format!("attn.{}", rest.join(".")),
        _ => rest.join("."),
    };
    Stored {
        name: format!("transformer.resblocks.{i}.{rest}"),
        part,
        transposed: false,
    }
}
