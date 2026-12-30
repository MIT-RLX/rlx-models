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

//! The FLUX.2 autoencoder of rlx-flux2, with the published decoder or the narrower one that
//! MOSS-Image comes with.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_core::WeightMap;
use rlx_flux2::latent_ops::{
    bn_normalize_patchified_latents, denorm_patchified_latents, patchify_latents,
    unpatchify_latents,
};
use rlx_flux2::vae::{
    Flux2VaeConfig, Flux2VaeWeights, build_flux2_vae_decoder_built, build_flux2_vae_encoder_built,
};
use rlx_runtime::Device;
use rlx_z_image::config::{Fields, read_json};
use rlx_z_image::graph::run;
use serde_json::Value;

use crate::transformer::Latent;

/// Pixels per latent value in each direction.
pub const SCALE: usize = 16;
/// The autoencoder's own latent image has four values where the transformer's has one.
const PATCH: usize = 2;
const LEVELS: usize = 4;

/// The loaded autoencoder.
pub struct Vae {
    cfg: Flux2VaeConfig,
    weights: Flux2VaeWeights,
    device: Device,
    unused: Vec<String>,
}

/// Names of the original code to those of diffusers.
fn rename(name: String) -> String {
    for (from, to) in [
        ("decoder.post_quant_conv.", "post_quant_conv."),
        ("encoder.quant_conv.", "quant_conv."),
    ] {
        if let Some(rest) = name.strip_prefix(from) {
            return format!("{to}{rest}");
        }
    }
    rlx_flux1::vae::ldm_to_diffusers(&name, LEVELS).unwrap_or(name)
}

impl Vae {
    /// Load a directory with `config.json`, or a single file under the names of diffusers or of
    /// the original code.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let file = if path.is_dir() {
            path.join("diffusion_pytorch_model.safetensors")
        } else {
            path.to_path_buf()
        };
        let label = file.display().to_string();
        ensure!(file.is_file(), "{label}: no such file");
        let mut wm = WeightMap::from_file(file.to_str().context("the path is not UTF-8")?)?;
        wm.remap_keys(rename);
        let json = path.join("config.json");
        let cfg = match json.is_file() {
            true => config(&read_json(&json)?).with_context(|| json.display().to_string())?,
            false => published(),
        };
        // Both sides have four levels; their widths are those of the file.
        let shape = |name: &str| -> Result<Vec<usize>> {
            let (_, shape) = wm
                .get(name)
                .with_context(|| format!("{label}: no tensor {name}"))?;
            Ok(shape.to_vec())
        };
        let mut widths = [Vec::new(), Vec::new()];
        for i in 0..LEVELS {
            let of = |name: String| -> Result<usize> {
                let s = shape(&name)?;
                let n = s
                    .first()
                    .copied()
                    .filter(|&n| n.is_multiple_of(cfg.norm_num_groups));
                n.filter(|&n| n > 0)
                    .with_context(|| format!("{label}: {name} has shape {s:?}"))
            };
            widths[0].push(of(format!(
                "encoder.down_blocks.{i}.resnets.0.conv2.weight"
            ))?);
            let up = LEVELS - 1 - i;
            widths[1].push(of(format!(
                "decoder.up_blocks.{up}.resnets.0.conv2.weight"
            ))?);
        }
        let expected = tensors(&cfg, &widths);
        let names: Vec<String> = wm.keys().map(str::to_string).collect();
        let mut unused = Vec::new();
        for name in names.iter().filter(|n| !expected.contains_key(*n)) {
            unused.push(if name == "bn.num_batches_tracked" {
                format!("{name}: a counter of the training")
            } else {
                format!("{name}: not part of this autoencoder")
            });
        }
        for (name, shape) in &expected {
            let (data, have) = wm
                .take(name)
                .with_context(|| format!("{label}: no tensor {name}"))?;
            let mut trimmed = have.clone();
            while trimmed.len() > shape.len() && trimmed.last() == Some(&1) {
                trimmed.pop();
            }
            ensure!(
                trimmed == *shape,
                "{label}: {name} has shape {have:?}, expected {shape:?}"
            );
            wm.insert(name.clone(), data, shape.clone());
        }
        let weights = rlx_flux2::vae::weights::extract_flux2_vae_weights(wm, &cfg)?;
        Ok(Self {
            cfg,
            weights,
            device,
            unused,
        })
    }

    /// Channels of the transformer's latent image.
    pub fn channels(&self) -> usize {
        self.cfg.latent_channels * PATCH * PATCH
    }

    /// Tensors of the file that are not used.
    pub fn unused(&self) -> &[String] {
        &self.unused
    }

    /// Latent images `[channels, h, w]` of the transformer to RGB `[3, 16h, 16w]` in about -1 to
    /// 1. Each picture goes to `each` before the next latent image is taken.
    pub fn decode_each(
        &self,
        latents: impl IntoIterator<Item = Vec<f32>>,
        [h, w]: [usize; 2],
        mut each: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        let mut graph = None;
        for z in latents {
            ensure!(
                h > 0 && w > 0 && z.len() == self.channels() * h * w,
                "a latent image that is not {}x{h}x{w}",
                self.channels()
            );
            if graph.is_none() {
                let (h, w) = (PATCH * h, PATCH * w);
                let built = build_flux2_vae_decoder_built(&self.cfg, &self.weights, 1, h, w)?;
                graph = Some(self.compile(built)?);
            }
            let graph = graph.as_mut().context("no graph")?;
            let (mean, var) = (&self.weights.bn_running_mean, &self.weights.bn_running_var);
            let z = denorm_patchified_latents(&z, mean, var, self.cfg.batch_norm_eps);
            let z = unpatchify_latents(&z, 1, self.channels(), h, w);
            let len = 3 * h * w * SCALE * SCALE;
            each(run(graph, &[("latents", &z)], len)?)?;
        }
        Ok(())
    }

    /// The latent image of RGB `[3, h, w]` in -1 to 1, as the transformer takes it.
    pub fn encode(&self, rgb: &[f32], [h, w]: [usize; 2]) -> Result<Latent> {
        ensure!(
            h > 0
                && w > 0
                && h.is_multiple_of(SCALE)
                && w.is_multiple_of(SCALE)
                && rgb.len() == 3 * h * w,
            "a picture of {h}x{w} in {} values",
            rgb.len()
        );
        let built = build_flux2_vae_encoder_built(&self.cfg, &self.weights, 1, h, w)?;
        let mut graph = self.compile(built)?;
        let size = [h / SCALE, w / SCALE];
        let len = self.channels() * size[0] * size[1];
        let z = run(&mut graph, &[("rgb", rgb)], len)?;
        let z = patchify_latents(&z, 1, self.cfg.latent_channels, size[0], size[1]);
        let (mean, var) = (&self.weights.bn_running_mean, &self.weights.bn_running_var);
        let values = bn_normalize_patchified_latents(&z, mean, var, self.cfg.batch_norm_eps);
        Ok(Latent { size, values })
    }

    fn compile(&self, built: rlx_flow::BuiltModel) -> Result<rlx_runtime::CompiledGraph> {
        ensure!(
            rlx_runtime::is_available(self.device),
            "device {:?} is not available in this build",
            self.device
        );
        rlx_core::flow_util::compile_built(built, self.device)
            .map_err(|e| anyhow!("autoencoder: {e:#}"))
    }
}

/// The settings of the published autoencoders.
fn published() -> Flux2VaeConfig {
    Flux2VaeConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 32,
        layers_per_block: 2,
        norm_num_groups: 32,
        block_out_channels: vec![128, 256, 512, 512],
        act_fn: "silu".into(),
        batch_norm_eps: 1e-4,
        mid_block_add_attention: true,
        use_post_quant_conv: true,
        scaling_factor: 1.0,
        shift_factor: 0.0,
    }
}

/// `vae/config.json`.
fn config(json: &Value) -> Result<Flux2VaeConfig> {
    let f = Fields(json);
    f.only("_class_name", &Value::from("AutoencoderKLFlux2"))?;
    f.only("act_fn", &Value::from("silu"))?;
    f.only("in_channels", &Value::from(3))?;
    f.only("out_channels", &Value::from(3))?;
    f.only("patch_size", &Value::from(vec![PATCH; 2]))?;
    for key in [
        "mid_block_add_attention",
        "use_quant_conv",
        "use_post_quant_conv",
    ] {
        f.only(key, &Value::from(true))?;
    }
    let c = Flux2VaeConfig {
        latent_channels: f.usize("latent_channels")?,
        layers_per_block: f.usize("layers_per_block")?,
        norm_num_groups: f.usize("norm_num_groups")?,
        block_out_channels: f.list("block_out_channels")?,
        batch_norm_eps: f.f64("batch_norm_eps", 1e-4)? as f32,
        ..published()
    };
    ensure!(
        c.block_out_channels.len() == LEVELS && c.layers_per_block <= 16,
        "config: {} levels of {} layers",
        c.block_out_channels.len(),
        c.layers_per_block
    );
    Ok(c)
}

/// The tensors of an autoencoder whose sides have these widths, and their shapes.
fn tensors(c: &Flux2VaeConfig, [down, up]: &[Vec<usize>; 2]) -> BTreeMap<String, Vec<usize>> {
    let mut out = BTreeMap::new();
    let mut add = |name: String, shape: &[usize]| {
        out.insert(format!("{name}.bias"), vec![shape[0]]);
        out.insert(format!("{name}.weight"), shape.to_vec());
    };
    let mut resnet = |name: String, from: usize, to: usize| {
        add(format!("{name}.norm1"), &[from]);
        add(format!("{name}.conv1"), &[to, from, 3, 3]);
        add(format!("{name}.norm2"), &[to]);
        add(format!("{name}.conv2"), &[to, to, 3, 3]);
        if from != to {
            add(format!("{name}.conv_shortcut"), &[to, from]);
        }
    };
    let last = LEVELS - 1;
    let mut from = down[0];
    for (i, &to) in down.iter().enumerate() {
        for j in 0..c.layers_per_block {
            resnet(format!("encoder.down_blocks.{i}.resnets.{j}"), from, to);
            from = to;
        }
    }
    let mut from = up[last];
    for (i, &to) in up.iter().rev().enumerate() {
        for j in 0..=c.layers_per_block {
            resnet(format!("decoder.up_blocks.{i}.resnets.{j}"), from, to);
            from = to;
        }
    }
    for (side, d) in [("encoder", down[last]), ("decoder", up[last])] {
        for j in 0..2 {
            resnet(format!("{side}.mid_block.resnets.{j}"), d, d);
        }
    }
    for (side, d) in [("encoder", down[last]), ("decoder", up[last])] {
        let a = format!("{side}.mid_block.attentions.0");
        add(format!("{a}.group_norm"), &[d]);
        for l in ["to_q", "to_k", "to_v", "to_out.0"] {
            add(format!("{a}.{l}"), &[d, d]);
        }
    }
    for i in 0..last {
        let (d, u) = (down[i], up[last - i]);
        let name = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
        add(name, &[d, d, 3, 3]);
        let name = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
        add(name, &[u, u, 3, 3]);
    }
    let lc = c.latent_channels;
    add("encoder.conv_in".into(), &[down[0], 3, 3, 3]);
    add("encoder.conv_norm_out".into(), &[down[last]]);
    add("encoder.conv_out".into(), &[2 * lc, down[last], 3, 3]);
    add("quant_conv".into(), &[2 * lc, 2 * lc]);
    add("post_quant_conv".into(), &[lc, lc]);
    add("decoder.conv_in".into(), &[up[last], lc, 3, 3]);
    add("decoder.conv_norm_out".into(), &[up[0]]);
    add("decoder.conv_out".into(), &[3, up[0], 3, 3]);
    for name in ["bn.running_mean", "bn.running_var"] {
        out.insert(name.into(), vec![lc * PATCH * PATCH]);
    }
    out
}
