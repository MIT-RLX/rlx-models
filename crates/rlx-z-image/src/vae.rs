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

//! The Flux autoencoder. The networks are those of rlx-flux2.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_core::weight_map::WeightMap;
use rlx_flux2::vae::{
    Flux2VaeConfig, Flux2VaeWeights, build_flux2_vae_decoder_built, build_flux2_vae_encoder_built,
};
use rlx_runtime::Device;

use crate::config::vae_config;
use crate::graph::run;
use crate::rng::Generator;

/// Pixels per latent pixel, in each direction.
pub const SCALE: usize = 8;

/// A loaded autoencoder.
pub struct Vae {
    cfg: Flux2VaeConfig,
    weights: Flux2VaeWeights,
    device: Device,
    unused: Vec<String>,
}

impl Vae {
    /// Load a directory with `config.json`, or a single file under the names of diffusers or of
    /// the original code. Without `config.json` or `cfg` it is Flux's.
    pub fn open(path: &Path, cfg: Option<Flux2VaeConfig>, device: Device) -> Result<Self> {
        let json = path.join("config.json");
        let cfg = match cfg {
            Some(cfg) => cfg,
            None if json.is_file() => vae_config(&json)?,
            None => rlx_flux1::vae::flux1_vae_config(),
        };
        let file = if path.is_dir() {
            ["diffusion_pytorch_model.safetensors", "ae.safetensors"]
                .iter()
                .map(|f| path.join(f))
                .find(|p| p.is_file())
                .with_context(|| format!("{}: no autoencoder weights", path.display()))?
        } else {
            path.to_path_buf()
        };
        let mut wm = WeightMap::from_file(file.to_str().context("the path is not UTF-8")?)?;
        let levels = cfg.block_out_channels.len();
        wm.remap_keys(|k| rlx_flux1::vae::ldm_to_diffusers(&k, levels).unwrap_or(k));

        let lc = cfg.latent_channels;
        let mut unused = Vec::new();
        let expected = tensors(&cfg, wm.has("quant_conv.weight"));
        let names: Vec<String> = wm.keys().map(str::to_string).collect();
        for name in names.iter().filter(|n| !expected.contains_key(*n)) {
            unused.push(format!("{name}: not part of this autoencoder"));
        }
        for (name, shape) in &expected {
            let (data, have) = wm
                .take(name)
                .with_context(|| format!("{}: no tensor {name}", file.display()))?;
            let mut trimmed = have.clone();
            while trimmed.len() > shape.len() && trimmed.last() == Some(&1) {
                trimmed.pop();
            }
            ensure!(
                trimmed == *shape,
                "{}: {name} has shape {have:?}, expected {shape:?}",
                file.display()
            );
            wm.insert(name.clone(), data, shape.clone());
        }
        // rlx-flux2's encoder returns the first half of what quant_conv makes, the mean. Zero
        // channels after the real ones make that half the mean and the variance.
        let side = 2 * lc;
        let (mut w, mut bias) = match wm.has("quant_conv.weight") {
            true => (
                wm.take("quant_conv.weight")?.0,
                wm.take("quant_conv.bias")?.0,
            ),
            false => {
                let one = |i: usize| f32::from(u8::from(i / side == i % side));
                ((0..side * side).map(one).collect(), vec![0.0; side])
            }
        };
        w.resize(2 * side * side, 0.0);
        bias.resize(2 * side, 0.0);
        wm.insert("quant_conv.weight", w, vec![2 * side, side, 1, 1]);
        wm.insert("quant_conv.bias", bias, vec![2 * side]);
        // FLUX.2's latent statistics, which this autoencoder does not have.
        let bn = cfg.bn_channels();
        wm.insert("bn.running_mean", vec![0.0; bn], vec![bn]);
        wm.insert("bn.running_var", vec![1.0; bn], vec![bn]);
        let weights = rlx_flux2::vae::weights::extract_flux2_vae_weights(wm, &cfg)?;
        Ok(Self {
            cfg,
            weights,
            device,
            unused,
        })
    }

    pub fn config(&self) -> &Flux2VaeConfig {
        &self.cfg
    }

    /// Tensors of the file that are not used.
    pub fn unused(&self) -> &[String] {
        &self.unused
    }

    /// Latent images `[channels, h, w]` as the transformer makes them, to RGB `[3, 8h, 8w]` in
    /// about -1 to 1.
    pub fn decode(&self, latents: &[Vec<f32>], size: [usize; 2]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(latents.len());
        self.decode_each(latents.iter().cloned(), size, |rgb| {
            out.push(rgb);
            Ok(())
        })?;
        Ok(out)
    }

    /// As [`Self::decode`], but each picture goes to `each` before the next latent image is taken.
    pub fn decode_each(
        &self,
        latents: impl IntoIterator<Item = Vec<f32>>,
        [h, w]: [usize; 2],
        mut each: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        let c = &self.cfg;
        let mut graph = None;
        for mut z in latents {
            ensure!(
                h > 0 && w > 0 && z.len() == c.latent_channels * h * w,
                "a latent image that is not {}x{h}x{w}",
                c.latent_channels
            );
            if graph.is_none() {
                let built = build_flux2_vae_decoder_built(c, &self.weights, 1, h, w)?;
                graph = Some(self.compile(built)?);
            }
            let graph = graph.as_mut().context("no graph")?;
            for v in &mut z {
                *v = *v / c.scaling_factor + c.shift_factor;
            }
            let len = 3 * h * w * SCALE * SCALE;
            each(run(graph, &[("latents", &z)], len)?)?;
        }
        Ok(())
    }

    /// Mean and logarithm of the variance, `[2 · channels, h / 8, w / 8]`, of RGB `[3, h, w]` in
    /// -1 to 1.
    pub fn encode(&self, rgb: &[f32], [h, w]: [usize; 2]) -> Result<Vec<f32>> {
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
        let len = 2 * self.cfg.latent_channels * (h / SCALE) * (w / SCALE);
        let mut moments = run(&mut graph, &[("rgb", rgb)], len)?;
        // The limits of diffusers.
        for v in &mut moments[len / 2..] {
            *v = v.clamp(-30.0, 20.0);
        }
        Ok(moments)
    }

    /// A latent image drawn from what [`Self::encode`] returned, in the transformer's range.
    pub fn sample(&self, moments: &[f32], rng: &mut Generator) -> Vec<f32> {
        sample(&self.cfg, moments, rng)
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

/// [`Vae::sample`], which needs only the settings of the autoencoder.
pub(crate) fn sample(c: &Flux2VaeConfig, moments: &[f32], rng: &mut Generator) -> Vec<f32> {
    let (mean, logvar) = moments.split_at(moments.len() / 2);
    let noise = rng.randn(mean.len());
    mean.iter()
        .zip(logvar)
        .zip(noise)
        .map(|((m, v), n)| {
            let std = (0.5 * v).exp();
            (m + std * n - c.shift_factor) * c.scaling_factor
        })
        .collect()
}

/// The tensors of the autoencoder and their shapes.
fn tensors(c: &Flux2VaeConfig, quant_conv: bool) -> BTreeMap<String, Vec<usize>> {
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
    let widths = &c.block_out_channels;
    let (first, last) = (widths[0], widths[widths.len() - 1]);
    let mut from = first;
    for (i, &to) in widths.iter().enumerate() {
        for j in 0..c.layers_per_block {
            resnet(format!("encoder.down_blocks.{i}.resnets.{j}"), from, to);
            from = to;
        }
    }
    let mut from = last;
    for (i, &to) in widths.iter().rev().enumerate() {
        for j in 0..=c.layers_per_block {
            resnet(format!("decoder.up_blocks.{i}.resnets.{j}"), from, to);
            from = to;
        }
    }
    for side in ["encoder", "decoder"] {
        for j in 0..2 {
            resnet(format!("{side}.mid_block.resnets.{j}"), last, last);
        }
    }
    for side in ["encoder", "decoder"] {
        if c.mid_block_add_attention {
            let a = format!("{side}.mid_block.attentions.0");
            add(format!("{a}.group_norm"), &[last]);
            for l in ["to_q", "to_k", "to_v", "to_out.0"] {
                add(format!("{a}.{l}"), &[last, last]);
            }
        }
    }
    let lc = c.latent_channels;
    let reversed: Vec<usize> = widths.iter().rev().copied().collect();
    for i in 0..widths.len() - 1 {
        let (d, u) = (widths[i], reversed[i]);
        let down = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
        add(down, &[d, d, 3, 3]);
        let up = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
        add(up, &[u, u, 3, 3]);
    }
    add("encoder.conv_in".into(), &[first, 3, 3, 3]);
    add("encoder.conv_norm_out".into(), &[last]);
    add("encoder.conv_out".into(), &[2 * lc, last, 3, 3]);
    add("decoder.conv_in".into(), &[last, lc, 3, 3]);
    add("decoder.conv_norm_out".into(), &[first]);
    add("decoder.conv_out".into(), &[3, first, 3, 3]);
    if quant_conv {
        add("quant_conv".into(), &[2 * lc, 2 * lc]);
    }
    if c.use_post_quant_conv {
        add("post_quant_conv".into(), &[lc, lc]);
    }
    out
}
