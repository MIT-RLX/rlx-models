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

//! Finding the four networks in the files: a repository in the diffusers layout, a single file in
//! the original one, or parts of either.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use rlx_clip::TextConfig;
use serde_json::Value;

use crate::checkpoint::Checkpoint;
use crate::config::{UnetConfig, VaeConfig, clip_g, clip_l, get, object, text_config};
use crate::lora::{Modules, Patches};
use crate::names::{Naming, UnetShape};
use crate::scheduler::{Prediction, SchedulerConfig};
use crate::text::PromptTokenizer;
use crate::weights::{Hold, Part, Weights};
use crate::{text, unet, vae};

/// Where the model is. What is given for a part replaces that of `model`.
#[derive(Clone, Debug, Default)]
pub struct Files {
    /// A directory in the diffusers layout or a single file.
    pub model: Option<PathBuf>,
    /// Directories or files.
    pub unet: Option<PathBuf>,
    pub vae: Option<PathBuf>,
    pub text_encoder: Option<PathBuf>,
    pub text_encoder_2: Option<PathBuf>,
    /// A directory with a CLIP tokenizer, for both encoders. Single files have none.
    pub tokenizer: Option<PathBuf>,
    /// A `scheduler_config.json` or its directory.
    pub scheduler: Option<PathBuf>,
    /// A directory in the diffusers layout from which only settings and tokenizers are taken, for
    /// single files that are not as published.
    pub config: Option<PathBuf>,
    /// LoRA files and their strength.
    pub loras: Vec<(PathBuf, f32)>,
}

/// One text encoder.
pub struct Encoder {
    pub cfg: TextConfig,
    pub weights: Weights,
    pub tokenizer: PromptTokenizer,
}

/// The settings of a model and its open files.
pub struct Model {
    pub unet: UnetConfig,
    pub unet_weights: Weights,
    pub vae: VaeConfig,
    pub vae_weights: Weights,
    /// Missing in the refiner.
    pub text: Option<Encoder>,
    pub text_2: Encoder,
    pub scheduler: SchedulerConfig,
    /// Without a negative prompt, guide away from zeros, not from the empty prompt.
    pub zeros_for_empty: bool,
}

/// How to tell where a part is in a file: its prefix, its naming and a tensor it has there.
fn layouts(part: Part) -> Vec<(&'static str, Naming, &'static str)> {
    let shape = UnetShape {
        layers: 0,
        up_attention: Vec::new(),
    };
    let unet = Naming::Unet(shape);
    let vae = Naming::Vae { levels: 0 };
    let clip = "text_model.embeddings.token_embedding.weight";
    let open = "token_embedding.weight";
    match part {
        Part::Unet => vec![
            (
                "model.diffusion_model.",
                unet.clone(),
                "input_blocks.0.0.weight",
            ),
            ("", unet, "input_blocks.0.0.weight"),
            ("", Naming::Same, "conv_in.weight"),
        ],
        Part::Vae => vec![
            (
                "first_stage_model.",
                vae.clone(),
                "decoder.mid.attn_1.q.weight",
            ),
            ("", vae, "decoder.mid.attn_1.q.weight"),
            ("", Naming::Same, "decoder.conv_in.weight"),
        ],
        Part::Text1 => vec![
            ("conditioner.embedders.0.transformer.", Naming::Same, clip),
            ("", Naming::Same, clip),
        ],
        Part::Text2 => vec![
            ("conditioner.embedders.1.model.", Naming::OpenClip, open),
            // The refiner has only this one.
            ("conditioner.embedders.0.model.", Naming::OpenClip, open),
            ("", Naming::OpenClip, open),
            ("", Naming::Same, clip),
        ],
    }
}

/// The directory of a part in the diffusers layout.
fn folder(part: Part) -> &'static str {
    match part {
        Part::Unet => "unet",
        Part::Text1 => "text_encoder",
        Part::Text2 => "text_encoder_2",
        Part::Vae => "vae",
    }
}

/// An open part: its file, prefix and naming, and its `config.json` if it has one.
struct Found {
    ck: Arc<Checkpoint>,
    prefix: &'static str,
    naming: Naming,
    config: Option<PathBuf>,
}

impl Found {
    fn new(part: Part, ck: Arc<Checkpoint>, config: Option<PathBuf>) -> Result<Self> {
        let mut all = layouts(part).into_iter();
        let found = all.find(|(prefix, _, name)| ck.has(&format!("{prefix}{name}")));
        let (prefix, naming, _) =
            found.with_context(|| format!("{}: no {} of SDXL in it", ck.label(), folder(part)))?;
        Ok(Self {
            ck,
            prefix,
            naming,
            config,
        })
    }

    fn weights(self, naming: Naming, hold: Hold) -> Weights {
        Weights::new(self.ck, self.prefix, naming, hold)
    }

    fn unet_config(&self) -> Result<UnetConfig> {
        if let Some(path) = &self.config {
            return UnetConfig::from_file(path);
        }
        let name = match self.naming {
            Naming::Same => "add_embedding.linear_1.weight",
            _ => "label_emb.0.0.weight",
        };
        let name = format!("{}{name}", self.prefix);
        let shape = match self.ck.has(&name) {
            true => self.ck.shape(&name)?,
            false => bail!("{}: {name} is missing: not an SDXL UNet", self.ck.label()),
        };
        [UnetConfig::base(), UnetConfig::refiner()]
            .into_iter()
            .find(|c| shape == [4 * c.channels[0], c.added])
            .with_context(|| {
                format!(
                    "{}: {name} has shape {shape:?}, which is neither SDXL's nor its refiner's; \
                     the settings are needed",
                    self.ck.label()
                )
            })
    }
}

impl Files {
    /// The file of one part.
    fn find(&self, part: Part, single: Option<&Arc<Checkpoint>>) -> Result<Found> {
        let own = match part {
            Part::Unet => &self.unet,
            Part::Vae => &self.vae,
            Part::Text1 => &self.text_encoder,
            Part::Text2 => &self.text_encoder_2,
        };
        let settings = |dir: &Path| {
            let path = dir.join(folder(part)).join("config.json");
            path.is_file().then_some(path)
        };
        let shared = self.config.as_deref().and_then(settings);
        if let Some(path) = own {
            let dir = if path.is_dir() {
                Some(path.as_path())
            } else {
                path.parent()
            };
            let ck = Arc::new(Checkpoint::open(path)?);
            let found = Found::new(part, ck, None)?;
            // Beside a file of the original layout is no file of settings, or that of another.
            let same = matches!(found.naming, Naming::Same);
            let beside = dir.map(|d| d.join("config.json"));
            let beside = beside.filter(|p| same && p.is_file());
            let config = beside.or(shared);
            return Ok(Found { config, ..found });
        }
        if let Some(ck) = single {
            return Found::new(part, ck.clone(), shared);
        }
        let Some(dir) = &self.model else {
            bail!(
                "no {}: neither a model nor this part is given",
                folder(part)
            );
        };
        let own = dir.join(folder(part));
        ensure!(own.is_dir(), "{}: no {}", dir.display(), folder(part));
        let config = settings(dir).or(shared);
        let ck = Arc::new(Checkpoint::open(&own)?);
        Found::new(part, ck, config)
    }

    /// The UNet, checked, with the modules a LoRA can change.
    #[allow(clippy::type_complexity)]
    fn unet(
        &self,
        single: Option<&Arc<Checkpoint>>,
        hold: Hold,
    ) -> Result<(UnetConfig, Weights, Vec<(String, usize)>)> {
        let found = self.find(Part::Unet, single)?;
        let unet = found.unet_config()?;
        let naming = match found.naming {
            Naming::Unet(_) => Naming::Unet(unet.shape()),
            _ => Naming::Same,
        };
        let weights = found.weights(naming, hold);
        let modules = unet::check(&unet, &weights)?;
        no_others(Part::Unet, &weights)?;
        Ok((unet, weights, modules))
    }

    /// The single file, if the model is one.
    fn single(&self) -> Result<Option<Arc<Checkpoint>>> {
        match &self.model {
            Some(path) if !path.is_dir() => Ok(Some(Arc::new(Checkpoint::open(path)?))),
            _ => Ok(None),
        }
    }

    fn tokenizer(&self, second: bool) -> Result<PromptTokenizer> {
        if let Some(dir) = &self.tokenizer {
            return PromptTokenizer::open(dir, second);
        }
        let folder = if second { "tokenizer_2" } else { "tokenizer" };
        let dirs = [&self.model, &self.config].into_iter().flatten();
        let own = dirs.map(|d| d.join(folder)).find(|d| d.is_dir());
        let own = own.context(
            "no tokenizer: a single file has none, name a directory with vocab.json and merges.txt",
        )?;
        PromptTokenizer::open_own(&own, second)
    }

    fn scheduler(&self, single: Option<&Arc<Checkpoint>>) -> Result<SchedulerConfig> {
        let name = "scheduler_config.json";
        let layout = [&self.model, &self.config].into_iter().flatten();
        let mut layout = layout.map(|d| d.join("scheduler").join(name));
        let path = match &self.scheduler {
            Some(p) if p.is_dir() => Some(p.join(name)),
            Some(p) => Some(p.clone()),
            None => layout.find(|p| p.is_file()),
        };
        let mut c = match path {
            Some(p) => SchedulerConfig::from_file(&p)?,
            None => SchedulerConfig::published(),
        };
        // Notes some single files carry.
        if let Some(ck) = single {
            let edm = ck.names().find(|n| n.starts_with("edm_"));
            ensure!(
                edm.is_none(),
                "{}: models of the EDM kind are not supported",
                ck.label()
            );
            if ck.has("v_pred") {
                c.prediction = Prediction::Velocity;
            }
            if ck.has("ztsnr") {
                c.zero_snr = true;
            }
        }
        Ok(c)
    }
}

/// Tensors the network has no use for mean that it is another network. But some files of the
/// autoencoder have notes of its training beside it.
fn no_others(part: Part, weights: &Weights) -> Result<()> {
    let own = |n: &String| {
        let parts = ["encoder.", "decoder.", "quant_conv.", "post_quant_conv."];
        part != Part::Vae || parts.iter().any(|p| weights.is_in(n, p))
    };
    let unknown: Vec<String> = weights.unused().into_iter().filter(own).collect();
    if let Some(name) = unknown.first() {
        bail!(
            "{} tensors of the {} belong to no part of SDXL's, such as {name}",
            unknown.len(),
            folder(part)
        );
    }
    Ok(())
}

impl Model {
    /// Open the files and check that every tensor needed is there with the right shape. `log`
    /// gets a line for each one that is not used.
    pub fn open(files: &Files, hold: Hold, log: &mut dyn FnMut(&str)) -> Result<Self> {
        let single = files.single()?;
        let single = single.as_ref();

        let (unet, mut unet_weights, changeable) = files.unet(single, hold)?;

        let found = files.find(Part::Vae, single)?;
        let vae = match &found.config {
            Some(path) => VaeConfig::from_file(path)?,
            None => VaeConfig::published(),
        };
        let naming = match found.naming {
            Naming::Vae { .. } => Naming::Vae {
                levels: vae.channels.len(),
            },
            _ => Naming::Same,
        };
        let vae_weights = found.weights(naming, Hold::F32);
        vae::check(&vae, &vae_weights)?;
        no_others(Part::Vae, &vae_weights)?;
        ensure!(
            vae.latent_channels == unet.latent_channels,
            "the autoencoder has {} channels, the UNet {}",
            vae.latent_channels,
            unet.latent_channels
        );

        let encoder = |part: Part| -> Result<Encoder> {
            let found = files.find(part, single)?;
            let cfg = match &found.config {
                Some(path) => text_config(path)?,
                None if part == Part::Text1 => clip_l(),
                None => clip_g(),
            };
            let naming = found.naming.clone();
            let weights = found.weights(naming, hold);
            text::check(&cfg, &weights, part == Part::Text2)?;
            Ok(Encoder {
                tokenizer: files.tokenizer(part == Part::Text2)?,
                cfg,
                weights,
            })
        };
        let mut text_2 = encoder(Part::Text2)?;
        // The UNet tells whether it reads the first one.
        let mut text = None;
        if unet.context != text_2.cfg.hidden_size {
            text = Some(encoder(Part::Text1)?);
        }
        let width = text_2.cfg.hidden_size + text.as_ref().map_or(0, |t| t.cfg.hidden_size);
        ensure!(
            width == unet.context,
            "the text encoders give {width} values per token, the UNet takes {}",
            unet.context
        );
        let sizes = unet.added.checked_sub(text_2.cfg.projection_dim);
        ensure!(
            sizes.is_some_and(|n| n == 6 * unet.size_embed || n == 5 * unet.size_embed),
            "the UNet takes {} added values, of which {} are the pooled text",
            unet.added,
            text_2.cfg.projection_dim
        );

        let texts = text.iter().chain([&text_2]).map(|t| &t.weights);
        for name in texts.chain([&vae_weights]).flat_map(Weights::unused) {
            log(&format!("not used: {name}"));
        }
        if let Some(ck) = single {
            let parts = [
                "model.diffusion_model.",
                "first_stage_model.",
                "conditioner.",
            ];
            let other = |n: &&str| !parts.iter().any(|p| n.starts_with(p));
            for name in ck.unused().into_iter().filter(other) {
                log(&format!("not used: {name}"));
            }
        }

        if !files.loras.is_empty() {
            let mut modules = Modules::new();
            for (name, outputs) in &changeable {
                modules.unet(name, *outputs, &unet.shape());
            }
            if let Some(t) = &text {
                for (name, outputs) in text::modules(&t.cfg) {
                    modules.text(Part::Text1, &name, outputs);
                }
            }
            for (name, outputs) in text::modules(&text_2.cfg) {
                modules.text(Part::Text2, &name, outputs);
            }
            let mut patches = Patches::new();
            for (path, scale) in &files.loras {
                let n = modules.read(path, *scale, &mut patches)?;
                log(&format!("LoRA {}: {n} layers", path.display()));
            }
            let mut take = |part| patches.remove(&part).unwrap_or_default();
            unet_weights.patch(take(Part::Unet))?;
            if let Some(t) = &mut text {
                t.weights.patch(take(Part::Text1))?;
            }
            text_2.weights.patch(take(Part::Text2))?;
        }

        let index = [&files.model, &files.config].into_iter().flatten();
        let index = index
            .map(|d| d.join("model_index.json"))
            .find(|p| p.is_file());
        let mut zeros_for_empty = text.is_some();
        if let Some(path) = index {
            let json = object(&path)?;
            let v = get(&json, "force_zeros_for_empty_prompt").and_then(Value::as_bool);
            zeros_for_empty = v.unwrap_or(true);
        }
        Ok(Self {
            unet,
            unet_weights,
            vae,
            vae_weights,
            text,
            text_2,
            scheduler: files.scheduler(single)?,
            zeros_for_empty,
        })
    }

    /// Open only the UNet.
    pub fn open_unet(files: &Files, hold: Hold) -> Result<(UnetConfig, Weights)> {
        let single = files.single()?;
        let (cfg, weights, _) = files.unet(single.as_ref(), hold)?;
        Ok((cfg, weights))
    }

    /// Whether the UNet is told how beautiful the picture is, as the refiner, and not its size.
    pub fn takes_score(&self) -> bool {
        self.unet.added == self.text_2.cfg.projection_dim + 5 * self.unet.size_embed
    }
}
