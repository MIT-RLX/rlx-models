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

//! LoRA files in the layouts of kohya's trainer (with the block names of diffusers or of the
//! original code) and of diffusers, merged into the weights when these are read.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::checkpoint::Checkpoint;
use crate::names::{UnetShape, unet};
use crate::weights::Part;

/// One low-rank addition to a weight: `up · down`, already scaled.
#[derive(Clone)]
pub struct Patch {
    /// `[outputs, rank]`
    up: Vec<f32>,
    /// `[rank, the rest of the weight]`
    down: Vec<f32>,
    rank: usize,
}

impl Patch {
    /// Values of the weight it is for.
    pub fn size(&self) -> usize {
        self.up.len() / self.rank * (self.down.len() / self.rank)
    }

    /// Add to a weight with this many outputs.
    pub fn apply(&self, weight: &mut [f32], outputs: usize) -> Result<()> {
        let rest = weight.len() / outputs.max(1);
        ensure!(
            self.up.len() == outputs * self.rank && self.down.len() == rest * self.rank,
            "made for a weight of {} x {}, not {outputs} x {rest}",
            self.up.len() / self.rank,
            self.down.len() / self.rank
        );
        weight
            .par_chunks_mut(rest)
            .zip(self.up.par_chunks(self.rank))
            .for_each(|(row, up)| {
                for (&u, down) in up.iter().zip(self.down.chunks_exact(rest)) {
                    row.iter_mut().zip(down).for_each(|(w, d)| *w += u * d);
                }
            });
        Ok(())
    }
}

/// The patches of each network by the name of the module.
pub type Patches = BTreeMap<Part, BTreeMap<String, Vec<Patch>>>;

/// The modules a LoRA can change, by the names they have in LoRA files.
pub struct Modules(HashMap<String, (Part, String, usize)>);

impl Modules {
    pub fn new() -> Self {
        Self(HashMap::new())
    }

    fn insert(&mut self, prefix: &str, name: &str, to: (Part, &str, usize)) {
        let key = format!("{prefix}_{}", name.replace('.', "_"));
        self.0.insert(key, (to.0, to.1.to_string(), to.2));
    }

    /// Add a module of the UNet with this many outputs.
    pub fn unet(&mut self, module: &str, outputs: usize, shape: &UnetShape) {
        let to = (Part::Unet, module, outputs);
        self.insert("unet", module, to);
        self.insert("unet", &unet(module, shape), to);
    }

    /// Add a module of a text encoder.
    pub fn text(&mut self, part: Part, module: &str, outputs: usize) {
        let prefix = if part == Part::Text1 { "te1" } else { "te2" };
        let to = (part, module, outputs);
        self.insert(prefix, module, to);
        // Newer versions of transformers leave the first part out.
        if let Some(short) = module.strip_prefix("text_model.") {
            self.insert(prefix, short, to);
        }
    }

    fn find(&self, module: &str) -> Option<&(Part, String, usize)> {
        let kohya = [
            ("lora_unet_", "unet"),
            ("lora_te1_", "te1"),
            ("lora_te2_", "te2"),
            ("lora_te_", "te1"),
        ];
        let peft = [
            ("unet.", "unet"),
            ("text_encoder.", "te1"),
            ("text_encoder_2.", "te2"),
        ];
        let split = |list: &[(&str, &'static str)]| {
            let one = |(p, part): &(&str, &'static str)| Some((*part, module.strip_prefix(p)?));
            list.iter().find_map(one)
        };
        if let Some((part, name)) = split(&kohya) {
            return self.0.get(&format!("{part}_{name}"));
        }
        let (part, name) = split(&peft).unwrap_or(("unet", module));
        // Older versions of diffusers name the layers after what they do in the attention.
        let mut name = name.replace(".processor", "");
        for (old, new) in [
            (".to_q_lora", ".to_q"),
            (".to_k_lora", ".to_k"),
            (".to_v_lora", ".to_v"),
            (".to_out_lora", ".to_out.0"),
        ] {
            if let Some(head) = name.strip_suffix(old) {
                name = format!("{head}{new}");
            }
        }
        if part != "unet" {
            for (old, new) in [
                (".to_q", ".q_proj"),
                (".to_k", ".k_proj"),
                (".to_v", ".v_proj"),
                (".to_out.0", ".out_proj"),
            ] {
                if let Some(head) = name.strip_suffix(old) {
                    name = format!("{head}{new}");
                }
            }
        }
        self.0.get(&format!("{part}_{}", name.replace('.', "_")))
    }

    /// Read a file and add its patches, `scale` times as strong as they are.
    pub fn read(&self, path: &Path, scale: f32, into: &mut Patches) -> Result<usize> {
        let ck = Checkpoint::open(path)?;
        self.add(&ck, scale, into)
            .with_context(|| format!("LoRA {}", path.display()))
    }

    fn add(&self, ck: &Checkpoint, scale: f32, into: &mut Patches) -> Result<usize> {
        ensure!(scale.is_finite(), "scale {scale}");
        let mut layers: BTreeMap<&str, Layer> = BTreeMap::new();
        for name in ck.names() {
            let (module, role) = split(name)?;
            let layer = layers.entry(module).or_default();
            let slot = match role {
                Role::Down => &mut layer.down,
                Role::Up => &mut layer.up,
                Role::Mid => &mut layer.mid,
                Role::Alpha => &mut layer.alpha,
            };
            ensure!(
                slot.is_none(),
                "{module} has two tensors for the same thing"
            );
            *slot = Some(name);
        }
        ensure!(!layers.is_empty(), "no layers");
        let alphas = Alphas::new(ck.metadata("lora_adapter_metadata"))?;
        let mut unknown = Vec::new();
        for (module, layer) in &layers {
            let Some((part, name, outputs)) = self.find(module) else {
                unknown.push(*module);
                continue;
            };
            let patch = layer
                .patch(ck, *outputs, scale, |rank| alphas.of(*part, name, rank))
                .with_context(|| module.to_string())?;
            let part = into.entry(*part).or_default();
            part.entry(name.clone()).or_default().push(patch);
        }
        ensure!(
            unknown.is_empty(),
            "{} of {} layers are not in this model: {}{}",
            unknown.len(),
            layers.len(),
            unknown[..unknown.len().min(3)].join(", "),
            if unknown.len() > 3 { ", ..." } else { "" }
        );
        Ok(layers.len())
    }
}

enum Role {
    Down,
    Up,
    Mid,
    Alpha,
}

/// The module and the role of a tensor.
fn split(name: &str) -> Result<(&str, Role)> {
    let ends = [
        (".lora_A.weight", Role::Down),
        (".lora_B.weight", Role::Up),
        (".lora_A.default.weight", Role::Down),
        (".lora_B.default.weight", Role::Up),
        (".lora_down.weight", Role::Down),
        (".lora_up.weight", Role::Up),
        (".lora_mid.weight", Role::Mid),
        (".lora_linear_layer.down.weight", Role::Down),
        (".lora_linear_layer.up.weight", Role::Up),
        (".lora.down.weight", Role::Down),
        (".lora.up.weight", Role::Up),
        (".alpha", Role::Alpha),
    ];
    for (end, role) in ends {
        if let Some(module) = name.strip_suffix(end) {
            return Ok((module, role));
        }
    }
    // `to_q_lora.down.weight`: the module keeps its `_lora`.
    if let Some(module) = name.strip_suffix(".down.weight")
        && module.ends_with("_lora")
    {
        return Ok((module, Role::Down));
    }
    if let Some(module) = name.strip_suffix(".up.weight")
        && module.ends_with("_lora")
    {
        return Ok((module, Role::Up));
    }
    bail!("{name} is not of a LoRA this crate can merge (LoHa, LoKr, DoRA and others are not)")
}

#[derive(Default)]
struct Layer<'a> {
    down: Option<&'a str>,
    up: Option<&'a str>,
    mid: Option<&'a str>,
    alpha: Option<&'a str>,
}

impl Layer<'_> {
    fn patch(
        &self,
        ck: &Checkpoint,
        outputs: usize,
        scale: f32,
        default_alpha: impl Fn(usize) -> f32,
    ) -> Result<Patch> {
        let (Some(down), Some(up)) = (self.down, self.up) else {
            bail!("only one half of the layer is there");
        };
        let rank = ck.shape(down)?.first().copied().unwrap_or(0);
        let shape = ck.shape(up)?;
        let up_rank = shape.get(1).copied().unwrap_or(0);
        ensure!(
            rank > 0 && up_rank > 0 && shape[0] == outputs && shape[2..].iter().all(|&d| d == 1),
            "down {:?} and up {shape:?} for {outputs} outputs",
            ck.shape(down)?
        );
        let mut down = ck.floats(down)?;
        ensure!(!down.is_empty(), "down is empty");
        match self.mid {
            None => ensure!(rank == up_rank, "ranks {rank} and {up_rank}"),
            Some(mid) => {
                // A convolution split into 1 x 1, k x k and 1 x 1.
                let shape = ck.shape(mid)?;
                ensure!(
                    shape.len() == 4 && shape[..2] == [up_rank, rank] && !shape.contains(&0),
                    "middle {shape:?} between ranks {up_rank} and {rank}"
                );
                down = through(&ck.floats(mid)?, &down, rank, up_rank);
            }
        }
        let alpha = match self.alpha {
            Some(name) => ck.number(name)?,
            None => default_alpha(rank),
        };
        let k = scale * alpha / rank as f32;
        let mut up = ck.floats(up)?;
        up.iter_mut().for_each(|v| *v *= k);
        Ok(Patch {
            up,
            down,
            rank: up_rank,
        })
    }
}

/// `[a, b, k] · [b, inputs]` as `[a, inputs, k]`.
fn through(mid: &[f32], down: &[f32], b: usize, a: usize) -> Vec<f32> {
    let (inputs, k) = (down.len() / b, mid.len() / (a * b));
    let mut out = vec![0f32; a * inputs * k];
    for (out, mid) in out
        .chunks_exact_mut(inputs * k)
        .zip(mid.chunks_exact(b * k))
    {
        for (mid, down) in mid.chunks_exact(k).zip(down.chunks_exact(inputs)) {
            for (out, d) in out.chunks_exact_mut(k).zip(down) {
                out.iter_mut().zip(mid).for_each(|(o, m)| *o += m * d);
            }
        }
    }
    out
}

/// The strengths newer versions of diffusers note in the header.
struct Alphas(Option<Value>);

impl Alphas {
    fn new(text: Option<&str>) -> Result<Self> {
        let json: Option<Value> = text
            .map(serde_json::from_str)
            .transpose()
            .context("lora_adapter_metadata")?;
        for part in ["unet", "text_encoder", "text_encoder_2"] {
            for key in ["use_dora", "use_rslora"] {
                let on = json.as_ref().and_then(|j| j.get(format!("{part}.{key}")));
                ensure!(
                    on.is_none_or(|v| v != &Value::Bool(true)),
                    "{part}.{key} is not supported"
                );
            }
        }
        Ok(Self(json))
    }

    /// Without a note, the strength is the rank.
    fn of(&self, part: Part, module: &str, rank: usize) -> f32 {
        let part = match part {
            Part::Text1 => "text_encoder",
            Part::Text2 => "text_encoder_2",
            _ => "unet",
        };
        let get = |key: &str| self.0.as_ref()?.get(format!("{part}.{key}"));
        let own = get("alpha_pattern").and_then(|p| {
            let mut all = p.as_object()?.iter();
            let fits = |k: &str| module == k || module.ends_with(&format!(".{k}"));
            all.find(|(k, _)| fits(k))?.1.as_f64()
        });
        own.or_else(|| get("lora_alpha")?.as_f64())
            .map_or(rank as f32, |a| a as f32)
    }
}
