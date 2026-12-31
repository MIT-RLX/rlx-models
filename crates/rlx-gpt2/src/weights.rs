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

//! A checkpoint on disk, checked against the config before anything is built.
//!
//! Tensors go by their names without the `transformer.` / `model.decoder.` /
//! `decoder.` prefix some files have. They are read one at a time, when a graph
//! is compiled, so the host never holds a second copy of the model.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use rlx_core::weight_map::transpose_2d;
use rlx_flow::WeightSource;
use rlx_flow::formats::SafetensorsSource;
use rlx_torch_ckpt::PtModel;

use crate::config::{Arch, Gpt2Config};

/// A tensor the graphs read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Spec {
    /// As stored.
    pub shape: Vec<usize>,
    /// Stored as `[out, in]` (or `[vocab, width]`), used the other way round.
    pub transpose: bool,
}

pub(crate) const HEAD: &str = "lm_head.weight";

impl Gpt2Config {
    pub(crate) fn embedding(&self) -> &'static str {
        match self.arch {
            Arch::Gpt2 => "wte.weight",
            Arch::Opt => "embed_tokens.weight",
        }
    }

    pub(crate) fn positions(&self) -> &'static str {
        match self.arch {
            Arch::Gpt2 => "wpe.weight",
            Arch::Opt => "embed_positions.weight",
        }
    }

    /// Every tensor of such a model.
    pub(crate) fn tensors(&self) -> BTreeMap<String, Spec> {
        let (d, e, f) = (self.hidden_size, self.embed_dim, self.ffn_dim);
        let mut m = BTreeMap::new();
        let mut put = |name: String, shape: &[usize], transpose: bool| {
            let shape = shape.to_vec();
            m.insert(name, Spec { shape, transpose });
        };
        put(self.embedding().into(), &[self.vocab_size, e], true);
        let rows = self.max_positions + self.position_offset;
        put(self.positions().into(), &[rows, d], false);
        if !self.tied {
            put(HEAD.into(), &[self.vocab_size, e], true);
        }
        if self.projects() {
            put("project_in.weight".into(), &[d, e], true);
            put("project_out.weight".into(), &[e, d], true);
        }
        let mut norms = vec![];
        let (mut linears, layer) = (vec![], self.layer_prefix());
        for i in 0..self.num_layers {
            let p = format!("{layer}.{i}");
            match self.arch {
                Arch::Gpt2 => {
                    norms.extend([format!("{p}.ln_1"), format!("{p}.ln_2")]);
                    linears.extend([
                        (format!("{p}.attn.c_attn"), d, 3 * d),
                        (format!("{p}.attn.c_proj"), d, d),
                        (format!("{p}.mlp.c_fc"), d, f),
                        (format!("{p}.mlp.c_proj"), f, d),
                    ]);
                }
                Arch::Opt => {
                    let names = ["self_attn_layer_norm", "final_layer_norm"];
                    norms.extend(names.map(|n| format!("{p}.{n}")));
                    let att = ["q_proj", "k_proj", "v_proj", "out_proj"];
                    linears.extend(att.map(|n| (format!("{p}.self_attn.{n}"), d, d)));
                    linears.push((format!("{p}.fc1"), d, f));
                    linears.push((format!("{p}.fc2"), f, d));
                }
            }
        }
        if self.final_norm {
            norms.push(self.final_norm_name().into());
        }
        if self.norm_affine {
            for n in norms {
                put(format!("{n}.weight"), &[d], false);
                put(format!("{n}.bias"), &[d], false);
            }
        }
        for (n, from, to) in linears {
            // GPT-2's Conv1D stores [in, out], a Linear [out, in]
            match self.arch {
                Arch::Gpt2 => put(format!("{n}.weight"), &[from, to], false),
                Arch::Opt => put(format!("{n}.weight"), &[to, from], true),
            }
            if self.bias {
                put(format!("{n}.bias"), &[to], false);
            }
        }
        m
    }

    pub(crate) fn layer_prefix(&self) -> &'static str {
        match self.arch {
            Arch::Gpt2 => "h",
            Arch::Opt => "layers",
        }
    }

    pub(crate) fn final_norm_name(&self) -> &'static str {
        match self.arch {
            Arch::Gpt2 => "ln_f",
            Arch::Opt => "final_layer_norm",
        }
    }

    /// The stored name without its prefix.
    fn canonical<'a>(&self, stored: &'a str) -> &'a str {
        let prefixes: &[&str] = match self.arch {
            Arch::Gpt2 => &["transformer."],
            Arch::Opt => &["model.decoder.", "decoder."],
        };
        prefixes
            .iter()
            .find_map(|p| stored.strip_prefix(p))
            .unwrap_or(stored)
    }

    /// Why a tensor that is not in [`Self::tensors`] may be left unread.
    fn unused_reason(&self, name: &str) -> Option<&'static str> {
        if name == HEAD && self.tied {
            return Some("tied: equal to the token embedding, which is used instead");
        }
        let (layer, rest) = name.strip_prefix("h.")?.split_once('.')?;
        let known =
            self.arch == Arch::Gpt2 && layer.parse::<usize>().is_ok_and(|i| i < self.num_layers);
        match rest {
            "attn.bias" if known => Some("causal mask buffer; the graph makes its own"),
            "attn.masked_bias" if known => Some("fill value of the causal mask buffer"),
            _ => None,
        }
    }
}

enum Files {
    Safetensors(Box<SafetensorsSource>),
    Torch(Vec<PtModel>),
}

/// A checked checkpoint.
pub(crate) struct Weights {
    files: Files,
    /// Name without prefix → name in the file.
    stored: HashMap<String, String>,
    specs: BTreeMap<String, Spec>,
    /// `(name in the file, reason)`.
    pub unused: Vec<(String, &'static str)>,
}

fn torch_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v = vec![];
    for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let p = e?.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("pytorch_model") && name.ends_with(".bin") {
            v.push(p);
        }
    }
    v.sort();
    Ok(v)
}

fn has_extension(p: &Path, wanted: &str) -> bool {
    p.extension().is_some_and(|e| e == wanted)
}

impl Weights {
    /// A directory (`*.safetensors`, else `pytorch_model*.bin`, sharded or not)
    /// or one such file. Fails on a missing, misshapen or unknown tensor.
    pub fn open(path: &Path, cfg: &Gpt2Config) -> Result<Self> {
        let files = if path.is_dir() {
            let safetensors = std::fs::read_dir(path)?
                .filter_map(|e| e.ok())
                .any(|e| has_extension(&e.path(), "safetensors"));
            if safetensors {
                Files::Safetensors(Box::new(SafetensorsSource::open(path)?))
            } else {
                let bins = torch_files(path)?;
                ensure!(
                    !bins.is_empty(),
                    "{}: no *.safetensors or pytorch_model*.bin",
                    path.display()
                );
                Files::Torch(
                    bins.iter()
                        .map(|p| PtModel::open(p))
                        .collect::<Result<_>>()?,
                )
            }
        } else if has_extension(path, "safetensors") {
            Files::Safetensors(Box::new(SafetensorsSource::open(path)?))
        } else if has_extension(path, "bin") {
            Files::Torch(vec![PtModel::open(path)?])
        } else {
            bail!(
                "{}: expected a checkpoint directory, .safetensors or .bin",
                path.display()
            );
        };
        let mut w = Self {
            files,
            stored: HashMap::new(),
            specs: cfg.tensors(),
            unused: vec![],
        };
        w.check(cfg)
            .with_context(|| format!("checking {}", path.display()))?;
        Ok(w)
    }

    fn check(&mut self, cfg: &Gpt2Config) -> Result<()> {
        let mut names = match &self.files {
            Files::Safetensors(s) => s.keys(),
            Files::Torch(m) => m.iter().flat_map(PtModel::names).collect(),
        };
        names.sort();
        let mut unknown = vec![];
        let mut head = None;
        for name in names {
            let c = cfg.canonical(&name);
            if self.specs.contains_key(c) {
                if let Some(other) = self.stored.insert(c.to_string(), name.clone()) {
                    bail!("both {other} and {name} are {c}");
                }
            } else if let Some(reason) = cfg.unused_reason(c) {
                if c == HEAD {
                    head = Some(name.clone());
                }
                self.unused.push((name, reason));
            } else {
                unknown.push(name);
            }
        }
        ensure!(
            unknown.is_empty(),
            "{} tensors do not belong to this model, e.g. {:?}",
            unknown.len(),
            &unknown[..unknown.len().min(4)]
        );
        for (name, spec) in &self.specs {
            let stored = self.stored.get(name);
            let stored = stored.with_context(|| format!("missing tensor {name}"))?;
            let got = self.shape(stored).context("tensor without a shape")?;
            ensure!(
                got == spec.shape,
                "{stored}: expected {:?}, got {got:?}",
                spec.shape
            );
        }
        if let Some(head) = head {
            let embedding = self.stored[cfg.embedding()].clone();
            ensure!(
                self.read(&head)? == self.read(&embedding)?,
                "{head} differs from {embedding}, but the config ties them \
                 (tie_word_embeddings)"
            );
        }
        Ok(())
    }

    fn shape(&self, stored: &str) -> Option<Vec<usize>> {
        match &self.files {
            Files::Safetensors(s) => s.info(stored).map(|(_, s)| s.to_vec()),
            Files::Torch(m) => m
                .iter()
                .find_map(|m| m.shape_of(stored))
                .map(<[usize]>::to_vec),
        }
    }

    fn read(&mut self, stored: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match &mut self.files {
            Files::Safetensors(s) => s.take(stored, false),
            Files::Torch(m) => {
                let m = m.iter().find(|m| m.shape_of(stored).is_some());
                let t = m
                    .with_context(|| format!("missing tensor {stored}"))?
                    .tensor(stored)?;
                Ok((t.data, t.shape))
            }
        }
    }

    /// Tensor `name` as the graphs use it.
    pub fn load(&mut self, name: &str) -> Result<Vec<f32>> {
        let transpose = self.specs.get(name).is_some_and(|s| s.transpose);
        let stored = self.stored.get(name).cloned();
        let stored = stored.with_context(|| format!("unknown tensor {name}"))?;
        let (data, shape) = self.read(&stored)?;
        Ok(if transpose {
            transpose_2d(&data, shape[0], shape[1])
        } else {
            data
        })
    }
}
