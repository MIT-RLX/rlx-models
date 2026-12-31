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

//! A checkpoint on disk, checked against its config before anything is built. Tensors are
//! read one at a time, when a graph is compiled.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_core::weight_map::transpose_2d;

use crate::config::{FEATURES, ModelConfig, TokenizerConfig};
use crate::graph::SECOND_HEADS;

/// A tensor the graphs read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Spec {
    /// As stored.
    pub shape: Vec<usize>,
    /// A linear layer's, stored as `[out, in]` and used as `[in, out]`.
    pub transpose: bool,
}

/// What a checkpoint must hold.
#[derive(Default)]
pub(crate) struct Manifest {
    pub used: BTreeMap<String, Spec>,
    /// Name, shape and why no graph reads it.
    pub unused: Vec<(String, Vec<usize>, &'static str)>,
    /// Rotary frequencies, a copy per layer, and how many there are.
    rotary: Vec<(String, usize)>,
}

impl Manifest {
    fn plain(&mut self, name: String, shape: &[usize]) {
        let shape = shape.to_vec();
        let transpose = false;
        self.used.insert(name, Spec { shape, transpose });
    }

    fn linear(&mut self, name: &str, from: usize, to: usize, bias: bool) {
        let shape = vec![to, from];
        let transpose = true;
        let spec = Spec { shape, transpose };
        self.used.insert(format!("{name}.weight"), spec);
        if bias {
            self.plain(format!("{name}.bias"), &[to]);
        }
    }

    fn attention(&mut self, name: &str, d: usize, heads: usize) {
        for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            self.linear(&format!("{name}.{p}"), d, d, true);
        }
        let rotary = format!("{name}.rotary.inv_freq");
        self.rotary.push((rotary, d / heads / 2));
    }

    fn block(&mut self, name: &str, d: usize, heads: usize, ff: usize) {
        self.plain(format!("{name}.norm1.weight"), &[d]);
        self.plain(format!("{name}.norm2.weight"), &[d]);
        self.attention(&format!("{name}.self_attn"), d, heads);
        self.linear(&format!("{name}.ffn.w1"), d, ff, false);
        self.linear(&format!("{name}.ffn.w3"), d, ff, false);
        self.linear(&format!("{name}.ffn.w2"), ff, d, false);
    }

    pub fn tokenizer(c: &TokenizerConfig) -> Self {
        let mut m = Self::default();
        let (d, bits) = (c.d_model, c.code_bits());
        m.linear("embed", FEATURES, d, true);
        m.linear("quant_embed", d, bits, true);
        m.linear("post_quant_embed", bits, d, true);
        m.linear("head", d, FEATURES, true);
        for (stack, layers) in [("encoder", c.n_enc_layers), ("decoder", c.n_dec_layers)] {
            for i in 0..layers - 1 {
                m.block(&format!("{stack}.{i}"), d, c.n_heads, c.ff_dim);
            }
        }
        let coarse = "reconstructs from s1 alone, for the training loss";
        let basis = "powers of two for the training metrics";
        m.unused = vec![
            (
                "post_quant_embed_pre.weight".into(),
                vec![d, c.s1_bits],
                coarse,
            ),
            ("post_quant_embed_pre.bias".into(), vec![d], coarse),
            ("tokenizer.bsq.basis".into(), vec![bits], basis),
            (
                "tokenizer.bsq.group_basis".into(),
                vec![c.group_size],
                basis,
            ),
        ];
        m
    }

    pub fn model(c: &ModelConfig) -> Self {
        let mut m = Self::default();
        let (d, vocab) = (c.d_model, c.vocab());
        m.plain("embedding.emb_s1.weight".into(), &[vocab, d]);
        m.plain("embedding.emb_s2.weight".into(), &[vocab, d]);
        m.linear("embedding.fusion_proj", 2 * d, d, true);
        for (_, table, rows) in crate::graph::TIME_TABLES {
            m.plain(c.time_table(table), &[rows, d]);
        }
        for i in 0..c.n_layers {
            m.block(&format!("transformer.{i}"), d, c.n_heads, c.ff_dim);
        }
        m.plain("norm.weight".into(), &[d]);
        m.attention("dep_layer.cross_attn", d, SECOND_HEADS);
        if let Some((name, n)) = m.rotary.pop() {
            let why = "its only query is at position 0, which rotates nothing";
            m.unused.push((name, vec![n], why));
        }
        m.plain("dep_layer.norm.weight".into(), &[d]);
        m.linear("head.proj_s1", d, vocab, true);
        m.linear("head.proj_s2", d, vocab, true);
        m
    }
}

impl ModelConfig {
    /// Checkpoint name of a time table.
    pub(crate) fn time_table(&self, name: &str) -> String {
        let inner = if self.learn_te { "" } else { "emb." };
        format!("time_emb.{name}_embed.{inner}weight")
    }
}

/// Two models in one process must not share weights by name.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A checked checkpoint.
pub(crate) struct Weights {
    file: SafetensorsCheckpoint,
    specs: BTreeMap<String, Spec>,
    /// Rotary frequencies of every layer.
    pub frequencies: Vec<f32>,
    /// Name of this checkpoint's weights among those that graphs share.
    pub scope: String,
}

impl Weights {
    /// A folder with `model.safetensors`, or such a file. A missing, misshapen or unknown
    /// tensor is an error.
    pub fn open(path: &Path, manifest: Manifest) -> Result<Self> {
        let file = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_path_buf()
        };
        let checkpoint = SafetensorsCheckpoint::open_file(&file)
            .with_context(|| format!("opening {}", file.display()))?;
        Self::check(checkpoint, manifest).with_context(|| format!("checking {}", file.display()))
    }

    pub fn from_bytes(bytes: Vec<u8>, manifest: Manifest) -> Result<Self> {
        let files = vec![("model.safetensors".to_string(), bytes)];
        Self::check(SafetensorsCheckpoint::from_bytes(files)?, manifest)
    }

    fn check(file: SafetensorsCheckpoint, manifest: Manifest) -> Result<Self> {
        let mut wanted: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (name, spec) in &manifest.used {
            wanted.insert(name, spec.shape.clone());
        }
        for (name, shape, _) in &manifest.unused {
            wanted.insert(name, shape.clone());
        }
        for (name, n) in &manifest.rotary {
            wanted.insert(name, vec![*n]);
        }
        let mut extra: Vec<&str> = file.keys().filter(|k| !wanted.contains_key(k)).collect();
        extra.sort_unstable();
        ensure!(
            extra.is_empty(),
            "{} tensors do not belong to this model, e.g. {:?}",
            extra.len(),
            &extra[..extra.len().min(4)]
        );
        for (name, want) in &wanted {
            let got = file.shape_of(name);
            let got = got.with_context(|| format!("the checkpoint has no tensor {name}"))?;
            ensure!(&got == want, "{name}: expected {want:?}, got {got:?}");
        }
        let mut frequencies: Vec<f32> = vec![];
        for (name, _) in &manifest.rotary {
            let (f, _) = file.load_tensor_f32(name)?;
            ensure!(f.iter().all(|v| v.is_finite()), "{name} is not finite");
            if frequencies.is_empty() {
                frequencies = f;
            } else {
                ensure!(f == frequencies, "{name} differs from the first layer's");
            }
        }
        Ok(Self {
            file,
            specs: manifest.used,
            frequencies,
            scope: format!("rlx-kronos-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)),
        })
    }

    /// Shape of `name` as the graphs use it.
    pub fn shape(&self, name: &str) -> Vec<usize> {
        let spec = &self.specs[name];
        let mut shape = spec.shape.clone();
        if spec.transpose {
            shape.reverse();
        }
        shape
    }

    /// Values of `name` as the graphs use them.
    pub fn load(&self, name: &str) -> Result<Vec<f32>> {
        let (data, shape) = self.file.load_tensor_f32(name)?;
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "{name} holds a non-finite value"
        );
        Ok(if self.specs[name].transpose {
            transpose_2d(&data, shape[0], shape[1])
        } else {
            data
        })
    }
}
