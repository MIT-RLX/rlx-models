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

//! Checkpoint tensors by name, from GGUF or safetensors, in the precision they are stored in.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, anyhow, bail};
use half::bf16;
use rlx_gguf::{GgmlType, GgufFile};
use rlx_ir::quant::QuantScheme;
use safetensors::{Dtype, SafeTensors};

/// Values as the file stores them.
#[derive(Debug, Clone)]
pub enum Data {
    F32(Vec<f32>),
    Bf16(Vec<bf16>),
    /// GGUF blocks, rows in order.
    Packed(QuantScheme, Vec<u8>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    /// The values in f32.
    pub fn f32(&self) -> Result<Vec<f32>> {
        match &self.data {
            Data::F32(v) => Ok(v.clone()),
            Data::Bf16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            Data::Packed(scheme, raw) => {
                let n = self.shape.iter().product();
                match scheme {
                    QuantScheme::GgufQ8_0 => rlx_gguf::dequant_q8_0(raw, n),
                    QuantScheme::GgufQ4K => rlx_gguf::dequant_q4_k(raw, n),
                    other => bail!("{other:?} is not supported"),
                }
                .map_err(|e| anyhow!("{e}"))
            }
        }
    }
}

pub struct Weights {
    tensors: BTreeMap<String, Tensor>,
    used: RefCell<BTreeSet<String>>,
}

/// The names other exports of these models use, in the ones used here.
fn canonical(name: &str) -> String {
    name.replace(
        "flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight",
        "flow_lm.speaker_proj_weight",
    )
    .replace(
        "flow_lm.condition_provider.conditioners.transcript_in_segment.",
        "flow_lm.conditioner.",
    )
    .replace("flow_lm.backbone.", "flow_lm.transformer.")
    .replace("flow_lm.flow.", "flow_lm.flow_net.")
    .replace("mimi.model.", "mimi.")
    .replace(".output_projs.", ".output_proj.")
}

/// Why a tensor is not read, when there is a reason.
pub fn unused_reason(name: &str) -> Option<&'static str> {
    if name.contains(".w_s_t.") {
        Some("the training loss's weighting network")
    } else if name.ends_with(".learnt_padding") {
        Some("stands in for an absent condition; every condition is given")
    } else if name.starts_with("mimi.encoder")
        || name.starts_with("mimi.downsample.")
        || name.starts_with("mimi.quantizer.")
        || name.starts_with("speaker_mimi")
        || name.starts_with("mimi_speaker")
    {
        Some("the encoder side of a codec, for cloning a voice from audio")
    } else {
        None
    }
}

impl Weights {
    /// From a `.gguf` or `.safetensors` file's bytes, told apart by their content.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let tensors = if bytes.starts_with(b"GGUF") {
            Self::gguf(bytes)?
        } else {
            Self::safetensors(bytes)?
        };
        Ok(Self {
            tensors,
            used: RefCell::default(),
        })
    }

    fn gguf(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
        // The header only: the file may be large and is already in memory.
        let file = GgufFile::header_from_bytes(bytes).map_err(|e| anyhow!("gguf: {e}"))?;
        let mut out = BTreeMap::new();
        for t in file.tensors.values() {
            let n = t.n_elements();
            let start = (file.data_offset() + t.offset) as usize;
            let raw = rlx_gguf::bytes_for_public(t.dtype, n)
                .and_then(|len| bytes.get(start..start.checked_add(len)?))
                .ok_or_else(|| anyhow!("{} runs past the end of the file", t.name))?;
            // GGUF lists the innermost dimension first.
            let shape: Vec<usize> = t.shape.iter().rev().copied().collect();
            let packed = |scheme| Data::Packed(scheme, raw.to_vec());
            let data = match t.dtype {
                GgmlType::BF16 => Data::Bf16(read_bf16(raw)),
                GgmlType::Q8_0 if shape.len() == 2 => packed(QuantScheme::GgufQ8_0),
                GgmlType::Q4K if shape.len() == 2 => packed(QuantScheme::GgufQ4K),
                other => Data::F32(
                    rlx_gguf::dequant_typed(other, raw, n, &t.name).map_err(|e| anyhow!("{e}"))?,
                ),
            };
            out.insert(canonical(&t.name), Tensor { shape, data });
        }
        Ok(out)
    }

    fn safetensors(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
        let file = SafeTensors::deserialize(bytes).context("safetensors")?;
        let mut out = BTreeMap::new();
        for (name, view) in file.tensors() {
            let raw = view.data();
            let data = match view.dtype() {
                Dtype::F32 => Data::F32(read_f32(raw)),
                Dtype::BF16 => Data::Bf16(read_bf16(raw)),
                Dtype::F16 => Data::F32(
                    raw.chunks_exact(2)
                        .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                        .collect(),
                ),
                other => bail!("{name}: {other:?} is not supported"),
            };
            let shape = view.shape().to_vec();
            out.insert(canonical(&name), Tensor { shape, data });
        }
        Ok(out)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The shape of `name`, when the checkpoint has it.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    /// The tensor `name`, which must have `shape`.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<&Tensor> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("the checkpoint has no {name}"))?;
        if t.shape != shape {
            bail!("{name} is {:?}, the config asks for {shape:?}", t.shape);
        }
        self.used.borrow_mut().insert(name.to_string());
        Ok(t)
    }

    /// [`Self::get`] in f32.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.get(name, shape)?
            .f32()
            .with_context(|| name.to_string())
    }

    /// Check that every tensor was read or has a known reason not to be.
    pub fn check_all_used(&self) -> Result<()> {
        let used = self.used.borrow();
        let left: Vec<&String> = self
            .tensors
            .keys()
            .filter(|k| !used.contains(*k) && unused_reason(k).is_none())
            .collect();
        if !left.is_empty() {
            bail!("the checkpoint has tensors this model does not know: {left:?}");
        }
        Ok(())
    }

    /// Tensors not read, with the reason.
    pub fn unused(&self) -> Vec<(String, &'static str)> {
        let used = self.used.borrow();
        self.tensors
            .keys()
            .filter(|k| !used.contains(*k))
            .map(|k| (k.clone(), unused_reason(k).unwrap_or("unknown")))
            .collect()
    }

    /// Drop the tensors `keep` does not want.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.tensors.retain(|k, _| keep(k));
    }
}

pub fn read_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn read_bf16(raw: &[u8]) -> Vec<bf16> {
    raw.chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]))
        .collect()
}
