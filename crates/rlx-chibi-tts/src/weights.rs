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
//! Tensors by name, from GGUF or safetensors, in the precision they are stored in.

use std::collections::BTreeMap;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_gguf::{GgmlType, GgufFile, MetaValue};
use rlx_ir::quant::QuantScheme;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Map, Value};

#[derive(Clone, Debug)]
pub enum Data {
    F32(Vec<f32>),
    /// GGUF blocks along the last axis, rows in order.
    Packed(QuantScheme, Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

fn unpack(scheme: QuantScheme, raw: &[u8], count: usize) -> Result<Vec<f32>> {
    match scheme {
        QuantScheme::GgufQ8_0 => rlx_gguf::dequant_q8_0(raw, count),
        QuantScheme::GgufQ4_1 => rlx_gguf::dequant_q4_1(raw, count),
        other => bail!("{other:?} is not supported"),
    }
}

impl Tensor {
    /// The values in f32.
    pub fn floats(&self) -> Result<Vec<f32>> {
        match &self.data {
            Data::F32(values) => Ok(values.clone()),
            Data::Packed(scheme, raw) => unpack(*scheme, raw, self.shape.iter().product()),
        }
    }

    /// Rows `from..to` of a matrix. A packed row is made of whole blocks.
    pub fn rows(&self, from: usize, to: usize) -> Tensor {
        let (all, width) = (self.shape[0], self.shape[1]);
        let data = match &self.data {
            Data::F32(values) => Data::F32(values[from * width..to * width].to_vec()),
            Data::Packed(scheme, raw) => {
                let row = raw.len() / all;
                Data::Packed(*scheme, raw[from * row..to * row].to_vec())
            }
        };
        Tensor {
            shape: vec![to - from, width],
            data,
        }
    }

    /// Add row `index` of an embedding table to `out`.
    pub fn add_row(&self, index: usize, out: &mut [f32]) -> Result<()> {
        let row = self.rows(index, index + 1).floats()?;
        out.iter_mut().zip(row).for_each(|(o, v)| *o += v);
        Ok(())
    }
}

/// How a tensor may be stored, and how the graphs want it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// In f32 in every file.
    Plain,
    /// A matrix or table that may be packed.
    Matrix,
    /// A 1-D convolution `[out, in, taps]`, used as a matrix `[out, (tap, in)]`, which is how
    /// a GGUF file holds it.
    Convolution,
    /// A depthwise convolution `[channels, 1, taps]`, used as `[taps, channels]`.
    Depthwise,
}

/// Names and shapes a network reads, in the terms of `model.safetensors`.
#[derive(Clone, Debug, Default)]
pub struct Manifest(Vec<(String, Vec<usize>, Kind)>);

impl Manifest {
    pub fn plain(&mut self, name: &str, shape: &[usize]) {
        self.0.push((name.into(), shape.to_vec(), Kind::Plain));
    }

    pub fn matrix(&mut self, name: &str, shape: [usize; 2]) {
        self.0.push((name.into(), shape.to_vec(), Kind::Matrix));
    }

    /// Weight `[output, input]` and bias of a linear layer.
    pub fn linear(&mut self, name: &str, input: usize, output: usize) {
        self.matrix(&format!("{name}.weight"), [output, input]);
        self.plain(&format!("{name}.bias"), &[output]);
    }

    /// Weight and bias of a layer norm.
    pub fn norm(&mut self, name: &str, size: usize) {
        self.plain(&format!("{name}.weight"), &[size]);
        self.plain(&format!("{name}.bias"), &[size]);
    }

    pub fn convolution(&mut self, name: &str, shape: [usize; 3]) {
        let weight = format!("{name}.weight");
        self.0.push((weight, shape.to_vec(), Kind::Convolution));
        self.plain(&format!("{name}.bias"), &shape[..1]);
    }

    pub fn depthwise(&mut self, name: &str, channels: usize, taps: usize) {
        let weight = format!("{name}.weight");
        self.0
            .push((weight, vec![channels, 1, taps], Kind::Depthwise));
        self.plain(&format!("{name}.bias"), &[channels]);
    }
}

#[derive(Clone, Debug, Default)]
pub struct Weights(BTreeMap<String, Tensor>);

/// `from[i, j]` of a `[rows, columns]` matrix as `[columns, rows]`.
pub fn transposed(from: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(from.len());
    for j in 0..columns {
        out.extend((0..rows).map(|i| from[i * columns + j]));
    }
    out
}

impl Weights {
    pub fn insert(&mut self, name: &str, shape: Vec<usize>, data: Vec<f32>) -> Result<()> {
        ensure!(
            shape.iter().product::<usize>() == data.len(),
            "{name}: {} values for the shape {shape:?}",
            data.len()
        );
        let data = Data::F32(data);
        self.0.insert(name.into(), Tensor { shape, data });
        Ok(())
    }

    pub fn safetensors(bytes: &[u8]) -> Result<Self> {
        let file = SafeTensors::deserialize(bytes)?;
        let mut out = Self::default();
        for (name, view) in file.tensors() {
            ensure!(
                view.dtype() == Dtype::F32,
                "{name}: {:?} is not supported",
                view.dtype()
            );
            let values = view.data().as_chunks::<4>().0.iter();
            let values = values.map(|b| f32::from_le_bytes(*b));
            out.insert(&name, view.shape().to_vec(), values.collect())?;
        }
        Ok(out)
    }

    pub fn gguf(file: &GgufFile) -> Result<Self> {
        let mut out = Self::default();
        for (name, tensor) in &file.tensors {
            let raw = file.tensor_bytes(tensor)?;
            // rlx-gguf panics on floats that are not aligned
            ensure!(
                raw.as_ptr().cast::<f32>().is_aligned(),
                "{name}: the offset {} is not aligned",
                tensor.offset
            );
            // GGUF lists the innermost dimension first
            let shape: Vec<usize> = tensor.shape.iter().rev().copied().collect();
            let packed = |scheme| {
                let whole = shape.len() == 2 && shape[1].is_multiple_of(32);
                ensure!(whole, "{name}: {shape:?} does not hold whole blocks");
                Ok(Data::Packed(scheme, raw.to_vec()))
            };
            let data = match tensor.dtype {
                GgmlType::Q8_0 => packed(QuantScheme::GgufQ8_0)?,
                GgmlType::Q4_1 => packed(QuantScheme::GgufQ4_1)?,
                other @ (GgmlType::F32 | GgmlType::F16) => {
                    let count = tensor.n_elements();
                    Data::F32(rlx_gguf::dequant_typed(other, raw, count, name)?)
                }
                other => bail!("{name}: {other:?} is not supported"),
            };
            out.0.insert(name.clone(), Tensor { shape, data });
        }
        Ok(out)
    }

    /// An error if there are fewer tensors than `layers`: a damaged setting is noticed before the
    /// names of all their tensors are made.
    pub fn check_layers(&self, layers: usize) -> Result<()> {
        ensure!(
            layers <= self.0.len(),
            "no tensors for the {layers} layers in the settings: the file has {}",
            self.0.len()
        );
        Ok(())
    }

    /// Exactly the tensors of `manifest`: a missing, misshapen or unknown one is an error.
    pub fn take(mut self, manifest: &Manifest) -> Result<Self> {
        let mut out = Self::default();
        for (name, want, kind) in &manifest.0 {
            let found = self.0.remove(name);
            let mut tensor = found.with_context(|| format!("no tensor {name}"))?;
            // the shape in a GGUF file, when that is another
            let other = match kind {
                Kind::Convolution => vec![want[0], want[1] * want[2]],
                Kind::Depthwise => vec![want[0], want[2]],
                _ => want.clone(),
            };
            ensure!(
                tensor.shape == *want || tensor.shape == other,
                "{name}: expected {want:?}, got {:?}",
                tensor.shape
            );
            let float = matches!(tensor.data, Data::F32(_));
            ensure!(
                float || matches!(kind, Kind::Matrix | Kind::Convolution),
                "{name} must be stored as float32"
            );
            if let Data::F32(values) = &mut tensor.data {
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "{name} has a value that is not finite"
                );
                if *kind == Kind::Convolution && tensor.shape.len() == 3 {
                    let (inputs, taps) = (want[1], want[2]);
                    let rows = values.chunks_exact(inputs * taps);
                    *values = rows.flat_map(|r| transposed(r, inputs, taps)).collect();
                } else if *kind == Kind::Depthwise {
                    *values = transposed(values, want[0], want[2]);
                }
            }
            tensor.shape = match kind {
                Kind::Depthwise => vec![want[2], want[0]],
                _ => other,
            };
            out.0.insert(name.clone(), tensor);
        }
        let extra: Vec<&String> = self.0.keys().take(4).collect();
        ensure!(
            extra.is_empty(),
            "{} tensors do not belong to this model, e.g. {extra:?}",
            self.0.len()
        );
        Ok(out)
    }

    /// A tensor the manifest has checked.
    pub(crate) fn get(&self, name: &str) -> &Tensor {
        &self.0[name]
    }
}

fn json(value: &MetaValue) -> Value {
    match value {
        MetaValue::U8(v) => (*v).into(),
        MetaValue::I8(v) => (*v).into(),
        MetaValue::U16(v) => (*v).into(),
        MetaValue::I16(v) => (*v).into(),
        MetaValue::U32(v) => (*v).into(),
        MetaValue::I32(v) => (*v).into(),
        MetaValue::U64(v) => (*v).into(),
        MetaValue::I64(v) => (*v).into(),
        MetaValue::F32(v) => (*v).into(),
        MetaValue::F64(v) => (*v).into(),
        MetaValue::Bool(v) => (*v).into(),
        MetaValue::String(v) => v.as_str().into(),
        MetaValue::Array(v) => v.iter().map(json).collect(),
    }
}

/// The settings of a GGUF file of `architecture`, laid out as in `config.json`.
pub fn settings(file: &GgufFile, architecture: &str) -> Result<Value> {
    let text = |name: &str| file.metadata.get(name).and_then(MetaValue::as_str);
    let found = text("general.architecture").unwrap_or("nothing");
    ensure!(
        found == architecture,
        "the file holds {found}, not {architecture}"
    );
    let layout = file.metadata.get("chibi.layout").and_then(|v| v.as_u32());
    ensure!(
        layout == Some(2),
        "GGUF layout {layout:?} is not supported, only 2"
    );
    let mut out = Map::new();
    let prefix = format!("{architecture}.");
    for (name, value) in &file.metadata {
        let Some(name) = name.strip_prefix(&prefix) else {
            continue;
        };
        match name.split_once('.') {
            None => {
                out.insert(name.into(), json(value));
            }
            Some((group, name)) => {
                let group = out.entry(group).or_insert_with(|| Map::new().into());
                let group = group.as_object_mut();
                let group = group.ok_or_else(|| anyhow!("{name}: a group and a value"))?;
                group.insert(name.into(), json(value));
            }
        }
    }
    out.insert("model".into(), architecture.into());
    Ok(out.into())
}
