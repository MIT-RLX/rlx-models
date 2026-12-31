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

//! Weights out of an ONNX file: its tensors, and the names of those the exporter renamed.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};

use crate::weights::Weights;

/// Fields of a protobuf message.
struct Fields<'a>(&'a [u8]);

enum Field<'a> {
    Number(u64),
    Bytes(&'a [u8]),
}

impl<'a> Fields<'a> {
    fn number(&mut self) -> Result<u64> {
        let mut out = 0u64;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = self.0.split_first().context("the ONNX file is cut short")?;
            self.0 = rest;
            out |= ((byte & 0x7f) as u64) << shift;
            if byte < 0x80 {
                return Ok(out);
            }
        }
        bail!("not an ONNX file")
    }

    fn bytes(&mut self, size: usize) -> Result<&'a [u8]> {
        ensure!(size <= self.0.len(), "the ONNX file is cut short");
        let (out, rest) = self.0.split_at(size);
        self.0 = rest;
        Ok(out)
    }

    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.number()?;
        let field = match key & 7 {
            0 => Field::Number(self.number()?),
            1 => Field::Bytes(self.bytes(8)?),
            2 => {
                let size = self.number()? as usize;
                Field::Bytes(self.bytes(size)?)
            }
            5 => Field::Bytes(self.bytes(4)?),
            kind => bail!("not an ONNX file: field type {kind}"),
        };
        Ok(Some((key >> 3, field)))
    }
}

fn text(bytes: &[u8]) -> Result<String> {
    Ok(std::str::from_utf8(bytes)?.to_string())
}

#[derive(Default)]
struct Node {
    kind: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
}

#[derive(Default)]
struct Tensor<'a> {
    shape: Vec<usize>,
    kind: u64,
    data: &'a [u8],
    /// Values of a small tensor stored as a list.
    listed: Vec<f32>,
}

fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let fraction = (bits & 0x3ff) as f32;
    sign * match bits >> 10 & 0x1f {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        exponent => (1024.0 + fraction) * 2f32.powi(exponent as i32 - 25),
    }
}

impl<'a> Tensor<'a> {
    fn read(bytes: &'a [u8]) -> Result<(String, Self)> {
        let (mut name, mut out) = (String::new(), Self::default());
        let mut fields = Fields(bytes);
        while let Some((id, field)) = fields.next()? {
            match (id, field) {
                (1, Field::Number(n)) => out.shape.push(n as usize),
                (1, Field::Bytes(b)) => {
                    let mut dims = Fields(b);
                    while !dims.0.is_empty() {
                        out.shape.push(dims.number()? as usize);
                    }
                }
                (2, Field::Number(n)) => out.kind = n,
                // one value or all of them
                (4, Field::Bytes(b)) => {
                    let words = b.as_chunks::<4>().0;
                    let values = words.iter().map(|b| f32::from_le_bytes(*b));
                    out.listed.extend(values);
                }
                (5, Field::Number(n)) => out.listed.push(n as i64 as f32),
                (5, Field::Bytes(b)) => {
                    let mut values = Fields(b);
                    while !values.0.is_empty() {
                        out.listed.push(values.number()? as i64 as f32);
                    }
                }
                (8, Field::Bytes(b)) => name = text(b)?,
                (9, Field::Bytes(b)) => out.data = b,
                _ => {}
            }
        }
        Ok((name, out))
    }

    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let d = self.data;
        let values = match self.kind {
            _ if d.is_empty() => self.listed.clone(),
            1 => {
                let words = d.as_chunks::<4>().0;
                words.iter().map(|b| f32::from_le_bytes(*b)).collect()
            }
            2 => d.iter().map(|&b| b as f32).collect(),
            3 => d.iter().map(|&b| b as i8 as f32).collect(),
            10 => {
                let words = d.as_chunks::<2>().0;
                words.iter().map(|b| half(u16::from_le_bytes(*b))).collect()
            }
            kind => bail!("{name}: tensors of ONNX type {kind} are not read"),
        };
        ensure!(
            values.len() == self.shape.iter().product::<usize>(),
            "{name}: {} values for the shape {:?}",
            values.len(),
            self.shape
        );
        Ok(values)
    }
}

pub struct Onnx<'a> {
    nodes: Vec<Node>,
    tensors: HashMap<String, Tensor<'a>>,
}

impl<'a> Onnx<'a> {
    pub fn read(bytes: &'a [u8]) -> Result<Self> {
        let mut out = Self {
            nodes: vec![],
            tensors: HashMap::new(),
        };
        let mut fields = Fields(bytes);
        while let Some((id, field)) = fields.next()? {
            if let (7, Field::Bytes(graph)) = (id, field) {
                out.graph(graph)?;
            }
        }
        ensure!(!out.tensors.is_empty(), "the ONNX file has no weights");
        Ok(out)
    }

    fn graph(&mut self, bytes: &'a [u8]) -> Result<()> {
        let mut fields = Fields(bytes);
        while let Some((id, field)) = fields.next()? {
            match (id, field) {
                (1, Field::Bytes(b)) => {
                    let (mut node, mut fields) = (Node::default(), Fields(b));
                    while let Some((id, field)) = fields.next()? {
                        match (id, field) {
                            (1, Field::Bytes(b)) => node.inputs.push(text(b)?),
                            (2, Field::Bytes(b)) => node.outputs.push(text(b)?),
                            (4, Field::Bytes(b)) => node.kind = text(b)?,
                            _ => {}
                        }
                    }
                    self.nodes.push(node);
                }
                (5, Field::Bytes(b)) => {
                    let (name, tensor) = Tensor::read(b)?;
                    self.tensors.insert(name, tensor);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Names of the tensors with weights, without the endings of their stored parts.
    fn names(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .tensors
            .keys()
            .filter(|name| {
                !["_s16", "_z", "_scale", "_zero_point"]
                    .iter()
                    .any(|end| name.ends_with(end))
            })
            .map(|name| {
                let end = ["_quantized", "_q", "_16"]
                    .into_iter()
                    .find(|end| name.ends_with(end));
                name[..name.len() - end.map_or(0, str::len)].to_string()
            })
            .collect();
        out.sort();
        out
    }

    /// A tensor as floats, whichever way it is stored.
    fn floats(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let part = |end: &str| -> Result<Option<(Vec<usize>, Vec<f32>)>> {
            let full = format!("{name}{end}");
            let Some(tensor) = self.tensors.get(&full) else {
                return Ok(None);
            };
            Ok(Some((tensor.shape.clone(), tensor.values(&full)?)))
        };
        for end in ["", "_16"] {
            if let Some(found) = part(end)? {
                return Ok(found);
            }
        }
        for [end, scales, zeros] in [
            ["_q", "_s16", "_z"],
            ["_quantized", "_scale", "_zero_point"],
        ] {
            let Some((shape, mut values)) = part(end)? else {
                continue;
            };
            let (_, scales) = part(scales)?.with_context(|| format!("no scale for {name}"))?;
            let (_, zeros) = part(zeros)?.with_context(|| format!("no zero point for {name}"))?;
            ensure!(
                scales.len() == zeros.len()
                    && (scales.len() == 1 || Some(&scales.len()) == shape.first()),
                "{name}: {} scales for the shape {shape:?}",
                scales.len()
            );
            let row = values.len() / scales.len();
            for (row, (scale, zero)) in values.chunks_mut(row.max(1)).zip(scales.iter().zip(&zeros))
            {
                row.iter_mut().for_each(|v| *v = (*v - zero) * scale);
            }
            return Ok((shape, values));
        }
        bail!("no tensor {name}")
    }

    /// The names of matrices the exporter transposed and numbered: each is named after the bias
    /// that is added to its product. They stay transposed, `[in, out]`.
    fn matrices(&self) -> HashMap<String, String> {
        let mut users: HashMap<&str, Vec<&Node>> = HashMap::new();
        for node in &self.nodes {
            for input in &node.inputs {
                users.entry(input).or_default().push(node);
            }
        }
        // shared weights go through an identity
        let same: HashMap<&str, &str> = self
            .nodes
            .iter()
            .filter(|n| n.kind == "Identity")
            .filter_map(|n| Some((n.outputs.first()?.as_str(), n.inputs.first()?.as_str())))
            .collect();
        let mut out = HashMap::new();
        for node in &self.nodes {
            if !node.kind.starts_with("MatMul") || node.inputs.len() < 2 {
                continue;
            }
            let matrix = node.inputs[1].as_str();
            let matrix = same.get(matrix).copied().unwrap_or(matrix);
            let matrix = matrix.strip_suffix("_quantized").unwrap_or(matrix);
            if !matrix.starts_with("onnx::") {
                continue;
            }
            let mut at = node;
            let bias = loop {
                let next = at.outputs.first().and_then(|o| users.get(o.as_str()));
                match next.and_then(|n| n.first()) {
                    Some(next) if next.kind == "Add" => {
                        break next.inputs.iter().find(|i| i.ends_with("bias"));
                    }
                    Some(next) if ["Cast", "Mul"].contains(&next.kind.as_str()) => at = next,
                    _ => break None,
                }
            };
            if let Some(bias) = bias {
                let owner = bias.strip_suffix("bias").unwrap_or(bias);
                out.insert(matrix.to_string(), format!("{owner}weight"));
            }
        }
        out
    }

    /// Every weight under its name in the PyTorch model. `lstms` names the recurrent layers in
    /// the order of the graph; tensors whose name starts like one of `unused` are left out.
    pub fn weights(&self, lstms: &[&str], unused: &[&str]) -> Result<Weights> {
        let mut out = Weights::default();
        let matrices = self.matrices();
        let layers: Vec<&Node> = self.nodes.iter().filter(|n| n.kind == "LSTM").collect();
        ensure!(
            layers.len() == lstms.len(),
            "expected {} recurrent layers, found {}",
            lstms.len(),
            layers.len()
        );
        let mut done = vec![];
        for (name, node) in lstms.iter().zip(layers) {
            ensure!(node.inputs.len() >= 4, "{name}: an LSTM without weights");
            self.lstm(name, &node.inputs[1..4], &mut out)?;
            done.extend_from_slice(&node.inputs[1..4]);
        }
        let names = self.names();
        for name in &names {
            if done.contains(name) || unused.iter().any(|u| name.starts_with(u)) {
                continue;
            }
            let (shape, values) = self.floats(name)?;
            out.insert(matrices.get(name).unwrap_or(name), shape, values)?;
        }
        // of equal tensors the exporter keeps one
        for node in self.nodes.iter().filter(|n| n.kind == "Identity") {
            let ([from], [to]) = (&node.inputs[..], &node.outputs[..]) else {
                continue;
            };
            if names.contains(from) && ![from, to].iter().any(|n| n.starts_with("onnx::")) {
                let (shape, values) = self.floats(from)?;
                out.insert(to, shape, values)?;
            }
        }
        Ok(out)
    }

    /// Two directions of an LSTM. ONNX keeps the gates in the order input, output, forget, cell;
    /// PyTorch and RLX in the order input, forget, cell, output, and RLX has one bias.
    fn lstm(&self, name: &str, inputs: &[String], out: &mut Weights) -> Result<()> {
        const ORDER: [usize; 4] = [0, 2, 3, 1];
        let [w, r, b] = [0, 1, 2].map(|i| self.floats(&inputs[i]));
        let ((ws, w), (rs, r), (bs, b)) = (w?, r?, b?);
        ensure!(
            ws.len() == 3
                && rs.len() == 3
                && ws[0] == 2
                && ws[1] == 4 * rs[2]
                && rs == [2, 4 * rs[2], rs[2]]
                && bs == [2, 8 * rs[2]],
            "{name}: LSTM weights of shapes {ws:?}, {rs:?}, {bs:?}"
        );
        let (hidden, input) = (rs[2], ws[2]);
        for (d, end) in ["", "_reverse"].into_iter().enumerate() {
            let gates = |data: &[f32], width: usize| -> Vec<f32> {
                let block = hidden * width;
                let data = &data[d * 4 * block..];
                let blocks = ORDER
                    .iter()
                    .flat_map(|&g| &data[g * block..(g + 1) * block]);
                blocks.copied().collect()
            };
            let bias = &b[d * 8 * hidden..];
            let bias: Vec<f32> = ORDER
                .iter()
                .flat_map(|&g| (0..hidden).map(move |i| g * hidden + i))
                .map(|i| bias[i] + bias[4 * hidden + i])
                .collect();
            out.insert(
                &format!("{name}.weight_ih_l0{end}"),
                vec![4 * hidden, input],
                gates(&w, input),
            )?;
            out.insert(
                &format!("{name}.weight_hh_l0{end}"),
                vec![4 * hidden, hidden],
                gates(&r, hidden),
            )?;
            out.insert(&format!("{name}.bias_l0{end}"), vec![4 * hidden], bias)?;
        }
        Ok(())
    }
}
