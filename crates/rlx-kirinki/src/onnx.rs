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

//! The nodes and tensors of an ONNX file, as much as the weights need.

use std::collections::BTreeMap;

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::weights::{Bytes, f32s};

pub(crate) struct Node {
    pub name: String,
    pub op: String,
    pub inputs: Vec<String>,
}

/// A tensor: where its bytes are in the file.
pub(crate) struct Raw<'a> {
    file: Bytes<'a>,
    at: std::ops::Range<usize>,
    ty: u64,
    /// Values that are written out as numbers: those of single integers.
    numbers: Vec<f32>,
    pub dims: Vec<usize>,
}

impl<'a> Raw<'a> {
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    /// Its values as f32.
    pub fn load(&self) -> impl FnOnce() -> Result<Vec<f32>> + use<'a> {
        let (file, at, ty, len) = (self.file.clone(), self.at.clone(), self.ty, self.len());
        let numbers = self.numbers.clone();
        move || {
            if !numbers.is_empty() {
                ensure!(numbers.len() == len, "{} values, not {len}", numbers.len());
                return Ok(numbers);
            }
            let b = &file[at];
            let v: Vec<f32> = match ty {
                1 => f32s(b),
                2 => b.iter().map(|&c| f32::from(c)).collect(),
                3 => b.iter().map(|&c| f32::from(c as i8)).collect(),
                _ => bail!("ONNX type {ty} is not supported"),
            };
            ensure!(v.len() == len, "{} values, not {len}", v.len());
            Ok(v)
        }
    }
}

pub(crate) struct Model<'a> {
    pub nodes: Vec<Node>,
    pub tensors: BTreeMap<String, Raw<'a>>,
}

impl<'a> Model<'a> {
    pub fn parse(file: Bytes<'a>) -> Result<Model<'a>> {
        let mut m = Model {
            nodes: vec![],
            tensors: BTreeMap::new(),
        };
        for f in fields(&file, 0..file.len()) {
            let (7, Value::Bytes(graph)) = f? else {
                continue;
            };
            for f in fields(&file, graph) {
                match f? {
                    (1, Value::Bytes(at)) => m.nodes.push(node(&file, at)?),
                    (5, Value::Bytes(at)) => {
                        let (name, t) = tensor(&file, at)?;
                        m.tensors.insert(name, t);
                    }
                    _ => {}
                }
            }
        }
        ensure!(!m.nodes.is_empty(), "not an ONNX model");
        Ok(m)
    }
}

fn text(file: &[u8], at: std::ops::Range<usize>) -> Result<String> {
    Ok(std::str::from_utf8(&file[at])?.to_string())
}

fn node(file: &[u8], at: std::ops::Range<usize>) -> Result<Node> {
    let mut n = Node {
        name: String::new(),
        op: String::new(),
        inputs: vec![],
    };
    for f in fields(file, at) {
        match f? {
            (1, Value::Bytes(at)) => n.inputs.push(text(file, at)?),
            (3, Value::Bytes(at)) => n.name = text(file, at)?,
            (4, Value::Bytes(at)) => n.op = text(file, at)?,
            _ => {}
        }
    }
    Ok(n)
}

fn tensor<'a>(file: &Bytes<'a>, at: std::ops::Range<usize>) -> Result<(String, Raw<'a>)> {
    let (mut name, mut dims, mut ty, mut data) = (String::new(), vec![], 0, 0..0);
    let mut numbers = vec![];
    for f in fields(file, at) {
        match f? {
            (1, Value::Number(d)) => dims.push(usize::try_from(d)?),
            (1, Value::Bytes(mut at)) => {
                while !at.is_empty() {
                    dims.push(usize::try_from(varint(file, &mut at)?)?);
                }
            }
            (2, Value::Number(t)) => ty = t,
            (4 | 9, Value::Bytes(at)) => data = at,
            (5, Value::Number(v)) => numbers.push(v as i64 as f32),
            (5, Value::Bytes(mut at)) => {
                while !at.is_empty() {
                    numbers.push(varint(file, &mut at)? as i64 as f32);
                }
            }
            (8, Value::Bytes(at)) => name = text(file, at)?,
            _ => {}
        }
    }
    let len = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    ensure!(len.is_some_and(|n| n <= 1 << 28), "{name}: size {dims:?}");
    let file = file.clone();
    Ok((
        name,
        Raw {
            file,
            at: data,
            ty,
            numbers,
            dims,
        },
    ))
}

enum Value {
    Number(u64),
    Bytes(std::ops::Range<usize>),
    Other,
}

fn varint(b: &[u8], at: &mut std::ops::Range<usize>) -> Result<u64> {
    let mut v = 0;
    for shift in (0..64).step_by(7) {
        let c = at.next().and_then(|i| b.get(i));
        let c = *c.context("the ONNX file ends early")?;
        v |= u64::from(c & 0x7f) << shift;
        if c & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("bad number in the ONNX file")
}

/// The fields of the protobuf message at `at`.
fn fields(
    b: &[u8],
    mut at: std::ops::Range<usize>,
) -> impl Iterator<Item = Result<(u64, Value)>> + '_ {
    let mut next = move || -> Result<Option<(u64, Value)>> {
        if at.is_empty() {
            return Ok(None);
        }
        let key = varint(b, &mut at)?;
        let len = match key & 7 {
            0 => return Ok(Some((key >> 3, Value::Number(varint(b, &mut at)?)))),
            1 => 8,
            2 => varint(b, &mut at)?,
            5 => 4,
            t => bail!("bad field type {t} in the ONNX file"),
        };
        let end = usize::try_from(len)
            .ok()
            .and_then(|n| at.start.checked_add(n));
        let end = end.filter(|&e| e <= at.end);
        let end = end.ok_or_else(|| anyhow!("the ONNX file ends early"))?;
        let r = std::mem::replace(&mut at.start, end)..end;
        let v = if key & 7 == 2 {
            Value::Bytes(r)
        } else {
            Value::Other
        };
        Ok(Some((key >> 3, v)))
    };
    let mut over = false;
    std::iter::from_fn(move || {
        if over {
            return None;
        }
        let r = next().transpose();
        over = !matches!(r, Some(Ok(_)));
        r
    })
}
