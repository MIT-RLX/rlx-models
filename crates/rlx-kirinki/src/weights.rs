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

//! The published weight files as named f32 tensors, each decoded when it is asked for.
//!
//! | files | what they hold |
//! |---|---|
//! | `coreml/*.mlmodelc` | 4 and 6 bit palettes, int8 for the decoder, f16 biases |
//! | `onnx/*.onnx` | int8 matrices, f32 convolutions, f32 decoder |
//! | `*.nemo`, `pytorch_edit/model.safetensors` | f32, the only ones with the CTC head |
//!
//! All get the names of the NeMo checkpoint with `_` for `.` and without `encoder.`. Two things
//! are brought to one form: batch norm is folded into the convolution before it, and the
//! relative positions are kept as projected for each layer (heads × width × lags).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::rc::Rc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::AssetSource;

use crate::graph::f16_to_f32;
use crate::onnx;

/// Which of the published files to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// The Core ML bundle's 4 and 6 bit weights, 84 MB: the default.
    CoreMl,
    /// The int8 ONNX files, 219 MB.
    Onnx,
    /// The `.nemo` checkpoint and `pytorch_edit`, 513 MB. Not in the browser.
    Float,
}

pub(crate) type Bytes<'a> = Rc<Cow<'a, [u8]>>;
type Load<'a> = Box<dyn FnOnce() -> Result<Vec<f32>> + 'a>;

pub(crate) struct Tensors<'a> {
    map: BTreeMap<String, (Vec<usize>, Load<'a>)>,
    /// Round matrices to int8 for the graphs.
    pub pack: bool,
}

impl<'a> Tensors<'a> {
    pub fn new(pack: bool) -> Tensors<'a> {
        Tensors {
            map: BTreeMap::new(),
            pack,
        }
    }

    pub fn add(
        &mut self,
        name: impl Into<String>,
        dims: Vec<usize>,
        load: impl FnOnce() -> Result<Vec<f32>> + 'a,
    ) -> Result<()> {
        let name = name.into();
        let old = self.map.insert(name.clone(), (dims, Box::new(load)));
        ensure!(old.is_none(), "tensor {name} is there twice");
        Ok(())
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn dims(&self, name: &str) -> Result<&[usize]> {
        let t = self.map.get(name);
        Ok(&t.ok_or_else(|| anyhow!("tensor {name} is missing"))?.0)
    }

    /// The two axes of matrix `name`.
    pub fn matrix(&self, name: &str) -> Result<[usize; 2]> {
        match *self.dims(name)? {
            [a, b] if a > 0 && b > 0 => Ok([a, b]),
            ref d => bail!("tensor {name} is {d:?}, not a matrix"),
        }
    }

    pub fn take(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let got = self.dims(name)?;
        ensure!(got == dims, "tensor {name} is {got:?}, expected {dims:?}");
        self.read(name)
    }

    /// [`Self::take`], more axes of length 1 allowed at the end.
    pub fn take_len(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let got = self.dims(name)?;
        ensure!(
            got.starts_with(dims) && got[dims.len()..].iter().all(|&d| d == 1),
            "tensor {name} is {got:?}, expected {dims:?}"
        );
        self.read(name)
    }

    fn read(&mut self, name: &str) -> Result<Vec<f32>> {
        let (dims, load) = self.map.remove(name).expect("seen above");
        let v = load().with_context(|| format!("tensor {name}"))?;
        ensure!(
            v.len() == dims.iter().product::<usize>(),
            "tensor {name}: {} values for {dims:?}",
            v.len()
        );
        ensure!(v.iter().all(|x| x.is_finite()), "tensor {name}: not finite");
        Ok(v)
    }

    /// Nothing may be left.
    pub fn done(self) -> Result<()> {
        let left: Vec<_> = self.map.into_keys().collect();
        ensure!(left.is_empty(), "unknown tensors: {}", left.join(", "));
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<()> {
        let (dims, load) = self
            .map
            .remove(from)
            .ok_or_else(|| anyhow!("tensor {from} is missing"))?;
        self.add(to, dims, load)
    }
}

/// The only file whose path ends in `end` (at a folder's border), if there is one.
pub(crate) fn find(files: &AssetSource, end: &str) -> Result<Option<String>> {
    let names = files.names()?;
    let mut hits = names
        .into_iter()
        .filter(|n| n == end || (n.ends_with(end) && n[..n.len() - end.len()].ends_with('/')));
    let first = hits.next();
    if let (Some(a), Some(b)) = (&first, hits.next()) {
        bail!("two files {end}: {a} and {b}");
    }
    Ok(first)
}

fn need(files: &AssetSource, end: &str) -> Result<String> {
    find(files, end)?.ok_or_else(|| anyhow!("no file {end}"))
}

pub(crate) fn is_nemo(name: &str) -> bool {
    name.ends_with(".nemo")
}

/// The recognizer's files: the first kind that is there, or `only`.
pub(crate) fn recognizer(files: &AssetSource, only: Option<Weights>) -> Result<Weights> {
    let has = |w: Weights| -> Result<bool> {
        Ok(match w {
            Weights::CoreMl => find(files, "Preprocessor.mlmodelc/model.mil")?.is_some(),
            Weights::Onnx => find(files, "encoder.int8.onnx")?.is_some(),
            Weights::Float => files.names()?.iter().any(|n| is_nemo(n)),
        })
    };
    let all = [Weights::CoreMl, Weights::Onnx, Weights::Float];
    for w in only.map_or(all.to_vec(), |w| vec![w]) {
        if has(w)? {
            return Ok(w);
        }
    }
    bail!(
        "kirinki: no weights among the files: expected coreml/Preprocessor.mlmodelc, \
         onnx/encoder.int8.onnx or a .nemo file{}",
        only.map_or(String::new(), |w| format!(" ({w:?} asked for)"))
    )
}

/// The tagger's files: those of `kind`, else any.
pub(crate) fn tagger(files: &AssetSource, kind: Weights) -> Result<Option<Weights>> {
    for w in [kind, Weights::CoreMl, Weights::Onnx, Weights::Float] {
        let end = match w {
            Weights::CoreMl => "KirinkiEdit.mlmodelc/model.mil",
            Weights::Onnx => "kirinki_edit.int8.onnx",
            Weights::Float => "pytorch_edit/model.safetensors",
        };
        if find(files, end)?.is_some() {
            return Ok(Some(w));
        }
    }
    Ok(None)
}

// ------------------------------------------------------------------------------ Core ML

/// The tensors of a compiled Core ML model in the order of its program text.
fn mil<'a>(files: &'a AssetSource, model: &str) -> Result<Vec<(String, Vec<usize>, Load<'a>)>> {
    let text = files.read_to_string(&need(files, &format!("{model}.mlmodelc/model.mil"))?)?;
    let raw = files.read(&need(
        files,
        &format!("{model}.mlmodelc/weights/weight.bin"),
    )?)?;
    parse_mil(&text, Rc::new(raw)).with_context(|| format!("{model}.mlmodelc"))
}

fn parse_mil<'a>(text: &str, raw: Bytes<'a>) -> Result<Vec<(String, Vec<usize>, Load<'a>)>> {
    let mut out: Vec<(String, Vec<usize>, Load<'a>)> = Vec::new();
    for line in text.lines().filter(|l| l.contains("BLOBFILE(")) {
        let (left, right) = line.split_once(" = ").context("not an assignment")?;
        let name = left.rsplit(' ').next().unwrap_or_default();
        let mut parts = blobs(right).with_context(|| name.to_string())?.into_iter();
        let mut next = || parts.next().with_context(|| format!("{name}: no data"));
        let (kind, dims, at) = next()?;
        let len = size(&dims)?;
        let raw = raw.clone();
        let load: Load<'a> = if right.starts_with("constexpr_lut_to_dense(") {
            let bits = kind.strip_prefix("uint").and_then(|b| b.parse().ok());
            let bits: usize = bits
                .filter(|b| (1..=8).contains(b))
                .with_context(|| format!("{name}: {kind} indices"))?;
            let (table_kind, table, table_at) = next()?;
            // rows in groups, a palette of 2^bits for each; no other axis is divided
            ensure!(
                table_kind == "fp16"
                    && table.len() == dims.len() + 2
                    && table[1..dims.len()].iter().all(|&d| d == 1)
                    && table[dims.len()..] == [1 << bits, 1]
                    || is_band_table(&table, bits),
                "{name}: palettes {table_kind} {table:?} for {dims:?}"
            );
            if is_band_table(&table, bits) {
                continue; // the mel filterbank, computed here
            }
            let (rows, groups) = (dims[0], table[0]);
            ensure!(
                groups > 0 && rows % groups == 0,
                "{name}: {groups} palettes for {rows} rows"
            );
            Box::new(move || {
                let data = blob(&raw, at, (len * bits).div_ceil(8))?;
                let table = f16s(blob(&raw, table_at, (groups << bits) * 2)?);
                let mut codes = codes(data, bits);
                let mut out = Vec::with_capacity(len);
                for palette in table.chunks_exact(1 << bits) {
                    out.extend(codes.by_ref().take(len / groups).map(|i| palette[i]));
                }
                Ok(out)
            })
        } else if right.starts_with("constexpr_blockwise_shift_scale(") {
            let (scale_kind, scale, scale_at) = next()?;
            ensure!(
                kind == "int8" && scale_kind == "fp16" && scale == [dims[0], 1] && dims.len() == 2,
                "{name}: {kind} {dims:?} scaled by {scale_kind} {scale:?}"
            );
            let k = dims[1];
            Box::new(move || {
                let scale = f16s(blob(&raw, scale_at, scale[0] * 2)?);
                let data = blob(&raw, at, len)?;
                Ok(data
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| f32::from(c as i8) * scale[i / k])
                    .collect())
            })
        } else if kind == "fp16" {
            Box::new(move || Ok(f16s(blob(&raw, at, len * 2)?)))
        } else {
            continue; // integer tables of the graph: masks and position numbers
        };
        let name = name.trim_end_matches("_palettized");
        let name = name.trim_end_matches("_quantized");
        out.push((name.trim_end_matches("_to_fp16").into(), dims, load));
    }
    Ok(out)
}

/// Numbers of `bits` bits, the lowest first.
fn codes(data: &[u8], bits: usize) -> impl Iterator<Item = usize> + '_ {
    let mut bytes = data.iter();
    let (mut have, mut n) = (0usize, 0);
    std::iter::from_fn(move || {
        if n < bits {
            have |= usize::from(*bytes.next()?) << n;
            n += 8;
        }
        let code = have & ((1 << bits) - 1);
        have >>= bits;
        n -= bits;
        Some(code)
    })
}

/// The mel filterbank's palettes: one per 16 bands, on the second axis.
fn is_band_table(t: &[usize], bits: usize) -> bool {
    matches!(*t, [1, _, 1, n, 1] if n == 1 << bits)
}

fn size(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .filter(|n| (1..=1 << 28).contains(n))
        .ok_or_else(|| anyhow!("impossible size {dims:?}"))
}

/// Every `tensor<kind, [dims]>(BLOBFILE(…, offset = uint64(at)))` in the text.
fn blobs(mut s: &str) -> Result<Vec<(String, Vec<usize>, usize)>> {
    let mut out = Vec::new();
    while let Some(i) = s.find(">(BLOBFILE(") {
        let head = &s[..i];
        let ty = &head[head.rfind("tensor<").context("no type")? + 7..];
        let (kind, dims) = ty.split_once(", [").context("no shape")?;
        let dims = dims.trim_end_matches(']').split(',');
        let dims = dims.map(|d| d.trim().parse()).collect::<Result<_, _>>()?;
        s = &s[i + 11..];
        let at = &s[s.find("uint64(").context("no offset")? + 7..];
        let at = at[..at.find(')').context("no offset")?].parse()?;
        out.push((kind.to_string(), dims, at));
    }
    Ok(out)
}

/// The `len` bytes of the record at `at`: a header of 64 bytes says where they are.
fn blob(raw: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    let word = |i: usize| -> Option<u64> {
        let b = raw.get(at.checked_add(i)?..)?.get(..8)?;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    };
    let cut = || anyhow!("weight.bin ends early");
    let magic = word(0).ok_or_else(cut)? as u32;
    ensure!(magic == 0xdead_beef, "weight.bin: no record at {at}");
    let (size, start) = (word(8).ok_or_else(cut)?, word(16).ok_or_else(cut)?);
    ensure!(size == len as u64, "weight.bin: {size} bytes, not {len}");
    let start = usize::try_from(start)?;
    let end = start.checked_add(len).ok_or_else(cut)?;
    raw.get(start..end).ok_or_else(cut)
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

pub(crate) fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn coreml<'a>(files: &'a AssetSource, t: &mut Tensors<'a>) -> Result<()> {
    let mut all = mil(files, "Preprocessor")?;
    // the folded convolutions and the projected positions have only numbers for names; they are
    // used right before parameters that have one
    let out = "encoder_module_layers_";
    for i in 0.. {
        let at = |s: &str| {
            let name = format!("{out}{i}_{s}");
            all.iter().position(|x| x.0 == name)
        };
        let Some(pw) = at("conv_pointwise_conv2_weight") else {
            break;
        };
        let att = at("self_attn_linear_out_weight").context("no attention output")?;
        ensure!(pw >= 2 && att >= 1, "unexpected order of layer {i}");
        ensure!(
            matches!(all[pw - 2].1[..], [_, 1, _]) && matches!(all[att - 1].1[..], [1, _, _, _]),
            "unexpected tensors in layer {i}"
        );
        all[pw - 2].0 = format!("{out}{i}_conv_dw_weight");
        all[pw - 1].0 = format!("{out}{i}_conv_dw_bias");
        all[att - 1].0 = format!("{out}{i}_positions");
        all[att - 1].1.remove(0);
    }
    for (name, dims, load) in all {
        // the rest is the mel front end: Fourier kernels and zeros
        if let Some(name) = name.strip_prefix("encoder_module_") {
            t.add(name, dims, load)?;
        }
    }
    let mut lstm = BTreeMap::new();
    for (name, dims, load) in mil(files, "Decoder")? {
        match &name[..] {
            "module_prediction_embed_weight" => t.add("embed", dims, load)?,
            "concat_0" | "concat_1" | "concat_2" => drop(lstm.insert(name, (dims, load))),
            _ => bail!("Decoder.mlmodelc: unknown tensor {name}"),
        }
    }
    for (from, to) in [
        ("concat_1", "lstm_ih"),
        ("concat_2", "lstm_hh"),
        ("concat_0", "lstm_b"),
    ] {
        let (dims, load) = lstm.remove(from).with_context(|| format!("no {from}"))?;
        t.add(to, dims, move || gates(load()?, [0, 1, 3, 2]))?;
    }
    for (name, dims, load) in mil(files, "JointDecision")? {
        let name = name.replacen("joint_module_", "joint_", 1);
        t.add(name, dims, load)?;
    }
    Ok(())
}

/// The LSTM's four gates in torch's order (input, forget, cell, output): gate `i` of the result
/// is gate `from[i]` of `v`.
fn gates(v: Vec<f32>, from: [usize; 4]) -> Result<Vec<f32>> {
    ensure!(v.len() % 4 == 0, "{} values for four gates", v.len());
    let n = v.len() / 4;
    Ok(from
        .iter()
        .flat_map(|&g| &v[g * n..][..n])
        .copied()
        .collect())
}

// ------------------------------------------------------------------------------ ONNX

fn onnx_file<'a>(files: &'a AssetSource, name: &str) -> Result<onnx::Model<'a>> {
    let raw = files.read(&need(files, name)?)?;
    onnx::Model::parse(Rc::new(raw)).with_context(|| name.to_string())
}

/// Tensors under their own names, matrices under those of the nodes that multiply by them.
fn onnx_named<'a>(m: &onnx::Model<'a>, t: &mut Tensors<'a>, strip: &str) -> Result<()> {
    let clean = |s: &str| {
        let s = s.trim_start_matches('/').replace(['/', '.'], "_");
        let s = s.replacen("joint_module_", "joint_", 1);
        s.strip_prefix(strip).map_or(s.clone(), str::to_string)
    };
    for (name, x) in &m.tensors {
        if name.ends_with(".weight") || name.ends_with(".bias") || name.contains(".pos_bias_") {
            t.add(clean(name), x.dims.clone(), x.load())?;
        }
    }
    for n in &m.nodes {
        let base = clean(&n.name);
        if base.contains("Constant") {
            continue;
        }
        match &n.op[..] {
            "MatMul" | "MatMulInteger" => {
                let Some(x) = n.inputs.get(1).and_then(|i| m.tensors.get(i)) else {
                    continue;
                };
                let base = base.trim_end_matches("_quant").trim_end_matches("_MatMul");
                let [k, rows] = x.dims[..] else {
                    bail!("{}: {:?}", n.name, x.dims);
                };
                let load: Load<'a> = if n.op == "MatMul" {
                    Box::new(x.load())
                } else {
                    let id = n.inputs[1].trim_end_matches("_quantized");
                    let one = |end: &str| {
                        let t = m.tensors.get(&format!("{id}_{end}"));
                        t.filter(|t| t.len() == 1)
                            .with_context(|| format!("{}: no {end}", n.name))
                    };
                    let (zero, scale) = (one("zero_point")?.load(), one("scale")?.load());
                    let x = x.load();
                    Box::new(move || {
                        let (zero, scale) = (zero()?, scale()?);
                        let (zero, scale) = (zero[0], scale[0]);
                        Ok(x()?.iter().map(|c| (c - zero) * scale).collect())
                    })
                };
                t.add(format!("{base}_weight"), vec![rows, k], move || {
                    let v = load()?;
                    ensure!(v.len() == rows * k, "{} values", v.len());
                    Ok(transpose(&v, k, rows))
                })?;
            }
            "Conv" if n.inputs.get(1).is_some_and(|i| i.starts_with("onnx::")) => {
                let base = base.trim_end_matches("_depthwise_conv_Conv");
                for (i, end) in [(1, "weight"), (2, "bias")] {
                    let x = n.inputs.get(i).and_then(|i| m.tensors.get(i));
                    let x = x.with_context(|| format!("{}: no {end}", n.name))?;
                    t.add(format!("{base}_dw_{end}"), x.dims.clone(), x.load())?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| v[r * cols + c]))
        .collect()
}

fn onnx<'a>(files: &'a AssetSource, t: &mut Tensors<'a>) -> Result<()> {
    onnx_named(&onnx_file(files, "encoder.int8.onnx")?, t, "")?;
    onnx_named(&onnx_file(files, "joint_decision.onnx")?, t, "")?;
    let m = onnx_file(files, "decoder.onnx")?;
    onnx_named(&m, t, "")?;
    t.rename("module_prediction_embed_weight", "embed")?;
    let lstm = m.nodes.iter().find(|n| n.op == "LSTM");
    let lstm = lstm.context("decoder.onnx: no LSTM")?;
    for (i, to) in [(1, "lstm_ih"), (2, "lstm_hh"), (3, "lstm_b")] {
        let x = lstm.inputs.get(i).and_then(|i| m.tensors.get(i));
        let x = x.with_context(|| format!("decoder.onnx: no {to}"))?;
        // one direction; the bias is that of the input and that of the state, one after the other
        ensure!(
            x.dims.len() > 1 && x.dims[0] == 1,
            "decoder.onnx: {to} {:?}",
            x.dims
        );
        let mut dims = x.dims[1..].to_vec();
        let two = to == "lstm_b";
        if two {
            dims[0] /= 2;
        }
        let load = x.load();
        t.add(to, dims, move || {
            let mut v = load()?;
            if two {
                let half = v.len() / 2;
                let (a, b) = v.split_at_mut(half);
                a.iter_mut().zip(b).for_each(|(a, b)| *a += *b);
                v.truncate(half);
            }
            gates(v, [0, 2, 3, 1])
        })?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------ PyTorch

/// `encoder.`, `decoder.`, `joint.` and `ctc_decoder.` tensors of the NeMo checkpoint.
#[cfg(any(test, not(target_family = "wasm")))]
pub(crate) fn torch_name(name: &str) -> Option<String> {
    Some(match name {
        "decoder.prediction.embed.weight" => "embed".into(),
        "decoder.prediction.dec_rnn.lstm.weight_ih_l0" => "lstm_ih".into(),
        "decoder.prediction.dec_rnn.lstm.weight_hh_l0" => "lstm_hh".into(),
        "decoder.prediction.dec_rnn.lstm.bias_ih_l0" => "lstm_b_ih".into(),
        "decoder.prediction.dec_rnn.lstm.bias_hh_l0" => "lstm_b_hh".into(),
        "ctc_decoder.decoder_layers.0.weight" => "ctc_weight".into(),
        "ctc_decoder.decoder_layers.0.bias" => "ctc_bias".into(),
        // a counter of training, and tables computed here
        _ if name.ends_with(".num_batches_tracked") || name.starts_with("preprocessor.") => {
            return None;
        }
        _ => name
            .strip_prefix("encoder.")
            .unwrap_or(name)
            .replace('.', "_"),
    })
}

/// Batch norm into the convolution before it, positions through their projection, the LSTM's two
/// biases into one.
pub(crate) fn fold(t: &mut Tensors, max_frames: usize) -> Result<()> {
    for i in 0.. {
        let p = format!("layers_{i}");
        let conv = format!("{p}_conv_depthwise_conv_weight");
        if !t.has(&conv) {
            break;
        }
        let dims = t.dims(&conv)?.to_vec();
        ensure!(
            dims.len() > 1 && !dims.contains(&0),
            "tensor {conv} is {dims:?}, not a convolution"
        );
        let d = dims[0];
        let mut w = t.take(&conv, &dims)?;
        let mut b = t.take(&format!("{p}_conv_depthwise_conv_bias"), &[d])?;
        let mut bn = |s: &str| t.take(&format!("{p}_conv_batch_norm_{s}"), &[d]);
        let (gain, shift) = (bn("weight")?, bn("bias")?);
        let (mean, var) = (bn("running_mean")?, bn("running_var")?);
        for (c, row) in w.chunks_exact_mut(dims[1..].iter().product()).enumerate() {
            let g = f64::from(gain[c]) / (f64::from(var[c]) + 1e-5).sqrt();
            row.iter_mut().for_each(|x| *x = (f64::from(*x) * g) as f32);
            b[c] = ((f64::from(b[c]) - f64::from(mean[c])) * g + f64::from(shift[c])) as f32;
        }
        t.add(format!("{p}_conv_dw_weight"), dims, || Ok(w))?;
        t.add(format!("{p}_conv_dw_bias"), vec![d], || Ok(b))?;
    }
    project_positions(t, max_frames)?;
    if t.has("lstm_b_ih") {
        let n = t.dims("lstm_b_ih")?.to_vec();
        let (mut a, b) = (t.take("lstm_b_ih", &n)?, t.take("lstm_b_hh", &n)?);
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        t.add("lstm_b", n, || Ok(a))?;
    }
    Ok(())
}

/// `linear_pos` of sines and cosines of the lags `max_frames − 1` down to `−(max_frames − 1)`.
fn project_positions(t: &mut Tensors, max_frames: usize) -> Result<()> {
    let lags = 2 * max_frames - 1;
    let mut waves: Vec<f32> = Vec::new();
    for i in 0.. {
        let name = format!("layers_{i}_self_attn_linear_pos_weight");
        if !t.has(&name) {
            break;
        }
        let [d, k] = t.matrix(&name)?;
        ensure!(d == k && d % 2 == 0, "{name}: {d} × {k}");
        let [h, w] = t.matrix(&format!("layers_{i}_self_attn_pos_bias_u"))?;
        ensure!(h * w == d, "{h} heads of {w} for a width of {d}");
        if waves.is_empty() {
            waves = vec![0.0; lags * d];
            for (j, row) in waves.chunks_exact_mut(d).enumerate() {
                let lag = max_frames as f64 - 1.0 - j as f64;
                for (c, two) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let a = lag * (-(10000f64.ln()) * (2 * c) as f64 / d as f64).exp();
                    *two = [a.sin() as f32, a.cos() as f32];
                }
            }
        }
        let m = t.take(&name, &[d, d])?;
        let mut out = vec![0f32; d * lags];
        for (o, m) in out.chunks_exact_mut(lags).zip(m.chunks_exact(d)) {
            for (o, x) in o.iter_mut().zip(waves.chunks_exact(d)) {
                *o = x.iter().zip(m).map(|(a, b)| a * b).sum();
            }
        }
        t.add(format!("layers_{i}_positions"), vec![h, w, lags], || {
            Ok(out)
        })?;
    }
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
mod nemo {
    use super::*;
    use rlx_nemo::{NemoConfig, NemoModel};

    pub fn open(files: &AssetSource) -> Result<Rc<NemoModel>> {
        let dir = files
            .dir_path()
            .context("kirinki: a .nemo file is read from a directory only")?;
        let names = files.names()?;
        // the repository has the same file twice
        let name = names.iter().filter(|n| is_nemo(n)).min();
        let m = NemoModel::open(&dir.join(name.context("no .nemo file")?))?;
        check(m.config())?;
        Ok(Rc::new(m))
    }

    /// Settings that the tensors' shapes do not show.
    fn check(c: &NemoConfig) -> Result<()> {
        let text = [
            ("preprocessor.normalize", "per_feature"),
            ("preprocessor.window", "hann"),
            ("encoder.subsampling", "dw_striding"),
            ("encoder.self_attention_model", "rel_pos"),
            ("encoder.att_context_style", "regular"),
            ("encoder.conv_norm_type", "batch_norm"),
            ("joint.jointnet.activation", "relu"),
            ("decoding.model_type", "tdt"),
        ];
        for (k, want) in text {
            let got = c.get_str(k);
            ensure!(
                got == Some(want),
                "model_config.yaml: {k} is {got:?}, not {want}"
            );
        }
        let numbers = [
            ("preprocessor.sample_rate", 16000),
            ("preprocessor.features", 80),
            ("preprocessor.n_fft", 512),
            ("encoder.subsampling_factor", 8),
            ("decoder.prednet.pred_rnn_layers", 1),
        ];
        for (k, want) in numbers {
            let got = c.get_i64(k);
            ensure!(
                got == Some(want),
                "model_config.yaml: {k} is {got:?}, not {want}"
            );
        }
        for (k, want) in [
            ("preprocessor.window_size", 0.025),
            ("preprocessor.window_stride", 0.01),
        ] {
            let got = c.get_f64(k);
            ensure!(
                got == Some(want),
                "model_config.yaml: {k} is {got:?}, not {want}"
            );
        }
        for k in ["encoder.causal_downsampling", "encoder.xscaling"] {
            ensure!(
                c.get_bool(k) != Some(true),
                "model_config.yaml: {k} is not supported"
            );
        }
        let d = c.get_i64_vec("decoding.durations");
        ensure!(
            d.as_deref() == Some(&[0, 1, 2, 3, 4]),
            "model_config.yaml: durations {d:?}"
        );
        let a = c.get_i64_vec("encoder.att_context_size");
        ensure!(
            a.as_deref() == Some(&[-1, -1]),
            "model_config.yaml: limited attention {a:?}"
        );
        Ok(())
    }

    pub fn tensors(m: Rc<NemoModel>, t: &mut Tensors<'_>) -> Result<()> {
        for name in m.names() {
            let Some(to) = torch_name(&name) else {
                continue;
            };
            let dims = m.shape_of(&name).unwrap_or_default().to_vec();
            let m = m.clone();
            t.add(to, dims, move || Ok(m.tensor(&name)?.data))?;
        }
        Ok(())
    }

    /// Token pieces of the SentencePiece vocabulary in the archive.
    pub fn pieces(m: &NemoModel) -> Result<Vec<String>> {
        let v = m
            .tokenizers()
            .iter()
            .find(|t| t.name.ends_with("tokenizer.vocab"))
            .context("no tokenizer.vocab in the .nemo file")?;
        let text = std::str::from_utf8(&v.bytes)?;
        Ok(text
            .lines()
            .map(|l| l.split('\t').next().unwrap_or_default().to_string())
            .collect())
    }
}

/// The recognizer's tensors, and its token pieces.
pub(crate) fn open_recognizer<'a>(
    files: &'a AssetSource,
    kind: Weights,
    pack: bool,
    max_frames: usize,
) -> Result<(Tensors<'a>, Vec<String>)> {
    let mut t = Tensors::new(pack);
    #[cfg_attr(target_family = "wasm", expect(unused_mut))]
    let mut pieces = None;
    match kind {
        Weights::CoreMl => coreml(files, &mut t)?,
        Weights::Onnx => onnx(files, &mut t)?,
        #[cfg(not(target_family = "wasm"))]
        Weights::Float => {
            let m = nemo::open(files)?;
            pieces = Some(nemo::pieces(&m)?);
            nemo::tensors(m, &mut t)?;
        }
        #[cfg(target_family = "wasm")]
        Weights::Float => bail!("kirinki: the .nemo checkpoint is not read in a browser"),
    }
    fold(&mut t, max_frames)?;
    let pieces = match pieces {
        Some(p) => p,
        None => vocabulary(files)?,
    };
    Ok((t, pieces))
}

/// `parakeet_vocab.json`: a list of pieces.
fn vocabulary(files: &AssetSource) -> Result<Vec<String>> {
    // a copy of the repository has the same file for Core ML and for ONNX
    let names = files.names()?;
    let name = names
        .iter()
        .filter(|n| n.rsplit('/').next() == Some("parakeet_vocab.json"))
        .min()
        .context("no file parakeet_vocab.json")?;
    files.read_json(name)
}

/// The tagger's tensors.
pub(crate) fn open_tagger<'a>(
    files: &'a AssetSource,
    kind: Weights,
    pack: bool,
) -> Result<Tensors<'a>> {
    let mut t = Tensors::new(pack);
    match kind {
        Weights::CoreMl => {
            for (name, mut dims, load) in mil(files, "KirinkiEdit")? {
                let name = match &name[..] {
                    "position_embeddings_1" => "electra_embeddings_position_embeddings_weight",
                    "token_type_embeddings_1" => "electra_embeddings_token_type_embeddings_weight",
                    n => n,
                };
                if dims.len() == 3 {
                    ensure!(dims.remove(0) == 1, "{name}: a batch");
                }
                t.add(name, dims, load)?;
            }
        }
        Weights::Onnx => {
            onnx_named(&onnx_file(files, "kirinki_edit.int8.onnx")?, &mut t, "m_")?;
        }
        Weights::Float => {
            let raw = files.read(&need(files, "pytorch_edit/model.safetensors")?)?;
            safetensors(&mut t, Rc::new(raw), |n| Some(n.replace('.', "_")))?;
        }
    }
    Ok(t)
}

pub(crate) fn safetensors<'a>(
    t: &mut Tensors<'a>,
    raw: Bytes<'a>,
    rename: impl Fn(&str) -> Option<String>,
) -> Result<()> {
    let st = safetensors::SafeTensors::deserialize(&raw)?;
    for (name, x) in st.iter() {
        let Some(to) = rename(name) else {
            continue;
        };
        ensure!(
            x.dtype() == safetensors::Dtype::F32,
            "{name} is {:?}",
            x.dtype()
        );
        let (raw, name) = (raw.clone(), name.to_string());
        t.add(to, x.shape().to_vec(), move || {
            let st = safetensors::SafeTensors::deserialize(&raw)?;
            Ok(f32s(st.tensor(&name)?.data()))
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(raw: &mut Vec<u8>, data: &[u8]) -> usize {
        let at = raw.len();
        raw.extend(0xdead_beef_u32.to_le_bytes());
        raw.extend(1u32.to_le_bytes());
        raw.extend((data.len() as u64).to_le_bytes());
        raw.extend((at as u64 + 64).to_le_bytes());
        raw.resize(at + 64, 0);
        raw.extend(data);
        raw.resize(raw.len().next_multiple_of(64), 0);
        at
    }

    fn halves(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// A bundle with palettes of 6 bits, int8 rows and plain f16, and what goes wrong with it.
    #[test]
    fn compiled_core_ml() {
        let mut raw = vec![0; 64];
        // 4 rows of 2, two rows to a palette: indices 0 1, 2 63, 3 4, 5 6
        let idx = [0u64, 1, 2, 63, 3, 4, 5, 6];
        let bits = idx.iter().enumerate().fold(0, |a, (i, x)| a | x << (6 * i));
        let a = record(&mut raw, &bits.to_le_bytes()[..6]);
        // palette g has half(g·64 + i): small whole numbers are easy in f16 from 1024 up
        let b = record(
            &mut raw,
            &halves(&(0..128).map(|i| 0x6400 + i).collect::<Vec<_>>()),
        );
        let c = record(&mut raw, &[1, 0xff, 2, 0x80]);
        let d = record(&mut raw, &halves(&[0x3800, 0x4000]));
        let file =
            |at| format!("(BLOBFILE(path = string(\"@model_path/w\"), offset = uint64({at})))");
        let text = format!(
            "    tensor<fp16, [4, 2]> x_weight_to_fp16_palettized = constexpr_lut_to_dense(indices = \
             tensor<uint6, [4, 2]>{}, lut = tensor<fp16, [2, 1, 64, 1]>{})[name = string(\"x\")];\n\
             tensor<fp16, [2, 2]> y_to_fp16_quantized = constexpr_blockwise_shift_scale(data = \
             tensor<int8, [2, 2]>{}, scale = tensor<fp16, [2, 1]>{})[name = string(\"y\")];\n\
             tensor<fp16, [2]> z_to_fp16 = const()[name = string(\"z\"), val = tensor<fp16, [2]>{}];\n\
             tensor<int32, [1]> n = const()[name = string(\"n\"), val = tensor<int32, [1]>([1])];\n",
            file(a),
            file(b),
            file(c),
            file(d),
            file(d)
        );
        let read = |raw: &[u8]| -> Result<Vec<(String, Vec<f32>)>> {
            let t = parse_mil(&text, Rc::new(Cow::Owned(raw.to_vec())))?;
            t.into_iter().map(|(n, _, l)| Ok((n, l()?))).collect()
        };
        let t = read(&raw).unwrap();
        let names: Vec<_> = t.iter().map(|t| &t.0[..]).collect();
        assert_eq!(names, ["x_weight", "y", "z"]);
        let want = [0, 1, 2, 63, 64 + 3, 64 + 4, 64 + 5, 64 + 6];
        assert_eq!(t[0].1, want.map(|i| 1024.0 + i as f32));
        assert_eq!(t[1].1, [0.5, -0.5, 4.0, -256.0]);
        assert_eq!(t[2].1, [0.5, 2.0]);
        for cut in [raw.len() - 64, d + 30, b, 0] {
            assert!(read(&raw[..cut]).is_err(), "{cut}");
        }
    }

    /// A field of a protobuf message.
    fn field(k: u8, v: &[u8]) -> Vec<u8> {
        [&[k << 3 | 2, v.len() as u8], v].concat()
    }

    fn node(op: &str, name: &str, inputs: &[&str]) -> Vec<u8> {
        let mut n: Vec<u8> = inputs.iter().flat_map(|i| field(1, i.as_bytes())).collect();
        n.extend(field(3, name.as_bytes()));
        n.extend(field(4, op.as_bytes()));
        field(1, &n)
    }

    fn tensor(name: &str, dims: &[u8], ty: u8, k: u8, data: &[u8]) -> Vec<u8> {
        let mut t: Vec<u8> = dims.iter().flat_map(|&d| [8, d]).collect();
        t.extend([16, ty]);
        t.extend(field(k, data));
        t.extend(field(8, name.as_bytes()));
        field(5, &t)
    }

    fn onnx_bytes(graph: &[Vec<u8>]) -> Vec<u8> {
        let graph = graph.concat();
        let len = [graph.len() as u8 | 0x80, (graph.len() >> 7) as u8];
        [&[7 << 3 | 2], &len[..], &graph].concat()
    }

    /// An int8 matrix, a convolution known by its node only and a named bias.
    #[test]
    fn quantized_onnx() {
        let f = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let graph = [
            node(
                "MatMulInteger",
                "/layers.3/ff/MatMul_quant",
                &["x", "m_quantized"],
            ),
            node(
                "Conv",
                "/layers.3/conv/depthwise_conv/Conv",
                &["x", "onnx::1", "onnx::2"],
            ),
            tensor("m_quantized", &[2, 3], 2, 9, &[0, 100, 200, 103, 104, 105]),
            tensor("m_scale", &[], 1, 4, &f(&[0.5])),
            tensor("m_zero_point", &[], 2, 5, &[100]),
            tensor("onnx::1", &[1, 1, 2], 1, 9, &f(&[1.0, 2.0])),
            tensor("onnx::2", &[1], 1, 9, &f(&[3.0])),
            tensor("layers.3.ff.bias", &[3], 1, 9, &f(&[4.0, 5.0, 6.0])),
        ];
        let file = onnx_bytes(&graph);
        let load = |file: &[u8]| -> Result<Vec<Vec<f32>>> {
            let mut t = Tensors::new(false);
            let m = onnx::Model::parse(Rc::new(Cow::Owned(file.to_vec())))?;
            onnx_named(&m, &mut t, "")?;
            let out = vec![
                t.take("layers_3_ff_weight", &[3, 2])?,
                t.take("layers_3_conv_dw_weight", &[1, 1, 2])?,
                t.take("layers_3_conv_dw_bias", &[1])?,
                t.take("layers_3_ff_bias", &[3])?,
            ];
            t.done()?;
            Ok(out)
        };
        let got = load(&file).unwrap();
        assert_eq!(got[0], [-50.0, 1.5, 0.0, 2.0, 50.0, 2.5]);
        assert_eq!(got[1..], [vec![1.0, 2.0], vec![3.0], vec![4.0, 5.0, 6.0]]);
        for n in 0..file.len() {
            assert!(load(&file[..n]).is_err(), "cut at {n}");
        }
    }

    #[test]
    fn a_malformed_lstm_is_an_error() {
        let load = |bias: &[u8]| {
            let other = onnx_bytes(&[node("Relu", "relu", &["x"])]);
            let files = [
                ("encoder.int8.onnx", other.clone()),
                ("joint_decision.onnx", other),
                (
                    "decoder.onnx",
                    onnx_bytes(&[
                        tensor("module.prediction.embed.weight", &[1, 1], 1, 9, &[0; 4]),
                        node("LSTM", "lstm", &["x", "w", "r", "b"]),
                        tensor("w", &[1, 4, 1], 1, 9, &[0; 16]),
                        tensor("r", &[1, 4, 1], 1, 9, &[0; 16]),
                        tensor("b", bias, 1, 9, &[0; 32]),
                    ]),
                ),
            ];
            let files = files.map(|(n, f)| (n.to_string(), f));
            let files = AssetSource::memory(files.into_iter().collect());
            let mut t = Tensors::new(false);
            onnx(&files, &mut t)?;
            t.take("lstm_b", &[4])
        };
        assert_eq!(load(&[1, 8]).unwrap(), [0.0; 4]);
        for bad in [&[1][..], &[], &[2, 4]] {
            let e = format!("{:#}", load(bad).unwrap_err());
            assert!(e.contains("lstm_b"), "{e}");
        }
    }

    #[test]
    fn gate_order() {
        let v = vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
        let got = gates(v, [0, 2, 3, 1]).unwrap();
        assert_eq!(got, [1.0, 1.5, 3.0, 3.5, 4.0, 4.5, 2.0, 2.5]);
    }
}
