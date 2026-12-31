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

//! Model files: the `.tzf` pack (TZF1 to TZF7, plain or gzip) and the float32 checkpoint
//! (`model.safetensors` with its JSON files), both as named tensors.
//!
//! Integer tensors stay integers. rlx multiplies by GGUF blocks of 32 values, and the packs
//! scale whole multiples of 32, so int4 becomes `Q4_0` and int8 `Q8_0` with the same codes and
//! the same scales. Rows with one f32 scale get blocks of scale 1 and a factor on the output.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Read;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::AssetSource;
use rlx_ir::quant::QuantScheme;

/// Values in a GGUF block.
const BLOCK: usize = 32;
/// 1.0 as an f16.
const ONE: u16 = 0x3c00;

pub(crate) enum Data {
    F32(Vec<f32>),
    /// `rows` × `row` codes: int8, or int4 plus 8 two to a byte, the low half first. Every
    /// `group` codes share a scale; `half` has the scales' f16 bits when they were stored so.
    Int {
        bits: u8,
        group: usize,
        row: usize,
        codes: Vec<u8>,
        scales: Vec<f32>,
        half: Option<Vec<u16>>,
    },
}

pub(crate) struct Tensor {
    pub dims: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    fn rows(&self) -> usize {
        self.dims.first().copied().unwrap_or(1)
    }

    /// The values as f32, rows without their padding.
    pub fn f32(&self) -> Cow<'_, [f32]> {
        let (rows, len) = (self.rows(), self.dims.iter().product::<usize>());
        match &self.data {
            Data::F32(v) => v.into(),
            Data::Int {
                bits,
                group,
                row,
                codes,
                scales,
                ..
            } => {
                let k = len / rows;
                let mut out = Vec::with_capacity(len);
                for r in 0..rows {
                    for c in 0..k {
                        let i = r * row + c;
                        out.push(f32::from(code(codes, *bits, i)) * scales[i / group]);
                    }
                }
                out.into()
            }
        }
    }

    /// Rows `ids` as a layer of `k` inputs without bias.
    pub fn layer(&self, name: String, k: usize, ids: &[u32]) -> Lin {
        Lin {
            name,
            n: ids.len(),
            k,
            w: Weight::new(self, k, ids),
            b: None,
        }
    }
}

fn code(codes: &[u8], bits: u8, i: usize) -> i8 {
    if bits == 8 {
        codes[i] as i8
    } else {
        ((codes[i / 2] >> (4 * (i % 2))) & 15) as i8 - 8
    }
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// A matrix `n × k` to multiply rows of `k` values by.
#[derive(Clone)]
pub(crate) enum Weight {
    /// `k × n`, row-major.
    F32(Arc<Vec<f32>>),
    /// GGUF blocks, `n` rows of `pad` values (`pad ≥ k`, the rest zeros).
    Blocks {
        scheme: QuantScheme,
        pad: usize,
        bytes: Arc<Vec<u8>>,
        /// A factor for each of the `n` outputs.
        scale: Option<Arc<Vec<f32>>>,
    },
}

/// A linear layer.
#[derive(Clone)]
pub(crate) struct Lin {
    pub name: String,
    pub n: usize,
    pub k: usize,
    pub w: Weight,
    pub b: Option<Arc<Vec<f32>>>,
}

impl Weight {
    /// Rows `ids` of `k` values.
    fn new(t: &Tensor, k: usize, ids: &[u32]) -> Weight {
        if let Data::Int {
            bits,
            group,
            row,
            codes,
            scales,
            half,
        } = &t.data
            && row % BLOCK == 0
            && group % BLOCK == 0
            && (half.is_some() || group == row)
        {
            let at = if *bits == 4 { 2 + BLOCK / 2 } else { 2 + BLOCK };
            let mut bytes = Vec::with_capacity(ids.len() * row / BLOCK * at);
            for &r in ids {
                for b in 0..row / BLOCK {
                    let i = r as usize * row + b * BLOCK;
                    let s = half.as_ref().map_or(ONE, |h| h[i / group]);
                    bytes.extend(s.to_le_bytes());
                    if *bits == 8 {
                        bytes.extend(&codes[i..i + BLOCK]);
                    } else {
                        // the pack pairs neighbours, GGUF value j with value j + 16
                        let q = |j: usize| (code(codes, 4, i + j) + 8) as u8;
                        bytes.extend((0..BLOCK / 2).map(|j| q(j) | q(j + BLOCK / 2) << 4));
                    }
                }
            }
            return Weight::Blocks {
                scheme: if *bits == 4 {
                    QuantScheme::GgufQ4_0
                } else {
                    QuantScheme::GgufQ8_0
                },
                pad: *row,
                bytes: Arc::new(bytes),
                scale: half
                    .is_none()
                    .then(|| Arc::new(ids.iter().map(|&r| scales[r as usize]).collect())),
            };
        }
        let v = t.f32();
        let n = ids.len();
        let mut w = vec![0.0; n * k];
        for (j, &r) in ids.iter().enumerate() {
            for c in 0..k {
                w[c * n + j] = v[r as usize * k + c];
            }
        }
        Weight::F32(Arc::new(w))
    }
}

/// Token embeddings: int8 rows with a scale each, or f32.
pub(crate) enum Emb {
    F32(Vec<f32>),
    I8(Vec<u8>, Vec<f32>),
}

impl Emb {
    pub fn row(&self, id: usize, out: &mut [f32]) {
        let d = out.len();
        match self {
            Emb::F32(v) => out.copy_from_slice(&v[id * d..(id + 1) * d]),
            Emb::I8(q, s) => {
                for (o, &c) in out.iter_mut().zip(&q[id * d..(id + 1) * d]) {
                    *o = f32::from(c as i8) * s[id];
                }
            }
        }
    }
}

/// A model file's settings, tensors and token pieces.
pub(crate) struct Pack {
    pub cfg: BTreeMap<String, i32>,
    pub text: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, Tensor>,
    pub pieces: Vec<String>,
}

impl Pack {
    /// The model in `files`: its only `.tzf.gz` or `.tzf`, else a float32 checkpoint.
    pub fn open(files: &AssetSource) -> Result<Pack> {
        let names = files.names()?;
        let packs: Vec<&String> = names
            .iter()
            .filter(|n| n.ends_with(".tzf") || n.ends_with(".tzf.gz"))
            .collect();
        match packs[..] {
            [name] => {
                let raw = files.read(name)?;
                Pack::parse(&gunzip(&raw).with_context(|| format!("unpack {name}"))?)
                    .with_context(|| format!("read {name}"))
            }
            [] => float_checkpoint(files),
            _ => bail!("tinyasr: several packs ({packs:?}): give a directory with one of them"),
        }
    }

    pub fn parse(b: &[u8]) -> Result<Pack> {
        let mut r = Cursor { b, p: 0 };
        let magic = r.take(4)?;
        ensure!(
            magic.starts_with(b"TZF") && (b'1'..=b'7').contains(&magic[3]),
            "not a TZF1 to TZF7 file"
        );
        let version = magic[3] - b'0';
        let mut cfg = BTreeMap::new();
        for _ in 0..r.u32()? {
            cfg.insert(r.text()?, r.u32()? as i32);
        }
        let mut text = BTreeMap::new();
        if version >= 3 {
            for _ in 0..r.u32()? {
                text.insert(r.text()?, r.text()?);
            }
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..r.u32()? {
            let name = r.text()?;
            let t = r.tensor(version).with_context(|| name.clone())?;
            if tensors.insert(name.clone(), t).is_some() {
                bail!("{name} is there twice");
            }
        }
        let pieces = (0..r.u32()?).map(|_| r.text()).collect::<Result<_>>()?;
        ensure!(r.p == b.len(), "{} bytes after the end", b.len() - r.p);
        Ok(Pack {
            cfg,
            text,
            tensors,
            pieces,
        })
    }

    /// Setting `k`, within `lo..=hi`.
    pub fn c(&self, k: &str, lo: usize, hi: usize) -> Result<usize> {
        let v = *self
            .cfg
            .get(k)
            .ok_or_else(|| anyhow!("setting {k} is missing"))?;
        usize::try_from(v)
            .ok()
            .filter(|v| (lo..=hi).contains(v))
            .ok_or_else(|| anyhow!("setting {k} is {v}, expected {lo} to {hi}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn take(&mut self, name: &str) -> Result<Tensor> {
        self.tensors
            .remove(name)
            .ok_or_else(|| anyhow!("tensor {name} is missing"))
    }

    /// Tensor `name` of these dimensions as f32.
    pub fn vec(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let t = self.take(name)?;
        ensure!(
            t.dims == dims,
            "tensor {name} is {:?}, expected {dims:?}",
            t.dims
        );
        Ok(t.f32().into_owned())
    }

    /// One finite value, stored as `[]` or `[1]`.
    pub fn scalar(&mut self, name: &str) -> Result<f32> {
        let t = self.take(name)?;
        ensure!(
            t.dims.iter().product::<usize>() == 1,
            "tensor {name} is {:?}, expected one value",
            t.dims
        );
        let v = t.f32()[0];
        ensure!(v.is_finite(), "tensor {name} is {v}");
        Ok(v)
    }

    /// The linear layer `name` (`.weight`, and `.bias` if `bias`) from `k` values to `n`
    /// (any number if `None`).
    pub fn lin(&mut self, name: &str, bias: bool, n: Option<usize>, k: usize) -> Result<Lin> {
        let mut l = self.matrix(&format!("{name}.weight"), n, k)?;
        if bias {
            l.b = Some(Arc::new(self.vec(&format!("{name}.bias"), &[l.n])?));
        }
        Ok(l)
    }

    /// The weight `name` as a layer without bias.
    pub fn matrix(&mut self, name: &str, n: Option<usize>, k: usize) -> Result<Lin> {
        let t = self.take(name)?;
        let rows = t.rows();
        ensure!(
            t.dims.len() >= 2
                && t.dims[1..].iter().product::<usize>() == k
                && n.is_none_or(|n| n == rows),
            "tensor {name} is {:?}, expected {} rows of {k}",
            t.dims,
            n.map_or("any".to_string(), |n| n.to_string())
        );
        let ids: Vec<u32> = (0..rows as u32).collect();
        Ok(t.layer(name.to_string(), k, &ids))
    }

    /// Token embeddings: (rows, width, values).
    pub fn emb(&mut self, name: &str) -> Result<(usize, usize, Emb)> {
        let t = self.take(name)?;
        let [n, d] = t.dims[..] else {
            bail!("tensor {name} is {:?}, expected a matrix", t.dims);
        };
        let keep =
            matches!(&t.data, Data::Int { bits: 8, group, row, .. } if *row == d && *group == d);
        Ok((
            n,
            d,
            match t.data {
                Data::Int { codes, scales, .. } if keep => Emb::I8(codes, scales),
                data => Emb::F32(
                    Tensor {
                        dims: vec![n, d],
                        data,
                    }
                    .f32()
                    .into_owned(),
                ),
            },
        ))
    }
}

/// Plain bytes of a file that may be gzip.
pub(crate) fn gunzip(raw: &[u8]) -> Result<Cow<'_, [u8]>> {
    if !raw.starts_with(&[0x1f, 0x8b]) {
        return Ok(raw.into());
    }
    let mut out = Vec::new();
    flate2::read::MultiGzDecoder::new(raw).read_to_end(&mut out)?;
    Ok(out.into())
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| anyhow!("the file ends early"))?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn text(&mut self) -> Result<String> {
        let b = self.take(2)?;
        let n = usize::from(u16::from_le_bytes([b[0], b[1]]));
        Ok(String::from_utf8(self.take(n)?.to_vec())?)
    }
    fn align(&mut self) -> Result<()> {
        self.take(self.p.wrapping_neg() % 4).map(|_| ())
    }

    fn tensor(&mut self, version: u8) -> Result<Tensor> {
        let int = version >= 2 && self.u8()? != 0;
        let dims = (0..self.u8()?)
            .map(|_| Ok(self.u32()? as usize))
            .collect::<Result<Vec<_>>>()?;
        let len = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        let len = len
            .filter(|&n| n > 0 && n <= 1 << 30)
            .ok_or_else(|| anyhow!("impossible size {dims:?}"))?;
        let f32s = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        if !int {
            self.align()?;
            let data = Data::F32(f32s(self.take(len * 4)?));
            return Ok(Tensor { dims, data });
        }
        let (bits, group, scale) = (self.u8()?, self.u32()? as usize, self.u8()?);
        ensure!(
            matches!(bits, 4 | 8) && (1..=1 << 20).contains(&group) && scale <= 1,
            "unknown integer format ({bits} bits, groups of {group}, scales {scale})"
        );
        let rows = dims.first().copied().unwrap_or(1);
        let row = (len / rows).div_ceil(group) * group;
        let total = rows * row;
        self.align()?;
        let codes = self.take(if bits == 8 { total } else { total.div_ceil(2) })?;
        let codes = codes.to_vec();
        self.align()?;
        let n = total / group;
        let (scales, half) = if scale == 1 {
            let h: Vec<u16> = self
                .take(n * 2)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            (h.iter().map(|&h| f16_to_f32(h)).collect(), Some(h))
        } else {
            (f32s(self.take(n * 4)?), None)
        };
        let data = Data::Int {
            bits,
            group,
            row,
            codes,
            scales,
            half,
        };
        Ok(Tensor { dims, data })
    }
}

/// `checkpoints/float32/<name>` of the hub: the training layout, which differs from the
/// packs' in the Zapformer stacks' projection (not scaled) and in vocabulary blocks nobody
/// uses (left out).
fn float_checkpoint(files: &AssetSource) -> Result<Pack> {
    let first = |names: [&'static str; 2]| names.into_iter().find(|n| files.exists(n));
    let weights = first(["model.safetensors", "model.dequantized.safetensors"])
        .ok_or_else(|| anyhow!("tinyasr: no .tzf.gz pack and no model.safetensors here"))?;
    let config = first(["runtime_config.json", "config.json"])
        .ok_or_else(|| anyhow!("tinyasr: {weights} without config.json"))?;
    let v: serde_json::Value = files.read_json(config)?;
    let pieces: Vec<String> = match v.get("tokens") {
        Some(t) => serde_json::from_value(t.clone())?,
        None => files.read_json("tokens.json")?,
    };
    let mut p = Pack {
        cfg: serde_json::from_value(v["runtime_config"].clone()).context("runtime_config")?,
        text: serde_json::from_value(v["text_config"].clone()).context("text_config")?,
        tensors: BTreeMap::new(),
        pieces,
    };
    let head = "eou_head.dequantized.safetensors";
    for name in [Some(weights), files.exists(head).then_some(head)]
        .into_iter()
        .flatten()
    {
        let raw = files.read(name)?;
        for (k, t) in safetensors::SafeTensors::deserialize(&raw)?.tensors() {
            ensure!(
                t.dtype() == safetensors::Dtype::F32,
                "{name}: {k} is {:?}, expected F32",
                t.dtype()
            );
            let data = t.data().as_chunks().0.iter();
            let data = data.map(|&c| f32::from_le_bytes(c));
            p.tensors.insert(
                k,
                Tensor {
                    dims: t.shape().to_vec(),
                    data: Data::F32(data.collect()),
                },
            );
        }
    }
    for (k, t) in &mut p.tensors {
        if k.starts_with("encoder.encoders.")
            && k.ends_with(".proj.weight")
            && let Data::F32(v) = &mut t.data
        {
            ensure!(t.dims.len() == 2, "{k}: {:?} is no matrix", t.dims);
            let s = ((t.dims[1] as f64).powf(-0.5) / 0.3) as f32;
            v.iter_mut().for_each(|v| *v *= s);
        }
    }
    let rows = |p: &Pack| {
        p.tensors
            .get("joiner.output_linear.weight")
            .map(Tensor::rows)
    };
    if let Some(rows) = rows(&p).filter(|&r| r < p.pieces.len()) {
        let (size, shared) = (p.c("lang_size", 1, 1 << 16)?, p.c("shared", 0, 1 << 16)?);
        let mut keep: Vec<usize> = (0..shared).collect();
        for a in (shared..p.pieces.len()).step_by(size) {
            let block = a..(a + size).min(p.pieces.len());
            if p.pieces[block.clone()].iter().any(|s| s != "<unused>") {
                keep.extend(block);
            }
        }
        ensure!(
            keep.len() == rows,
            "{rows} output rows for {} tokens in use",
            keep.len()
        );
        for k in [
            "decoder.embedding.weight",
            "joiner.output_linear.weight",
            "joiner.output_linear.bias",
        ] {
            let mut t = p.take(k)?;
            ensure!(!t.dims.is_empty() && !t.dims.contains(&0), "{k} is empty");
            t.dims[0] = p.pieces.len();
            let d: usize = t.dims[1..].iter().product();
            let mut full = vec![0.0; t.dims[0] * d];
            if let Data::F32(v) = &t.data {
                for (r, &to) in v.chunks_exact(d).zip(&keep) {
                    full[to * d..(to + 1) * d].copy_from_slice(r);
                }
            }
            t.data = Data::F32(full);
            p.tensors.insert(k.to_string(), t);
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves() {
        for (h, f) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
        ] {
            assert_eq!(f16_to_f32(h), f);
        }
    }

    /// Two rows of 48 int4 codes in groups of 64: the blocks hold the pack's own codes.
    #[test]
    fn int4_blocks_keep_the_codes() {
        let codes: Vec<u8> = (0..64).map(|i| (i * 7 % 256) as u8).collect();
        let half = vec![0x3800, 0x4000];
        let t = || Tensor {
            dims: vec![2, 48],
            data: Data::Int {
                bits: 4,
                group: 64,
                row: 64,
                codes: codes.clone(),
                scales: vec![0.5, 2.0],
                half: Some(half.clone()),
            },
        };
        let Weight::Blocks { bytes, pad, .. } = Weight::new(&t(), 48, &[0, 1]) else {
            panic!("widened");
        };
        assert_eq!((bytes.len(), pad), (4 * 18, 64));
        let want = t();
        let want = want.f32();
        for r in 0..2 {
            for c in 0..48 {
                let b = &bytes[(r * 2 + c / 32) * 18..][..18];
                let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let j = c % 32;
                let q = b[2 + j % 16] >> (4 * (j / 16)) & 15;
                assert_eq!((f32::from(q) - 8.0) * s, want[r * 48 + c]);
            }
        }
    }

    #[test]
    fn broken_files_are_errors() {
        assert!(Pack::parse(b"TZF9").is_err());
        assert!(Pack::parse(b"TZF1\x01\0\0\0").is_err());
        assert!(gunzip(&[0x1f, 0x8b, 1, 2]).is_err());
    }
}
