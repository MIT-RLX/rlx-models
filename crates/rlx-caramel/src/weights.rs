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

//! Checkpoint tensors by name, from safetensors or GGUF, and the form their matrices take in
//! memory: packed Q8_0 or Q4_K blocks, or f32.
//!
//! The bytes of the file are dropped once the graphs hold the weights. A graph compiled later
//! finds the large ones on pages shared with the first; if not, the file is read again.

use std::borrow::Cow;
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::AssetSource;
use rlx_gguf::{GgmlType, GgufFile};
use rlx_ir::quant::QuantScheme;
use safetensors::{Dtype, SafeTensors};

/// How the matrices of the transformers are held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// 8 bits, 1.1 GB for the published model.
    Q8,
    /// 4 bits, and 8 for the flow transformer, whose output changes most: 0.8 GB.
    Q4K,
    /// f32, 4.4 GB.
    Float,
}

impl Precision {
    /// For the matrix `name`.
    fn packed(self, name: &str) -> Option<GgmlType> {
        match self {
            Self::Q4K if !name.starts_with("feat_decoder.") => Some(GgmlType::Q4K),
            Self::Q8 | Self::Q4K => Some(GgmlType::Q8_0),
            Self::Float => None,
        }
    }
}

/// Values in a block of `t`.
fn block(t: GgmlType) -> usize {
    match t {
        GgmlType::Q8_0 => 32,
        GgmlType::Q4K => 256,
        _ => 1,
    }
}

fn scheme(t: GgmlType) -> Option<QuantScheme> {
    match t {
        GgmlType::Q8_0 => Some(QuantScheme::GgufQ8_0),
        GgmlType::Q4K => Some(QuantScheme::GgufQ4K),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct Entry {
    kind: GgmlType,
    shape: Vec<usize>,
    range: Range<usize>,
}

/// Tensors with the same number of columns, one under the other.
#[derive(Debug, Clone)]
pub struct Matrix {
    /// Names and rows.
    pub parts: Vec<(String, usize)>,
    pub cols: usize,
    /// Whether it may be quantized.
    pub pack: bool,
}

impl Matrix {
    pub fn rows(&self) -> usize {
        self.parts.iter().map(|p| p.1).sum()
    }
}

/// How a graph is to hold a [`Matrix`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Form {
    /// Rows of blocks, this many bytes in all.
    Packed(QuantScheme, usize),
    /// f32, transposed: `[cols, rows]`.
    Float,
}

/// Values in the largest matrix that is kept in f32.
const SMALL: usize = 1 << 16;

pub struct Weights<'a> {
    index: BTreeMap<String, Entry>,
    bytes: OnceCell<Cow<'a, [u8]>>,
    precision: Precision,
    used: RefCell<BTreeSet<String>>,
    /// The small tensors read so far.
    kept: RefCell<BTreeMap<String, Vec<f32>>>,
    /// Where to read the file again.
    source: Option<(AssetSource, String)>,
}

impl<'a> Weights<'a> {
    /// `precision` applies to a float file; a quantized one is used as it is.
    pub fn new(bytes: Cow<'a, [u8]>, precision: Option<Precision>) -> Result<Self> {
        let index = match bytes.starts_with(b"GGUF") {
            true => gguf_index(&bytes)?,
            false => safetensors_index(&bytes)?,
        };
        let has = |kind| index.values().any(|e| e.kind == kind);
        let stored = match (has(GgmlType::Q4K), has(GgmlType::Q8_0)) {
            (true, _) => Some(Precision::Q4K),
            (false, true) => Some(Precision::Q8),
            _ => None,
        };
        let precision = match (stored, precision) {
            (Some(s), Some(p)) if s != p => {
                bail!("the file is quantized as {s:?} and cannot be used as {p:?}")
            }
            (Some(s), _) => s,
            (None, p) => p.unwrap_or(Precision::Q8),
        };
        Ok(Self {
            index,
            bytes: OnceCell::from(bytes),
            precision,
            used: RefCell::default(),
            kept: RefCell::default(),
            source: None,
        })
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Let go of the file's bytes. With `source` they are read again if needed.
    pub fn close(self, source: Option<(AssetSource, String)>) -> Weights<'static> {
        Weights {
            index: self.index,
            bytes: OnceCell::new(),
            precision: self.precision,
            used: self.used,
            kept: self.kept,
            source,
        }
    }

    /// Let go of bytes that were read again.
    pub fn close_again(&mut self) {
        if self.source.is_some() {
            self.bytes = OnceCell::new();
        }
    }

    fn bytes(&self) -> Result<&[u8]> {
        if let Some(b) = self.bytes.get() {
            return Ok(b);
        }
        let Some((files, name)) = &self.source else {
            bail!("the weights are not in memory any more");
        };
        let bytes = files.read_vec(name)?;
        let last = self.index.values().map(|e| e.range.end).max().unwrap_or(0);
        ensure!(
            bytes.len() >= last,
            "{name} has changed since it was loaded"
        );
        Ok(self.bytes.get_or_init(|| Cow::Owned(bytes)))
    }

    fn entry(&self, name: &str, shape: &[usize]) -> Result<&Entry> {
        let e = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("the checkpoint has no {name}"))?;
        ensure!(
            e.shape == shape,
            "{name} is {:?}, the config asks for {shape:?}",
            e.shape
        );
        self.used.borrow_mut().insert(name.to_string());
        Ok(e)
    }

    /// The shape of `name`.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        let e = self.index.get(name);
        Ok(&e
            .with_context(|| format!("the checkpoint has no {name}"))?
            .shape)
    }

    /// A small tensor in f32. It stays in memory.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let e = self.entry(name, shape)?;
        if let Some(v) = self.kept.borrow().get(name) {
            return Ok(v.clone());
        }
        let v = floats(e.kind, &self.bytes()?[e.range.clone()])?;
        self.kept.borrow_mut().insert(name.to_string(), v.clone());
        Ok(v)
    }

    /// How `m` will be held. Checks names and shapes too.
    pub fn form(&self, m: &Matrix) -> Result<Form> {
        let mut kinds = Vec::new();
        for (name, rows) in &m.parts {
            kinds.push(self.entry(name, &[*rows, m.cols])?.kind);
        }
        let stored = kinds[0];
        let target = match (scheme(stored), self.precision.packed(&m.parts[0].0)) {
            (Some(_), _) => {
                ensure!(
                    kinds.iter().all(|k| *k == stored),
                    "{} and its neighbours are stored in different ways",
                    m.parts[0].0
                );
                Some(stored)
            }
            (None, Some(t)) if m.pack && m.cols.is_multiple_of(block(t)) => Some(t),
            _ => None,
        };
        Ok(match target.and_then(|t| Some((t, scheme(t)?))) {
            Some((t, s)) => {
                let n = m.rows() * m.cols;
                let bytes = rlx_gguf::bytes_for_public(t, n).context("not whole blocks")?;
                Form::Packed(s, bytes)
            }
            None => Form::Float,
        })
    }

    /// The blocks of a [`Form::Packed`] matrix.
    pub fn packed(&self, m: &Matrix) -> Result<Vec<u8>> {
        let bytes = self.bytes()?;
        let mut out = Vec::new();
        for (name, _) in &m.parts {
            let e = &self.index[name];
            let raw = &bytes[e.range.clone()];
            match (scheme(e.kind), self.precision.packed(name)) {
                (Some(_), _) => out.extend_from_slice(raw),
                (None, Some(t)) => out.extend(quantize(e.kind, raw, t)?),
                (None, None) => bail!("{name} is not quantized"),
            }
        }
        Ok(out)
    }

    /// A [`Form::Float`] matrix, `[cols, rows]`.
    pub fn transposed(&self, m: &Matrix) -> Result<Vec<f32>> {
        // Too small for graphs to share: each asks again, long after the file is let go.
        let small = m.rows() * m.cols <= SMALL;
        let mut rows = Vec::with_capacity(m.rows() * m.cols);
        for (name, n) in &m.parts {
            if small {
                rows.extend(self.f32(name, &[*n, m.cols])?);
                continue;
            }
            let e = &self.index[name];
            rows.extend(floats(e.kind, &self.bytes()?[e.range.clone()])?);
        }
        Ok(transpose(&rows, m.rows(), m.cols))
    }

    /// A table to look rows up in, held as the matrices are.
    pub fn table(&self, name: &str, rows: usize, cols: usize) -> Result<Table> {
        let m = Matrix {
            parts: vec![(name.to_string(), rows)],
            cols,
            pack: true,
        };
        let (kind, bytes) = match self.form(&m)? {
            Form::Packed(QuantScheme::GgufQ4K, _) => (GgmlType::Q4K, self.packed(&m)?),
            Form::Packed(..) => (GgmlType::Q8_0, self.packed(&m)?),
            Form::Float => {
                let e = &self.index[name];
                (e.kind, self.bytes()?[e.range.clone()].to_vec())
            }
        };
        let row = bytes.len() / rows;
        Ok(Table { kind, bytes, row })
    }

    /// Check that every tensor has been read.
    pub fn check_all_used(&self) -> Result<()> {
        let used = self.used.borrow();
        let left: Vec<&String> = self.index.keys().filter(|k| !used.contains(*k)).collect();
        ensure!(
            left.is_empty(),
            "the checkpoint has {} tensors this model does not know, among them {:?}",
            left.len(),
            &left[..left.len().min(4)]
        );
        Ok(())
    }

    /// Write a GGUF file with the matrices for which `pack` holds quantized, and the rest as
    /// they are. Tensors keep their names. The file gets its name when it is complete.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_quantized(
        &self,
        path: &std::path::Path,
        to: Precision,
        pack: impl Fn(&str) -> bool,
    ) -> Result<()> {
        ensure!(to != Precision::Float, "choose Q8 or Q4K");
        let bytes = self.bytes()?;
        let mut out = rlx_gguf::writer::GgufWriter::new();
        out.set_arch("caramel-2");
        for (name, e) in &self.index {
            ensure!(
                scheme(e.kind).is_none(),
                "the weights are quantized already"
            );
            let fits = |t: &GgmlType| e.shape.len() == 2 && e.shape[1].is_multiple_of(block(*t));
            let target = to.packed(name).filter(|t| pack(name) && fits(t));
            let kind = target.unwrap_or(e.kind);
            // GGUF lists the innermost dimension first.
            let shape = e.shape.iter().rev().copied().collect();
            out.add_tensor_later(name.clone(), shape, kind)?;
        }
        let mut part = path.as_os_str().to_owned();
        part.push(".part");
        let part = std::path::PathBuf::from(part);
        let written = out.write_to_path_with(&part, |t| {
            let e = &self.index[&t.name];
            let raw = &bytes[e.range.clone()];
            match t.dtype == e.kind {
                true => Ok(raw.to_vec()),
                false => quantize(e.kind, raw, t.dtype),
            }
        });
        let done = written.and_then(|()| {
            std::fs::rename(&part, path).with_context(|| format!("write {}", path.display()))
        });
        if done.is_err() {
            // It may not even be there.
            let _ = std::fs::remove_file(&part);
        }
        done
    }
}

/// Rows of values in the form the file or the precision gives them.
pub struct Table {
    kind: GgmlType,
    bytes: Vec<u8>,
    row: usize,
}

impl Table {
    pub fn row(&self, i: usize) -> Result<Vec<f32>> {
        let raw = self.bytes.get(i * self.row..(i + 1) * self.row);
        floats(self.kind, raw.context("no such row")?)
    }
}

fn safetensors_index(bytes: &[u8]) -> Result<BTreeMap<String, Entry>> {
    let file = SafeTensors::deserialize(bytes).context("safetensors")?;
    let mut out = BTreeMap::new();
    for (name, view) in file.tensors() {
        let kind = match view.dtype() {
            Dtype::F32 => GgmlType::F32,
            Dtype::F16 => GgmlType::F16,
            Dtype::BF16 => GgmlType::BF16,
            other => bail!("{name}: {other:?} is not supported"),
        };
        // The view is a slice of `bytes`.
        let start = view.data().as_ptr() as usize - bytes.as_ptr() as usize;
        let entry = Entry {
            kind,
            shape: view.shape().to_vec(),
            range: start..start + view.data().len(),
        };
        out.insert(name, entry);
    }
    Ok(out)
}

fn gguf_index(bytes: &[u8]) -> Result<BTreeMap<String, Entry>> {
    let file = GgufFile::header_from_bytes(bytes).map_err(|e| anyhow!("gguf: {e}"))?;
    let mut out = BTreeMap::new();
    for t in file.tensors.values() {
        if !matches!(
            t.dtype,
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::Q4K
        ) {
            bail!("{}: {:?} is not supported", t.name, t.dtype);
        }
        let range = (|| {
            let n = t.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
            let len = rlx_gguf::bytes_for_public(t.dtype, n)?;
            let start = usize::try_from(file.data_offset().checked_add(t.offset)?).ok()?;
            let end = start.checked_add(len)?;
            (end <= bytes.len()).then_some(start..end)
        })();
        let entry = Entry {
            kind: t.dtype,
            shape: t.shape.iter().rev().copied().collect(),
            range: range.with_context(|| format!("{} runs past the end of the file", t.name))?,
        };
        out.insert(t.name.clone(), entry);
    }
    Ok(out)
}

fn floats(kind: GgmlType, raw: &[u8]) -> Result<Vec<f32>> {
    let half = |f: fn([u8; 2]) -> f32| raw.chunks_exact(2).map(|b| f([b[0], b[1]])).collect();
    Ok(match kind {
        GgmlType::F32 => raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        GgmlType::BF16 => half(|b| half::bf16::from_le_bytes(b).to_f32()),
        GgmlType::F16 => half(|b| half::f16::from_le_bytes(b).to_f32()),
        GgmlType::Q8_0 => rlx_gguf::dequant_q8_0(raw, raw.len() / 34 * 32)?,
        GgmlType::Q4K => rlx_gguf::dequant_q4_k(raw, raw.len() / 144 * 256)?,
        other => bail!("{other:?} is not supported"),
    })
}

/// Encode a float tensor in blocks, on all cores where there are threads.
fn quantize(from: GgmlType, raw: &[u8], to: GgmlType) -> Result<Vec<u8>> {
    let width = rlx_gguf::bytes_for_public(from, 1).context("not a float type")?;
    let part = |raw: &[u8]| rlx_gguf::quantize::quantize(&floats(from, raw)?, to);
    #[cfg(target_family = "wasm")]
    let threads = 1;
    #[cfg(not(target_family = "wasm"))]
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let blocks = raw.len() / width / block(to);
    if threads == 1 || blocks < 4096 {
        return part(raw);
    }
    let size = blocks.div_ceil(threads) * block(to) * width;
    let parts: Vec<Result<Vec<u8>>> = std::thread::scope(|s| {
        let jobs: Vec<_> = raw
            .chunks(size)
            .map(|raw| s.spawn(move || part(raw)))
            .collect();
        let join = |j: std::thread::ScopedJoinHandle<'_, _>| {
            j.join()
                .unwrap_or_else(|_| Err(anyhow!("the quantizer panicked")))
        };
        jobs.into_iter().map(join).collect()
    });
    let mut out = Vec::new();
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// `[rows, cols]` to `[cols, rows]`, in tiles that stay in cache.
pub fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut out = vec![0.0; rows * cols];
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..(r0 + TILE).min(rows) {
                for c in c0..(c0 + TILE).min(cols) {
                    out[c * rows + r] = data[r * cols + c];
                }
            }
        }
    }
    out
}
