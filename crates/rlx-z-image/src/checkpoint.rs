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

//! Weight files: safetensors (one file or shards) and GGUF.
//!
//! Tensors are found by the names of the published single-file checkpoint and read from disk one
//! at a time. Matrices stay in the precision they are stored in, except that f16 is held in f32 or,
//! on request, in bf16. The formats of ComfyUI's quantized files follow comfy-kitchen 0.2.45
//! (Apache-2.0).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rlx_gguf::{GgmlType, GgufFile};
use rlx_ir::lowp_codec::fp8_b128;
use rlx_ir::quant::{QuantScheme, ScaledFormat};
use serde_json::Value;

/// Largest safetensors header read, as in the safetensors crate.
const MAX_HEADER: u64 = 100_000_000;

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Gguf(GgmlType),
    /// safetensors dtype
    Plain(String),
}

struct Entry {
    file: usize,
    kind: Kind,
    /// Outermost dimension first.
    shape: Vec<usize>,
    offset: u64,
    len: usize,
}

/// How ComfyUI stored a matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Fp8,
    Nvfp4,
    /// With `rotate`, every run of that many inputs was multiplied by a Hadamard matrix.
    Int8 {
        rotate: Option<usize>,
    },
}

/// How a matrix goes into the graph.
#[derive(Default)]
pub struct Layout {
    /// Scheme and size in bytes; `None` is dense f32.
    pub packed: Option<(QuantScheme, usize)>,
    /// Factor of each output, or one for all.
    pub scale: Option<Vec<f32>>,
    /// Size of the Hadamard blocks the input is multiplied by.
    pub rotate: Option<usize>,
}

/// An open checkpoint.
pub struct Checkpoint {
    label: String,
    files: Vec<Mutex<File>>,
    entries: BTreeMap<String, Entry>,
    formats: BTreeMap<String, Format>,
    read: Mutex<BTreeSet<String>>,
    foreign: Vec<String>,
    floats_as_bf16: bool,
}

fn layer(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

fn squeezed(shape: &[usize]) -> Vec<usize> {
    shape.iter().copied().filter(|&d| d != 1).collect()
}

impl Checkpoint {
    /// Open a file, or a directory with one checkpoint. When a name starts with one of
    /// `prefixes`, only the tensors under that prefix belong to the model. `rename` maps a
    /// published name to the one looked up.
    pub fn open(path: &Path, prefixes: &[&str], rename: fn(&str) -> String) -> Result<Self> {
        let mut ck = Self {
            label: path.display().to_string(),
            files: Vec::new(),
            entries: BTreeMap::new(),
            formats: BTreeMap::new(),
            read: Mutex::default(),
            foreign: Vec::new(),
            floats_as_bf16: false,
        };
        let mut found = Vec::new();
        let mut quant = Vec::new();
        for file in weight_files(path)? {
            let context = || format!("reading {}", file.display());
            let mut f = File::open(&file).with_context(context)?;
            let index = ck.files.len();
            let mut magic = [0u8; 4];
            let read = f.read(&mut magic).with_context(context)?;
            f.seek(SeekFrom::Start(0))?;
            if read == 4 && &magic == b"GGUF" {
                gguf_entries(&file, &f, index, &mut found).with_context(context)?;
            } else {
                safetensors_entries(&mut f, index, &mut found, &mut quant).with_context(context)?;
            }
            ck.files.push(Mutex::new(f));
        }
        let prefix = prefixes
            .iter()
            .find(|p| found.iter().any(|(n, _)| n.starts_with(**p)))
            .copied()
            .unwrap_or("");
        for (name, entry) in found {
            let Some(rest) = name.strip_prefix(prefix) else {
                ck.foreign.push(name);
                continue;
            };
            let name = rename(rest);
            ensure!(
                ck.entries.insert(name.clone(), entry).is_none(),
                "{}: tensor {name} is there twice",
                ck.label
            );
        }
        ck.find_formats(quant, prefix, rename)?;
        Ok(ck)
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.floats_as_bf16 = on;
    }

    /// Note the ComfyUI format of each layer that has one.
    fn find_formats(
        &mut self,
        quant: Vec<Value>,
        prefix: &str,
        rename: fn(&str) -> String,
    ) -> Result<()> {
        for q in quant {
            let layers = q.get("layers").and_then(Value::as_object);
            for (name, conf) in layers.context("_quantization_metadata has no layers")? {
                let name = name.strip_prefix(prefix).unwrap_or(name);
                let name = rename(&format!("{name}.weight"));
                let format = parse_format(conf).with_context(|| name.clone())?;
                self.formats.insert(layer(&name).to_string(), format);
            }
        }
        let names: Vec<String> = self.entries.keys().cloned().collect();
        for name in &names {
            if let Some(l) = name.strip_suffix(".comfy_quant") {
                let conf = serde_json::from_slice(&self.bytes(name)?)
                    .with_context(|| format!("{name} is not JSON"))?;
                let format = parse_format(&conf).with_context(|| name.clone())?;
                self.formats.insert(l.to_string(), format);
            }
        }
        for (name, e) in &self.entries {
            let Kind::Plain(dtype) = &e.kind else {
                continue;
            };
            let stated = self.formats.get(layer(name));
            match dtype.as_str() {
                "F8_E4M3" if name.ends_with(".weight") && stated.is_none() => {
                    self.formats.insert(layer(name).to_string(), Format::Fp8);
                }
                "I8" | "U8" if name.ends_with(".weight") && stated.is_none() => {
                    bail!(
                        "{}: {name} is {dtype} without a comfy_quant format",
                        self.label
                    )
                }
                _ => {}
            }
        }
        // Marker of the older scaled fp8 files.
        if self.entries.contains_key("scaled_fp8") {
            self.mark("scaled_fp8");
        }
        Ok(())
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Shape of a tensor, outermost dimension first.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entry(name)?.shape)
    }

    /// Number of blocks named `{prefix}.0.`, `{prefix}.1.`, …
    pub fn count(&self, prefix: &str) -> usize {
        self.entries
            .keys()
            .filter_map(|k| k.strip_prefix(prefix)?.strip_prefix('.'))
            .filter_map(|k| k.split('.').next()?.parse::<usize>().ok())
            .max()
            .map_or(0, |n| n.saturating_add(1))
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .with_context(|| format!("{}: no tensor {name}", self.label))
    }

    fn mark(&self, name: &str) {
        let mut read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        read.insert(name.to_string());
    }

    fn read_at(&self, e: &Entry, start: usize, len: usize) -> Result<Vec<u8>> {
        debug_assert!(start + len <= e.len);
        let mut out = vec![0u8; len];
        let mut f = self.files[e.file]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        f.seek(SeekFrom::Start(e.offset + start as u64))?;
        f.read_exact(&mut out)
            .with_context(|| format!("reading {}", self.label))?;
        Ok(out)
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        self.mark(name);
        self.read_at(e, 0, e.len)
    }

    /// Check the shape, where dimensions of 1 do not count.
    fn check(&self, name: &str, shape: &[usize]) -> Result<&Entry> {
        let e = self.entry(name)?;
        ensure!(
            squeezed(&e.shape) == squeezed(shape),
            "{}: {name} has shape {:?}, expected {shape:?}",
            self.label,
            e.shape
        );
        Ok(e)
    }

    /// A tensor of plain floats.
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let e = self.check(name, shape)?;
        to_f32(&e.kind, &self.bytes(name)?, shape.iter().product())
            .with_context(|| format!("{}: {name}", self.label))
    }

    /// The scales of a quantized layer under its newer or older name.
    fn scales(&self, name: &str) -> Result<Option<Vec<f32>>> {
        for suffix in ["weight_scale", "scale_weight"] {
            let s = format!("{}.{suffix}", layer(name));
            if let Some(e) = self.entries.get(&s) {
                return self.floats(&s, &e.shape.clone()).map(Some);
            }
        }
        Ok(None)
    }

    /// One scale per row, or one for all.
    fn row_scales(&self, name: &str, rows: usize) -> Result<Option<Vec<f32>>> {
        let scale = self.scales(name)?;
        if let Some(s) = &scale {
            ensure!(
                s.len() == 1 || s.len() == rows,
                "{}: {name} has {} scales for {rows} rows",
                self.label,
                s.len()
            );
        }
        Ok(scale)
    }

    /// How [`Self::packed`] stores the `[rows, cols]` matrix `name`.
    pub fn layout(&self, name: &str, rows: usize, cols: usize) -> Result<Layout> {
        let shape = &self.entry(name)?.shape;
        let format = self.formats.get(layer(name)).copied();
        let stored = match format {
            Some(Format::Nvfp4) => [rows, cols / 2],
            _ => [rows, cols],
        };
        let e = self.check(name, &stored)?;
        ensure!(
            shape.len() == 2,
            "{}: {name} has shape {shape:?}, expected a matrix",
            self.label
        );
        self.mark(name);
        let n = rows * cols;
        let dtype = |want: &str| -> Result<()> {
            ensure!(
                e.kind == Kind::Plain(want.into()),
                "{}: {name} is {:?}, its format needs {want}",
                self.label,
                e.kind
            );
            Ok(())
        };
        let packed = |scheme, bytes| Layout {
            packed: Some((scheme, bytes)),
            ..Layout::default()
        };
        Ok(match (format, &e.kind) {
            (Some(Format::Fp8), _) => {
                dtype("F8_E4M3")?;
                let bytes = fp8_b128::packed_bytes(rows, cols);
                bytes.map_or_else(Layout::default, |b| packed(QuantScheme::Fp8E4m3B128, b))
            }
            (Some(Format::Nvfp4), _) => {
                dtype("U8")?;
                ensure!(cols.is_multiple_of(16), "{name}: nvfp4 with {cols} inputs");
                if !cols.is_multiple_of(64) {
                    return Ok(Layout::default());
                }
                let scale2 = format!("{}.weight_scale_2", layer(name));
                Layout {
                    scale: Some(self.floats(&scale2, &[1])?),
                    ..packed(QuantScheme::GgufNVFP4, n / 64 * 36)
                }
            }
            (Some(Format::Int8 { rotate }), _) => {
                dtype("I8")?;
                if let Some(g) = rotate {
                    ensure!(
                        cols.is_multiple_of(g),
                        "{name}: rotation {g} of {cols} inputs"
                    );
                }
                if !cols.is_multiple_of(32) {
                    return Ok(Layout::default());
                }
                Layout {
                    scale: self.row_scales(name, rows)?,
                    rotate,
                    ..packed(QuantScheme::GgufQ8_0, n / 32 * 34)
                }
            }
            (None, Kind::Gguf(t)) if rlx_gguf::quant_scheme(*t).is_some() => {
                let scheme = rlx_gguf::quant_scheme(*t).context("scheme")?;
                packed(scheme, e.len)
            }
            (None, k) if self.is_bf16(k) => packed(QuantScheme::GgufBF16, 2 * n),
            _ => Layout::default(),
        })
    }

    fn is_bf16(&self, kind: &Kind) -> bool {
        match kind {
            Kind::Gguf(GgmlType::BF16) => true,
            Kind::Gguf(GgmlType::F32 | GgmlType::F16) => self.floats_as_bf16,
            Kind::Gguf(_) => false,
            Kind::Plain(d) => d == "BF16" || (matches!(&**d, "F32" | "F16") && self.floats_as_bf16),
        }
    }

    /// The matrix in the scheme [`Self::layout`] gives.
    pub fn packed(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        let raw = self.bytes(name)?;
        Ok(match self.formats.get(layer(name)) {
            Some(Format::Fp8) => {
                let scale = self.row_scales(name, rows)?.unwrap_or_else(|| vec![1.0]);
                let blocks = cols / fp8_b128::QK;
                let scales: Vec<f32> = (0..rows * blocks)
                    .map(|b| scale[(b / blocks) % scale.len()])
                    .collect();
                fp8_b128::pack(&raw, &scales, rows, cols).map_err(anyhow::Error::msg)?
            }
            Some(Format::Nvfp4) => {
                let all: Vec<usize> = (0..rows).collect();
                pack_nvfp4(&raw, &self.nvfp4_scales(name, rows, cols, &all)?, cols)
            }
            Some(Format::Int8 { .. }) => {
                let one = f16::ONE.to_le_bytes();
                let mut out = Vec::with_capacity(raw.len() / 32 * 34);
                for q in raw.chunks_exact(32) {
                    out.extend_from_slice(&one);
                    out.extend_from_slice(q);
                }
                out
            }
            None if self.floats_as_bf16
                && matches!(
                    self.layout(name, rows, cols)?.packed,
                    Some((QuantScheme::GgufBF16, _))
                ) =>
            {
                let values = to_f32(&e.kind, &raw, rows * cols)?;
                let half = |v: f32| bf16::from_f32(v).to_le_bytes();
                values.into_iter().flat_map(half).collect()
            }
            None => raw,
        })
    }

    /// The block scales of the rows `at` of an nvfp4 matrix as F8_E4M3 codes, row by row.
    fn nvfp4_scales(&self, name: &str, rows: usize, cols: usize, at: &[usize]) -> Result<Vec<u8>> {
        let name = format!("{}.weight_scale", layer(name));
        let e = self.entry(&name)?;
        ensure!(
            e.kind == Kind::Plain("F8_E4M3".into()),
            "{}: {name} is {:?}, expected F8_E4M3",
            self.label,
            e.kind
        );
        // cuBLAS's block-linear layout: blocks of 128 rows and 4 scales, 16 scales of one block of
        // rows next to each other.
        let per_row = cols / 16;
        let (across, down) = (per_row.div_ceil(4), rows.div_ceil(128));
        ensure!(
            e.len == across * down * 512,
            "{}: {name} has {} scales for [{rows}, {cols}]",
            self.label,
            e.len
        );
        let stored = self.bytes(&name)?;
        let mut out = Vec::with_capacity(at.len() * per_row);
        for &r in at {
            for c in 0..per_row {
                let block = r / 128 * across + c / 4;
                let row = r % 128;
                out.push(stored[block * 512 + row % 32 * 16 + row / 32 * 4 + c % 4]);
            }
        }
        Ok(out)
    }

    /// The matrix in f32, whatever it is stored in.
    pub fn dense(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
        // Checks shape and dtype.
        self.layout(name, rows, cols)?;
        let e = self.entry(name)?;
        let raw = self.bytes(name)?;
        match self.formats.get(layer(name)) {
            None => to_f32(&e.kind, &raw, rows * cols)
                .with_context(|| format!("{}: {name}", self.label)),
            Some(&format) => {
                let all: Vec<usize> = (0..rows).collect();
                self.decoded(name, format, [rows, cols], &all, &raw)
            }
        }
    }

    /// The rows `at` of a matrix in one of ComfyUI's formats in f32, from their bytes `raw`.
    fn decoded(
        &self,
        name: &str,
        format: Format,
        [rows, cols]: [usize; 2],
        at: &[usize],
        raw: &[u8],
    ) -> Result<Vec<f32>> {
        let mut out: Vec<f32>;
        let mut scale = None;
        match format {
            Format::Fp8 => {
                scale = self.row_scales(name, rows)?;
                out = raw.iter().map(|&c| e4m3(c)).collect();
            }
            Format::Int8 { .. } => {
                scale = self.row_scales(name, rows)?;
                out = raw.iter().map(|&c| f32::from(c as i8)).collect();
            }
            Format::Nvfp4 => {
                let scale2 = format!("{}.weight_scale_2", layer(name));
                let scale2 = self.floats(&scale2, &[1])?[0];
                let blocks = self.nvfp4_scales(name, rows, cols, at)?;
                out = raw
                    .iter()
                    .flat_map(|&b| [e2m1(b >> 4), e2m1(b & 15)])
                    .collect();
                for (run, &s) in out.chunks_exact_mut(16).zip(&blocks) {
                    let s = e4m3(s) * scale2;
                    run.iter_mut().for_each(|v| *v *= s);
                }
            }
        }
        if let Some(s) = scale {
            for (r, row) in at.iter().zip(out.chunks_exact_mut(cols)) {
                let s = s[r % s.len()];
                row.iter_mut().for_each(|v| *v *= s);
            }
        }
        if let Format::Int8 { rotate: Some(g) } = format {
            let h = hadamard(g);
            let mut turned = vec![0f32; g];
            for run in out.chunks_exact_mut(g) {
                for (t, col) in turned.iter_mut().zip(h.chunks_exact(g)) {
                    *t = run.iter().zip(col).map(|(a, b)| a * b).sum();
                }
                run.copy_from_slice(&turned);
            }
        }
        Ok(out)
    }

    /// Some rows of a `[rows, cols]` matrix in f32.
    pub fn rows(&self, name: &str, rows: usize, cols: usize, ids: &[u32]) -> Result<Vec<f32>> {
        if let Some(id) = ids.iter().find(|&&i| i as usize >= rows) {
            bail!("row {id} of {name}, which has {rows}");
        }
        self.layout(name, rows, cols)?;
        let e = self.entry(name)?;
        ensure!(
            e.len.is_multiple_of(rows),
            "{}: rows of {name} are not whole blocks",
            self.label
        );
        let row = e.len / rows;
        if let Some(&format) = self.formats.get(layer(name)) {
            let at: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
            let mut raw = Vec::with_capacity(at.len() * row);
            for r in &at {
                raw.extend(self.read_at(e, r * row, row)?);
            }
            return self.decoded(name, format, [rows, cols], &at, &raw);
        }
        let mut out = Vec::with_capacity(ids.len() * cols);
        for &id in ids {
            let raw = self.read_at(e, id as usize * row, row)?;
            out.extend(to_f32(&e.kind, &raw, cols).with_context(|| name.to_string())?);
        }
        Ok(out)
    }

    /// The tensors nothing asked for, with `reason`'s explanation. One it has none for is an
    /// error: the file then holds a model this crate does not know.
    pub fn unused(&self, reason: impl Fn(&str) -> Option<&'static str>) -> Result<Vec<String>> {
        let read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = Vec::new();
        for name in self.entries.keys().filter(|n| !read.contains(*n)) {
            let why = if name.ends_with(".input_scale") || name.ends_with(".scale_input") {
                Some("activation scale, activations are not quantized here")
            } else {
                reason(name)
            };
            match why {
                Some(why) => out.push(format!("{name}: {why}")),
                None => bail!("{}: unexpected tensor {name}", self.label),
            }
        }
        out.extend(
            self.foreign
                .iter()
                .map(|n| format!("{n}: of another model in the file")),
        );
        Ok(out)
    }
}

/// The weight files of a checkpoint.
fn weight_files(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.is_dir() {
        ensure!(path.is_file(), "{}: no such file", path.display());
        return Ok(vec![path.to_path_buf()]);
    }
    let mut names = Vec::new();
    for item in std::fs::read_dir(path).with_context(|| path.display().to_string())? {
        names.extend(item?.file_name().into_string());
    }
    names.sort();
    let index = |n: &&String| n.ends_with(".safetensors.index.json");
    if let Some(index) = names.iter().find(index) {
        let file = path.join(index);
        let context = || format!("reading {}", file.display());
        let text = std::fs::read_to_string(&file).with_context(context)?;
        let json: Value = serde_json::from_str(&text).with_context(context)?;
        let map = json.get("weight_map").and_then(Value::as_object);
        let shards: BTreeSet<&str> = map
            .with_context(|| format!("{}: no weight_map", file.display()))?
            .values()
            .filter_map(Value::as_str)
            .collect();
        for s in &shards {
            ensure!(
                names.iter().any(|n| n == s),
                "{}: shard {s} is missing",
                path.display()
            );
        }
        return Ok(shards.iter().map(|s| path.join(s)).collect());
    }
    let weights: Vec<&String> = names
        .iter()
        .filter(|n| n.ends_with(".safetensors") || n.ends_with(".gguf"))
        .collect();
    match weights[..] {
        [one] => Ok(vec![path.join(one)]),
        [] => bail!("{}: no .safetensors or .gguf file", path.display()),
        _ => bail!("{}: several weight files, name one", path.display()),
    }
}

fn gguf_entries(
    path: &Path,
    file: &File,
    index: usize,
    out: &mut Vec<(String, Entry)>,
) -> Result<()> {
    let g = GgufFile::header_from_path(path)?;
    let size = file.metadata()?.len();
    for (name, t) in &g.tensors {
        let n = t.shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        let len = n.and_then(|n| rlx_gguf::bytes_for_public(t.dtype, n));
        let len = len.with_context(|| format!("{name}: {:?} of type {}", t.shape, t.dtype))?;
        let offset = g.data_offset().checked_add(t.offset);
        let offset = offset.with_context(|| format!("{name}: bad offset"))?;
        ensure!(
            offset
                .checked_add(len as u64)
                .is_some_and(|end| end <= size),
            "{name} ends past the end of the file; is the download complete?"
        );
        let entry = Entry {
            file: index,
            kind: Kind::Gguf(t.dtype),
            shape: t.shape.iter().rev().copied().collect(),
            offset,
            len,
        };
        out.push((name.clone(), entry));
    }
    Ok(())
}

fn safetensors_entries(
    file: &mut File,
    index: usize,
    out: &mut Vec<(String, Entry)>,
    quant: &mut Vec<Value>,
) -> Result<()> {
    let size = file.metadata()?.len();
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .context("not a safetensors file")?;
    let len = u64::from_le_bytes(len);
    ensure!(
        len <= MAX_HEADER && len + 8 <= size,
        "not a safetensors or GGUF file"
    );
    let mut header = vec![0u8; len as usize];
    file.read_exact(&mut header)?;
    let header: Value = serde_json::from_slice(&header).context("not a safetensors file")?;
    let header = header.as_object().context("not a safetensors file")?;
    for (name, t) in header {
        if name == "__metadata__" {
            if let Some(q) = t.get("_quantization_metadata").and_then(Value::as_str) {
                quant.push(serde_json::from_str(q).context("_quantization_metadata")?);
            }
            continue;
        }
        let numbers = |key: &str| -> Option<Vec<usize>> {
            let list = t.get(key)?.as_array()?;
            let one = |v: &Value| usize::try_from(v.as_u64()?).ok();
            list.iter().map(one).collect()
        };
        let bad = || format!("malformed header entry {name}");
        let dtype = t.get("dtype").and_then(Value::as_str).with_context(bad)?;
        let shape = numbers("shape").with_context(bad)?;
        let offsets = numbers("data_offsets").with_context(bad)?;
        let [start, end] = offsets[..] else {
            bail!(bad());
        };
        let width = match dtype {
            "F64" | "I64" | "U64" => 8,
            "F32" | "I32" | "U32" => 4,
            "F16" | "BF16" | "I16" | "U16" => 2,
            _ => 1,
        };
        let bytes = shape
            .iter()
            .try_fold(width, |a: usize, &d| a.checked_mul(d));
        ensure!(
            start <= end && bytes == Some(end - start),
            "{name}: {dtype} {shape:?} in {} bytes",
            end.saturating_sub(start)
        );
        ensure!(
            end as u64 <= size - 8 - len,
            "{name} ends past the end of the file; is the download complete?"
        );
        let entry = Entry {
            file: index,
            kind: Kind::Plain(dtype.to_string()),
            shape,
            offset: 8 + len + start as u64,
            len: end - start,
        };
        out.push((name.clone(), entry));
    }
    Ok(())
}

fn parse_format(conf: &Value) -> Result<Format> {
    let format = conf.get("format").and_then(Value::as_str);
    Ok(match format.context("no quantization format")? {
        "float8_e4m3fn" => Format::Fp8,
        "nvfp4" => Format::Nvfp4,
        "int8_tensorwise" => {
            let on = conf.get("convrot").and_then(Value::as_bool);
            let size = conf.get("convrot_groupsize").and_then(Value::as_u64);
            let size = size.unwrap_or(256);
            // 16 to 4096, the powers of 4 for which the matrix is defined.
            ensure!(
                size.is_power_of_two() && size.trailing_zeros().is_multiple_of(2) && size <= 4096,
                "convrot_groupsize {size}"
            );
            Format::Int8 {
                rotate: (on == Some(true)).then_some(size as usize),
            }
        }
        other => bail!(
            "quantization format {other} is not supported \
             (float8_e4m3fn, nvfp4 and int8_tensorwise are)"
        ),
    })
}

fn to_f32(kind: &Kind, raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let half = |f: fn([u8; 2]) -> f32| raw.as_chunks::<2>().0.iter().map(|&b| f(b)).collect();
    Ok(match kind {
        Kind::Gguf(t) => rlx_gguf::dequant_typed(*t, raw, n, "tensor")?,
        Kind::Plain(d) => match d.as_str() {
            "F32" => {
                let (words, _) = raw.as_chunks::<4>();
                words.iter().map(|&b| f32::from_le_bytes(b)).collect()
            }
            "F16" => half(|b| f16::from_le_bytes(b).to_f32()),
            "BF16" => half(|b| bf16::from_le_bytes(b).to_f32()),
            "F8_E4M3" => raw.iter().map(|&c| e4m3(c)).collect(),
            other => bail!("type {other} where floats are expected"),
        },
    })
}

fn e4m3(code: u8) -> f32 {
    rlx_ir::lowp_codec::decode(ScaledFormat::F8E4M3, code)
}

/// E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
fn e2m1(code: u8) -> f32 {
    let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 != 0 { -v } else { v }
}

/// ComfyUI's nvfp4 (first element in the high half of a byte, scales apart) as blocks of 64
/// elements: 4 scales, then per 16 elements 8 bytes with element `j` low and `j + 8` high.
fn pack_nvfp4(codes: &[u8], scales: &[u8], cols: usize) -> Vec<u8> {
    debug_assert!(cols.is_multiple_of(64));
    let mut out = Vec::with_capacity(codes.len() / 32 * 36);
    for (block, s) in codes.chunks_exact(32).zip(scales.chunks_exact(4)) {
        out.extend_from_slice(s);
        for run in block.chunks_exact(8) {
            let at = |i: usize| (run[i / 2] >> if i.is_multiple_of(2) { 4 } else { 0 }) & 15;
            out.extend((0..8).map(|j| at(j) | at(j + 8) << 4));
        }
    }
    out
}

/// The orthogonal, symmetric matrix of the rotated int8 files, for a power of 4.
pub fn hadamard(size: usize) -> Vec<f32> {
    const H4: [[f32; 4]; 4] = [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];
    let norm = 1.0 / (size as f32).sqrt();
    let mut out = Vec::with_capacity(size * size);
    for r in 0..size {
        for c in 0..size {
            let (mut r, mut c, mut v, mut left) = (r, c, norm, size);
            while left > 1 {
                v *= H4[r % 4][c % 4];
                (r, c, left) = (r / 4, c / 4, left / 4);
            }
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::Dtype;
    use safetensors::tensor::TensorView;

    /// Rows of a table are read alone: the rest of the file may even be gone.
    #[test]
    fn rows_do_not_read_the_table() {
        let name = format!("rlx-z-image-rows-{}.safetensors", std::process::id());
        let file = std::env::temp_dir().join(name);
        // The codes of 1 and 2.
        let codes = [[0x38u8; 128], [0x40; 128], [0x38; 128], [0x38; 128]].concat();
        let view = TensorView::new(Dtype::F8_E4M3, vec![4, 128], &codes).unwrap();
        safetensors::serialize_to_file([("e.weight", view)], None, &file).unwrap();
        let ck = Checkpoint::open(&file, &[], str::to_string).unwrap();
        let len = std::fs::metadata(&file).unwrap().len();
        let short = File::options().write(true).open(&file).unwrap();
        short.set_len(len - 256).unwrap();
        let got = ck.rows("e.weight", 4, 128, &[1, 0]);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(got.unwrap(), [[2.0; 128], [1.0; 128]].concat());
    }

    #[test]
    fn hadamard_is_its_own_inverse() {
        let h = hadamard(16);
        for r in 0..16 {
            for c in 0..16 {
                let dot: f32 = (0..16).map(|k| h[r * 16 + k] * h[k * 16 + c]).sum();
                assert!((dot - f32::from(u8::from(r == c))).abs() < 1e-6);
            }
        }
    }
}
