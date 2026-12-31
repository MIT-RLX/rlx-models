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

//! safetensors files, read one tensor at a time and kept in their stored precision.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use rlx_ir::DType;
use serde_json::{Map, Value};

/// Largest header read, as in the safetensors crate.
const MAX_HEADER: u64 = 100_000_000;

struct Entry {
    file: usize,
    /// `None` is a type that is not a float of 16, 32 or 64 bits.
    dtype: Option<DType>,
    shape: Vec<usize>,
    offset: u64,
    len: usize,
}

/// An open file, or the parts of a sharded one.
pub struct Checkpoint {
    label: String,
    files: Vec<Mutex<File>>,
    entries: BTreeMap<String, Entry>,
    metadata: Map<String, Value>,
    used: Mutex<BTreeSet<String>>,
}

impl Checkpoint {
    /// Open a file, or a directory in the diffusers layout. If a directory has the weights in
    /// more than one precision, the full one is taken.
    pub fn open(path: &Path) -> Result<Self> {
        let mut ck = Self {
            label: path.display().to_string(),
            files: Vec::new(),
            entries: BTreeMap::new(),
            metadata: Map::new(),
            used: Mutex::default(),
        };
        for file in weight_files(path)? {
            let mut f = File::open(&file).with_context(|| format!("opening {}", file.display()))?;
            ck.add(&mut f)
                .with_context(|| format!("reading {}", file.display()))?;
            ck.files.push(Mutex::new(f));
        }
        Ok(ck)
    }

    fn add(&mut self, file: &mut File) -> Result<()> {
        let size = file.metadata()?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len)
            .context("not a safetensors file")?;
        let len = u64::from_le_bytes(len);
        ensure!(
            len <= MAX_HEADER && len + 8 <= size,
            "not a safetensors file"
        );
        let mut header = vec![0u8; len as usize];
        file.read_exact(&mut header)?;
        let header: Value = serde_json::from_slice(&header).context("not a safetensors file")?;
        let Value::Object(header) = header else {
            bail!("not a safetensors file");
        };
        for (name, t) in header {
            if name == "__metadata__" {
                self.metadata
                    .extend(t.as_object().cloned().unwrap_or_default());
                continue;
            }
            let bad = || format!("malformed header entry {name}");
            let numbers = |key: &str| -> Option<Vec<usize>> {
                let one = |v: &Value| usize::try_from(v.as_u64()?).ok();
                t.get(key)?.as_array()?.iter().map(one).collect()
            };
            let dtype = t.get("dtype").and_then(Value::as_str).with_context(bad)?;
            let shape = numbers("shape").with_context(bad)?;
            let offsets = numbers("data_offsets").with_context(bad)?;
            let [start, end] = offsets[..] else {
                bail!(bad());
            };
            let dtype = match dtype {
                "F64" => Some(DType::F64),
                "F32" => Some(DType::F32),
                "F16" => Some(DType::F16),
                "BF16" => Some(DType::BF16),
                _ => None,
            };
            ensure!(start <= end, bad());
            if let Some(d) = dtype {
                let bytes = shape
                    .iter()
                    .try_fold(d.size_bytes(), |a, &n| a.checked_mul(n));
                ensure!(bytes == Some(end - start), bad());
            }
            ensure!(
                end as u64 <= size - 8 - len,
                "{name} ends past the end of the file; is the download complete?"
            );
            let entry = Entry {
                file: self.files.len(),
                dtype,
                shape,
                offset: 8 + len + start as u64,
                len: end - start,
            };
            ensure!(
                self.entries.insert(name.clone(), entry).is_none(),
                "tensor {name} is there twice"
            );
        }
        Ok(())
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key)?.as_str()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .with_context(|| format!("{}: no tensor {name}", self.label))
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entry(name)?.shape)
    }

    /// The type of a tensor of floats.
    pub fn dtype(&self, name: &str) -> Result<DType> {
        self.entry(name)?
            .dtype
            .with_context(|| format!("{}: {name} does not hold floats", self.label))
    }

    /// Note that a tensor belongs to the model.
    pub fn mark(&self, name: &str) {
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        used.insert(name.to_string());
    }

    /// The value of a tensor with only one.
    pub fn number(&self, name: &str) -> Result<f32> {
        let v = self.floats(name)?;
        ensure!(v.len() == 1, "{}: {} values in {name}", self.label, v.len());
        Ok(v[0])
    }

    /// The tensors nothing marked.
    pub fn unused(&self) -> Vec<&str> {
        let used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        self.names().filter(|n| !used.contains(*n)).collect()
    }

    /// Bytes of the rows `start..start + count` of the first axis.
    pub fn rows(&self, name: &str, start: usize, count: usize) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        let rows = e.shape.first().copied().unwrap_or(1);
        ensure!(
            start + count <= rows,
            "{}: rows {start}..{} of {name}, which has {rows}",
            self.label,
            start + count
        );
        let row = e.len / rows.max(1);
        let mut out = vec![0u8; row * count];
        let mut f = self.files[e.file]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        f.seek(SeekFrom::Start(e.offset + (row * start) as u64))?;
        f.read_exact(&mut out)
            .with_context(|| format!("reading {name} of {}", self.label))?;
        Ok(out)
    }

    /// A whole tensor in f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let rows = self.shape(name)?.first().copied().unwrap_or(1);
        to_f32(self.dtype(name)?, &self.rows(name, 0, rows)?)
    }
}

/// Little-endian floats of type `dtype` in f32.
pub fn to_f32(dtype: DType, raw: &[u8]) -> Result<Vec<f32>> {
    let half = |f: fn([u8; 2]) -> f32| raw.as_chunks::<2>().0.par_iter().map(|&b| f(b)).collect();
    Ok(match dtype {
        DType::F32 => {
            let (words, _) = raw.as_chunks::<4>();
            words.par_iter().map(|&b| f32::from_le_bytes(b)).collect()
        }
        DType::F64 => {
            let (words, _) = raw.as_chunks::<8>();
            words
                .iter()
                .map(|&b| f64::from_le_bytes(b) as f32)
                .collect()
        }
        DType::F16 => half(|b| f16::from_le_bytes(b).to_f32()),
        DType::BF16 => half(|b| bf16::from_le_bytes(b).to_f32()),
        other => bail!("type {other:?} where floats are expected"),
    })
}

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
    // `model.safetensors` and `model.fp16.safetensors`: the full precision first.
    let half = |n: &str| n.contains(".fp16.");
    let find = |end: &str| {
        let mut all: Vec<&String> = names.iter().filter(|n| n.ends_with(end)).collect();
        if all.iter().any(|n| !half(n)) {
            all.retain(|n| !half(n));
        }
        all
    };
    let [index] = find(".safetensors.index.json")[..] else {
        return match find(".safetensors")[..] {
            [one] => Ok(vec![path.join(one)]),
            [] => bail!("{}: no .safetensors file", path.display()),
            _ => bail!("{}: several weight files, name one", path.display()),
        };
    };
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
    Ok(shards.iter().map(|s| path.join(s)).collect())
}
