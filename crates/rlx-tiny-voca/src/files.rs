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

//! The files of a checkpoint: one of its GGUF files, which carry everything, or the PyTorch
//! file with `config.json` and `phonemizer/` beside it.

use std::collections::HashMap;
use std::io::Read;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::AssetSource;
use rlx_gguf::{GgufFile, MetaValue};
use rlx_torch_ckpt::PtModel;
use serde_json::Value;

use crate::weights::Weights;

/// Looked for in this order. The first is the smallest and the one meant for a browser.
const NAMES: [&str; 11] = [
    "tiny-voca-js.gguf",
    "tiny-voca-q8_0.gguf",
    "tiny-voca-q4_0.gguf",
    "tiny-voca-f16.gguf",
    "tiny-voca-orig.gguf",
    "gguf/tiny-voca-js.gguf",
    "gguf/tiny-voca-q8_0.gguf",
    "gguf/tiny-voca-q4_0.gguf",
    "gguf/tiny-voca-f16.gguf",
    "gguf/tiny-voca-orig.gguf",
    "tiny-voca.pt",
];

pub struct Files {
    source: AssetSource,
    /// Name of the weight file read.
    pub name: String,
    gguf: Option<GgufFile>,
    /// Files inside the GGUF.
    inner: HashMap<String, Vec<u8>>,
}

pub fn gunzip(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = vec![];
    flate2::read::GzDecoder::new(data).read_to_end(&mut out)?;
    Ok(out)
}

/// The files listed under `audiocpp.embedded_files`.
fn embedded(gguf: &mut GgufFile) -> Result<HashMap<String, Vec<u8>>> {
    let mut list = |name: &str| match gguf
        .metadata
        .remove(&format!("audiocpp.embedded_files.{name}"))
    {
        Some(MetaValue::Array(items)) => Ok(items),
        _ => bail!("the GGUF file has no embedded files: not a tiny-voca one"),
    };
    let (names, offsets) = (list("names")?, list("offsets")?);
    let data: Vec<u8> = list("data")?
        .into_iter()
        .map(|v| match v {
            MetaValue::U8(b) => Ok(b),
            _ => bail!("embedded files are not bytes"),
        })
        .collect::<Result<_>>()?;
    // the last offset is the end
    ensure!(offsets.len() == names.len() + 1, "embedded files: offsets");
    let start = |i: usize| {
        let offset = offsets[i].as_u64().map(|n| n as usize);
        offset.context("embedded files: offsets")
    };
    let mut out = HashMap::new();
    for (i, name) in names.iter().enumerate() {
        let name = name.as_str().context("embedded files: names")?;
        let bytes = data.get(start(i)?..start(i + 1)?);
        out.insert(
            name.into(),
            bytes.context("embedded files: offsets")?.to_vec(),
        );
    }
    Ok(out)
}

impl Files {
    /// `weights` names the weight file, or the first known one is taken.
    pub fn open(source: &AssetSource, weights: Option<&str>) -> Result<Self> {
        let known = || NAMES.into_iter().find(|n| source.exists(n));
        let name = weights
            .or_else(known)
            .with_context(|| format!("no tiny-voca weights: looked for {}", NAMES.join(", ")))?;
        let (mut gguf, mut inner) = (None, HashMap::new());
        if name.ends_with(".gguf") {
            let file = GgufFile::from_bytes(source.read_vec(name)?);
            let mut file = file.with_context(|| format!("reading {name}"))?;
            inner = embedded(&mut file).with_context(|| format!("reading {name}"))?;
            gguf = Some(file);
        }
        Ok(Self {
            source: source.clone(),
            name: name.into(),
            gguf,
            inner,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.inner.contains_key(name) || self.gguf.is_none() && self.source.exists(name)
    }

    pub fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        match self.inner.get(name) {
            Some(bytes) => Ok(bytes.clone()),
            None if self.gguf.is_some() => bail!("{} holds no {name}", self.name),
            None => self.source.read_vec(name),
        }
    }

    pub fn text(&self, name: &str) -> Result<String> {
        String::from_utf8(self.bytes(name)?).with_context(|| format!("{name} is not UTF-8"))
    }

    pub fn json(&self, name: &str) -> Result<Value> {
        serde_json::from_str(&self.text(name)?).with_context(|| format!("reading {name}"))
    }

    /// Tensors of a GGUF file whose names start with `prefix`, widened to f32.
    fn tensors(gguf: &GgufFile, prefix: &str) -> Result<Weights> {
        let mut out = Weights::default();
        for (name, tensor) in &gguf.tensors {
            if let Some(short) = name.strip_prefix(prefix) {
                let (data, _) = gguf.dequant_f32(name)?;
                let shape = tensor.shape.iter().rev().copied().collect();
                out.insert(short, shape, data)?;
            }
        }
        Ok(out)
    }

    /// Tensors of the voice.
    pub fn model(&self) -> Result<Weights> {
        if let Some(gguf) = &self.gguf {
            return Self::tensors(gguf, "model/");
        }
        let file = PtModel::from_bytes(self.source.read_vec(&self.name)?);
        let file = file.with_context(|| format!("reading {}", self.name))?;
        let mut out = Weights::default();
        for name in file.names() {
            let tensor = file.tensor(&name)?;
            let short = name.strip_prefix("model.").unwrap_or(&name);
            out.insert(short, tensor.shape, tensor.data)?;
        }
        Ok(out)
    }

    /// Tensors of the unknown-word model.
    pub fn g2p(&self) -> Result<Weights> {
        match &self.gguf {
            Some(gguf) => Self::tensors(gguf, "g2p/"),
            None => npz(&self.bytes("phonemizer/g2p.npz")?).context("reading g2p.npz"),
        }
    }
}

fn number(data: &[u8], at: usize, size: usize) -> Result<usize> {
    let bytes = data.get(at..at + size).context("the file is cut short")?;
    Ok(bytes.iter().rev().fold(0, |n, &b| n << 8 | b as usize))
}

/// The f32 arrays of a NumPy `.npz`: a ZIP archive of `.npy` files.
fn npz(data: &[u8]) -> Result<Weights> {
    // the end record, then the central directory it points to
    let end = data.windows(4).rposition(|w| w == b"PK\x05\x06");
    let end = end.context("not a ZIP archive")?;
    let count = number(data, end + 10, 2)?;
    let mut at = number(data, end + 16, 4)?;
    let mut out = Weights::default();
    for _ in 0..count {
        ensure!(number(data, at, 4)? == 0x0201_4b50, "not a ZIP directory");
        let method = number(data, at + 10, 2)?;
        let (packed, full) = (number(data, at + 20, 4)?, number(data, at + 24, 4)?);
        let sizes = [28, 30, 32].map(|o| number(data, at + o, 2));
        let [name, extra, comment] = sizes;
        let (name, extra, comment) = (name?, extra?, comment?);
        let local = number(data, at + 42, 4)?;
        let path = data
            .get(at + 46..at + 46 + name)
            .context("the file is cut short")?;
        let path = String::from_utf8_lossy(path).into_owned();
        at += 46 + name + extra + comment;

        let start = local + 30 + number(data, local + 26, 2)? + number(data, local + 28, 2)?;
        let bytes = data
            .get(start..start + packed)
            .context("the file is cut short")?;
        let bytes = match method {
            0 => bytes.to_vec(),
            8 => {
                let mut out = Vec::with_capacity(full);
                flate2::read::DeflateDecoder::new(bytes).read_to_end(&mut out)?;
                out
            }
            other => bail!("{path}: ZIP method {other}"),
        };
        let (shape, values) = npy(&bytes).with_context(|| path.clone())?;
        out.insert(path.trim_end_matches(".npy"), shape, values)?;
    }
    Ok(out)
}

/// Shape and values of a little-endian f32 `.npy` in C order.
fn npy(data: &[u8]) -> Result<(Vec<usize>, Vec<f32>)> {
    ensure!(data.starts_with(b"\x93NUMPY\x01"), "not a NumPy 1 array");
    let size = number(data, 8, 2)?;
    let header = data.get(10..10 + size).context("the file is cut short")?;
    let header = String::from_utf8_lossy(header);
    ensure!(
        header.contains("'<f4'") && header.contains("'fortran_order': False"),
        "not f32 in C order: {header}"
    );
    let shape = header.split_once('(').and_then(|h| h.1.split_once(')'));
    let shape: Vec<usize> = shape
        .context("no shape")?
        .0
        .split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let values = data[10 + size..].chunks_exact(4);
    Ok((
        shape,
        values
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    ))
}
