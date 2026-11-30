// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Where checkpoint tensors come from: a [`Tensors`] source hands them out
//! one at a time, so a backbone converts each as it arrives and the whole
//! decoded state dict never exists at once.
//!
//! - [`RangeSafetensors`] — safetensors through a byte-range reader: a file
//!   (seek + read), a browser `Uint8Array` (sub-arrays). Only the header and
//!   the tensors asked for are read: SigLIP 2's 1.4 GB file costs its 354 MB
//!   vision tower.
//! - [`BytesSafetensors`] — safetensors already in memory, read in place.
//! - [`TorchTensors`] — a `torch.save` checkpoint (`.pth`, `.bin`).
//! - [`MapTensors`] — a `name → (values, shape)` map (tests).
//!
//! F32, F16 and BF16 tensors are read; all come out as `f32`.

use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::path::Path;

/// A tensor and its shape.
pub type Tensor = (Vec<f32>, Vec<usize>);

/// A checkpoint's tensors, read on demand.
pub trait Tensors {
    /// Every tensor name.
    fn names(&self) -> Vec<String>;
    /// The shape of `name`, without reading it.
    fn shape(&self, name: &str) -> Option<Vec<usize>>;
    /// Read `name` as `f32`.
    fn get(&mut self, name: &str) -> Result<Tensor>;

    fn has(&self, name: &str) -> bool {
        self.shape(name).is_some()
    }
}

/// Safetensors: an 8-byte little-endian header length, then a JSON header.
pub fn is_safetensors(bytes: &[u8]) -> bool {
    bytes.len() > 9
        && bytes[8] == b'{'
        && u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"))
            .checked_add(8)
            .is_some_and(|end| end <= bytes.len() as u64)
}

/// Raw little-endian bytes of `dtype` → `f32`.
pub fn decode(dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        "BF16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect(),
        "F16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        other => bail!("unsupported tensor dtype {other}"),
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if frac == 0 => sign,
        0 => {
            // Subnormal: renormalize.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

fn dtype_width(dtype: &str) -> usize {
    match dtype {
        "F16" | "BF16" => 2,
        _ => 4,
    }
}

/// One entry of a safetensors header.
#[derive(Clone, Debug)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn parse_header(json: &[u8]) -> Result<HashMap<String, Entry>> {
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(json).context("reading the safetensors header")?;
    let mut out = HashMap::with_capacity(header.len());
    for (name, info) in header {
        if name == "__metadata__" {
            continue;
        }
        let nums = |key: &str| -> Result<Vec<usize>> {
            info.get(key)
                .and_then(|v| v.as_array())
                .with_context(|| format!("{name}: no {key}"))?
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize).context("not a number"))
                .collect()
        };
        let (shape, offsets) = (nums("shape")?, nums("data_offsets")?);
        ensure!(
            offsets.len() == 2 && offsets[0] <= offsets[1],
            "{name}: bad data_offsets"
        );
        let dtype = info
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        out.insert(
            name,
            Entry {
                dtype,
                shape,
                start: offsets[0],
                end: offsets[1],
            },
        );
    }
    Ok(out)
}

fn read_entry(name: &str, e: &Entry, raw: &[u8]) -> Result<Tensor> {
    let n: usize = e.shape.iter().product();
    ensure!(
        raw.len() == n * dtype_width(&e.dtype),
        "{name}: {} bytes for {} × {:?}",
        raw.len(),
        e.dtype,
        e.shape
    );
    Ok((
        decode(&e.dtype, raw).with_context(|| name.to_string())?,
        e.shape.clone(),
    ))
}

/// Safetensors read through `read(offset, len)`: the JSON header first, then
/// one range per tensor asked for — never the whole file.
pub struct RangeSafetensors<R> {
    read: R,
    data_start: u64,
    entries: HashMap<String, Entry>,
}

impl<R: FnMut(u64, usize) -> Result<Vec<u8>>> RangeSafetensors<R> {
    pub fn new(mut read: R) -> Result<Self> {
        let len = read(0, 8)?;
        ensure!(len.len() == 8, "safetensors: short read");
        let n = u64::from_le_bytes(len.try_into().expect("8 bytes"));
        ensure!(n < 100 << 20, "safetensors header of {n} bytes");
        let entries = parse_header(&read(8, n as usize)?)?;
        Ok(Self {
            read,
            data_start: 8 + n,
            entries,
        })
    }
}

impl<R: FnMut(u64, usize) -> Result<Vec<u8>>> Tensors for RangeSafetensors<R> {
    fn names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.entries.get(name).map(|e| e.shape.clone())
    }

    fn get(&mut self, name: &str) -> Result<Tensor> {
        let e = self
            .entries
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let raw = (self.read)(self.data_start + e.start as u64, e.end - e.start)?;
        read_entry(name, e, &raw)
    }
}

/// A safetensors file on disk, read by seeks.
pub fn safetensors_file(
    path: &Path,
) -> Result<RangeSafetensors<impl FnMut(u64, usize) -> Result<Vec<u8>> + use<>>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    RangeSafetensors::new(move |offset, len| {
        let mut buf = vec![0u8; len];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        Ok(buf)
    })
}

/// Safetensors already in memory, read in place.
pub struct BytesSafetensors<'a> {
    bytes: &'a [u8],
    data_start: usize,
    entries: HashMap<String, Entry>,
}

impl<'a> BytesSafetensors<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self> {
        ensure!(is_safetensors(bytes), "not a safetensors file");
        let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        Ok(Self {
            bytes,
            data_start: 8 + n,
            entries: parse_header(&bytes[8..8 + n])?,
        })
    }
}

impl Tensors for BytesSafetensors<'_> {
    fn names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.entries.get(name).map(|e| e.shape.clone())
    }

    fn get(&mut self, name: &str) -> Result<Tensor> {
        let e = self
            .entries
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let raw = self
            .bytes
            .get(self.data_start + e.start..self.data_start + e.end)
            .with_context(|| format!("{name}: data past the end of the file"))?;
        read_entry(name, e, raw)
    }
}

/// A `torch.save` checkpoint (`.pth`, `pytorch_model.bin`, ZIP or legacy).
pub struct TorchTensors(pub rlx_torch_ckpt::PtModel);

impl Tensors for TorchTensors {
    fn names(&self) -> Vec<String> {
        self.0.names()
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.0.shape_of(name).map(<[usize]>::to_vec)
    }

    fn get(&mut self, name: &str) -> Result<Tensor> {
        let t = self.0.tensor(name)?;
        Ok((t.data, t.shape))
    }
}

/// A `name → (values, shape)` map; `get` clones.
pub struct MapTensors<'a>(pub &'a HashMap<String, Tensor>);

impl Tensors for MapTensors<'_> {
    fn names(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.0.get(name).map(|t| t.1.clone())
    }

    fn get(&mut self, name: &str) -> Result<Tensor> {
        self.0
            .get(name)
            .cloned()
            .with_context(|| format!("state dict has no {name}"))
    }
}

/// Open a weights file of either format (detected from its first bytes).
pub fn open_file(path: &Path) -> Result<Box<dyn Tensors>> {
    use std::io::Read;
    let mut head = [0u8; 9];
    let n = std::fs::File::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .read(&mut head)?;
    if n == head.len() && head[8] == b'{' {
        Ok(Box::new(safetensors_file(path)?))
    } else {
        let model = rlx_torch_ckpt::PtModel::open(path)
            .with_context(|| format!("reading {} as a torch checkpoint", path.display()))?;
        Ok(Box::new(TorchTensors(model)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_decode() {
        // 1.0, -2.0, 0.5, smallest subnormal, +inf
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x3800, 0.5),
            (0x0001, 5.960_464_5e-8),
            (0x7c00, f32::INFINITY),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#x}");
        }
        let bf = decode("BF16", &[0x80, 0x3f]).unwrap();
        assert_eq!(bf, vec![1.0]);
    }
}
