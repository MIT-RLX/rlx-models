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

//! Minimal NumPy `.npz` I/O for OrthoSLAM's prepared sensor streams and
//! trajectory outputs: little-endian `f8`/`f4`/`i8`/`i4`/`b1` arrays and the
//! 0-d unicode metadata string.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

#[derive(Debug, Clone)]
pub enum Data {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    U8(Vec<u8>),
    Str(String),
}

#[derive(Debug, Clone)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Array {
    pub fn f64(shape: &[usize], data: Vec<f64>) -> Self {
        Self {
            shape: shape.to_vec(),
            data: Data::F64(data),
        }
    }
    pub fn i64(data: Vec<i64>) -> Self {
        Self {
            shape: vec![data.len()],
            data: Data::I64(data),
        }
    }
    pub fn u8(shape: &[usize], data: Vec<u8>) -> Self {
        Self {
            shape: shape.to_vec(),
            data: Data::U8(data),
        }
    }
    pub fn bool(data: Vec<bool>) -> Self {
        Self {
            shape: vec![data.len()],
            data: Data::Bool(data),
        }
    }

    /// Values as `f64` (integers and booleans converted).
    pub fn as_f64(&self) -> Result<Vec<f64>> {
        Ok(match &self.data {
            Data::F64(v) => v.clone(),
            Data::I64(v) => v.iter().map(|x| *x as f64).collect(),
            Data::Bool(v) => v.iter().map(|x| f64::from(u8::from(*x))).collect(),
            Data::U8(v) => v.iter().map(|x| f64::from(*x)).collect(),
            Data::Str(_) => bail!("string array has no numeric values"),
        })
    }

    pub fn as_str(&self) -> Result<&str> {
        match &self.data {
            Data::Str(s) => Ok(s),
            _ => bail!("not a string array"),
        }
    }
}

fn parse_header(h: &str) -> Result<(String, bool, Vec<usize>)> {
    let field = |key: &str| -> Result<&str> {
        let i = h
            .find(&format!("'{key}'"))
            .ok_or_else(|| anyhow!("npy header without {key}"))?;
        Ok(h[i + key.len() + 2..]
            .trim_start()
            .trim_start_matches(':')
            .trim_start())
    };
    let descr = field("descr")?;
    let descr = descr[1..]
        .split('\'')
        .next()
        .unwrap_or_default()
        .to_string();
    let fortran = field("fortran_order")?.starts_with("True");
    let shape_s = field("shape")?;
    let shape_s = &shape_s[1..shape_s.find(')').unwrap_or(1)];
    let shape = shape_s
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|e| anyhow!("{e}")))
        .collect::<Result<Vec<_>>>()?;
    Ok((descr, fortran, shape))
}

pub fn parse_npy(bytes: &[u8]) -> Result<Array> {
    ensure!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "not an npy file"
    );
    let (hlen, off) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(bytes[8..12].try_into()?) as usize, 12)
    };
    let header = std::str::from_utf8(&bytes[off..off + hlen])?;
    let (descr, fortran, shape) = parse_header(header)?;
    ensure!(
        !fortran || shape.len() <= 1,
        "Fortran-ordered arrays are not supported"
    );
    let body = &bytes[off + hlen..];
    let n: usize = shape.iter().product();
    let data = match descr.as_str() {
        "<f8" => Data::F64(
            body.as_chunks::<8>()
                .0
                .iter()
                .take(n)
                .map(|b| f64::from_le_bytes(*b))
                .collect(),
        ),
        "<f4" => Data::F64(
            body.as_chunks::<4>()
                .0
                .iter()
                .take(n)
                .map(|b| f32::from_le_bytes(*b) as f64)
                .collect(),
        ),
        "<i8" => Data::I64(
            body.as_chunks::<8>()
                .0
                .iter()
                .take(n)
                .map(|b| i64::from_le_bytes(*b))
                .collect(),
        ),
        "<i4" => Data::I64(
            body.as_chunks::<4>()
                .0
                .iter()
                .take(n)
                .map(|b| i32::from_le_bytes(*b) as i64)
                .collect(),
        ),
        "|b1" => Data::Bool(body.iter().take(n).map(|b| *b != 0).collect()),
        "|u1" => Data::U8(body.iter().take(n).copied().collect()),
        d if d.starts_with("<U") => {
            let s: String = body
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .take_while(|c| *c != 0)
                .filter_map(char::from_u32)
                .collect();
            Data::Str(s)
        }
        d => bail!("unsupported npy dtype {d}"),
    };
    Ok(Array { shape, data })
}

pub fn read_npz(path: &Path) -> Result<BTreeMap<String, Array>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut out = BTreeMap::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i)?;
        let name = f.name().trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        out.insert(
            name.clone(),
            parse_npy(&buf).with_context(|| format!("{}: {name}", path.display()))?,
        );
    }
    Ok(out)
}

fn npy_bytes(a: &Array) -> Vec<u8> {
    let descr = match &a.data {
        Data::F64(_) => "<f8".to_string(),
        Data::I64(_) => "<i8".to_string(),
        Data::Bool(_) => "|b1".to_string(),
        Data::U8(_) => "|u1".to_string(),
        Data::Str(s) => format!("<U{}", s.chars().count().max(1)),
    };
    let shape = match a.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    match &a.data {
        Data::F64(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        Data::I64(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        Data::Bool(v) => out.extend(v.iter().map(|b| u8::from(*b))),
        Data::U8(v) => out.extend_from_slice(v),
        Data::Str(s) => s
            .chars()
            .for_each(|c| out.extend_from_slice(&(c as u32).to_le_bytes())),
    }
    out
}

pub fn write_npz(path: &Path, arrays: &BTreeMap<String, Array>) -> Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let file = std::fs::File::create(&tmp)?;
        let mut zip = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, a) in arrays {
            zip.start_file(format!("{name}.npy"), opts)?;
            zip.write_all(&npy_bytes(a))?;
        }
        zip.finish()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.npz");
        let mut m = BTreeMap::new();
        m.insert(
            "x".to_string(),
            Array::f64(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        );
        m.insert("i".to_string(), Array::i64(vec![7, -8]));
        m.insert("b".to_string(), Array::bool(vec![true, false]));
        m.insert(
            "s".to_string(),
            Array {
                shape: vec![],
                data: Data::Str("{\"k\": 1}".into()),
            },
        );
        write_npz(&p, &m).unwrap();
        let r = read_npz(&p).unwrap();
        assert_eq!(r["x"].shape, vec![2, 3]);
        assert_eq!(r["x"].as_f64().unwrap()[4], 5.0);
        assert_eq!(r["i"].as_f64().unwrap(), vec![7.0, -8.0]);
        assert_eq!(r["s"].as_str().unwrap(), "{\"k\": 1}");
    }
}
