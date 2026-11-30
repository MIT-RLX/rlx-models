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

//! TensorFlow checkpoint reader (the V2 "tensor bundle": `PREFIX.index` +
//! `PREFIX.data-SSSSS-of-NNNNN`), without TensorFlow.
//!
//! - `.index` is a LevelDB table: data blocks of prefix-compressed
//!   `key → value` entries, an index block pointing at them, a 48-byte footer.
//!   The bundle writer never compresses blocks, so a compressed one is an error.
//! - The value under the empty key is a `BundleHeaderProto` (shard count,
//!   endianness); every other key is a tensor name with a `BundleEntryProto`
//!   (dtype, shape, shard, offset, size, masked crc32c).
//! - `.data-*` shards hold the raw little-endian tensor bytes.
//!
//! Tensor names are TF's object-graph paths, e.g.
//! `model/front_conv/layer_with_weights-0/conv2d_1x3/kernel/.ATTRIBUTES/VARIABLE_VALUE`.
//! Checksums are verified on every read.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

/// TF `DataType` values this reader decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TfDtype {
    F32,
    F64,
    F16,
    Bf16,
    I32,
    I64,
    /// Anything else (strings, resources, …): listed, not decodable.
    Other(u64),
}

impl TfDtype {
    fn from_proto(v: u64) -> Self {
        match v {
            1 => Self::F32,
            2 => Self::F64,
            3 => Self::I32,
            9 => Self::I64,
            14 => Self::Bf16,
            19 => Self::F16,
            o => Self::Other(o),
        }
    }

    /// Bytes per element, for the fixed-width types.
    pub fn size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::I32 => Some(4),
            Self::F64 | Self::I64 => Some(8),
            Self::F16 | Self::Bf16 => Some(2),
            Self::Other(_) => None,
        }
    }
}

/// One tensor's index entry.
#[derive(Debug, Clone, PartialEq)]
pub struct TfEntry {
    pub dtype: TfDtype,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub offset: u64,
    pub size: u64,
    /// Masked crc32c of the tensor bytes, as TF stores it.
    pub crc32c: Option<u32>,
}

/// An opened checkpoint: the parsed index plus the shard paths. Tensor bytes
/// are read on demand.
#[derive(Debug, Clone)]
pub struct TfBundle {
    pub prefix: PathBuf,
    pub entries: BTreeMap<String, TfEntry>,
    shards: Vec<PathBuf>,
}

impl TfBundle {
    /// Open `prefix` (the path without `.index`), or a directory, in which case
    /// the `checkpoint` file's `model_checkpoint_path` (else the only
    /// `*.index`) picks the prefix.
    pub fn open(path: &Path) -> Result<Self> {
        let prefix = if path.is_dir() {
            latest_prefix(path)?
        } else if path.extension().is_some_and(|e| e == "index") {
            path.with_extension("")
        } else {
            path.to_path_buf()
        };
        let index_path = PathBuf::from(format!("{}.index", prefix.display()));
        let buf =
            std::fs::read(&index_path).with_context(|| format!("read {}", index_path.display()))?;
        let (header, entries) =
            parse_index(&buf).with_context(|| format!("parse {}", index_path.display()))?;
        let shards = (0..header.num_shards)
            .map(|s| {
                PathBuf::from(format!(
                    "{}.data-{s:05}-of-{:05}",
                    prefix.display(),
                    header.num_shards
                ))
            })
            .collect();
        Ok(Self {
            prefix,
            entries,
            shards,
        })
    }

    pub fn entry(&self, name: &str) -> Result<&TfEntry> {
        self.entries
            .get(name)
            .with_context(|| format!("checkpoint has no tensor {name}"))
    }

    /// The raw bytes of `name`, checksum verified.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let e = self.entry(name)?;
        let shard = self
            .shards
            .get(e.shard)
            .with_context(|| format!("{name}: shard {} of {}", e.shard, self.shards.len()))?;
        let mut f = File::open(shard).with_context(|| format!("open {}", shard.display()))?;
        f.seek(SeekFrom::Start(e.offset))?;
        let mut bytes = vec![0u8; e.size as usize];
        f.read_exact(&mut bytes)
            .with_context(|| format!("{name}: read {} bytes at {}", e.size, e.offset))?;
        if let Some(want) = e.crc32c {
            let got = mask_crc(crc32c(&bytes));
            ensure!(
                got == want,
                "{name}: crc32c {got:#010x}, index says {want:#010x}"
            );
        }
        Ok(bytes)
    }

    /// `name` as f32 (from f32, f16 or bf16 storage), with its shape.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let e = self.entry(name)?;
        let n: usize = e.shape.iter().product();
        let bytes = self.read_bytes(name)?;
        let elem = e
            .dtype
            .size()
            .with_context(|| format!("{name}: {:?} is not a numeric tensor", e.dtype))?;
        ensure!(
            bytes.len() == n * elem,
            "{name}: {} bytes for shape {:?}",
            bytes.len(),
            e.shape
        );
        let v = match e.dtype {
            TfDtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            TfDtype::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
                .collect(),
            TfDtype::Bf16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                .collect(),
            d => bail!("{name}: {d:?}, want a float tensor"),
        };
        Ok((v, e.shape.clone()))
    }
}

/// The prefix a checkpoint directory points at.
fn latest_prefix(dir: &Path) -> Result<PathBuf> {
    if let Ok(text) = std::fs::read_to_string(dir.join("checkpoint")) {
        for line in text.lines() {
            if let Some(rest) = line.trim().strip_prefix("model_checkpoint_path:") {
                let p = rest.trim().trim_matches('"');
                let p = Path::new(p);
                return Ok(if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    dir.join(p)
                });
            }
        }
    }
    let mut found = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let p = e?.path();
        if p.extension().is_some_and(|x| x == "index") {
            found.push(p.with_extension(""));
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => bail!(
            "{}: no checkpoint (no `checkpoint` file, no *.index)",
            dir.display()
        ),
        _ => bail!(
            "{}: {} *.index files and no `checkpoint` file to choose",
            dir.display(),
            found.len()
        ),
    }
}

struct Header {
    num_shards: usize,
}

const TABLE_MAGIC: u64 = 0xdb47_7524_8b80_fb57;
const FOOTER_LEN: usize = 48;

fn parse_index(buf: &[u8]) -> Result<(Header, BTreeMap<String, TfEntry>)> {
    ensure!(
        buf.len() >= FOOTER_LEN,
        "{} bytes: no table footer",
        buf.len()
    );
    let footer = &buf[buf.len() - FOOTER_LEN..];
    let magic = u64::from_le_bytes(footer[40..48].try_into().unwrap());
    ensure!(magic == TABLE_MAGIC, "bad table magic {magic:#x}");
    let mut p = 0;
    let _meta_off = varint(footer, &mut p)?;
    let _meta_len = varint(footer, &mut p)?;
    let index_off = varint(footer, &mut p)?;
    let index_len = varint(footer, &mut p)?;

    let mut header = None;
    let mut entries = BTreeMap::new();
    for (_, handle) in block_entries(buf, index_off, index_len)? {
        let mut q = 0;
        let off = varint(&handle, &mut q)?;
        let len = varint(&handle, &mut q)?;
        for (key, value) in block_entries(buf, off, len)? {
            let fields = proto_fields(&value)?;
            if key.is_empty() {
                let num_shards = field_u64(&fields, 1).unwrap_or(1) as usize;
                let endianness = field_u64(&fields, 2).unwrap_or(0);
                ensure!(endianness == 0, "big-endian bundle");
                header = Some(Header { num_shards });
                continue;
            }
            let name = String::from_utf8(key).context("tensor name is not UTF-8")?;
            let shape = match field_bytes(&fields, 2) {
                Some(s) => proto_fields(s)?
                    .iter()
                    .filter(|(f, _)| *f == 2)
                    .map(|(_, d)| match d {
                        Field::Bytes(b) => Ok(proto_fields(b)?
                            .iter()
                            .find_map(|(f, v)| match (f, v) {
                                (1, Field::Varint(n)) => Some(*n as usize),
                                _ => None,
                            })
                            .unwrap_or(0)),
                        _ => bail!("{name}: malformed shape"),
                    })
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };
            ensure!(
                field_bytes(&fields, 7).is_none(),
                "{name}: sliced (partitioned) variables are not supported"
            );
            entries.insert(
                name,
                TfEntry {
                    dtype: TfDtype::from_proto(field_u64(&fields, 1).unwrap_or(0)),
                    shape,
                    shard: field_u64(&fields, 3).unwrap_or(0) as usize,
                    offset: field_u64(&fields, 4).unwrap_or(0),
                    size: field_u64(&fields, 5).unwrap_or(0),
                    crc32c: fields.iter().find_map(|(f, v)| match (f, v) {
                        (6, Field::Fixed32(c)) => Some(*c),
                        _ => None,
                    }),
                },
            );
        }
    }
    let header = header.context("no bundle header (empty key)")?;
    Ok((header, entries))
}

/// The `(key, value)` pairs of the table block at `off`, `len` bytes long.
fn block_entries(buf: &[u8], off: u64, len: u64) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let (off, len) = (off as usize, len as usize);
    ensure!(off + len + 5 <= buf.len(), "block {off}+{len} past the end");
    ensure!(
        buf[off + len] == 0,
        "compressed table block (type {}), not written by a tensor bundle",
        buf[off + len]
    );
    let b = &buf[off..off + len];
    ensure!(b.len() >= 4, "block too short");
    let restarts = u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap()) as usize;
    let end = b
        .len()
        .checked_sub(4 + 4 * restarts)
        .context("restart array past the block")?;
    let mut out = Vec::new();
    let mut key: Vec<u8> = Vec::new();
    let mut p = 0;
    while p < end {
        let shared = varint(b, &mut p)? as usize;
        let unshared = varint(b, &mut p)? as usize;
        let vlen = varint(b, &mut p)? as usize;
        ensure!(
            shared <= key.len() && p + unshared + vlen <= end,
            "bad block entry"
        );
        key.truncate(shared);
        key.extend_from_slice(&b[p..p + unshared]);
        p += unshared;
        out.push((key.clone(), b[p..p + vlen].to_vec()));
        p += vlen;
    }
    Ok(out)
}

fn varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let c = *b.get(*p).context("truncated varint")?;
        *p += 1;
        v |= ((c & 0x7f) as u64) << shift;
        if c < 0x80 {
            return Ok(v);
        }
    }
    bail!("varint longer than 10 bytes")
}

enum Field<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64(u64),
    Bytes(&'a [u8]),
}

fn proto_fields(b: &[u8]) -> Result<Vec<(u64, Field<'_>)>> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < b.len() {
        let tag = varint(b, &mut p)?;
        let f = match tag & 7 {
            0 => Field::Varint(varint(b, &mut p)?),
            1 => {
                ensure!(p + 8 <= b.len(), "truncated fixed64");
                p += 8;
                Field::Fixed64(u64::from_le_bytes(b[p - 8..p].try_into().unwrap()))
            }
            2 => {
                let n = varint(b, &mut p)? as usize;
                ensure!(p + n <= b.len(), "truncated length-delimited field");
                p += n;
                Field::Bytes(&b[p - n..p])
            }
            5 => {
                ensure!(p + 4 <= b.len(), "truncated fixed32");
                p += 4;
                Field::Fixed32(u32::from_le_bytes(b[p - 4..p].try_into().unwrap()))
            }
            w => bail!("protobuf wire type {w}"),
        };
        out.push((tag >> 3, f));
    }
    Ok(out)
}

fn field_u64(fields: &[(u64, Field<'_>)], n: u64) -> Option<u64> {
    fields.iter().find_map(|(f, v)| match v {
        Field::Varint(x) if *f == n => Some(*x),
        Field::Fixed64(x) if *f == n => Some(*x),
        _ => None,
    })
}

fn field_bytes<'a>(fields: &'a [(u64, Field<'a>)], n: u64) -> Option<&'a [u8]> {
    fields.iter().find_map(|(f, v)| match v {
        Field::Bytes(b) if *f == n => Some(*b),
        _ => None,
    })
}

/// CRC-32C (Castagnoli), bitwise-table form.
pub fn crc32c(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0x82F6_3B78
                } else {
                    c >> 1
                };
            }
            *e = c;
        }
        t
    });
    !data.iter().fold(!0u32, |c, &b| {
        t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8)
    })
}

/// LevelDB's checksum masking, which TF applies before storing a crc.
pub fn mask_crc(c: u32) -> u32 {
    c.rotate_right(15).wrapping_add(0xa282_ead8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_known_value() {
        // RFC 3720 B.4: 32 bytes of zeros.
        assert_eq!(crc32c(&[0u8; 32]), 0x8a91_36aa);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    }
}
