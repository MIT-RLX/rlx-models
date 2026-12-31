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

//! The checkpoint: `earlybird.safetensors` (4- and 8-bit codes with an f16 scale and
//! zero point per group of 128 weights of a row) or a float `model.safetensors` with
//! the same tensor names. The file stays packed in memory; tensors are widened to f32
//! when a graph takes them, the embedding tables one row at a time.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::AssetSource;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

use crate::config::{CONV_K, Config};

const PACKED: &str = "earlybird.safetensors";
const FLOAT: &str = "model.safetensors";

#[derive(Debug)]
enum Data {
    F16(Range<usize>),
    F32(Range<usize>),
    /// `rows` rows of `n` codes; group `g` of row `r` has scale and zero `r · groups + g`.
    Codes {
        bits: usize,
        n: usize,
        group: usize,
        groups: usize,
        q: Range<usize>,
        s: Range<usize>,
        z: Range<usize>,
    },
}

#[derive(Debug)]
struct Entry {
    shape: Vec<usize>,
    data: Data,
}

pub struct Checkpoint {
    bytes: Vec<u8>,
    entries: BTreeMap<String, Entry>,
}

impl Checkpoint {
    pub fn open(files: &AssetSource, cfg: &Config) -> Result<Self> {
        let name = if files.exists(PACKED) { PACKED } else { FLOAT };
        let bytes = files
            .read_vec(name)
            .with_context(|| format!("earlybird: read {PACKED} or {FLOAT}"))?;
        let ck = Self::parse(bytes).with_context(|| format!("earlybird: {name}"))?;
        ck.check(cfg)?;
        Ok(ck)
    }

    fn parse(bytes: Vec<u8>) -> Result<Self> {
        let base = bytes.as_ptr() as usize;
        let st = SafeTensors::deserialize(&bytes)?;
        let (_, header) = SafeTensors::read_metadata(&bytes)?;
        let meta: Option<BTreeMap<String, Value>> = match header.metadata() {
            Some(m) => match m.get("earlybird") {
                Some(j) => Some(serde_json::from_str(j)?),
                None => None,
            },
            None => None,
        };
        let part = |name: &str| -> Result<(Dtype, Vec<usize>, Range<usize>)> {
            let t = st.tensor(name).with_context(|| name.to_string())?;
            let at = t.data().as_ptr() as usize - base;
            Ok((t.dtype(), t.shape().to_vec(), at..at + t.data().len()))
        };
        let float = |name: &str| -> Result<Entry> {
            let (dtype, shape, r) = part(name)?;
            let data = match dtype {
                Dtype::F16 => Data::F16(r),
                Dtype::F32 => Data::F32(r),
                d => bail!("{name}: dtype {d:?} is not supported"),
            };
            Ok(Entry { shape, data })
        };
        let mut entries = BTreeMap::new();
        let mut taken = BTreeSet::new();
        let Some(meta) = meta else {
            for name in st.names() {
                entries.insert(name.to_string(), float(name)?);
            }
            return Ok(Self { bytes, entries });
        };
        for (name, m) in &meta {
            let num = |k: &str| {
                m[k].as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| anyhow!("{name}: no {k}"))
            };
            let bits = num("bits")?;
            let shape = m["shape"]
                .as_array()
                .ok_or_else(|| anyhow!("{name}: no shape"))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| anyhow!("{name}: bad shape"))?;
            if bits == 16 {
                let e = float(name)?;
                ensure!(e.shape == shape, "{name}: {:?} is not {shape:?}", e.shape);
                entries.insert(name.clone(), e);
                taken.insert(name.clone());
                continue;
            }
            ensure!(bits == 4 || bits == 8, "{name}: {bits}-bit codes");
            let (n, group) = (num("n")?, num("group")?);
            ensure!(n > 0 && group > 0, "{name}: empty rows or groups");
            let count: usize = shape.iter().product();
            ensure!(
                count.is_multiple_of(n) && num("codes")? == count,
                "{name}: rows of {n} do not make {shape:?}"
            );
            let (rows, groups) = (count / n, n.div_ceil(group));
            let [q, s, z] = [".q", ".s", ".z"].map(|x| format!("{name}{x}"));
            let (qt, qs, qr) = part(&q)?;
            ensure!(
                qt == Dtype::U8 && qs == [(count * bits).div_ceil(8)],
                "{q}: {qt:?} {qs:?} for {count} codes of {bits} bits"
            );
            let mut side = |k: &str| -> Result<Range<usize>> {
                let (t, d, r) = part(k)?;
                ensure!(
                    t == Dtype::F16 && d == [rows, groups],
                    "{k}: {t:?} {d:?}, expected F16 [{rows}, {groups}]"
                );
                taken.insert(k.to_string());
                Ok(r)
            };
            let data = Data::Codes {
                bits,
                n,
                group,
                groups,
                q: qr,
                s: side(&s)?,
                z: side(&z)?,
            };
            taken.insert(q);
            entries.insert(name.clone(), Entry { shape, data });
        }
        if let Some(extra) = st.names().into_iter().find(|n| !taken.contains(*n)) {
            bail!("tensor {extra} is not described by the metadata");
        }
        Ok(Self { bytes, entries })
    }

    /// Every tensor of the architecture is there in its shape, and nothing else is.
    fn check(&self, c: &Config) -> Result<()> {
        let mut want: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut put = |k: String, s: &[usize]| {
            want.insert(k, s.to_vec());
        };
        let (d, a) = (c.enc_hidden, c.enc_heads * c.enc_head_dim);
        let e = "model.encoder";
        put(format!("{e}.embedder.comp.log_k"), &[]);
        put(format!("{e}.embedder.linear.weight"), &[d, c.frame_len]);
        put(format!("{e}.embedder.conv1.weight"), &[2 * d, d, CONV_K]);
        put(format!("{e}.embedder.conv1.bias"), &[2 * d]);
        put(format!("{e}.embedder.conv2.weight"), &[d, 2 * d, CONV_K]);
        put(format!("{e}.embedder.conv2.bias"), &[d]);
        put(format!("{e}.final_norm.gamma"), &[d]);
        for l in 0..c.enc_layers {
            let p = format!("{e}.layers.{l}");
            put(format!("{p}.input_layernorm.gamma"), &[d]);
            put(format!("{p}.post_attention_layernorm.gamma"), &[d]);
            for q in ["q", "k", "v"] {
                put(format!("{p}.self_attn.{q}_proj.weight"), &[a, d]);
            }
            put(format!("{p}.self_attn.o_proj.weight"), &[d, a]);
            put(format!("{p}.mlp.fc1.weight"), &[c.enc_ff, d]);
            put(format!("{p}.mlp.fc1.bias"), &[c.enc_ff]);
            put(format!("{p}.mlp.fc2.weight"), &[d, c.enc_ff]);
            put(format!("{p}.mlp.fc2.bias"), &[d]);
        }
        let (h, a) = (c.hidden, c.heads * c.head_dim);
        let e = "model.decoder";
        put(format!("{e}.embed_tokens.weight"), &[c.vocab, h]);
        put(format!("{e}.pos_emb.weight"), &[c.max_positions, d]);
        put(format!("{e}.norm.weight"), &[h]);
        if h != d {
            put(format!("{e}.proj.weight"), &[h, d]);
        }
        if self.has("proj_out.weight") {
            put("proj_out.weight".into(), &[c.vocab, h]);
        }
        for l in 0..c.layers {
            let p = format!("{e}.layers.{l}");
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "final_layernorm",
            ] {
                put(format!("{p}.{n}.weight"), &[h]);
            }
            for b in ["self_attn", "encoder_attn"] {
                for q in ["q", "k", "v"] {
                    put(format!("{p}.{b}.{q}_proj.weight"), &[a, h]);
                }
                put(format!("{p}.{b}.o_proj.weight"), &[h, a]);
            }
            put(format!("{p}.mlp.fc1.weight"), &[2 * c.ff, h]);
            put(format!("{p}.mlp.fc1.bias"), &[2 * c.ff]);
            put(format!("{p}.mlp.fc2.weight"), &[h, c.ff]);
            put(format!("{p}.mlp.fc2.bias"), &[h]);
        }
        for (k, s) in &want {
            let e = self.entry(k)?;
            ensure!(
                &e.shape == s,
                "earlybird: {k} is {:?}, expected {s:?}",
                e.shape
            );
        }
        if let Some(k) = self.entries.keys().find(|k| !want.contains_key(*k)) {
            bail!("earlybird: tensor {k} has no place in this architecture");
        }
        Ok(())
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .ok_or_else(|| anyhow!("earlybird: tensor {name} is missing"))
    }

    /// A tensor widened to f32, with its shape.
    pub fn tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let e = self.entry(name)?;
        let count = e.shape.iter().product::<usize>();
        let mut out = vec![0.0; count];
        self.read(e, 0, &mut out);
        Ok((out, e.shape.clone()))
    }

    /// Row `row` of a matrix.
    pub fn row(&self, name: &str, row: usize, out: &mut [f32]) -> Result<()> {
        let e = self.entry(name)?;
        ensure!(
            e.shape.len() == 2 && e.shape[1] == out.len() && row < e.shape[0],
            "earlybird: row {row} of {name} {:?}",
            e.shape
        );
        self.read(e, row * out.len(), out);
        Ok(())
    }

    /// Elements `at..at + out.len()` of a tensor; `at` starts a row.
    fn read(&self, e: &Entry, at: usize, out: &mut [f32]) {
        let half = |r: &Range<usize>, i: usize| {
            let b = &self.bytes[r.start + 2 * i..];
            f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
        };
        match &e.data {
            Data::F16(r) => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = half(r, at + i);
                }
            }
            Data::F32(r) => {
                let src = &self.bytes[r.start + 4 * at..r.end];
                for (o, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                    *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            Data::Codes {
                bits,
                n,
                group,
                groups,
                q,
                s,
                z,
            } => {
                let codes = &self.bytes[q.clone()];
                for (r, row) in out.chunks_mut(*n).enumerate() {
                    let row_at = at + r * n;
                    for (g, vals) in row.chunks_mut(*group).enumerate() {
                        let side = row_at / n * groups + g;
                        let (scale, zero) = (half(s, side), half(z, side));
                        let first = row_at + g * group;
                        for (i, v) in vals.iter_mut().enumerate() {
                            let j = first + i;
                            let code = match bits {
                                8 => codes[j],
                                _ => (codes[j / 2] >> (4 * (j % 2))) & 15,
                            };
                            *v = f32::from(code) * scale + zero;
                        }
                    }
                }
            }
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let (exp, man) = (u32::from(h >> 10) & 31, u32::from(h) & 1023);
    match exp {
        0 => {
            let v = man as f32 / (1u32 << 24) as f32;
            if sign != 0 { -v } else { v }
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves() {
        for (h, f) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x0001, 5.960_464_5e-8),
            (0x8001, -5.960_464_5e-8),
            (0x7bff, 65504.0),
        ] {
            assert_eq!(f16_to_f32(h), f);
        }
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}
