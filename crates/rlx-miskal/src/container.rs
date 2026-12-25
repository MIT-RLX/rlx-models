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

//! The authors' weight files: LCT2 and LCT3 (`.fry`, `.lct2`), TLM1 and TLM2 (`.tlm`).
//!
//! Weights are small integers, entropy-coded with rANS or Zstandard, with half-precision scales
//! per output row or per group; norms, biases and depthwise kernels are half-precision floats.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

use crate::zstd;

/// More than any published file needs (31 M weights), against files that claim too much.
const MAX_BYTES: usize = 1 << 27;
/// The same for headers, which take many times their size when parsed.
const MAX_HEADER: usize = 1 << 20;

/// Small integers and their scales: element `i` is `q[i]` times its scale.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Codes {
    pub shape: Vec<usize>,
    pub q: Vec<i8>,
    /// Half-precision bits, one per row of the first axis or one per `group` elements.
    pub scales: Vec<u16>,
    /// 0: a scale per row.
    pub group: usize,
    /// Largest magnitude: 1, 3 or 7.
    pub max: i8,
}

impl Codes {
    pub fn floats(&self) -> Vec<f32> {
        let n = match self.group {
            0 => self.q.len() / self.shape[0],
            g => g,
        };
        let parts = self.q.chunks(n).zip(&self.scales);
        parts
            .flat_map(|(q, &s)| {
                let s = half(s);
                q.iter().map(move |&q| f32::from(q) * s)
            })
            .collect()
    }
}

/// Where a tensor's codes are.
struct Entry {
    shape: Vec<usize>,
    group: usize,
    max: i8,
    codec: Codec,
    data: Vec<u8>,
    scales: Vec<u16>,
}

enum Codec {
    /// Symbol counts of the range coder.
    Rans(Vec<u64>),
    Zstd,
    /// Five base-3 digits a byte.
    Trits,
    /// Two codes a byte.
    Nibbles,
}

/// An opened file: tensors are taken out one by one, so that a loader can say what is left.
pub(crate) struct Weights {
    pub config: Value,
    codes: BTreeMap<String, Entry>,
    floats: BTreeMap<String, (Vec<usize>, Arc<Vec<f32>>)>,
    /// The built-in language model of a factorized transducer.
    pub lm: Option<Box<Weights>>,
    /// Whether layers are for [`crate::ints`], not for rlx's own kernels.
    pub ints: bool,
}

impl Weights {
    pub fn open(b: &[u8]) -> Result<Weights> {
        match b.get(..4) {
            Some(b"LCT2" | b"LCT3") => lct(b),
            Some(b"TLM1" | b"TLM2") => tlm(b),
            _ => bail!("not a miskal file (LCT2, LCT3, TLM1 or TLM2)"),
        }
    }

    /// The codes of tensor `name`, which must have the shape given.
    pub fn codes(&mut self, name: &str, shape: &[usize]) -> Result<Codes> {
        let e = self.codes.remove(name);
        let e = e.ok_or_else(|| match self.floats.contains_key(name) {
            true => anyhow!("tensor {name} is not quantized"),
            false => anyhow!("tensor {name} is missing"),
        })?;
        check(name, &e.shape, shape)?;
        let n = shape.iter().product();
        let q = symbols(&e.codec, &e.data, n).with_context(|| format!("tensor {name}"))?;
        let top = 2 * e.max as u8;
        ensure!(
            q.iter().all(|&s| s <= top),
            "tensor {name}: a code over {top}"
        );
        Ok(Codes {
            shape: e.shape,
            q: q.into_iter().map(|s| s as i8 - e.max).collect(),
            scales: e.scales,
            group: e.group,
            max: e.max,
        })
    }

    pub fn quantized(&self, name: &str) -> bool {
        self.codes.contains_key(name)
    }

    /// Tensor `name` as floats, however it is stored.
    pub fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Arc<Vec<f32>>> {
        if self.codes.contains_key(name) {
            return Ok(Arc::new(self.codes(name, shape)?.floats()));
        }
        let t = self.floats.remove(name);
        let (have, v) = t.ok_or_else(|| anyhow!("tensor {name} is missing"))?;
        check(name, &have, shape)?;
        Ok(v)
    }

    /// Fails if a tensor was not taken.
    pub fn finish(&self) -> Result<()> {
        let left: Vec<_> = self.codes.keys().chain(self.floats.keys()).collect();
        ensure!(left.is_empty(), "tensors nothing reads: {left:?}");
        Ok(())
    }
}

fn check(name: &str, have: &[usize], want: &[usize]) -> Result<()> {
    ensure!(
        have == want,
        "tensor {name} has shape {have:?}, expected {want:?}"
    );
    Ok(())
}

pub(crate) fn half(h: u16) -> f32 {
    let (s, e, m) = (h >> 15, u32::from(h >> 10 & 31), u32::from(h & 1023));
    let v = match e {
        0 => m as f32 / (1 << 24) as f32,
        31 => f32::from_bits(0x7f80_0000 | m << 13),
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if s == 1 { -v } else { v }
}

fn halves(b: &[u8]) -> Result<Vec<u16>> {
    let (v, rest) = b.as_chunks::<2>();
    ensure!(rest.is_empty(), "an odd number of bytes in floats");
    let v: Vec<u16> = v.iter().map(|&c| u16::from_le_bytes(c)).collect();
    ensure!(
        v.iter().all(|h| h >> 10 & 31 != 31),
        "a weight that is not finite"
    );
    Ok(v)
}

// -------------------------------------------------------------------------------- headers

fn int(v: &Value, key: &str) -> Result<usize> {
    let n = v[key].as_u64().filter(|&n| n <= MAX_BYTES as u64);
    n.map(|n| n as usize)
        .ok_or_else(|| anyhow!("header: {key} is {}", v[key]))
}

fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .ok_or_else(|| anyhow!("header: {key} is {}", v[key]))
}

fn list<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v[key]
        .as_array()
        .ok_or_else(|| anyhow!("header: no list {key}"))
}

/// Dimensions and how many elements they make.
fn dims(v: &Value) -> Result<(Vec<usize>, usize)> {
    let size = |x: &Value| usize::try_from(x.as_u64()?).ok();
    let d: Option<Vec<usize>> = v.as_array().and_then(|d| d.iter().map(size).collect());
    let d = d.ok_or_else(|| anyhow!("header: shape {v}"))?;
    let n = d.iter().try_fold(1usize, |n, &x| n.checked_mul(x));
    let n = n.filter(|&n| n > 0 && n <= MAX_BYTES);
    Ok((d, n.ok_or_else(|| anyhow!("header: shape {v}"))?))
}

fn part<'a>(b: &'a [u8], v: &Value, off: &str, len: &str) -> Result<&'a [u8]> {
    let (o, n) = (int(v, off)?, int(v, len)?);
    b.get(o..o + n)
        .ok_or_else(|| anyhow!("truncated: {n} bytes at {o} of {}", b.len()))
}

fn header(b: &[u8], at: usize) -> Result<(&[u8], &[u8])> {
    let b = b.get(at..).unwrap_or_default();
    let (n, b) = b.split_first_chunk::<4>().context("truncated header")?;
    b.split_at_checked(u32::from_le_bytes(*n) as usize)
        .context("truncated header")
}

fn stream(codec: &str, b: &[u8]) -> Result<Vec<u8>> {
    match codec {
        "raw" => Ok(b.to_vec()),
        "zstd" => zstd::decode(b, MAX_BYTES),
        // all low bytes, then all high bytes
        "planes-zstd" => {
            let b = zstd::decode(b, MAX_BYTES)?;
            ensure!(
                b.len().is_multiple_of(2),
                "an odd number of bytes in floats"
            );
            let (lo, hi) = b.split_at(b.len() / 2);
            Ok(lo.iter().zip(hi).flat_map(|(&l, &h)| [l, h]).collect())
        }
        c => bail!("unknown codec {c}"),
    }
}

/// Splits the floats of all small tensors, stored one after the other.
fn small(v: &Value, b: &[u8]) -> Result<BTreeMap<String, (Vec<usize>, Arc<Vec<f32>>)>> {
    let (names, shapes) = (list(v, "names")?, list(v, "shapes")?);
    ensure!(names.len() == shapes.len(), "header: names and shapes");
    let all = halves(b)?;
    let (mut rest, mut out) = (&all[..], BTreeMap::new());
    for (name, shape) in names.iter().zip(shapes) {
        let name = name.as_str().context("header: a tensor without a name")?;
        let (shape, n) = dims(shape)?;
        let (a, b) = rest.split_at_checked(n).context("truncated floats")?;
        rest = b;
        let v = a.iter().map(|&h| half(h)).collect();
        ensure!(
            out.insert(name.to_string(), (shape, Arc::new(v))).is_none(),
            "tensor {name} twice"
        );
    }
    ensure!(rest.is_empty(), "{} floats without a tensor", rest.len());
    Ok(out)
}

fn entry(t: &Value, codec: Codec, data: &[u8], scales: &[u8]) -> Result<Entry> {
    let (shape, n) = dims(&t["shape"])?;
    ensure!(!shape.is_empty(), "a number, not a tensor");
    ensure!(n == int(t, "n")?, "{n} elements, not {}", t["n"]);
    let group = match &t["group"] {
        Value::Null => 0,
        _ => int(t, "group")?,
    };
    let max = match text(t, "fmt")? {
        "ternary" => 1,
        "int3" => 3,
        "int4" => 7,
        f => bail!("unknown format {f}"),
    };
    let scales = halves(scales)?;
    let want = match group {
        0 => shape[0],
        g => n.div_ceil(g),
    };
    ensure!(
        scales.len() == want,
        "{} scales, expected {want}",
        scales.len()
    );
    Ok(Entry {
        shape,
        group,
        max,
        codec,
        data: data.to_vec(),
        scales,
    })
}

fn codec(t: &Value) -> Result<Codec> {
    match text(t, "codec")? {
        "rans" => {
            let c = list(t, "counts")?;
            let c: Option<Vec<u64>> = c.iter().map(Value::as_u64).collect();
            let c = c.context("header: counts")?;
            ensure!(
                (1..=256).contains(&c.len()) && c.iter().all(|&c| c <= MAX_BYTES as u64),
                "header: counts"
            );
            Ok(Codec::Rans(c))
        }
        "zstd" => Ok(Codec::Zstd),
        c => bail!("unknown codec {c}"),
    }
}

fn tensors(
    list: &[Value],
    read: impl Fn(&Value) -> Result<Entry>,
) -> Result<BTreeMap<String, Entry>> {
    let mut out = BTreeMap::new();
    // of all together: a small file can name the same bytes many times, or code many zeros
    let mut size = 0;
    for t in list {
        let name = text(t, "name")?;
        let e = read(t).with_context(|| format!("tensor {name}"))?;
        size += e.shape.iter().product::<usize>() + e.data.len() + 2 * e.scales.len();
        ensure!(size <= MAX_BYTES, "tensors of more than {MAX_BYTES} bytes");
        ensure!(
            out.insert(name.to_string(), e).is_none(),
            "tensor {name} twice"
        );
    }
    Ok(out)
}

fn lct(b: &[u8]) -> Result<Weights> {
    let packed = *b.get(4).context("truncated header")?;
    let (h, body) = header(b, 5)?;
    let h: Value = match packed {
        0 => serde_json::from_slice(h)?,
        1 => serde_json::from_slice(&zstd::decode(h, MAX_HEADER)?)?,
        c => bail!("header codec {c}"),
    };
    let own;
    let scales = if &b[..4] == b"LCT3" {
        let s = &h["scales"];
        own = stream(text(s, "codec")?, part(body, s, "off", "len")?).context("scales")?;
        &own
    } else {
        body
    };
    let codes = tensors(list(&h, "tensors")?, |t| {
        let data = part(body, t, "off", "len")?;
        entry(t, codec(t)?, data, part(scales, t, "soff", "slen")?)
    })?;
    let s = &h["small"];
    let floats = stream(text(s, "codec")?, part(body, s, "off", "len")?)
        .and_then(|b| small(s, &b))
        .context("small tensors")?;
    let lm = match &h["vocab_lm"] {
        Value::Null => None,
        v => {
            let w = tlm(part(body, v, "off", "len")?).context("built-in language model")?;
            Some(Box::new(w))
        }
    };
    Ok(Weights {
        config: h["config"].clone(),
        codes,
        floats,
        lm,
        ints: false,
    })
}

fn tlm(b: &[u8]) -> Result<Weights> {
    match b.get(..4) {
        Some(b"TLM1") => {
            let (h, body) = header(b, 4)?;
            tlm1(&serde_json::from_slice(h)?, body, &|t| {
                let codec = match text(t, "fmt")? {
                    "ternary" => Codec::Trits,
                    _ => Codec::Nibbles,
                };
                Ok((codec, part(body, t, "off", "len")?))
            })
        }
        Some(b"TLM2") => {
            let (h, body) = header(b, 4)?;
            let h: Value = serde_json::from_slice(&zstd::decode(h, MAX_HEADER)?)?;
            // the TLM1 file this one was made from, with nothing where codes were
            let mut plain = vec![0; int(&h, "plen")?];
            for key in ["f16", "raw"] {
                let s = &h[key];
                let ranges = list(s, "ranges")?;
                if ranges.is_empty() {
                    continue;
                }
                let all = stream(text(s, "codec")?, part(body, s, "eoff", "elen")?)?;
                let mut rest = &all[..];
                for r in ranges {
                    let (o, n) = (r[0].as_u64(), r[1].as_u64());
                    let (o, n) = o.zip(n).context("header: ranges")?;
                    ensure!(o.max(n) <= MAX_BYTES as u64, "header: ranges");
                    let (o, n) = (o as usize, n as usize);
                    let (a, b) = rest.split_at_checked(n).context("truncated floats")?;
                    rest = b;
                    plain
                        .get_mut(o..o + n)
                        .context("header: ranges")?
                        .copy_from_slice(a);
                }
            }
            let mut by_offset = BTreeMap::new();
            for c in list(&h, "codes")? {
                by_offset.insert(int(c, "off")?, c);
            }
            tlm1(
                &serde_json::from_str(text(&h, "tlm1_header")?)?,
                &plain,
                &|t| {
                    let c = by_offset
                        .get(&int(t, "off")?)
                        .context("no codes for a tensor")?;
                    let kind = match text(t, "fmt")? {
                        "ternary" => "trit5",
                        _ => "nib4",
                    };
                    ensure!(
                        text(c, "kind")? == kind && int(c, "len")? == int(t, "len")?,
                        "codes of another kind"
                    );
                    Ok((codec(c)?, part(body, c, "eoff", "elen")?))
                },
            )
        }
        _ => bail!("not a language model (TLM1 or TLM2)"),
    }
}

type Coded<'a> = &'a dyn Fn(&Value) -> Result<(Codec, &'a [u8])>;

fn tlm1(h: &Value, body: &[u8], coded: Coded) -> Result<Weights> {
    let codes = tensors(list(h, "tensors")?, |t| {
        let (codec, data) = coded(t)?;
        entry(t, codec, data, part(body, t, "soff", "slen")?)
    })?;
    let n = &h["norms"];
    Ok(Weights {
        config: h["config"].clone(),
        codes,
        floats: small(n, part(body, n, "off", "len")?).context("norms")?,
        lm: None,
        ints: false,
    })
}

// -------------------------------------------------------------------------------- codes

/// The `n` symbols of a tensor, and nothing else but padding.
fn symbols(codec: &Codec, b: &[u8], n: usize) -> Result<Vec<u8>> {
    let whole = |mut v: Vec<u8>, per: usize| {
        ensure!(
            v.len() >= n && v.len() - n < per,
            "{} symbols, expected {n}",
            v.len()
        );
        v.truncate(n);
        Ok(v)
    };
    match codec {
        // padding of a last byte is coded too
        Codec::Rans(counts) => {
            let all: u64 = counts.iter().sum();
            ensure!(
                all >= n as u64 && all - (n as u64) < 5,
                "{all} symbols, expected {n}"
            );
            whole(rans(b, all as usize, counts)?, 5)
        }
        Codec::Zstd => whole(zstd::decode(b, n + 4)?, 5),
        Codec::Trits => {
            let digits = |&c: &u8| [1, 3, 9, 27, 81].map(|p| c / p % 3);
            whole(b.iter().flat_map(digits).collect(), 5)
        }
        Codec::Nibbles => whole(b.iter().flat_map(|&c| [c & 15, c >> 4]).collect(), 2),
    }
}

/// Precision of the range coder's probabilities.
const BITS: u32 = 24;

/// Cumulative weights as constriction 0.5's `from_floating_point_probabilities_fast` rounds
/// them, sums in single precision included.
fn cumulative(counts: &[u64]) -> Vec<u32> {
    let total: f64 = counts.iter().map(|&c| c as f64 + 1.0).sum();
    let p = counts.iter().map(|&c| ((c as f64 + 1.0) / total) as f32);
    let sum = p.clone().fold(0.0f32, |a, x| a + x);
    let scale = ((1 << BITS) - counts.len()) as f32 / sum;
    let mut at = 0.0f32;
    let mut out = Vec::with_capacity(counts.len() + 1);
    for (i, x) in p.enumerate() {
        out.push((at * scale) as u32 + i as u32);
        at += x;
    }
    out.push(1 << BITS);
    out
}

/// The range coder (rANS) of constriction 0.5: 32-bit words read from the end, 64-bit state.
fn rans(b: &[u8], n: usize, counts: &[u64]) -> Result<Vec<u8>> {
    let (words, rest) = b.as_chunks::<4>();
    ensure!(rest.is_empty(), "rANS: {} bytes", b.len());
    let word = |w: &[u8; 4]| u64::from(u32::from_le_bytes(*w));
    let mut words = words.iter().rev().map(word);
    let cdf = cumulative(counts);
    let mut state = 0u64;
    for w in words.by_ref().take(2) {
        state = state << 32 | w;
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let q = (state & ((1 << BITS) - 1)) as u32;
        let mut s = 0;
        while cdf[s + 1] <= q {
            s += 1;
        }
        out.push(s as u8);
        state = (state >> BITS) * u64::from(cdf[s + 1] - cdf[s]) + u64::from(q - cdf[s]);
        if state >> 32 == 0
            && let Some(w) = words.next()
        {
            state = state << 32 | w;
        }
    }
    let mut seen = vec![0; counts.len()];
    out.iter().for_each(|&s| seen[usize::from(s)] += 1);
    ensure!(
        state == 0 && words.next().is_none() && seen == counts,
        "rANS: the stream is damaged"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn half_precision() {
        for (h, v) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x7bff, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x0400, 6.103_515_6e-5),
            (0x3555, 0.333_251_95),
        ] {
            assert_eq!(half(h), v);
        }
    }

    #[test]
    fn floats_apply_scales_by_row_or_group() {
        let mut c = Codes {
            shape: vec![2, 3],
            q: vec![1, -1, 0, 1, 1, -1],
            scales: vec![0x3c00, 0x4000],
            group: 0,
            max: 1,
        };
        assert_eq!(c.floats(), [1.0, -1.0, 0.0, 2.0, 2.0, -2.0]);
        c.group = 4;
        assert_eq!(c.floats(), [1.0, -1.0, 0.0, 1.0, 2.0, -2.0]);
    }

    /// Why a file with these tensors and an empty body of `body` bytes does not open.
    fn refused(tensors: &[Value], body: usize) -> String {
        let small = json!({"codec": "raw", "names": [], "shapes": [], "off": 0, "len": 0});
        let h = json!({"tensors": tensors, "small": small}).to_string();
        let mut b = b"LCT2\0".to_vec();
        b.extend((h.len() as u32).to_le_bytes());
        b.extend(h.as_bytes());
        b.resize(b.len() + body, 0);
        match Weights::open(&b) {
            Ok(_) => panic!("opened"),
            Err(e) => format!("{e:#}"),
        }
    }

    fn tensor(i: usize, shape: &[usize], len: usize) -> Value {
        let n: usize = shape.iter().product();
        json!({
            "name": i.to_string(), "shape": shape, "n": n, "group": n, "fmt": "ternary",
            "codec": "rans", "counts": [n], "off": 0, "len": len, "soff": 0, "slen": 2,
        })
    }

    #[test]
    fn a_tensor_without_a_shape_is_an_error() {
        let mut t = tensor(0, &[], 0);
        t["group"] = Value::Null;
        assert!(refused(&[t], 2).contains("tensor 0: a number"));
    }

    #[test]
    fn small_files_do_not_fill_the_memory() {
        // many zeros from no bytes, and the same bytes many times
        for (n, shape, len) in [(3, 1 << 26, 0), (40, 1, 1 << 22)] {
            let all: Vec<Value> = (0..n).map(|i| tensor(i, &[shape], len)).collect();
            let e = refused(&all, 1 << 22);
            assert!(e.contains("tensors of more than"), "{e}");
        }
    }

    #[test]
    fn packed_digits_and_nibbles() {
        let b = [1 + 2 * 3 + 9 + 2 * 81, 2];
        let v = symbols(&Codec::Trits, &b, 7).unwrap();
        assert_eq!(v, [1, 2, 1, 0, 2, 2, 0]);
        assert!(symbols(&Codec::Trits, &b, 5).is_err());
        assert_eq!(symbols(&Codec::Nibbles, &[0x4e], 2).unwrap(), [14, 4]);
        assert!(symbols(&Codec::Nibbles, &[0x4e], 3).is_err());
    }
}
