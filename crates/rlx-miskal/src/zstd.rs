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

//! A Zstandard decoder (RFC 8878) for the containers' small streams: whole frames in memory,
//! no dictionaries, checksums skipped.

use anyhow::{Result, bail, ensure};

const BLOCK_MAX: usize = 1 << 17;

/// The content of the frames in `src`, at most `limit` bytes.
pub(crate) fn decode(mut src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    ensure!(!src.is_empty(), "zstd: no data");
    while !src.is_empty() {
        frame(&mut src, &mut out, limit)?;
    }
    Ok(out)
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    ensure!(src.len() >= n, "zstd: truncated");
    let (a, b) = src.split_at(n);
    *src = b;
    Ok(a)
}

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |v, &x| v << 8 | u64::from(x))
}

fn frame(src: &mut &[u8], out: &mut Vec<u8>, limit: usize) -> Result<()> {
    ensure!(le(take(src, 4)?) == 0xfd2f_b528, "zstd: not a frame");
    let d = take(src, 1)?[0];
    let single = d & 0x20 != 0;
    ensure!(d & 8 == 0, "zstd: reserved bit set");
    if !single {
        take(src, 1)?;
    }
    let dict = take(src, [0, 1, 2, 4][usize::from(d & 3)])?;
    ensure!(le(dict) == 0, "zstd: needs a dictionary");
    let field = match d >> 6 {
        0 => usize::from(single),
        k => 1 << k,
    };
    let size = le(take(src, field)?) + if field == 2 { 256 } else { 0 };
    ensure!(size <= limit as u64, "zstd: {size} bytes, over {limit}");
    let start = out.len();
    let mut state = State {
        reps: [1, 4, 8],
        ..State::default()
    };
    loop {
        let h = le(take(src, 3)?) as usize;
        let n = h >> 3;
        match h >> 1 & 3 {
            0 => out.extend_from_slice(take(src, n)?),
            1 => {
                ensure!(n <= BLOCK_MAX, "zstd: a block of {n} bytes");
                let b = take(src, 1)?[0];
                out.resize(out.len() + n, b);
            }
            2 => state.block(take(src, n)?, out, start)?,
            _ => bail!("zstd: reserved block type"),
        }
        ensure!(out.len() <= limit, "zstd: over {limit} bytes");
        if h & 1 != 0 {
            break;
        }
    }
    if d & 4 != 0 {
        take(src, 4)?;
    }
    let n = (out.len() - start) as u64;
    ensure!(field == 0 || n == size, "zstd: {n} bytes, expected {size}");
    Ok(())
}

/// Reads bits from the end of a stream to its start.
struct Back<'a> {
    b: &'a [u8],
    /// Bits left; below zero after reading past the start, where zeros come.
    pos: isize,
}

impl<'a> Back<'a> {
    fn new(b: &'a [u8]) -> Result<Back<'a>> {
        match b.last() {
            Some(&l) if l != 0 => Ok(Back {
                b,
                pos: (b.len() * 8) as isize - 1 - l.leading_zeros() as isize,
            }),
            _ => bail!("zstd: a bit stream without an end"),
        }
    }

    /// The next `n` ≤ 32 bits, not consumed.
    fn peek(&self, n: u32) -> usize {
        let lo = self.pos - n as isize;
        let at = lo.max(0) as usize;
        let mut w = [0; 8];
        let from = self.b.get(at / 8..).unwrap_or_default();
        let k = from.len().min(8);
        w[..k].copy_from_slice(&from[..k]);
        let v = u64::from_le_bytes(w) >> (at % 8);
        let have = (self.pos.max(0) as u32).min(n);
        ((v & ((1u64 << have) - 1)) << (n - have)) as usize
    }

    fn read(&mut self, n: u32) -> usize {
        let v = self.peek(n);
        self.pos -= n as isize;
        v
    }
}

#[derive(Clone, Copy, Default)]
struct Cell {
    sym: u8,
    bits: u8,
    base: u16,
}

/// A finite-state entropy table.
#[derive(Clone, Default)]
struct Fse {
    log: u32,
    cells: Vec<Cell>,
}

impl Fse {
    fn one(sym: u8) -> Fse {
        let (bits, base) = (0, 0);
        Fse {
            log: 0,
            cells: vec![Cell { sym, bits, base }],
        }
    }

    fn new(log: u32, counts: &[i16]) -> Fse {
        let size = 1usize << log;
        let mut cells = vec![Cell::default(); size];
        let mut next: Vec<u32> = counts.iter().map(|&c| c.max(1) as u32).collect();
        let mut top = size;
        for (s, _) in counts.iter().enumerate().filter(|c| *c.1 == -1) {
            top -= 1;
            cells[top].sym = s as u8;
        }
        let mut at = 0;
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                cells[at].sym = s as u8;
                loop {
                    at = (at + (size >> 1) + (size >> 3) + 3) & (size - 1);
                    if at < top {
                        break;
                    }
                }
            }
        }
        for c in &mut cells {
            let n = &mut next[usize::from(c.sym)];
            c.bits = (log - n.ilog2()) as u8;
            c.base = ((*n << c.bits) - size as u32) as u16;
            *n += 1;
        }
        Fse { log, cells }
    }

    /// Reads a table's description off the front of `src`.
    fn parse(src: &mut &[u8], max_log: u32, symbols: usize) -> Result<Fse> {
        let bits = |at: usize, n: u32| -> usize {
            let mut w = [0; 8];
            let from = src.get(at / 8..).unwrap_or_default();
            let k = from.len().min(8);
            w[..k].copy_from_slice(&from[..k]);
            (u64::from_le_bytes(w) >> (at % 8)) as usize & ((1 << n) - 1)
        };
        let log = bits(0, 4) as u32 + 5;
        ensure!(log <= max_log, "zstd: a table of 2^{log} states");
        let (mut at, mut left) = (4, (1usize << log) + 1);
        let (mut threshold, mut width) = (1usize << log, log + 1);
        let mut counts: Vec<i16> = vec![];
        while left > 1 {
            ensure!(counts.len() < symbols, "zstd: too many symbols");
            let spare = 2 * threshold - 1 - left;
            let mut c = bits(at, width - 1);
            if c < spare {
                at += width as usize - 1;
            } else {
                c = bits(at, width);
                if c >= threshold {
                    c -= spare;
                }
                at += width as usize;
            }
            let c = c as i16 - 1;
            let used = usize::from(c.unsigned_abs());
            ensure!(used < left, "zstd: a table over its size");
            left -= used;
            counts.push(c);
            while left < threshold {
                width -= 1;
                threshold >>= 1;
            }
            while c == 0 {
                let zeros = bits(at, 2);
                at += 2;
                counts.resize(counts.len() + zeros, 0);
                if zeros < 3 {
                    break;
                }
                ensure!(counts.len() <= symbols, "zstd: too many symbols");
            }
        }
        ensure!(counts.len() <= symbols, "zstd: too many symbols");
        take(src, at.div_ceil(8))?;
        Ok(Fse::new(log, &counts))
    }
}

/// A Huffman table: symbol and length for every `log` bits.
#[derive(Default)]
struct Huffman {
    log: u32,
    cells: Vec<(u8, u8)>,
}

impl Huffman {
    fn parse(src: &mut &[u8]) -> Result<Huffman> {
        let h = usize::from(take(src, 1)?[0]);
        let mut weights: Vec<u8> = vec![];
        if h >= 128 {
            let n = h - 127;
            for &b in take(src, n.div_ceil(2))? {
                weights.extend([b >> 4, b & 15]);
            }
            weights.truncate(n);
        } else {
            let mut s = take(src, h)?;
            let t = Fse::parse(&mut s, 6, 256)?;
            let mut r = Back::new(s)?;
            let mut at = [r.read(t.log), r.read(t.log)];
            let mut k = 0;
            loop {
                let c = t.cells[at[k]];
                weights.push(c.sym);
                ensure!(weights.len() < 255, "zstd: too many Huffman weights");
                at[k] = usize::from(c.base) + r.read(c.bits.into());
                k ^= 1;
                if r.pos < 0 {
                    weights.push(t.cells[at[k]].sym);
                    break;
                }
            }
        }
        ensure!(weights.iter().all(|&w| w <= 11), "zstd: a Huffman weight");
        let sum: usize = weights.iter().map(|&w| (1 << w) >> 1).sum();
        ensure!(sum > 0, "zstd: no Huffman weights");
        let log = sum.ilog2() + 1;
        let rest = (1usize << log) - sum;
        ensure!(
            log <= 11 && rest.is_power_of_two(),
            "zstd: Huffman weights do not add up"
        );
        weights.push(rest.ilog2() as u8 + 1);
        let mut cells = Vec::with_capacity(1 << log);
        for w in 1..=log as u8 {
            for (s, _) in weights.iter().enumerate().filter(|x| *x.1 == w) {
                let cell = (s as u8, log as u8 + 1 - w);
                cells.resize(cells.len() + (1 << (w - 1)), cell);
            }
        }
        ensure!(cells.len() == 1 << log, "zstd: a Huffman table with holes");
        Ok(Huffman { log, cells })
    }

    fn read(&self, src: &[u8], n: usize, out: &mut Vec<u8>) -> Result<()> {
        let mut r = Back::new(src)?;
        for _ in 0..n {
            let (s, bits) = self.cells[r.peek(self.log)];
            r.pos -= isize::from(bits);
            out.push(s);
        }
        ensure!(r.pos == 0, "zstd: a literal stream of another length");
        Ok(())
    }
}

/// How far back a match is: a new distance, or one of the last three.
fn distance(r: &mut [usize; 3], v: usize, run: usize) -> usize {
    let k = match v {
        1..=3 => v - 1 + usize::from(run == 0),
        _ => 3,
    };
    let o = match k {
        3 if v > 3 => v - 3,
        3 => r[0].wrapping_sub(1),
        k => r[k],
    };
    if k > 1 {
        r[2] = r[1];
    }
    if k > 0 {
        r[1] = r[0];
    }
    r[0] = o;
    o
}

/// What one block hands to the next.
#[derive(Default)]
struct State {
    huffman: Option<Huffman>,
    /// Literal lengths, offsets, match lengths.
    tables: [Option<Fse>; 3],
    reps: [usize; 3],
}

impl State {
    fn block(&mut self, mut src: &[u8], out: &mut Vec<u8>, start: usize) -> Result<()> {
        let literals = self.literals(&mut src)?;
        let b = usize::from(take(&mut src, 1)?[0]);
        let n = match b {
            0..128 => b,
            128..255 => (b - 128) << 8 | usize::from(take(&mut src, 1)?[0]),
            _ => le(take(&mut src, 2)?) as usize + 0x7f00,
        };
        if n == 0 {
            ensure!(src.is_empty(), "zstd: bytes after a block");
            out.extend(literals);
            return Ok(());
        }
        let modes = take(&mut src, 1)?[0];
        for (i, (max_log, symbols, log, usual)) in [
            (9, 36, 6, &LENGTHS[..]),
            (8, 32, 5, &OFFSETS[..]),
            (9, 53, 6, &MATCHES[..]),
        ]
        .into_iter()
        .enumerate()
        {
            match modes >> (6 - 2 * i) & 3 {
                0 => self.tables[i] = Some(Fse::new(log, usual)),
                1 => {
                    let s = take(&mut src, 1)?[0];
                    ensure!(usize::from(s) < symbols, "zstd: symbol {s}");
                    self.tables[i] = Some(Fse::one(s));
                }
                2 => self.tables[i] = Some(Fse::parse(&mut src, max_log, symbols)?),
                _ => {}
            }
        }
        let [Some(ll), Some(of), Some(ml)] = &self.tables else {
            bail!("zstd: no table to repeat");
        };
        let mut r = Back::new(src)?;
        let mut at = [r.read(ll.log), r.read(of.log), r.read(ml.log)];
        let mut lit = &literals[..];
        let end = out.len() + BLOCK_MAX;
        for i in 0..n {
            let c = [ll.cells[at[0]], of.cells[at[1]], ml.cells[at[2]]];
            let code = u32::from(c[1].sym);
            let offset = (1usize << code) + r.read(code);
            let (base, bits) = MATCH_BASE[usize::from(c[2].sym)];
            let length = base as usize + r.read(bits);
            let (base, bits) = LENGTH_BASE[usize::from(c[0].sym)];
            let run = base as usize + r.read(bits);
            if i + 1 < n {
                for k in [0, 2, 1] {
                    at[k] = usize::from(c[k].base) + r.read(c[k].bits.into());
                }
            }
            ensure!(r.pos >= 0, "zstd: a short sequence stream");
            out.extend_from_slice(take(&mut lit, run)?);
            let offset = distance(&mut self.reps, offset, run);
            ensure!(
                offset > 0 && offset <= out.len() - start && out.len() + length <= end,
                "zstd: a match outside the data"
            );
            let from = out.len() - offset;
            for j in from..from + length {
                out.push(out[j]);
            }
        }
        ensure!(r.pos == 0, "zstd: a sequence stream of another length");
        out.extend_from_slice(lit);
        Ok(())
    }

    fn literals(&mut self, src: &mut &[u8]) -> Result<Vec<u8>> {
        let b = usize::from(*src.first().unwrap_or(&0));
        let (kind, format) = (b & 3, b >> 2 & 3);
        if kind < 2 {
            let (bytes, shift) = [(1, 3), (2, 4), (1, 3), (3, 4)][format];
            let n = le(take(src, bytes)?) as usize >> shift;
            ensure!(n <= BLOCK_MAX, "zstd: {n} literals");
            return Ok(match kind {
                0 => take(src, n)?.to_vec(),
                _ => vec![take(src, 1)?[0]; n],
            });
        }
        let (bytes, bits) = [(3, 10), (3, 10), (4, 14), (5, 18)][format];
        // up to 40 bits: more than a usize has in a browser
        let h = le(take(src, bytes)?) >> 4;
        let mask = (1u64 << bits) - 1;
        let (n, packed) = ((h & mask) as usize, (h >> bits & mask) as usize);
        ensure!(n <= BLOCK_MAX, "zstd: {n} literals");
        let mut s = take(src, packed)?;
        if kind == 2 {
            self.huffman = Some(Huffman::parse(&mut s)?);
        }
        let Some(t) = &self.huffman else {
            bail!("zstd: no Huffman table to repeat");
        };
        let mut out = Vec::with_capacity(n);
        if format == 0 {
            t.read(s, n, &mut out)?;
        } else {
            let sizes = take(&mut s, 6)?;
            let each = n.div_ceil(4);
            ensure!(3 * each <= n, "zstd: {n} literals in four streams");
            for k in 0..3 {
                let size = le(&sizes[2 * k..2 * k + 2]) as usize;
                t.read(take(&mut s, size)?, each, &mut out)?;
            }
            t.read(s, n - 3 * each, &mut out)?;
        }
        Ok(out)
    }
}

const LENGTHS: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
const OFFSETS: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
const MATCHES: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

/// First value and extra bits of each code, from runs of codes with the same number of bits.
const fn bases<const N: usize>(first: u32, runs: &[(usize, u32)]) -> [(u32, u32); N] {
    let mut t = [(0, 0); N];
    let (mut i, mut v, mut k) = (0, first, 0);
    while k < runs.len() {
        let mut j = 0;
        while j < runs[k].0 {
            t[i] = (v, runs[k].1);
            v += 1 << runs[k].1;
            i += 1;
            j += 1;
        }
        k += 1;
    }
    t
}
const LENGTH_BASE: [(u32, u32); 36] = {
    let runs = [(16, 0), (4, 1), (2, 2), (2, 3), (1, 4)];
    let mut t = bases(0, &runs);
    let mut i = 25;
    while i < 36 {
        // from 64 on, each code covers what lies below the next power of two
        t[i] = (1 << (i - 19), i as u32 - 19);
        i += 1;
    }
    t
};
const MATCH_BASE: [(u32, u32); 53] = {
    let runs = [(32, 0), (4, 1), (2, 2), (2, 3), (2, 4), (1, 5)];
    let mut t = bases(3, &runs);
    let mut i = 43;
    while i < 53 {
        t[i] = ((1 << (i - 36)) + 3, i as u32 - 36);
        i += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bases_are_the_ones_of_the_format() {
        assert_eq!(LENGTH_BASE[16], (16, 1));
        assert_eq!(LENGTH_BASE[24], (48, 4));
        assert_eq!(LENGTH_BASE[25], (64, 6));
        assert_eq!(LENGTH_BASE[35], (65536, 16));
        assert_eq!(MATCH_BASE[0], (3, 0));
        assert_eq!(MATCH_BASE[36], (43, 2));
        assert_eq!(MATCH_BASE[42], (99, 5));
        assert_eq!(MATCH_BASE[43], (131, 7));
        assert_eq!(MATCH_BASE[52], (65539, 16));
    }

    #[test]
    fn reads_libzstd_frames_and_survives_damage() {
        let b = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/zstd.safetensors"
        ))
        .unwrap();
        let f = safetensors::SafeTensors::deserialize(&b).unwrap();
        let get = |n: &str| f.tensor(n).unwrap().data().to_vec();
        for n in [0usize, 1, 300, 5000, 40_000, 300_000] {
            let want: Vec<u8> = if n == 300 {
                vec![b'z'; n]
            } else {
                let mut s = String::new();
                for j in 0..n {
                    s += &format!("{} {},", j * j % 977, j % 7);
                }
                s.into_bytes()[..n].to_vec()
            };
            let z = get(&n.to_string());
            assert!(decode(&z, n).unwrap() == want, "{n}");
            assert!(decode(&z[..z.len() - 1], n).is_err());
            assert!(n == 0 || decode(&z, n - 1).is_err());
        }
        let (z, want) = (get("noise"), get("noise_raw"));
        assert!(decode(&z, want.len()).unwrap() == want);
        // any answer will do, but not a panic
        for z in [get("5000"), z] {
            for i in 0..z.len().min(1500) {
                for x in [1, 0x10, 0x80, 0xff] {
                    let mut bad = z.clone();
                    bad[i] ^= x;
                    let _ = decode(&bad, 1 << 16);
                }
            }
        }
    }
}
