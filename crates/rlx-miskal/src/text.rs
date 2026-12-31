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

//! Token ids to text: the pieces of a SentencePiece model file.

use anyhow::{Result, bail, ensure};

enum Piece {
    Text(String),
    Byte(u8),
    Unknown,
    /// Written as nothing.
    Control,
}

pub(crate) struct Pieces(Vec<Piece>);

/// The fields of a protobuf message: number, varint or bytes.
fn fields(mut b: &[u8]) -> Result<Vec<(u64, u64, &[u8])>> {
    fn varint(b: &mut &[u8]) -> Result<u64> {
        let mut v = 0;
        for shift in (0..64).step_by(7) {
            let Some((&x, rest)) = b.split_first() else {
                break;
            };
            *b = rest;
            v |= u64::from(x & 127) << shift;
            if x < 128 {
                return Ok(v);
            }
        }
        bail!("a bad number")
    }
    let mut out = vec![];
    while !b.is_empty() {
        let tag = varint(&mut b)?;
        let mut v = 0;
        let n = match tag & 7 {
            0 => {
                v = varint(&mut b)?;
                0
            }
            1 => 8,
            2 => varint(&mut b)?,
            5 => 4,
            k => bail!("wire type {k}"),
        };
        ensure!(n <= b.len() as u64, "truncated");
        let (a, rest) = b.split_at(n as usize);
        out.push((tag >> 3, v, a));
        b = rest;
    }
    Ok(out)
}

impl Pieces {
    pub fn parse(b: &[u8]) -> Result<Pieces> {
        let mut out = vec![];
        for (_, _, p) in fields(b)?.into_iter().filter(|f| f.0 == 1) {
            let (mut text, mut kind) = ("", 1);
            for (k, v, s) in fields(p)? {
                match k {
                    1 => text = std::str::from_utf8(s)?,
                    3 => kind = v,
                    _ => {}
                }
            }
            out.push(match kind {
                2 => Piece::Unknown,
                3 => Piece::Control,
                6 => {
                    let hex = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>'));
                    match hex.map(|h| u8::from_str_radix(h, 16)) {
                        Some(Ok(b)) => Piece::Byte(b),
                        _ => bail!("byte piece {text:?}"),
                    }
                }
                _ => Piece::Text(text.replace('\u{2581}', " ")),
            });
        }
        ensure!(!out.is_empty(), "no pieces");
        Ok(Pieces(out))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Without spaces around it.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = vec![];
        for &i in ids {
            match &self.0[i as usize] {
                Piece::Text(t) => b.extend(t.as_bytes()),
                Piece::Byte(x) => b.push(*x),
                Piece::Unknown => b.extend(" \u{2047} ".as_bytes()),
                Piece::Control => {}
            }
        }
        String::from_utf8_lossy(&b).trim().to_string()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A model file of the pieces (text, type).
    pub fn model(pieces: &[(&str, u8)]) -> Vec<u8> {
        let mut b = vec![];
        for (t, k) in pieces {
            let mut p = vec![10, t.len() as u8];
            p.extend(t.as_bytes());
            // a score, which nothing reads
            p.extend([0x15, 0, 0, 0x80, 0xbf, 0x18, *k]);
            b.extend([10, p.len() as u8]);
            b.extend(p);
        }
        b
    }

    #[test]
    fn pieces_make_text() {
        let b = model(&[
            ("<unk>", 2),
            ("<s>", 3),
            ("\u{2581}he", 1),
            ("llo", 1),
            ("\u{2581}", 1),
            ("<0xC5>", 6),
            ("<0x9F>", 6),
        ]);
        let p = Pieces::parse(&b).unwrap();
        assert_eq!(p.len(), 7);
        assert_eq!(p.decode(&[2, 3, 1, 4, 5, 6, 2]), "hello \u{15f} he");
        assert_eq!(p.decode(&[2, 0, 3]), "he \u{2047} llo");
        assert_eq!(p.decode(&[]), "");
        assert!(Pieces::parse(&b[..b.len() - 1]).is_err());
        assert!(Pieces::parse(&[]).is_err());
        assert!(Pieces::parse(&model(&[("<0xZZ>", 6)])).is_err());
    }
}
