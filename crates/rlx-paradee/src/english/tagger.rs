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

//! Parts of speech from the network of spaCy's `en_core_web_sm`.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use rlx_ir::op::{BinaryOp, Op};
use rlx_ir::{HirGraphExt, HirNodeId};
use rlx_runtime::Device;
use rlx_spacy::tok2vec::{hash_string, thinc_hash, word_shape};
use rmpv::Value;

use super::tokenizer::{Token, field};
use crate::graph::{Graphs, Net};
use crate::pattern::is_space;
use crate::weights::{Manifest, Weights};

/// Rows of the hash tables, one for each feature of a token.
const TABLES: [usize; 6] = [5000, 1000, 2500, 2500, 50, 50];
/// The seed of the first table; each has the next.
const SEED: u32 = 8;
const WIDTH: usize = 96;
const PIECES: usize = 3;
const LAYERS: usize = 4;
/// Empty rows the reference puts on both sides.
const AROUND: usize = 4;
const SIZES: [usize; 4] = [16, 32, 64, 128];

/// spaCy's normal forms of signs, for every language (`spacy.lang.norm_exceptions`, MIT).
const NORMS: [(&str, &[&str]); 11] = [
    ("'s", &["'S", "'s", "\u{2019}S", "\u{2019}s"]),
    ("'", &["\u{b4}", "\u{2018}", "\u{2019}", "`"]),
    (
        "-",
        &["\u{2013}", "\u{2014}", "--", "\u{2014}\u{2014}", "---"],
    ),
    ("...", &["\u{2026}"]),
    (".", &["\u{3002}", "\u{964}"]),
    ("!", &["\u{ff01}"]),
    (",", &["\u{ff0c}"]),
    ("?", &["\u{ff1f}"]),
    (";", &["\u{ff1b}"]),
    (":", &["\u{ff1a}"]),
    (
        "\"",
        &[
            "\u{201c}",
            "\u{201d}",
            "''",
            "``",
            "\u{b4}\u{b4}",
            "\u{201e}",
            "\u{bb}",
            "\u{ab}",
            "\u{2018}\u{2018}",
            "\u{2019}\u{2019}",
        ],
    ),
];
const MONEY: [&str; 14] = [
    "A$", "C$", "E£", "Mex$", "US$", "£", "¥", "৳", "฿", "₣", "₩", "€", "₹", "₺",
];

pub struct Tagger {
    labels: Vec<String>,
    /// Normal forms of words by the hash of the word.
    norms: HashMap<u64, String>,
    tables: Vec<Vec<f32>>,
    weights: Weights,
    graphs: Graphs,
}

/// Arrays of every layer of a serialized network, by the name of its kind.
fn layers(mut bytes: &[u8]) -> Result<Vec<(String, HashMap<String, Array>)>> {
    let file = rmpv::decode::read_value(&mut bytes)?;
    let list = |name: &str| field(&file, name).and_then(Value::as_array);
    let (nodes, params) = list("nodes").zip(list("params")).context("no layers")?;
    let mut out = vec![];
    for (node, params) in nodes.iter().zip(params) {
        let name = field(node, "name").and_then(Value::as_str);
        let mut arrays = HashMap::new();
        for (name, value) in params.as_map().context("a layer without arrays")? {
            let name = name.as_str().context("an array without a name")?;
            arrays.insert(name.into(), array(value).context("an array")?);
        }
        if !arrays.is_empty() {
            out.push((name.unwrap_or_default().into(), arrays));
        }
    }
    Ok(out)
}

type Array = (Vec<usize>, Vec<f32>);

fn array(value: &Value) -> Result<Array> {
    let kind = field(value, "type").and_then(Value::as_str);
    ensure!(kind == Some("<f4"), "numbers of the type {kind:?}");
    let shape = field(value, "shape").and_then(Value::as_array);
    let shape = shape.context("no shape")?.iter();
    let shape: Option<Vec<usize>> = shape.map(|n| n.as_u64().map(|n| n as usize)).collect();
    let data = field(value, "data").and_then(Value::as_slice);
    let words = data.context("no data")?.as_chunks::<4>().0;
    let values = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
    Ok((shape.context("a shape")?, values))
}

/// The weights of a maxout layer piece by piece: `[out, pieces, in]` to a `[in, out]` for each.
fn pieces(name: &str, arrays: &HashMap<String, Array>, out: &mut Weights) -> Result<()> {
    let get = |key: &str| arrays.get(key).with_context(|| format!("{name}: no {key}"));
    let ((shape, w), (_, b)) = (get("W")?, get("b")?);
    ensure!(
        shape[..] == [WIDTH, PIECES, shape[2]] && b.len() == WIDTH * PIECES,
        "{name}: the shape {shape:?}"
    );
    let input = shape[2];
    for p in 0..PIECES {
        let at = |i: usize| w[(i % WIDTH * PIECES + p) * input + i / WIDTH];
        let matrix = (0..WIDTH * input).map(at).collect();
        out.insert(&format!("{name}.{p}.weight"), vec![input, WIDTH], matrix)?;
        let bias = (0..WIDTH).map(|o| b[o * PIECES + p]).collect();
        out.insert(&format!("{name}.{p}.bias"), vec![WIDTH], bias)?;
    }
    Ok(())
}

/// The largest of the pieces, normalized.
fn maxout(net: &mut Net<'_>, x: HirNodeId, name: &str) -> HirNodeId {
    let parts = [0, 1, 2].map(|p| net.linear(x, &format!("{name}.{p}")));
    let mut g = net.g();
    let shape = g.shape(parts[0]).clone();
    let y = g.add_node(
        Op::Binary(BinaryOp::Max),
        vec![parts[0], parts[1]],
        shape.clone(),
    );
    let y = g.add_node(Op::Binary(BinaryOp::Max), vec![y, parts[2]], shape);
    net.norm(y, &format!("{name}.norm"), 1e-8)
}

/// Rows around the tokens go through the windows too, as in the reference.
fn network(net: &mut Net<'_>, size: usize) -> Vec<HirNodeId> {
    let x = net.input("features", &[1, size, TABLES.len() * WIDTH]);
    let mask = net.input("mask", &[1, size, 1]);
    let edge = net.constant("@edge", &[1, 1, WIDTH], || vec![0.0; WIDTH]);
    let x = maxout(net, x, "reduce");
    let mut x = net.g().mul(x, mask);
    for i in 0..LAYERS {
        let mut g = net.g();
        let before = g.narrow_(x, 1, 0, size - 1);
        let before = g.concat_(vec![edge, before], 1);
        let after = g.narrow_(x, 1, 1, size - 1);
        let after = g.concat_(vec![after, edge], 1);
        let window = g.concat_(vec![before, x, after], 2);
        let y = maxout(net, window, &format!("window.{i}"));
        x = net.g().add(x, y);
    }
    vec![net.linear(x, "tag")]
}

impl Tagger {
    /// From the pipeline's `tok2vec/model`, `tagger/model`, `tagger/cfg` and
    /// `vocab/lookups.bin`.
    pub fn read(
        tok2vec: &[u8],
        tagger: &[u8],
        cfg: &[u8],
        mut lookups: &[u8],
        device: Device,
    ) -> Result<Self> {
        let cfg: serde_json::Value = serde_json::from_slice(cfg).context("tagger/cfg")?;
        let labels = cfg["labels"].as_array().context("tagger/cfg: no labels")?;
        let labels: Vec<String> = labels
            .iter()
            .map(|l| Ok(l.as_str().context("tagger/cfg: a label")?.to_string()))
            .collect::<Result<_>>()?;

        let lookups = rmpv::decode::read_value(&mut lookups).context("vocab/lookups.bin")?;
        let table = field(&lookups, "lexeme_norm").and_then(Value::as_map);
        let norms = table.context("vocab/lookups.bin: no lexeme_norm")?.iter();
        let norms: Option<HashMap<u64, String>> = norms
            .map(|(k, v)| Some((k.as_u64()?, v.as_str()?.to_string())))
            .collect();

        let mut weights = Weights::default();
        let mut tables = vec![];
        let (mut maxouts, mut norm) = (0, 0);
        let named = |i: usize| match i {
            0 => "reduce".to_string(),
            i => format!("window.{}", i - 1),
        };
        for (kind, arrays) in layers(tok2vec).context("tok2vec/model")? {
            let get = |key: &str| arrays.get(key).with_context(|| format!("{kind}: no {key}"));
            match kind.as_str() {
                "hashembed" => {
                    let (shape, values) = get("E")?;
                    let rows = TABLES.get(tables.len()).copied().unwrap_or(0);
                    ensure!(
                        shape[..] == [rows, WIDTH],
                        "tok2vec/model: a table of {shape:?}"
                    );
                    tables.push(values.clone());
                }
                "maxout" => {
                    pieces(&named(maxouts), &arrays, &mut weights)?;
                    maxouts += 1;
                }
                "layernorm" => {
                    let name = named(norm);
                    for (key, end) in [("G", "weight"), ("b", "bias")] {
                        let (shape, values) = get(key)?.clone();
                        weights.insert(&format!("{name}.norm.{end}"), shape, values)?;
                    }
                    norm += 1;
                }
                _ => anyhow::bail!("tok2vec/model: a layer {kind:?} that is not supported"),
            }
        }
        ensure!(
            tables.len() == TABLES.len(),
            "tok2vec/model: {} tables",
            tables.len()
        );
        for (kind, arrays) in layers(tagger).context("tagger/model")? {
            ensure!(
                kind == "softmax",
                "tagger/model: a layer {kind:?} that is not supported"
            );
            for (key, end) in [("W", "weight"), ("b", "bias")] {
                let array = arrays
                    .get(key)
                    .with_context(|| format!("tagger/model: no {key}"));
                let (shape, values) = array?.clone();
                weights.insert(&format!("tag.{end}"), shape, values)?;
            }
        }
        let mut manifest = Manifest::default();
        for i in 0..=LAYERS {
            let input = if i == 0 { TABLES.len() } else { 3 } * WIDTH;
            for p in 0..PIECES {
                manifest.add(format!("{}.{p}.weight", named(i)), &[input, WIDTH]);
                manifest.add(format!("{}.{p}.bias", named(i)), &[WIDTH]);
            }
            manifest.norm(&format!("{}.norm", named(i)), WIDTH);
        }
        manifest.linear("tag", WIDTH, labels.len());
        Ok(Self {
            weights: weights.take(&manifest).context("the tagger")?,
            norms: norms.context("vocab/lookups.bin: lexeme_norm")?,
            graphs: Graphs::new(device),
            labels,
            tables,
        })
    }

    fn norm(&self, token: &Token) -> String {
        let text = token.text.as_str();
        if let Some(norm) = &token.norm {
            return norm.clone();
        }
        if let Some(norm) = self.norms.get(&hash_string(text)) {
            return norm.clone();
        }
        if MONEY.contains(&text) {
            return "$".into();
        }
        let sign = NORMS.iter().find(|(_, signs)| signs.contains(&text));
        sign.map_or_else(|| text.to_lowercase(), |(norm, _)| norm.to_string())
    }

    /// The rows of the hash tables for a token, side by side.
    fn features(&self, token: &Token, out: &mut Vec<f32>) {
        let chars: Vec<char> = token.text.chars().collect();
        let part = |chars: &[char]| hash_string(&chars.iter().collect::<String>());
        let keys = [
            hash_string(&self.norm(token)),
            part(&chars[..chars.len().min(1)]),
            part(&chars[chars.len().saturating_sub(3)..]),
            hash_string(&word_shape(&token.text)),
            token.space as u64,
            chars.iter().all(|&c| is_space(c)) as u64,
        ];
        for ((key, table), seed) in keys.into_iter().zip(&self.tables).zip(SEED..) {
            let rows = table.len() / WIDTH;
            let from = out.len();
            out.resize(from + WIDTH, 0.0);
            for hash in thinc_hash(key, seed) {
                let row = hash as usize % rows;
                let row = &table[row * WIDTH..(row + 1) * WIDTH];
                out[from..].iter_mut().zip(row).for_each(|(o, v)| *o += v);
            }
        }
    }

    /// The part of speech of each token.
    pub fn tags(&mut self, tokens: &[Token]) -> Result<Vec<String>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let rows = tokens.len() + 2 * AROUND;
        let last = SIZES[SIZES.len() - 1];
        let size = SIZES.into_iter().find(|&s| s >= rows);
        let size = size.unwrap_or(rows.next_multiple_of(last));
        let width = TABLES.len() * WIDTH;
        let mut features = vec![0.0; AROUND * width];
        features.reserve_exact((size - AROUND) * width);
        for token in tokens {
            self.features(token, &mut features);
        }
        features.resize(size * width, 0.0);
        let real = AROUND..AROUND + tokens.len();
        let mask: Vec<f32> = (0..size).map(|i| real.contains(&i) as u8 as f32).collect();
        let inputs = [("features", &features[..]), ("mask", &mask)];
        let out = self
            .graphs
            .run(size, &inputs, &self.weights, |net| network(net, size))?;
        let count = self.labels.len();
        let scores = out[0].chunks_exact(count).skip(AROUND).take(tokens.len());
        let best = scores.map(|row| (0..count).fold(0, |b, i| if row[i] > row[b] { i } else { b }));
        Ok(best.map(|i| self.labels[i].clone()).collect())
    }
}
