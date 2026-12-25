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
//! chibi-yomi: the characters of a sentence to kana with pitch falls, phrases and pauses.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use rlx_ir::{HirGraphExt, HirNodeId};
use rlx_runtime::Device;

use crate::config::YomiConfig;
use crate::graph::{Graphs, Net, fitting, mask};
use crate::reading::{Kana, Mora, Words, layer1, marked};
use crate::text::Layer1;
use crate::weights::{Manifest, Weights};

/// What became of a sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reading {
    Read {
        /// The sentence in NFKC, with units and English words in kana.
        text: String,
        /// Kana, with `'` where the pitch falls, `/` between phrases and `_` for a pause.
        kana: String,
        layer1: Layer1,
    },
    /// Only marks, emoji and the like.
    Nothing,
    /// More characters or moras than the model has positions.
    TooLong,
}

/// Logits of one sentence, for tests.
#[derive(Clone, Debug, Default)]
pub struct Logits {
    /// A row a slot.
    pub kana: Vec<f32>,
    /// The kana read, by mora.
    pub moras: Vec<String>,
    /// A row a mora: fall (no, yes), boundary (none, phrase, pause), long (no, yes).
    pub accent: Vec<f32>,
}

pub struct Reader {
    config: YomiConfig,
    weights: Weights,
    chars: HashMap<char, usize>,
    moras: HashMap<String, usize>,
    kana: Kana,
    words: Words,
    read: Graphs,
    accent: Graphs,
    /// Compile for the exact sizes instead of padding (tests).
    pub exact: bool,
}

fn attention(out: &mut Manifest, name: &str, d: usize) {
    out.matrix(&format!("{name}.in_proj_weight"), [3 * d, d]);
    out.plain(&format!("{name}.in_proj_bias"), &[3 * d]);
    out.linear(&format!("{name}.out_proj"), d, d);
}

fn manifest(c: &YomiConfig) -> Manifest {
    let d = c.d;
    let mut out = Manifest::default();
    out.matrix("embed.0.weight", [c.chars.len(), c.emb]);
    out.matrix("embed.1.weight", [d, c.emb]);
    out.matrix("pos.weight", [c.max_chars, d]);
    out.linear("expand", d, c.k * d);
    out.matrix("slot.weight", [c.k, d]);
    out.norm("norm", d);
    out.linear("out", d, c.tokens.len());
    out.matrix("accent.embed.weight", [c.moras.len(), d]);
    out.matrix("accent.pos.weight", [c.max_moras, d]);
    out.norm("accent.norm", d);
    out.linear("accent.fall", d, 2);
    out.linear("accent.boundary", d, 3);
    out.linear("accent.long", d, 2);
    for (stack, layers, ff, decoder) in [
        ("encoder", c.layers, c.ff, false),
        ("slot_encoder", c.slot_layers, c.ff, false),
        ("accent.decoder", c.accent_layers, c.accent_ff, true),
    ] {
        for i in 0..layers {
            let layer = format!("{stack}.layers.{i}");
            attention(&mut out, &format!("{layer}.self_attn"), d);
            out.norm(&format!("{layer}.norm1"), d);
            out.norm(&format!("{layer}.norm2"), d);
            if decoder {
                attention(&mut out, &format!("{layer}.multihead_attn"), d);
                out.norm(&format!("{layer}.norm3"), d);
            }
            out.linear(&format!("{layer}.linear1"), d, ff);
            out.linear(&format!("{layer}.linear2"), ff, d);
        }
    }
    out
}

/// PyTorch's MultiheadAttention: of `x` over itself, or over `memory`. `mask` is that of the
/// keys.
fn attend(
    net: &mut Net<'_>,
    c: &YomiConfig,
    name: &str,
    x: HirNodeId,
    memory: Option<HirNodeId>,
    mask: HirNodeId,
) -> Result<HirNodeId> {
    let d = c.d;
    let [weight, bias] = ["weight", "bias"].map(|n| format!("{name}.in_proj_{n}"));
    let all = [&weight[..], &bias[..]];
    let split = |net: &mut Net<'_>, x, count: usize| -> Vec<HirNodeId> {
        let mut g = net.g();
        (0..count).map(|i| g.narrow_(x, 2, i * d, d)).collect()
    };
    let qkv = match memory {
        None => {
            let y = net.part(x, all, 0, 3 * d)?;
            split(net, y, 3)
        }
        Some(memory) => {
            let q = net.part(x, all, 0, d)?;
            let kv = net.part(memory, all, d, 3 * d)?;
            [vec![q], split(net, kv, 2)].concat()
        }
    };
    let y = net.attention([qkv[0], qkv[1], qkv[2]], mask, c.heads);
    net.linear(y, &format!("{name}.out_proj"))
}

/// A Transformer layer with its norms first; with `memory` and its mask, a decoder's.
fn layer(
    net: &mut Net<'_>,
    c: &YomiConfig,
    name: &str,
    x: HirNodeId,
    mask: HirNodeId,
    memory: Option<(HirNodeId, HirNodeId)>,
) -> Result<HirNodeId> {
    let h = net.norm(x, &format!("{name}.norm1"))?;
    let h = attend(net, c, &format!("{name}.self_attn"), h, None, mask)?;
    let mut x = net.g().add(x, h);
    let mut last = "norm2";
    if let Some((memory, mask)) = memory {
        let h = net.norm(x, &format!("{name}.norm2"))?;
        let name = format!("{name}.multihead_attn");
        let h = attend(net, c, &name, h, Some(memory), mask)?;
        x = net.g().add(x, h);
        last = "norm3";
    }
    let h = net.norm(x, &format!("{name}.{last}"))?;
    let h = net.linear(h, &format!("{name}.linear1"))?;
    let h = net.g().relu(h);
    let h = net.linear(h, &format!("{name}.linear2"))?;
    Ok(net.g().add(x, h))
}

/// chars (embeddings), pos, mask, slots (the mask of the kana slots): the states of the
/// characters and the logits of the slots.
fn read_graph(net: &mut Net<'_>, c: &YomiConfig, size: usize) -> Result<Vec<HirNodeId>> {
    let chars = net.input("chars", &[1, size, c.emb]);
    let pos = net.input("pos", &[1, size, c.d]);
    let mask = net.input("mask", &[1, size]);
    let slots = net.input("slots", &[1, size * c.k]);
    let x = net.matmul(chars, "embed.1.weight")?;
    let mut x = net.g().add(x, pos);
    for i in 0..c.layers {
        x = layer(net, c, &format!("encoder.layers.{i}"), x, mask, None)?;
    }
    let y = net.linear(x, "expand")?;
    let slot = net.weight("slot.weight")?;
    let mut g = net.g();
    let slot = g.reshape_(slot, vec![(c.k * c.d) as i64]);
    let y = g.add(y, slot);
    let mut y = g.reshape_(y, vec![1, (size * c.k) as i64, c.d as i64]);
    for i in 0..c.slot_layers {
        y = layer(net, c, &format!("slot_encoder.layers.{i}"), y, slots, None)?;
    }
    let y = net.norm(y, "norm")?;
    let y = net.linear(y, "out")?;
    Ok(vec![x, y])
}

/// moras (embeddings with their positions), mora_mask, memory (the states of the characters),
/// mask: the logits of fall, boundary and long for every mora.
fn accent_graph(net: &mut Net<'_>, c: &YomiConfig, size: [usize; 2]) -> Result<Vec<HirNodeId>> {
    let mut y = net.input("moras", &[1, size[0], c.d]);
    let mora_mask = net.input("mora_mask", &[1, size[0]]);
    let memory = net.input("memory", &[1, size[1], c.d]);
    let mask = net.input("mask", &[1, size[1]]);
    for i in 0..c.accent_layers {
        let name = format!("accent.decoder.layers.{i}");
        y = layer(net, c, &name, y, mora_mask, Some((memory, mask)))?;
    }
    let y = net.norm(y, "accent.norm")?;
    let heads = ["accent.fall", "accent.boundary", "accent.long"];
    let heads: Result<Vec<_>> = heads.iter().map(|name| net.linear(y, name)).collect();
    Ok(vec![net.g().concat_(heads?, 2)])
}

/// Index of the largest value, the first of equal ones.
fn largest(values: &[f32]) -> usize {
    let best = values.iter().enumerate();
    best.fold(0, |best, (i, v)| if *v > values[best] { i } else { best })
}

impl Reader {
    /// Every tensor of `weights` is read; a missing or an extra one is an error. `dictionary` is
    /// the text of `words.tsv`.
    pub fn new(
        config: YomiConfig,
        weights: Weights,
        dictionary: &str,
        device: Device,
    ) -> Result<Self> {
        rlx_core::validate_standard_device("chibi-yomi", device)?;
        let layers = config.layers + config.slot_layers + config.accent_layers;
        weights.check_layers(layers).context("chibi-yomi")?;
        let kana = Kana::default();
        let single = |(i, c): (usize, &String)| {
            let mut chars = c.chars();
            let first = chars.next().filter(|_| chars.next().is_none());
            first.map(|c| (c, i))
        };
        let moras = config.moras.iter().enumerate();
        Ok(Self {
            weights: weights.take(&manifest(&config)).context("chibi-yomi")?,
            chars: config.chars.iter().enumerate().filter_map(single).collect(),
            moras: moras.map(|(i, m)| (m.clone(), i)).collect(),
            words: Words::read(&kana, dictionary).context("the English word dictionary")?,
            kana,
            config,
            read: Graphs::new(device),
            accent: Graphs::new(device),
            exact: false,
        })
    }

    pub fn config(&self) -> &YomiConfig {
        &self.config
    }

    pub fn words(&self) -> &Words {
        &self.words
    }

    /// Add an English word of four or more letters or a phrase of words joined by single spaces,
    /// or replace its reading, which is in katakana.
    pub fn add_word(&mut self, word: &str, reading: &str) -> Result<()> {
        self.words.add(&self.kana, word, reading)
    }

    /// Embeddings `table` of `ids`, padded to `size` rows.
    fn rows(&self, table: &str, ids: impl Iterator<Item = usize>, out: &mut [f32]) -> Result<()> {
        let table = self.weights.get(table);
        let mut rows = out.chunks_exact_mut(table.shape[1]);
        ids.zip(&mut rows)
            .try_for_each(|(id, row)| table.add_row(id, row))
    }

    /// Run the networks on a prepared text; `None` when it is too long for them.
    pub fn logits(&mut self, text: &str) -> Result<Option<Logits>> {
        let (c, d) = (&self.config, self.config.d);
        // 1 is <unk>
        let id = |c: char| self.chars.get(&c).copied().unwrap_or(1);
        let ids: Vec<usize> = text.chars().map(id).collect();
        let n = ids.len();
        if n == 0 {
            return Ok(Some(Logits::default()));
        }
        if n > c.max_chars {
            return Ok(None);
        }
        let padded = |n: usize, most: usize| match self.exact {
            true => n,
            false => fitting(n, most),
        };
        let size = padded(n, c.max_chars);
        let (mut chars, mut pos) = (vec![0.0; size * c.emb], vec![0.0; size * d]);
        self.rows("embed.0.weight", ids.into_iter(), &mut chars)?;
        self.rows("pos.weight", 0..n, &mut pos)?;
        let (keep, slots) = (mask(n, size), mask(n * c.k, size * c.k));
        let inputs = [
            ("chars", &chars[..]),
            ("pos", &pos),
            ("mask", &keep),
            ("slots", &slots),
        ];
        let weights = &self.weights;
        let mut out = self
            .read
            .run([size, 0], &inputs, weights, |net| read_graph(net, c, size))?;
        let (Some(mut kana), Some(memory)) = (out.pop(), out.pop()) else {
            bail!("the reading graph returned too few outputs");
        };
        kana.truncate(n * c.k * c.tokens.len());
        // the likeliest kana of each slot, without repeats and blanks
        let (mut text, mut previous) = (String::new(), 0);
        for slot in kana.chunks_exact(c.tokens.len()) {
            let best = largest(slot);
            if best != previous && best != 0 {
                text.push_str(&c.tokens[best]);
            }
            previous = best;
        }
        let moras = self.kana.moras(&text);
        let count = moras.len();
        if count > c.max_moras {
            return Ok(None);
        }
        let mut accent = vec![];
        if count > 0 {
            let sizes = [padded(count, c.max_moras), size];
            let mut x = vec![0.0; sizes[0] * d];
            let ids = moras
                .iter()
                .map(|m| self.moras.get(m).copied().unwrap_or(1));
            self.rows("accent.embed.weight", ids, &mut x)?;
            self.rows("accent.pos.weight", 0..count, &mut x)?;
            let mora_mask = mask(count, sizes[0]);
            let inputs = [
                ("moras", &x[..]),
                ("mora_mask", &mora_mask),
                ("memory", &memory),
                ("mask", &keep),
            ];
            let mut out = self
                .accent
                .run(sizes, &inputs, weights, |net| accent_graph(net, c, sizes))?;
            accent = out.pop().context("the accent graph returned nothing")?;
            accent.truncate(count * 7);
        }
        Ok(Some(Logits {
            kana,
            moras,
            accent,
        }))
    }

    /// Read one sentence.
    pub fn read(&mut self, sentence: &str) -> Result<Reading> {
        let text = self.words.prepare(sentence);
        let Some(logits) = self.logits(&text)? else {
            return Ok(Reading::TooLong);
        };
        let rows = logits.accent.as_chunks::<7>().0;
        let said = logits.moras.into_iter().zip(rows).map(|(kana, row)| Mora {
            kana,
            fall: largest(&row[..2]) == 1,
            boundary: largest(&row[2..5]),
            long: largest(&row[5..]) == 1,
        });
        let mut moras: Vec<Mora> = said.collect();
        // no boundary follows the last mora
        if let Some(last) = moras.last_mut() {
            last.boundary = 0;
        }
        Ok(match layer1(&self.kana, &text, &moras) {
            None => Reading::Nothing,
            Some(layer1) => Reading::Read {
                kana: marked(&moras),
                text,
                layer1,
            },
        })
    }
}
