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

//! The model for words no dictionary has: letters to CMUdict phonemes. Letter embeddings (each
//! letter in two places), two bidirectional GRU layers and a CTC output read greedily.

use anyhow::{Context, Result, ensure};
use rlx_ir::op::Op;
use rlx_ir::{HirGraphExt, HirNodeId};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::graph::{Graphs, Net};
use crate::weights::{Manifest, Weights};

/// Letters of the smallest graph; longer words use the next power of two.
const SHORTEST: usize = 24;
/// Letters of the longest word spelled out: 512 sounds are the most spoken at once.
const LONGEST: usize = 1024;

pub struct G2p {
    letters: Vec<char>,
    symbols: Vec<String>,
    shape: Shape,
    weights: Weights,
    graphs: Graphs,
}

#[derive(Clone, Copy)]
struct Shape {
    letters: usize,
    symbols: usize,
    width: usize,
    hidden: usize,
    layers: usize,
    /// Places a letter takes in the sequence.
    slots: usize,
}

impl Shape {
    fn manifest(&self) -> Manifest {
        let gates = 3 * self.hidden;
        let mut out = Manifest::default();
        out.add("embed__weight", &[self.letters + 1, self.width]);
        out.add("slot", &[self.slots, self.width]);
        for layer in 0..self.layers {
            let input = if layer == 0 {
                self.width
            } else {
                2 * self.hidden
            };
            for side in ["", "_reverse"] {
                out.add(format!("gru__weight_ih_l{layer}{side}"), &[gates, input]);
                out.add(
                    format!("gru__weight_hh_l{layer}{side}"),
                    &[gates, self.hidden],
                );
                out.add(format!("gru__bias_ih_l{layer}{side}"), &[gates]);
                out.add(format!("gru__bias_hh_l{layer}{side}"), &[gates]);
            }
        }
        out.matrix("out__weight", &[self.symbols + 1, 2 * self.hidden]);
        out.add("out__bias", &[self.symbols + 1]);
        out
    }
}

impl G2p {
    /// From `g2p.json` and the tensors beside it.
    pub fn new(settings: &Value, tensors: Weights, device: rlx_runtime::Device) -> Result<Self> {
        let size = |name: &str| {
            let n = settings[name].as_u64();
            n.map(|n| n as usize)
                .with_context(|| format!("g2p.json: no {name}"))
        };
        ensure!(
            size("convs")? == 0,
            "g2p.json: convolutions are not supported"
        );
        let letters: Vec<char> = settings["letters"]
            .as_str()
            .context("g2p.json: no letters")?
            .chars()
            .collect();
        let symbols = settings["symbols"]
            .as_array()
            .context("g2p.json: no symbols")?;
        let symbols: Vec<String> = symbols
            .iter()
            .filter_map(|s| s.as_str().map(str::to_string))
            .collect();
        ensure!(
            super::convert::is_arpabet(&symbols),
            "g2p.json: a symbol is not CMUdict notation"
        );
        let shape = Shape {
            letters: letters.len(),
            symbols: symbols.len(),
            width: size("width")?,
            hidden: size("hidden")?,
            layers: size("layers")?,
            slots: size("slots")?,
        };
        ensure!(
            shape.slots > 0 && shape.layers > 0,
            "g2p.json: slots and layers must be positive"
        );
        Ok(Self {
            weights: tensors
                .take(&shape.manifest())
                .context("the unknown-word model")?,
            letters,
            symbols,
            shape,
            graphs: Graphs::new(device),
        })
    }

    /// `word` reduced to the letters the model knows, accents removed.
    pub fn spellable(&self, word: &str) -> String {
        let plain = word.to_lowercase().nfkd().collect::<String>();
        let known: String = plain.chars().filter(|c| self.letters.contains(c)).collect();
        known.trim_matches('\'').into()
    }

    /// Scores of every place of `word`, `symbols + 1` each.
    pub fn logits(&mut self, word: &str) -> Result<Vec<f32>> {
        let s = self.shape;
        let ids: Vec<usize> = word
            .chars()
            .map(|c| self.letters.iter().position(|l| *l == c).map(|i| i + 1))
            .collect::<Option<_>>()
            .context("a letter the model does not know")?;
        // Its sounds would be too many to speak at once, and time and memory go to waste on it.
        ensure!(
            ids.len() <= LONGEST,
            "one word is too long to speak: {} letters",
            ids.len()
        );
        let steps = ids.len() * s.slots;
        let length = s.slots * ids.len().next_power_of_two().max(SHORTEST);
        let mut letters = vec![0.0; length];
        let mut slots = vec![0.0; length];
        for i in 0..steps {
            letters[i] = ids[i / s.slots] as f32;
            slots[i] = (i % s.slots) as f32;
        }
        // the word backwards, the padding still last
        let order: Vec<f32> = (0..length)
            .map(|i| if i < steps { steps - 1 - i } else { i } as f32)
            .collect();
        let inputs = [
            ("letters", &letters[..]),
            ("slots", &slots[..]),
            ("order", &order[..]),
        ];
        let mut out = self.graphs.run(length, &inputs, &self.weights, |net| {
            Self::graph(net, s, length)
        })?;
        let mut logits = out.swap_remove(0);
        logits.truncate(steps * (s.symbols + 1));
        Ok(logits)
    }

    fn graph(net: &mut Net<'_>, s: Shape, length: usize) -> Vec<HirNodeId> {
        let [letters, slots, order] =
            ["letters", "slots", "order"].map(|n| net.input(n, &[length]));
        let (embed, slot) = (net.weight("embed__weight"), net.weight("slot"));
        let mut g = net.g();
        let x = g.gather_(embed, letters, 0);
        let place = g.gather_(slot, slots, 0);
        let mut x = g.add(x, place);
        for layer in 0..s.layers {
            let ahead = Self::gru(net, x, s, length, &format!("l{layer}"));
            let back = net.g().gather_(x, order, 0);
            let back = Self::gru(net, back, s, length, &format!("l{layer}_reverse"));
            let mut g = net.g();
            let back = g.gather_(back, order, 0);
            x = g.concat_(vec![ahead, back], 1);
        }
        let (w, b) = (net.weight("out__weight"), net.weight("out__bias"));
        let mut g = net.g();
        let x = g.mm(x, w);
        vec![g.add(x, b)]
    }

    /// One direction of one layer: `[length, input]` to `[length, hidden]`.
    fn gru(net: &mut Net<'_>, x: HirNodeId, s: Shape, length: usize, name: &str) -> HirNodeId {
        let parts = ["weight_ih", "weight_hh", "bias_ih", "bias_hh"];
        let weights = parts.map(|p| net.weight(&format!("gru__{p}_{name}")));
        let mut g = net.g();
        let width = g.shape(x).dim(1).unwrap_static() as i64;
        let x = g.reshape_(x, vec![1, length as i64, width]);
        let op = Op::Gru {
            hidden_size: s.hidden,
            num_layers: 1,
            bidirectional: false,
            carry: false,
        };
        let mut inputs = vec![x];
        inputs.extend(weights);
        let shape = crate::graph::floats(&[1, length, s.hidden]);
        let y = g.add_node(op, inputs, shape);
        g.reshape_(y, vec![length as i64, s.hidden as i64])
    }

    /// CMUdict symbols with stress digits for a spellable word.
    pub fn predict(&mut self, word: &str) -> Result<Vec<String>> {
        if word.is_empty() {
            return Ok(vec![]);
        }
        let logits = self.logits(word)?;
        let (mut out, mut previous) = (vec![], 0);
        for row in logits.chunks_exact(self.shape.symbols + 1) {
            let mut label = 0;
            for (i, score) in row.iter().enumerate() {
                if *score > row[label] {
                    label = i;
                }
            }
            if label != previous && label != 0 {
                out.push(self.symbols[label - 1].clone());
            }
            previous = label;
        }
        Ok(out)
    }
}
