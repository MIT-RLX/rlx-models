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

//! Kirinki-Edit-14M: an ELECTRA-small network that says for every word of a transcript whether
//! it stays, with what capital and what mark after it. Fillers and corrected phrases go.
//!
//! Port of the authors' `kirinki_edit_inference.py` (Apache-2.0, Feanor Labs).

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
use rlx_ir::hir::{HirGraphExt, HirNodeId as Id};
use unicode_general_category::{GeneralCategory as Cat, get_general_category};
use unicode_normalization::UnicodeNormalization;

use crate::graph::{Build, Held, Lin, Net, Table, Target, norm, release};
use crate::re::{Regex, is_space};
use crate::weights::Tensors;

/// Word pieces of a text at most, with the marks at both ends.
const SEQ: usize = 192;
/// Lengths the network is compiled for.
const LENGTHS: [usize; 3] = [48, 96, SEQ];
/// Words of a chunk; texts up to [`WHOLE`] are not cut.
pub(crate) const CHUNK: usize = 110;
const WHOLE: usize = 115;
/// Words a chunk may be longer so that a correction stays with what it corrects.
const MORE: usize = 25;
/// Attention heads, which no tensor shows.
const HEADS: usize = 4;
const EPS: f32 = 1e-12;
const UNK: usize = 100;
const CLS: usize = 101;
const SEP: usize = 102;
const LABELS: usize = 16;
const KEEP: usize = 1;

struct Layer {
    heads: usize,
    /// Query, key, value and output.
    att: [Lin; 4],
    ff: [Lin; 2],
    norms: [[Table; 2]; 2],
}

struct Electra {
    norm: [Table; 2],
    project: Lin,
    layers: Vec<Layer>,
    out: Lin,
}

pub(crate) struct Tagger {
    vocab: HashMap<String, usize>,
    /// The longest entry of the vocabulary, in characters.
    longest: usize,
    /// One row per word piece, and per place with the segment added.
    words: Vec<f32>,
    places: Vec<f32>,
    width: usize,
    net: Electra,
    nets: BTreeMap<usize, Net>,
    to: Target,
    pub threshold: f64,
}

/// The settings that come with the Core ML files.
fn config(files: &AssetSource) -> Result<f64> {
    let names = files.names()?;
    let Some(name) = names
        .iter()
        .find(|n| n.ends_with("kirinki_edit_config.json"))
    else {
        return Ok(0.65);
    };
    let c: serde_json::Value = files.read_json(name)?;
    for (k, want) in [("seq_len", SEQ), ("num_labels", LABELS)] {
        let got = c.get(k).and_then(|v| v.as_u64());
        ensure!(
            got == Some(want as u64),
            "{name}: {k} is {got:?}, not {want}"
        );
    }
    let t = c.get("default_delete_threshold").and_then(|v| v.as_f64());
    t.filter(|t| (0.0..=1.0).contains(t))
        .with_context(|| format!("{name}: no default_delete_threshold"))
}

fn vocabulary(files: &AssetSource) -> Result<HashMap<String, usize>> {
    let names = files.names()?;
    let last = |n: &&String, end: &str| n.rsplit('/').next() == Some(end);
    let name = names
        .iter()
        .filter(|n| last(n, "kirinki_edit_vocab.txt"))
        .min()
        .or_else(|| names.iter().find(|n| last(n, "vocab.txt")))
        .context("no file kirinki_edit_vocab.txt")?;
    let text = files.read_to_string(name)?;
    let map: HashMap<String, usize> = text
        .lines()
        .enumerate()
        .map(|(i, l)| (l.trim_end_matches('\r').to_string(), i))
        .collect();
    for (w, i) in [("[UNK]", UNK), ("[CLS]", CLS), ("[SEP]", SEP)] {
        ensure!(map.get(w) == Some(&i), "{name}: {w} is not entry {i}");
    }
    Ok(map)
}

impl Layer {
    fn load(t: &mut Tensors, i: usize, d: usize, heads: usize) -> Result<Layer> {
        let p = format!("electra_encoder_layer_{i}");
        let [ff, _] = t.matrix(&format!("{p}_intermediate_dense_weight"))?;
        let mut lin = |s: &str, n, k| Lin::load(t, &format!("{p}_{s}"), n, k);
        Ok(Layer {
            heads,
            att: [
                lin("attention_self_query", d, d)?,
                lin("attention_self_key", d, d)?,
                lin("attention_self_value", d, d)?,
                lin("attention_output_dense", d, d)?,
            ],
            ff: [
                lin("intermediate_dense", ff, d)?,
                lin("output_dense", d, ff)?,
            ],
            norms: [
                norm(t, &format!("{p}_attention_output_LayerNorm"), d)?,
                norm(t, &format!("{p}_output_LayerNorm"), d)?,
            ],
        })
    }

    fn build(&self, b: &mut Build, x: Id, keys: Id) -> Id {
        let [q, k, v] = [0, 1, 2].map(|i| {
            let y = b.lin(x, &self.att[i]);
            b.heads(y, self.heads)
        });
        let k = b.swap(k, &[0, 2, 1]);
        let s = b.g().mm(q, k);
        let s = b.times(s, ((self.att[0].n / self.heads) as f32).sqrt().recip());
        let s = b.g().add(s, keys);
        let y = b.attend(s, v);
        let y = b.lin(y, &self.att[3]);
        let y = b.g().add(x, y);
        let x = b.norm(y, &self.norms[0], EPS);
        let y = b.lin(x, &self.ff[0]);
        let y = b.g().gelu(y);
        let y = b.lin(y, &self.ff[1]);
        let y = b.g().add(x, y);
        b.norm(y, &self.norms[1], EPS)
    }
}

impl Electra {
    fn load(t: &mut Tensors, width: usize, heads: usize) -> Result<Electra> {
        let [d, _] = t.matrix("electra_embeddings_project_weight")?;
        ensure!(d % heads == 0, "a width of {d} for {heads} heads");
        let norm = norm(t, "electra_embeddings_LayerNorm", width)?;
        let project = Lin::load(t, "electra_embeddings_project", d, width)?;
        let mut layers = vec![];
        while t.has(&format!(
            "electra_encoder_layer_{}_output_dense_weight",
            layers.len()
        )) {
            layers.push(Layer::load(t, layers.len(), d, heads)?);
        }
        ensure!(!layers.is_empty(), "a tagger without layers");
        Ok(Electra {
            norm,
            project,
            layers,
            out: Lin::load(t, "classifier", LABELS, d)?,
        })
    }

    fn build(&self, t: usize, to: &Target) -> Result<Net> {
        let mut b = Build::new("kirinki_edit");
        let x = b.input("x", &[t, self.project.k]);
        let keys = b.input("keys", &[1, 1, t]);
        let x = b.norm(x, &self.norm, EPS);
        let mut x = b.lin(x, &self.project);
        for l in &self.layers {
            x = l.build(&mut b, x, keys);
        }
        let y = b.lin(x, &self.out);
        b.finish(vec![y], to)
    }

    fn release(&mut self, held: &Held) {
        release(held, [&mut self.project, &mut self.out], &mut self.norm);
        for l in &mut self.layers {
            let lins = l.att.iter_mut().chain(&mut l.ff);
            release(held, lins, l.norms.iter_mut().flatten());
        }
    }
}

/// The marks and words of a word as BERT's lower-case tokenizer cuts them.
fn basic(word: &str) -> Vec<Vec<char>> {
    let mut out = vec![];
    let mut buf = vec![];
    let mut close = |buf: &mut Vec<char>, mark: Option<char>| {
        if !buf.is_empty() {
            out.push(std::mem::take(buf));
        }
        out.extend(mark.map(|c| vec![c]));
    };
    for c in word.to_lowercase().nfd() {
        let cat = get_general_category(c);
        match cat {
            Cat::NonspacingMark => {}
            Cat::Control | Cat::Format | Cat::Surrogate | Cat::PrivateUse | Cat::Unassigned => {
                close(&mut buf, None);
            }
            _ if c == '\u{fffd}' || is_space(c) => close(&mut buf, None),
            Cat::ConnectorPunctuation
            | Cat::DashPunctuation
            | Cat::OpenPunctuation
            | Cat::ClosePunctuation
            | Cat::InitialPunctuation
            | Cat::FinalPunctuation
            | Cat::OtherPunctuation => close(&mut buf, Some(c)),
            _ if c.is_ascii_punctuation() => close(&mut buf, Some(c)),
            _ => buf.push(c),
        }
    }
    close(&mut buf, None);
    out
}

impl Tagger {
    pub fn load(mut t: Tensors, files: &AssetSource, to: Target) -> Result<Tagger> {
        let vocab = vocabulary(files)?;
        let threshold = config(files)?;
        let m = Tagger::new(&mut t, vocab, threshold, HEADS, to)?;
        t.done()?;
        Ok(m)
    }

    pub fn new(
        t: &mut Tensors,
        vocab: HashMap<String, usize>,
        threshold: f64,
        heads: usize,
        to: Target,
    ) -> Result<Tagger> {
        let name = |s: &str| format!("electra_embeddings_{s}_embeddings_weight");
        let [rows, width] = t.matrix(&name("word"))?;
        ensure!(
            vocab.values().all(|&i| i < rows),
            "more than {rows} words in the vocabulary"
        );
        let words = t.take(&name("word"), &[rows, width])?;
        let [n, _] = t.matrix(&name("position"))?;
        ensure!(n >= SEQ, "{n} places, not {SEQ}");
        let mut places = t.take(&name("position"), &[n, width])?;
        places.truncate(SEQ * width);
        let [n, _] = t.matrix(&name("token_type"))?;
        let kind = t.take(&name("token_type"), &[n, width])?;
        for row in places.chunks_exact_mut(width) {
            row.iter_mut().zip(&kind).for_each(|(a, b)| *a += b);
        }
        let net = Electra::load(t, width, heads)?;
        Ok(Tagger {
            longest: vocab.keys().map(|w| w.chars().count()).max().unwrap_or(0),
            vocab,
            words,
            places,
            width,
            net,
            nets: BTreeMap::new(),
            to,
            threshold,
        })
    }

    /// The longest entries that make up a token, or the unknown word.
    fn pieces(&self, token: &[char], out: &mut Vec<usize>) {
        let from = out.len();
        let mut start = 0;
        while token.len() <= 100 && start < token.len() {
            let mut s = String::from(if start > 0 { "##" } else { "" });
            let head = s.len();
            s.extend(token[start..].iter().take(self.longest));
            let hit = loop {
                if let Some(&id) = self.vocab.get(&s) {
                    break Some(id);
                }
                s.pop();
                if s.len() <= head {
                    break None;
                }
            };
            let Some(id) = hit else {
                break;
            };
            out.push(id);
            start += s[head..].chars().count();
        }
        if start < token.len() {
            out.truncate(from);
            out.push(UNK);
        }
    }

    /// Word pieces with the marks at both ends, and where each word begins. What does not fit is
    /// left out.
    pub fn encode(&self, words: &[&str]) -> (Vec<usize>, Vec<Option<usize>>) {
        let mut ids = vec![CLS];
        let mut first = Vec::with_capacity(words.len());
        for w in words {
            let at = ids.len();
            // a word cannot use more than the places left, whatever its length
            for token in basic(w) {
                if ids.len() >= SEQ {
                    break;
                }
                self.pieces(&token, &mut ids);
            }
            first.push((ids.len() > at && at < SEQ - 1).then_some(at));
        }
        ids.truncate(SEQ - 1);
        ids.push(SEP);
        (ids, first)
    }

    /// Scores of the labels, one row per word piece.
    pub fn scores(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        let t = LENGTHS.into_iter().find(|&l| l >= ids.len());
        let t = t.context("more word pieces than the tagger takes")?;
        if !self.nets.contains_key(&t) {
            let net = self.net.build(t, &self.to)?;
            self.net.release(&net.shared);
            self.nets.insert(t, net);
        }
        let w = self.width;
        let mut x = vec![0.0; t * w];
        for (i, row) in x.chunks_exact_mut(w).enumerate() {
            let id = ids.get(i).copied().unwrap_or(0);
            let (a, b) = (&self.words[id * w..][..w], &self.places[i * w..][..w]);
            for (o, (a, b)) in row.iter_mut().zip(a.iter().zip(b)) {
                *o = a + b;
            }
        }
        let keys: Vec<f32> = (0..t)
            .map(|i| if i < ids.len() { 0.0 } else { -1e9 })
            .collect();
        let net = self.nets.get_mut(&t).expect("just made");
        let mut y = net.run(&[("x", &x), ("keys", &keys)])?.swap_remove(0);
        y.truncate(ids.len() * LABELS);
        ensure!(
            y.iter().all(|v| v.is_finite()),
            "the tagger's output is not finite"
        );
        Ok(y)
    }

    fn labels(&mut self, words: &[&str]) -> Result<Vec<usize>> {
        let (ids, first) = self.encode(words);
        let y = self.scores(&ids)?;
        let tau = self.threshold;
        Ok(first
            .iter()
            .map(|at| at.map_or(KEEP, |at| label(&y[at * LABELS..][..LABELS], tau)))
            .collect())
    }

    /// The text without fillers and corrected phrases.
    pub fn edit(&mut self, text: &str) -> Result<String> {
        let words: Vec<&str> = split(text);
        if words.len() <= 1 {
            return Ok(words.concat());
        }
        let chunks = if words.len() > WHOLE {
            chunks(&words, CHUNK)
        } else {
            vec![words.clone()]
        };
        let mut out: Vec<String> = vec![];
        for c in chunks {
            let labels = self.labels(&c)?;
            out.extend(c.iter().zip(labels).filter_map(|(w, l)| apply(w, l)));
        }
        let (out, raw) = (out.join(" "), words.join(" "));
        let count = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).count();
        let (left, had) = (count(&out), count(&raw));
        // the tagger is not trusted to delete most of a long text
        if out.is_empty() || had >= 60 && 2 * left < had {
            return Ok(text.trim_matches(is_space).to_string());
        }
        Ok(out)
    }
}

pub(crate) fn split(text: &str) -> Vec<&str> {
    text.split(is_space).filter(|w| !w.is_empty()).collect()
}

/// The best label; deletion only if its probability reaches `tau`.
fn label(row: &[f32], tau: f64) -> usize {
    let k = crate::asr::best(row);
    let top = f64::from(row[k]);
    let sum: f64 = row.iter().map(|&v| (f64::from(v) - top).exp()).sum();
    if k == 0 && 1.0 / sum < tau {
        return 1 + crate::asr::best(&row[1..]);
    }
    k
}

/// A word as its label wants it, `None` if it goes.
fn apply(word: &str, label: usize) -> Option<String> {
    if label == 0 || label >= LABELS {
        return None;
    }
    let (case, mark) = ((label - 1) / 5, (label - 1) % 5);
    let at = word.len() - usize::from(word.ends_with([',', '.', '?', '!']));
    let (core, was) = word.split_at(at);
    let first = core.chars().next()?;
    let rest = &core[first.len_utf8()..];
    let upper = |s: &str| s.chars().any(char::is_uppercase) && !s.chars().any(char::is_lowercase);
    let mut out = match case {
        1 => first.to_uppercase().collect::<String>() + rest,
        2 if core != "I" && !core.starts_with("I'") && (rest.is_empty() || !upper(core)) => {
            first.to_lowercase().collect::<String>() + rest
        }
        _ => core.to_string(),
    };
    out.push_str([was, "", ",", ".", "?"][mark]);
    Some(out)
}

/// Whether words begin as a correction of what was said before them does.
pub(crate) fn repairs(words: &[&str]) -> bool {
    static START: OnceLock<Regex> = OnceLock::new();
    let re = START.get_or_init(|| {
        let p = "^(?:sorry|actually|wait|no|i\\s+mean|well|make\\s+that|scratch\\s+that|\
                 never\\s+mind|rather|oops)\\b";
        Regex::new(p, true, &[])
    });
    let head = words[..words.len().min(2)].join(" ");
    let head: Vec<char> = head
        .trim_end_matches([',', '.', '?', '!'])
        .chars()
        .collect();
    re.at(&head, 0).is_some()
}

/// Whether these words may correct what was said before them: "um, actually, eight". Fillers alone
/// leave it open.
pub(crate) fn may_repair(words: &[&str]) -> bool {
    let filler = |w: &&str| {
        let w = w.trim_end_matches([',', '.', '?', '!']).to_lowercase();
        matches!(
            &w[..],
            "um" | "umm" | "uh" | "uhm" | "er" | "erm" | "ah" | "oh" | "hm" | "hmm" | "mm"
        )
    };
    let n = words.iter().take_while(|w| filler(w)).count();
    n == words.len() || repairs(&words[n..])
}

/// Whether a word ends a sentence.
pub(crate) fn ends(w: &str) -> bool {
    w.ends_with(['.', '?', '!'])
}

/// Whole sentences to chunks of about `max` words, a correction with what it corrects.
fn chunks<'a>(words: &[&'a str], max: usize) -> Vec<Vec<&'a str>> {
    let mut merged: Vec<Vec<&str>> = vec![];
    for s in words.split_inclusive(|w| ends(w)) {
        match merged.last_mut() {
            Some(m) if repairs(s) && m.len() + s.len() <= max + MORE => m.extend(s),
            _ => merged.push(s.to_vec()),
        }
    }
    let mut out: Vec<Vec<&str>> = vec![];
    for s in merged {
        match out.last_mut() {
            Some(b) if b.len() + s.len() <= max => b.extend(s),
            _ => out.push(s),
        }
    }
    out.into_iter()
        .flat_map(|c| {
            let size = if c.len() <= max + MORE { c.len() } else { max };
            c.chunks(size).map(<[_]>::to_vec).collect::<Vec<_>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_change_words() {
        // as is, capital, lower; then the mark that was there, none, comma, full stop, question
        for (w, l, want) in [
            ("um,", 0, None),
            ("so,", 1, Some("so,")),
            ("so,", 2, Some("so")),
            ("so", 6, Some("So")),
            ("So.", 14, Some("so.")),
            ("so", 15, Some("so?")),
            ("I", 11, Some("I")),
            ("I'm", 11, Some("I'm")),
            ("NASA", 11, Some("NASA")),
            ("A", 11, Some("a")),
            ("ß", 6, Some("SS")),
            (".", 1, None),
        ] {
            assert_eq!(apply(w, l).as_deref(), want, "{w} {l}");
        }
    }

    #[test]
    fn deletion_needs_the_threshold() {
        let mut row = [0.0; LABELS];
        row[0] = 3.0; // e^3 / (e^3 + 15) = 0.57
        row[7] = 0.1;
        assert_eq!(label(&row, 0.5), 0);
        assert_eq!(label(&row, 0.65), 7);
    }

    #[test]
    fn long_texts_are_cut_at_sentences() {
        let mut t = vec!["a"; 60];
        t[59] = "a.";
        let mut u = t.clone();
        u[0] = "Actually,";
        let all = [t.clone(), t.clone(), u.clone(), t.clone()].concat();
        let len = |c: &[Vec<&str>]| c.iter().map(Vec::len).collect::<Vec<_>>();
        // the third sentence corrects the second and stays with it
        assert_eq!(len(&chunks(&all, 110)), [60, 120, 60]);
        assert_eq!(len(&chunks(&vec!["a"; 300], 110)), [110, 110, 80]);
        assert!(may_repair(&["Um,", "oh,", "actually,", "eight."]) && may_repair(&["Uh."]));
        assert!(!may_repair(&["Um,", "then", "no"]) && !repairs(&["Um,", "actually,"]));
        assert!(repairs(&["I", "mean,", "that"]) && !repairs(&["nobody"]) && !repairs(&[]));
    }

    #[test]
    fn words_become_tokens() {
        let s = |w: &str| {
            basic(w)
                .iter()
                .map(|t| t.iter().collect())
                .collect::<Vec<String>>()
        };
        assert_eq!(s("Don't."), ["don", "'", "t", "."]);
        assert_eq!(s("Él\u{0}x\u{200b}y"), ["el", "x", "y"]);
        assert_eq!(s("a$b—c"), ["a", "$", "b", "—", "c"]);
        assert!(s("\u{301}\u{fffd}").is_empty());
    }
}
