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

//! Paradee's own spelling to phonemes: word lists, a small network for the words that are not in
//! them, and numbers put together from pieces. It gives the phonemes of eSpeak NG, which the
//! reference learned them from.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{HirGraphExt, HirNodeId, op::MaskKind};
use rlx_runtime::Device;
use serde::Deserialize;

use crate::config::Language;
use crate::graph::{Graphs, Net, floats};
use crate::onnx::Onnx;
use crate::pattern::{digit_value, is_digit, is_space};
use crate::text::{is_word_letter, pieces, runs, trimmed};
use crate::weights::{Manifest, Weights};

/// Letters of a word the network reads.
const LETTERS: usize = 60;
/// Output steps of a letter.
const STEPS: usize = 3;
const HEADS: usize = 4;
/// Sizes the graph is compiled for, in letters with the marks around them.
const SIZES: [usize; 3] = [16, 32, LETTERS + 5];

#[derive(Deserialize)]
struct Vocab {
    #[serde(rename = "in")]
    letters: Vec<String>,
    out: Vec<String>,
}

#[derive(Deserialize)]
struct Lists {
    #[serde(rename = "w")]
    words: HashMap<String, String>,
    /// Words between two letters: "word\tbefore\tafter".
    #[serde(rename = "c")]
    contexts: HashMap<String, String>,
}

/// `g2p.json`.
#[derive(Deserialize)]
struct Data {
    vocab: Vocab,
    numbers: HashMap<String, Table>,
    lexicon: HashMap<String, Lists>,
}

type Table = HashMap<String, String>;

pub struct Speller {
    data: Data,
    ids: HashMap<String, usize>,
    weights: Weights,
    layers: usize,
    width: usize,
    graphs: Graphs,
}

/// A word with the letters next to it, '#' for a pause.
struct Job {
    word: String,
    before: char,
    after: char,
}

fn network(net: &mut Net<'_>, layers: usize, width: usize, size: usize) -> Vec<HirNodeId> {
    let ids = net.input("ids", &[size]);
    let mask = net.input("mask", &[1, size]);
    let [table, places] = ["m.emb.weight", "m.pos.weight"].map(|n| net.weight(n));
    let mut g = net.g();
    let x = g.gather_(table, ids, 0);
    let places = g.narrow_(places, 0, 0, size);
    let x = g.add(x, places);
    let mut x = g.reshape_(x, vec![1, size as i64, width as i64]);
    for i in 0..layers {
        let layer = format!("m.enc.layers.{i}");
        let h = net.norm(x, &format!("{layer}.norm1"), 1e-5);
        let attention = format!("{layer}.self_attn");
        let [w, b] = ["weight", "bias"].map(|n| net.weight(&format!("{attention}.in_proj_{n}")));
        let mut g = net.g();
        let h = g.mm(h, w);
        let h = g.add(h, b);
        let parts = [0, 1, 2].map(|i| g.narrow_(h, 2, i * width, width));
        let op = attention_kind_op(HEADS, width / HEADS, None, MaskKind::Custom, None, None);
        let inputs = vec![parts[0], parts[1], parts[2], mask];
        let h = g.add_node(op, inputs, floats(&[1, size, width]));
        let h = net.linear(h, &format!("{attention}.out_proj"));
        x = net.g().add(x, h);
        let h = net.norm(x, &format!("{layer}.norm2"), 1e-5);
        let h = net.linear(h, &format!("{layer}.linear1"));
        let h = net.g().relu(h);
        let h = net.linear(h, &format!("{layer}.linear2"));
        x = net.g().add(x, h);
    }
    let x = net.norm(x, "m.norm", 1e-5);
    vec![net.linear(x, "m.out")]
}

/// What the network needs, with its layers and their width.
fn manifest(letters: usize, sounds: usize, w: &Weights) -> Result<(Manifest, usize, usize)> {
    let size = |name: &str, axis: usize| {
        let size = w.shape(name).and_then(|shape| shape.get(axis).copied());
        size.with_context(|| format!("no tensor {name}"))
    };
    let width = size("m.emb.weight", 1)?;
    let layers = (0..)
        .take_while(|i| size(&format!("m.enc.layers.{i}.linear1.bias"), 0).is_ok())
        .count();
    ensure!(
        layers > 0 && width % HEADS == 0,
        "{layers} layers of width {width}"
    );
    let places = size("m.pos.weight", 0)?;
    ensure!(
        places >= STEPS * (LETTERS + 5),
        "{places} positions are too few"
    );
    let inner = size("m.enc.layers.0.linear1.bias", 0)?;
    let mut out = Manifest::default();
    out.add("m.emb.weight", &[letters, width]);
    out.add("m.pos.weight", &[places, width]);
    out.norm("m.norm", width);
    for i in 0..layers {
        out.norm(&format!("m.enc.layers.{i}.norm1"), width);
        out.norm(&format!("m.enc.layers.{i}.norm2"), width);
    }
    let mut product = |start: String, from: usize, to: usize| {
        out.add(format!("{start}weight"), &[from, to]);
        out.add(format!("{start}bias"), &[to]);
    };
    for i in 0..layers {
        let layer = format!("m.enc.layers.{i}");
        product(format!("{layer}.self_attn.in_proj_"), width, 3 * width);
        product(format!("{layer}.self_attn.out_proj."), width, width);
        product(format!("{layer}.linear1."), width, inner);
        product(format!("{layer}.linear2."), inner, width);
    }
    product("m.out.".into(), width, sounds);
    Ok((out, layers, width))
}

impl Speller {
    /// From the text of `g2p.json` and the bytes of `g2p.onnx`.
    pub fn new(json: &[u8], onnx: &[u8], device: Device) -> Result<Self> {
        let data: Data = serde_json::from_slice(json).context("g2p.json")?;
        let ids: HashMap<String, usize> = data.vocab.letters.iter().cloned().zip(0..).collect();
        for mark in ["<unk>", "<s1>", "<s2>"] {
            ensure!(ids.contains_key(mark), "g2p.json: no {mark}");
        }
        let weights = Onnx::read(onnx)?.weights(&[], &[])?;
        let (letters, sounds) = (data.vocab.letters.len(), data.vocab.out.len());
        let (manifest, layers, width) = manifest(letters, sounds, &weights)?;
        Ok(Self {
            weights: weights.take(&manifest)?,
            graphs: Graphs::new(device),
            data,
            ids,
            layers,
            width,
        })
    }

    /// Phonemes of a word from the network alone.
    fn guess(&mut self, language: Language, job: &Job) -> Result<String> {
        let id = |key: &str| self.ids.get(key).copied();
        let unknown = self.ids["<unk>"];
        let letter = |c: char| id(c.encode_utf8(&mut [0; 4])).unwrap_or(unknown);
        let mark = format!("<{}>", language.code());
        let mut row = vec![
            id(&mark).with_context(|| format!("g2p.json: no {mark}"))?,
            letter(job.before),
            self.ids["<s1>"],
        ];
        let word = job.word.to_lowercase();
        row.extend(word.chars().take(LETTERS).map(letter));
        row.extend([self.ids["<s2>"], letter(job.after)]);

        let size = SIZES.into_iter().find(|&s| s >= row.len());
        let size = STEPS * size.context("a word that is too long")?;
        let heard = STEPS * row.len();
        let ids: Vec<f32> = (0..size)
            .map(|i| row.get(i / STEPS).map_or(0.0, |&id| id as f32))
            .collect();
        let mask: Vec<f32> = (0..size).map(|i| (i < heard) as u8 as f32).collect();
        let (layers, width) = (self.layers, self.width);
        let inputs = [("ids", &ids[..]), ("mask", &mask)];
        let out = self.graphs.run(size, &inputs, &self.weights, |net| {
            network(net, layers, width, size)
        })?;
        let sounds = &self.data.vocab.out;
        let mut said = String::new();
        let mut last = 0;
        for scores in out[0].chunks_exact(sounds.len()).take(heard) {
            let better = |best: usize, i: usize| if scores[i] > scores[best] { i } else { best };
            let best = (0..scores.len()).fold(0, better);
            // repeats count once, 0 is a blank
            if best != last && best != 0 {
                said.push_str(&sounds[best]);
            }
            last = best;
        }
        Ok(said)
    }

    fn word(&mut self, language: Language, job: &Job) -> Result<String> {
        if let Some(lists) = self.data.lexicon.get(language.code()) {
            let key = format!("{}\t{}\t{}", job.word, job.before, job.after);
            let context = lists.contexts.get(&key).filter(|p| !p.is_empty());
            if let Some(said) = context.or_else(|| lists.words.get(&job.word)) {
                return Ok(said.clone());
            }
        }
        self.guess(language, job)
    }

    /// An English word the dictionaries do not have, without what is around it.
    pub fn english(&mut self, language: Language, word: &str) -> Result<String> {
        let job = Job {
            word: word.into(),
            before: '#',
            after: '#',
        };
        self.word(language, &job)
    }

    fn number(&self, n: u64, language: Language, before: char) -> Result<String> {
        let code = language.code();
        let table = self.data.numbers.get(code);
        let table = table.with_context(|| format!("g2p.json: no numbers for {code}"))?;
        let mut parts = match language {
            Language::Hindi => hindi(n, table)?,
            Language::French => french(n, table, true)?,
            _ => spanish(n, table)?,
        };
        if language == Language::Spanish {
            let mut before = before;
            for part in &mut parts {
                *part = softened(part, before);
                before = part.chars().last().unwrap_or(before);
            }
        }
        Ok(parts.join(" "))
    }

    /// Phonemes of a sentence in Hindi, French or Spanish: a space between words, the
    /// punctuation kept.
    pub fn sentence(&mut self, text: &str, language: Language) -> Result<String> {
        let text = cleaned(text, language);
        let raws: Vec<&str> = pieces(&text).collect();
        let words: Vec<Option<[&str; 3]>> = raws.iter().map(|raw| trimmed(raw)).collect();
        // two words with no punctuation in between
        let pair = |i: usize, j: usize| -> Option<(&str, &str)> {
            let (a, b) = (words.get(i)?.as_ref()?, words.get(j)?.as_ref()?);
            (a[2].is_empty() && b[0].is_empty()).then_some((a[1], b[1]))
        };
        let lower = |c: Option<char>| c.and_then(|c| c.to_lowercase().next()).unwrap_or('#');
        let mut out = vec![];
        for (i, (raw, word)) in raws.iter().zip(&words).enumerate() {
            let Some([lead, core, trail]) = word else {
                out.push(raw.to_string());
                continue;
            };
            let before = i.checked_sub(1).and_then(|h| pair(h, i));
            let before = lower(before.and_then(|(a, _)| a.chars().last()));
            let after = lower(pair(i, i + 1).and_then(|(_, b)| b.chars().next()));
            let mut parts = vec![];
            for (digits, mut run) in runs(core) {
                if !digits {
                    run = run.trim_matches(['-', '.', ',', '/', ':']).into();
                }
                if run.chars().any(is_word_letter) {
                    parts.push((digits, run));
                }
            }
            let mut said = vec![];
            for (digits, part) in &parts {
                let before = if *part == parts[0].1 { before } else { '#' };
                let last = *part == parts[parts.len() - 1].1;
                if !digits {
                    let job = Job {
                        word: part.clone(),
                        before,
                        after: if last { after } else { '#' },
                    };
                    said.push(self.word(language, &job)?);
                    continue;
                }
                let digits: Vec<u64> = part
                    .chars()
                    .filter_map(digit_value)
                    .map(u64::from)
                    .collect();
                if digits.len() < 10 {
                    let n = digits.iter().fold(0, |n, d| 10 * n + d);
                    said.push(self.number(n, language, before)?);
                } else {
                    for digit in digits {
                        said.push(self.number(digit, language, '#')?);
                    }
                }
            }
            out.push(format!("{lead}{}{trail}", said.join(" ")));
        }
        Ok(out.join(" ").replace('-', ""))
    }
}

/// The text with what is not read left out and what is read as words spelled out.
fn cleaned(text: &str, language: Language) -> String {
    let mut chars: Vec<char> = vec![];
    for c in text.chars() {
        chars.push(match c {
            '\u{200b}'..='\u{200d}' | '\u{feff}' => continue,
            '०'..='९' => char::from(b'0' + (c as u32 - '०' as u32) as u8),
            '«' => '“',
            '»' => '”',
            c => c,
        });
    }
    let digit = |i: usize| chars.get(i).is_some_and(|&c| is_digit(c));
    let space = |i: usize| chars.get(i).is_some_and(|&c| is_space(c));
    let percent = match language {
        Language::Hindi => " प्रतिशत",
        Language::French => " pour cent",
        _ => " por ciento",
    };
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // in French, 12 000 is one number
        let gap = language == Language::French
            && matches!(c, ' ' | '\u{a0}' | '\u{202f}')
            && i > 0
            && digit(i - 1)
            && (1..4).all(|k| digit(i + k))
            && !chars
                .get(i + 4)
                .is_some_and(|&c| is_word_letter(c) || c == '_');
        if !gap {
            out.push(c);
        }
        if matches!(c, '।' | '॥') && i + 1 < chars.len() && !space(i + 1) {
            out.push(' ');
        }
        if digit(i) {
            let at = i + 1 + space(i + 1) as usize;
            if chars.get(at) == Some(&'%') {
                out.push_str(percent);
                i = at;
            }
        }
        i += 1;
    }
    out
}

fn piece(table: &Table, key: impl ToString) -> Result<String> {
    let key = key.to_string();
    let found = table.get(&key).cloned();
    found.with_context(|| format!("g2p.json: no number {key}"))
}

fn hindi(mut n: u64, t: &Table) -> Result<Vec<String>> {
    if n < 100 {
        return Ok(vec![piece(t, n)?]);
    }
    let mut out = vec![];
    for (size, name) in [(10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand")] {
        if n >= size {
            out.extend(hindi(n / size, t)?);
            out.push(piece(t, name)?);
            n %= size;
        }
    }
    if n >= 100 {
        out.push(piece(t, n / 100 * 100)?);
        n %= 100;
    }
    if n > 0 {
        out.push(piece(t, n)?);
    }
    Ok(out)
}

fn french(mut n: u64, t: &Table, whole: bool) -> Result<Vec<String>> {
    let mut out = vec![];
    for (size, one, many) in [
        (1_000_000_000, "milliard", "milliards"),
        (1_000_000, "million", "millions"),
    ] {
        if n >= size {
            if n / size == 1 {
                out.extend(["œ\u{303}".to_string(), piece(t, one)?]);
            } else {
                out.extend(french(n / size, t, false)?);
                out.push(piece(t, many)?);
            }
            n %= size;
        }
    }
    if n >= 1000 {
        if n / 1000 > 1 {
            out.extend(french(n / 1000, t, false)?);
        }
        out.push(piece(t, "thousand")?);
        n %= 1000;
    }
    if n >= 100 {
        out.push(piece(t, n / 100 * 100)?);
        n %= 100;
    }
    if n > 0 || out.is_empty() {
        out.push(piece(t, n)?);
    }
    if whole {
        // only the last word of a number is stressed
        let last = out.len() - 1;
        for part in &mut out[..last] {
            *part = part.replace(['ˈ', 'ˌ'], "");
        }
    }
    Ok(out)
}

fn spanish(mut n: u64, t: &Table) -> Result<Vec<String>> {
    let mut out = vec![];
    if n >= 1_000_000 {
        if n / 1_000_000 == 1 {
            out.push(piece(t, "millón")?);
        } else {
            out.extend(spanish(n / 1_000_000, t)?);
            out.push(piece(t, "millones")?);
        }
        n %= 1_000_000;
    }
    if n >= 1000 {
        let count = n / 1000;
        if count > 1 {
            let mut parts = spanish(count, t)?;
            // veintiuno mil is said veintiún mil
            if let Some(last) = parts.last_mut()
                && count % 10 == 1
                && count % 100 != 11
                && last.ends_with('o')
            {
                last.pop();
            }
            out.extend(parts);
        }
        out.push(piece(t, "thousand")?);
        n %= 1000;
    }
    if n >= 100 {
        let hundreds = n / 100 * 100;
        n %= 100;
        out.push(if hundreds == 100 && n > 0 {
            piece(t, "100+")?
        } else {
            piece(t, hundreds)?
        });
    }
    if n > 0 || out.is_empty() {
        out.push(piece(t, n)?);
    }
    Ok(out)
}

/// Spanish b, d and g after a vowel and most consonants are said softly, also across words.
fn softened(said: &str, before: char) -> String {
    let start = said.len() - said.trim_start_matches(['ˈ', 'ˌ']).len();
    let first = said[start..].chars().next();
    let soft = match first {
        Some('b') => 'β',
        Some('d') => 'ð',
        Some('ɡ') => 'ɣ',
        _ => return said.into(),
    };
    if "#nmɲŋ".contains(before) || (first == Some('d') && before == 'l') {
        return said.into();
    }
    let rest = start + first.map_or(0, char::len_utf8);
    format!("{}{soft}{}", &said[..start], &said[rest..])
}
