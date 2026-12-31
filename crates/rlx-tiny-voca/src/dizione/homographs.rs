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

//! Words spelled alike and pronounced differently ("I read it" / "to read"): hand rules first,
//! then a linear classifier over the neighbouring words.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use super::symbols::{Phones, from_text};
use super::tables::{Condition, Rule, Tables};

const CLASSES: [(&str, &str); 13] = [
    ("TO", "to"),
    (
        "DET",
        "the a an this that these those every each no some any another such what which whose",
    ),
    ("POSS", "my your his her its our their"),
    ("SUBJ", "i you he she it we they who"),
    ("OBJ", "me him us them"),
    (
        "MODAL",
        "will would shall should can could may might must 'll 'd won't can't cannot couldn't \
         shouldn't wouldn't let's please",
    ),
    ("DO", "do does did don't doesn't didn't"),
    (
        "BE",
        "am is are was were be been being isn't aren't wasn't weren't i'm you're we're they're \
         he's she's it's that's there's",
    ),
    (
        "HAVE",
        "have has had having haven't hasn't hadn't i've you've we've they've",
    ),
    ("NEG", "not never"),
    (
        "PREP",
        "of in on at by for from with into onto over under about after before between through \
         during without within against among around across behind beside near upon toward towards \
         as than like",
    ),
    (
        "CONJ",
        "and or but nor so yet if because although though while when where unless until since \
         whether",
    ),
    (
        "ADV",
        "very too quite rather more most less least also just only even still always often \
         sometimes usually again now then here there soon already almost",
    ),
];
/// Tokens looked at on either side.
const WINDOW: usize = 6;
const START: &str = "<s>";
const END: &str = "</s>";

fn starts_alphabetic(token: &str) -> bool {
    token.chars().next().is_some_and(char::is_alphabetic)
}

fn starts_upper(token: &str) -> bool {
    token.chars().next().is_some_and(char::is_uppercase)
}

/// Coarse class of a neighbouring token. A word in two lists has the class of the later one,
/// as in the reference.
fn tag(token: &str) -> &'static str {
    if token == START {
        return START;
    }
    if token == END {
        return END;
    }
    if !starts_alphabetic(token) {
        let number = token.chars().next().is_some_and(crate::pattern::is_digit);
        return if number { "NUM" } else { "PUNCT" };
    }
    let lower = token.to_lowercase();
    let mut classes = CLASSES.iter().rev();
    if let Some((name, _)) = classes.find(|(_, words)| words.split(' ').any(|w| w == lower)) {
        return name;
    }
    let size = lower.chars().count();
    for (ending, name) in [("'s", "POS"), ("ly", "LY"), ("ing", "ING"), ("ed", "ED")] {
        if lower.ends_with(ending) && size > ending.len() + 1 {
            return name;
        }
    }
    if lower.ends_with('s') && !lower.ends_with("ss") && size > 3 {
        "S"
    } else if starts_upper(token) {
        "CAP"
    } else {
        "W"
    }
}

/// Names of the features that are on for `tokens[index]`, a word of one sentence.
fn features(tokens: &[String], index: usize) -> Vec<String> {
    let at = |offset: isize| -> &str {
        let place = index.checked_add_signed(offset);
        match place.and_then(|p| tokens.get(p)) {
            Some(token) => token,
            None if offset < 0 => START,
            None => END,
        }
    };
    let (p2, p1, n1, n2) = (at(-2), at(-1), at(1), at(2));
    let (tp2, tp1, tn1, tn2) = (tag(p2), tag(p1), tag(n1), tag(n2));
    let mut out = vec![
        format!("tp1={tp1}"),
        format!("tp2={tp2}"),
        format!("tn1={tn1}"),
        format!("tn2={tn2}"),
        format!("tp2p1={tp2}+{tp1}"),
        format!("tp1n1={tp1}+{tn1}"),
        format!("tn1n2={tn1}+{tn2}"),
    ];
    if index == 0 {
        out.push("first".into());
    } else if starts_upper(&tokens[index]) {
        out.push("cap".into());
    }
    for (name, token) in [("p1", p1), ("p2", p2), ("n1", n1), ("n2", n2)] {
        out.push(format!("{name}={}", token.to_lowercase()));
    }
    let near = window(tokens, index).iter();
    let nearby: BTreeSet<String> = near
        .filter(|t| starts_alphabetic(t))
        .map(|t| t.to_lowercase())
        .collect();
    let target = tokens[index].to_lowercase();
    out.extend(
        nearby
            .iter()
            .filter(|w| **w != target)
            .map(|w| format!("w={w}")),
    );
    out
}

fn window(tokens: &[String], index: usize) -> &[String] {
    &tokens[index.saturating_sub(WINDOW)..tokens.len().min(index + WINDOW + 1)]
}

/// The sentence around `tokens[index]` and the index inside it.
fn sentence_of(tokens: &[String], index: usize) -> (&[String], usize) {
    let ends = |t: &String| matches!(t.as_str(), "." | "?" | "!");
    let start = tokens[..index].iter().rposition(ends).map_or(0, |i| i + 1);
    let end = tokens[index..].iter().position(ends);
    let end = end.map_or(tokens.len(), |i| index + i + 1);
    (&tokens[start..end], index - start)
}

/// The nearest token to the left that is not of a skipped class, in lower case.
fn left(tokens: &[String], index: usize, skip: &[&str]) -> String {
    let near = tokens[index.saturating_sub(5)..index].iter().rev();
    let mut kept = near.filter(|t| !skip.contains(&tag(t)));
    match kept.next().map(|t| t.to_lowercase()) {
        None => START.into(),
        Some(t) if t.ends_with("'ll") => "will".into(),
        Some(t) if t.ends_with("'ve") => "have".into(),
        Some(t) => t,
    }
}

fn holds(
    rule: &(Condition, HashSet<String>),
    tokens: &[String],
    index: usize,
    joined: bool,
) -> bool {
    let (condition, words) = rule;
    match condition {
        Condition::First => index == 0,
        Condition::Joined => {
            joined && index > 0 && words.contains(&tokens[index - 1].to_lowercase())
        }
        Condition::Aux => {
            let skip = ["ADV", "NEG", "LY", "SUBJ", "OBJ", "DET", "POSS"];
            words.contains(&left(tokens, index, &skip))
        }
        Condition::Before => words.contains(&left(tokens, index, &["ADV", "NEG", "LY"])),
        Condition::Next => match tokens.get(index + 1) {
            Some(next) => words.contains(&next.to_lowercase()),
            None => words.contains(END),
        },
        Condition::Near => {
            let mut near = window(tokens, index).iter();
            near.any(|t| words.contains(&t.to_lowercase()))
        }
    }
}

struct Sense {
    id: String,
    verb: bool,
    noun: bool,
    phones: Phones,
}

type Weights = HashMap<String, f64>;

struct Linear {
    bias: f64,
    weights: Weights,
}

impl Linear {
    fn read(json: &Value) -> Result<Self> {
        Self::from_parts(&json["bias"], &json["weights"])
    }

    fn from_parts(bias: &Value, weights: &Value) -> Result<Self> {
        let mut table = Weights::new();
        for (name, weight) in weights.as_object().context("weights")? {
            table.insert(name.clone(), weight.as_f64().context("weights")?);
        }
        Ok(Self {
            bias: bias.as_f64().context("bias")?,
            weights: table,
        })
    }

    fn score<'a>(&self, names: impl Iterator<Item = &'a String>) -> f64 {
        self.bias + names.filter_map(|n| self.weights.get(n)).sum::<f64>()
    }
}

enum Model {
    /// Shares its weights on the neighbours' classes with the other noun-or-verb words.
    NounVerb(Linear),
    /// One set of weights a sense.
    Senses(Vec<Linear>),
}

struct Entry {
    senses: Vec<Sense>,
    model: Model,
}

pub struct Homographs {
    words: HashMap<String, Entry>,
    pooled: Linear,
    plural_bases: HashSet<String>,
}

impl Homographs {
    /// From `homographs.json`; every hand rule must name a sense it has.
    pub fn read(json: &Value, tables: &Tables) -> Result<Self> {
        let mut words = HashMap::new();
        for (word, entry) in json["words"].as_object().context("words")? {
            let text = |v: &Value| v.as_str().map(str::to_string).context("sense");
            let mut senses = vec![];
            for sense in entry["senses"].as_array().context("senses")? {
                senses.push(Sense {
                    id: text(&sense["id"])?,
                    verb: sense["role"] == "v",
                    noun: sense["role"] == "n",
                    phones: from_text(&text(&sense["phones"])?)?,
                });
            }
            let model = &entry["model"];
            let model = if model["kind"] == "noun-verb" {
                Model::NounVerb(Linear::read(model)?)
            } else {
                let bias = model["bias"].as_array().context("bias")?;
                let weights = model["weights"].as_array().context("weights")?;
                ensure!(
                    bias.len() == senses.len() && weights.len() == senses.len(),
                    "{word}: one bias and one set of weights a sense"
                );
                let parts = bias.iter().zip(weights);
                Model::Senses(
                    parts
                        .map(|(b, w)| Linear::from_parts(b, w))
                        .collect::<Result<_>>()?,
                )
            };
            ensure!(!senses.is_empty(), "{word} has no senses");
            words.insert(word.clone(), Entry { senses, model });
        }
        for (word, rules) in &tables.rules {
            for Rule { sense, .. } in rules {
                let senses = words.get(word).map_or(&[][..], |e| &e.senses);
                ensure!(
                    senses.iter().any(|s| s.id == *sense),
                    "homograph rule for {word:?} names the unknown sense {sense:?}"
                );
            }
        }
        let bases = json["plural_bases"].as_array().context("plural_bases")?;
        let plural_bases: HashSet<String> = bases
            .iter()
            .filter_map(|b| b.as_str().map(str::to_string))
            .collect();
        ensure!(
            plural_bases.iter().all(|b| words.contains_key(b)),
            "a plural base is no homograph"
        );
        Ok(Self {
            words,
            pooled: Linear::read(&json["pooled"])?,
            plural_bases,
        })
    }

    fn plural_base<'w>(&self, word: &'w str) -> Option<&'w str> {
        word.strip_suffix('s')
            .filter(|base| self.plural_bases.contains(*base))
    }

    /// Whether `word` is a homograph or the regular -s form of a noun-or-verb one.
    pub fn covers(&self, word: &str) -> bool {
        self.words.contains_key(word) || self.plural_base(word).is_some()
    }

    /// The phones meant by `tokens[index]`, and whether the -s ending is still to be added.
    /// `joined` says a hyphen joins the word to the one before it.
    pub fn pronounce(
        &self,
        word: &str,
        tokens: &[String],
        index: usize,
        joined: bool,
        tables: &Tables,
    ) -> Option<(Phones, bool)> {
        if let Some(entry) = self.words.get(word) {
            let sense = Self::choose(
                &self.pooled,
                entry,
                tables.rules.get(word),
                tokens,
                index,
                joined,
            );
            return Some((sense.phones.clone(), false));
        }
        let base = self.plural_base(word)?;
        let entry = self.words.get(base)?;
        // "separates" can only be the verb
        let noun = entry.senses.iter().find(|s| s.noun);
        let verb = entry.senses.iter().find(|s| s.verb);
        let sense = match verb {
            Some(verb) if noun.is_some_and(|n| n.id == "adj") => verb,
            _ => Self::choose(
                &self.pooled,
                entry,
                tables.rules.get(base),
                tokens,
                index,
                joined,
            ),
        };
        Some((sense.phones.clone(), true))
    }

    fn choose<'e>(
        pooled: &Linear,
        entry: &'e Entry,
        rules: Option<&Vec<Rule>>,
        tokens: &[String],
        index: usize,
        joined: bool,
    ) -> &'e Sense {
        let (sentence, place) = sentence_of(tokens, index);
        for rule in rules.into_iter().flatten() {
            let all = &rule.conditions;
            if all.iter().all(|c| holds(c, sentence, place, joined))
                && let Some(sense) = entry.senses.iter().find(|s| s.id == rule.sense)
            {
                return sense;
            }
        }
        let names = features(sentence, place);
        let scores: Vec<f64> = match &entry.model {
            Model::NounVerb(own) => {
                let shared = |n: &&String| n.starts_with('t') || *n == "first" || *n == "cap";
                let verb = pooled.score(names.iter().filter(shared)) + own.score(names.iter());
                let signed = |s: &Sense| if s.verb { verb } else { -verb };
                entry.senses.iter().map(signed).collect()
            }
            Model::Senses(models) => models.iter().map(|m| m.score(names.iter())).collect(),
        };
        let mut best = 0;
        for (i, score) in scores.iter().enumerate() {
            if *score > scores[best] {
                best = i;
            }
        }
        &entry.senses[best]
    }
}
