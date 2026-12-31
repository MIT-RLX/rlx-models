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

//! The hand-written tables of dizione (`data/*.txt`): one entry a line, columns parted by tabs
//! or by two or more spaces, `#` starts a comment line.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail, ensure};

use super::convert::is_arpabet;
use super::symbols::{Phones, from_text};

/// The tables as shipped with dizione 8cd889e, for checkpoints that do not carry them.
const BUILT_IN: [(&str, &str); 9] = [
    ("abbreviations", include_str!("data/abbreviations.txt")),
    ("chat", include_str!("data/chat.txt")),
    ("endings", include_str!("data/endings.txt")),
    ("exceptions", include_str!("data/exceptions.txt")),
    ("function_words", include_str!("data/function_words.txt")),
    ("homograph_rules", include_str!("data/homograph_rules.txt")),
    ("letters", include_str!("data/letters.txt")),
    ("phrases", include_str!("data/phrases.txt")),
    ("units", include_str!("data/units.txt")),
];

/// Text of the table `name`.
pub fn built_in(name: &str) -> &'static str {
    let found = BUILT_IN.iter().find(|(n, _)| *n == name);
    found.expect("a table of this crate").1
}

/// Columns of every entry.
fn rows(text: &str) -> Vec<Vec<String>> {
    let lines = text.lines().map(str::trim);
    lines
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            // a run of tabs or of two or more spaces parts two columns
            let mut columns = vec![String::new()];
            let mut rest = line;
            while let Some(c) = rest.chars().next() {
                let run = rest.len() - rest.trim_start_matches(c).len();
                if c == '\t' || c == ' ' && run >= 2 {
                    columns.push(String::new());
                    rest = &rest[run..];
                } else {
                    columns.last_mut().expect("a column").push(c);
                    rest = &rest[c.len_utf8()..];
                }
            }
            columns.iter().map(|c| c.trim().to_string()).collect()
        })
        .collect()
}

/// Two columns as a map; the second may be missing.
fn mapping(text: &str) -> HashMap<String, String> {
    let second = |row: &[String]| row.get(1).cloned().unwrap_or_default();
    rows(text)
        .into_iter()
        .map(|row| (row[0].clone(), second(&row)))
        .collect()
}

/// How a function word takes sentence stress (see `function_words.txt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// As written: ordinary words, and the classes p and ss.
    Fixed,
    Unstressed,
    /// Stressed only as the last word of its clause.
    StressedLast,
    /// Stressed when no stressed word follows.
    StressedIfNoneFollows,
    Secondary,
    SecondaryFirst,
    PrimaryLast,
}

impl Class {
    fn read(name: &str) -> Result<Self> {
        Ok(match name {
            "u" => Self::Unstressed,
            "uf" => Self::StressedLast,
            "ur" => Self::StressedIfNoneFollows,
            "s" => Self::Secondary,
            "si" => Self::SecondaryFirst,
            "pf" => Self::PrimaryLast,
            "p" | "ss" => Self::Fixed,
            other => bail!("unknown stress class {other:?}"),
        })
    }
}

/// A word (or a group of words) with its class.
#[derive(Clone, Debug)]
pub struct Form {
    pub class: Class,
    /// One entry, or one per word of a group whose boundaries stay.
    pub phones: Vec<Phones>,
    /// Used instead when the word is promoted.
    pub last: Option<Phones>,
}

/// A pronunciation of a table: CMUdict notation or phones.
#[derive(Clone, Debug)]
pub enum Said {
    Arpabet(Vec<String>),
    Phones(Phones),
}

impl Said {
    fn read(text: &str) -> Result<Self> {
        let symbols: Vec<String> = text.split_whitespace().map(str::to_string).collect();
        Ok(if is_arpabet(&symbols) {
            Self::Arpabet(symbols)
        } else {
            Self::Phones(from_text(text)?)
        })
    }
}

/// When an abbreviation is one (see `abbreviations.txt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    Always,
    Small,
    Title,
    Number,
}

/// A condition of a homograph rule and the words it asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Condition {
    Aux,
    Before,
    Next,
    Near,
    First,
    Joined,
}

pub struct Rule {
    pub sense: String,
    pub conditions: Vec<(Condition, HashSet<String>)>,
}

/// Singular and plural of a unit.
pub type Unit = (String, String);

pub struct Tables {
    pub abbreviations: HashMap<String, (When, String)>,
    pub units: HashMap<String, Unit>,
    /// Units that are written in one letter case only.
    pub exact_units: HashMap<String, Unit>,
    pub chat: HashMap<String, String>,
    /// Chat spellings read that way only as a clause by themselves.
    pub replies: HashSet<String>,
    /// Whether the ending of a file name or an address is said as a word.
    pub endings: HashMap<String, bool>,
    pub functions: HashMap<String, Form>,
    pub phrases: HashMap<Vec<String>, Form>,
    pub exceptions: HashMap<String, Said>,
    /// Names of several words, one pronunciation each.
    pub names: HashMap<Vec<String>, Vec<Said>>,
    pub letters: HashMap<char, Phones>,
    pub rules: HashMap<String, Vec<Rule>>,
}

fn form(row: &[String]) -> Result<Form> {
    ensure!(
        row.len() == 3 || row.len() == 4,
        "expected 3 or 4 columns, got {row:?}"
    );
    Ok(Form {
        class: Class::read(&row[1])?,
        phones: row[2].split('|').map(from_text).collect::<Result<_>>()?,
        last: row.get(3).map(|p| from_text(p)).transpose()?,
    })
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_string).collect()
}

fn rule(text: &str) -> Result<(Condition, HashSet<String>)> {
    let (name, list) = text.trim().split_once(':').unwrap_or((text.trim(), ""));
    let condition = match name {
        "aux" => Condition::Aux,
        "before" => Condition::Before,
        "next" => Condition::Next,
        "near" => Condition::Near,
        "first" => Condition::First,
        "joined" => Condition::Joined,
        _ => bail!("unknown condition {name:?}"),
    };
    let list: HashSet<String> = words(list).into_iter().collect();
    ensure!(
        (condition == Condition::First) == list.is_empty(),
        "bad condition {text:?}"
    );
    Ok((condition, list))
}

impl Tables {
    /// Parse the tables; `text` gives the contents of each by its name.
    pub fn read(text: impl Fn(&str) -> Result<String>) -> Result<Self> {
        let table = |name: &str| -> Result<Vec<Vec<String>>> { Ok(rows(&text(name)?)) };
        let mut abbreviations = HashMap::new();
        for row in table("abbreviations")? {
            ensure!(row.len() >= 3, "abbreviations: {row:?}");
            let when = match row[1].as_str() {
                "always" => When::Always,
                "small" => When::Small,
                "title" => When::Title,
                "number" => When::Number,
                other => bail!("abbreviations: {other:?}"),
            };
            abbreviations.insert(row[0].clone(), (when, row[2].clone()));
        }
        let (mut units, mut exact_units) = (HashMap::new(), HashMap::new());
        for row in table("units")? {
            ensure!(row.len() >= 3, "units: {row:?}");
            let names = (row[1].clone(), row[2].clone());
            if row.get(3).is_some_and(|c| c == "exact") {
                exact_units.insert(row[0].clone(), names);
            } else {
                units.insert(row[0].to_lowercase(), names);
            }
        }
        let (mut chat, mut replies) = (HashMap::new(), HashSet::new());
        for row in table("chat")? {
            chat.insert(
                row[0].clone(),
                row.get(1).cloned().unwrap_or_else(|| "-".into()),
            );
            if let Some(mark) = row.get(2) {
                ensure!(mark == "alone", "chat: {row:?}");
                replies.insert(row[0].clone());
            }
        }
        let endings = mapping(&text("endings")?);
        let mut functions = HashMap::new();
        for row in table("function_words")? {
            let form = form(&row).context("function_words")?;
            functions.insert(row[0].clone(), form);
        }
        let mut phrases = HashMap::new();
        for row in table("phrases")? {
            let (key, form) = (words(&row[0]), form(&row).context("phrases")?);
            ensure!(
                form.phones.len() == 1 || row[1] == "p" && form.phones.len() == key.len(),
                "phrases: {row:?}"
            );
            phrases.insert(key, form);
        }
        let (mut exceptions, mut names) = (HashMap::new(), HashMap::new());
        for row in table("exceptions")? {
            ensure!(row.len() == 2, "exceptions: {row:?}");
            let key = words(&row[0].to_lowercase());
            if key.len() == 1 {
                exceptions.insert(key[0].clone(), Said::read(&row[1])?);
                continue;
            }
            let said: Vec<Said> = row[1].split('|').map(Said::read).collect::<Result<_>>()?;
            ensure!(said.len() == key.len(), "exceptions: {row:?}");
            names.insert(key, said);
        }
        let mut letters = HashMap::new();
        for (letter, said) in mapping(&text("letters")?) {
            let letter = letter.chars().next().context("letters")?;
            letters.insert(letter, from_text(&said)?);
        }
        let mut rules: HashMap<String, Vec<Rule>> = HashMap::new();
        for row in table("homograph_rules")? {
            ensure!(row.len() == 3, "homograph_rules: {row:?}");
            let conditions = row[2].split(';').map(rule).collect::<Result<_>>();
            rules.entry(row[0].clone()).or_default().push(Rule {
                sense: row[1].clone(),
                conditions: conditions.context("homograph_rules")?,
            });
        }
        Ok(Self {
            abbreviations,
            units,
            exact_units,
            chat,
            replies,
            endings: endings.into_iter().map(|(k, v)| (k, v == "word")).collect(),
            functions,
            phrases,
            exceptions,
            names,
            letters,
            rules,
        })
    }
}
