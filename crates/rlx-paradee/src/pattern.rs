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

//! A small backtracking matcher for the regular expressions of the reference text code and of the
//! tokenizer file.
//!
//! The rules rely on Python's `re`: look-around and its choice between alternatives. Texts are
//! `[char]`.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};

use crate::text::is_letter;

/// One character: what a pattern position may match.
#[derive(Clone, Debug, Default)]
struct Set {
    ranges: Vec<(char, char)>,
    digit: bool,
    word: bool,
    space: bool,
    not_space: bool,
    /// Letters: any, uppercase, lowercase.
    letter: bool,
    upper: bool,
    lower: bool,
    negated: bool,
    /// The answer for each ASCII character.
    ascii: u128,
}

impl Set {
    fn listed(&self, c: char) -> bool {
        self.ranges.iter().any(|&(a, b)| a <= c && c <= b)
            || self.digit && is_digit(c)
            || self.word && is_word_char(c)
            || self.space && is_space(c)
            || self.not_space && !is_space(c)
            || self.letter && is_letter(c)
            || self.upper && is_letter(c) && c.is_uppercase()
            || self.lower && is_letter(c) && c.is_lowercase()
    }

    fn slow(&self, c: char) -> bool {
        self.listed(c) != self.negated
    }

    fn finish(mut self) -> Self {
        self.ascii = (0..128u8)
            .filter(|&b| self.slow(b as char))
            .fold(0, |bits, b| bits | 1 << b);
        self
    }

    fn has(&self, c: char) -> bool {
        if c.is_ascii() {
            self.ascii >> (c as u32) & 1 == 1
        } else {
            self.slow(c)
        }
    }
}

/// First code points of Unicode's runs of ten decimal digits.
const ZEROS: [u32; 69] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x16a60, 0x16ac0, 0x16b50,
    0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e950, 0x1fbf0, 0x11f50,
    0x1e4f0, 0x16d70,
];

/// Value of a decimal digit of any script.
pub fn digit_value(c: char) -> Option<u32> {
    if c.is_ascii() {
        return c.to_digit(10);
    }
    let c = c as u32;
    ZEROS
        .iter()
        .find(|&&zero| (zero..zero + 10).contains(&c))
        .map(|zero| c - zero)
}

pub fn is_digit(c: char) -> bool {
    digit_value(c).is_some()
}

pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[derive(Debug)]
enum Node {
    One(Set),
    Start,
    End,
    WordEdge,
    Cat(Vec<Node>),
    Alt(Vec<Node>),
    /// Fewest, most, and whether as few as possible come first.
    Repeat(Box<Node>, usize, Option<usize>, bool),
    Group(usize, Box<Node>),
    Look {
        ahead: bool,
        negated: bool,
        body: Box<Node>,
    },
}

impl Node {
    /// Characters a look-behind body takes; Python wants a fixed number too.
    fn width(&self) -> Result<usize> {
        Ok(match self {
            Node::One(_) => 1,
            Node::Cat(items) => items.iter().map(Node::width).sum::<Result<_>>()?,
            Node::Alt(items) => {
                let widths: Vec<usize> = items.iter().map(Node::width).collect::<Result<_>>()?;
                ensure!(widths.iter().all(|w| *w == widths[0]), "uneven look-behind");
                widths[0]
            }
            Node::Repeat(body, min, max, _) => {
                ensure!(Some(*min) == *max, "uneven look-behind");
                body.width()? * min
            }
            Node::Group(_, body) => body.width()?,
            Node::Start | Node::End | Node::WordEdge | Node::Look { .. } => 0,
        })
    }
}

struct Parser<'p> {
    pattern: &'p [char],
    at: usize,
    groups: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.pattern.get(self.at).copied()
    }

    fn next(&mut self) -> Result<char> {
        let c = self.peek().context("the pattern ends early")?;
        self.at += 1;
        Ok(c)
    }

    fn eat(&mut self, text: &str) -> bool {
        let n = text.chars().count();
        let rest = self.pattern[self.at..].iter().copied();
        let found = rest.take(n).eq(text.chars());
        if found {
            self.at += n;
        }
        found
    }

    fn until(&mut self, end: char) -> Result<String> {
        let mut out = String::new();
        loop {
            match self.next()? {
                c if c == end => return Ok(out),
                c => out.push(c),
            }
        }
    }

    fn alternatives(&mut self) -> Result<Node> {
        let mut items = vec![self.sequence()?];
        while self.eat("|") {
            items.push(self.sequence()?);
        }
        Ok(if items.len() == 1 {
            items.remove(0)
        } else {
            Node::Alt(items)
        })
    }

    fn sequence(&mut self) -> Result<Node> {
        let mut items = vec![];
        while self.peek().is_some_and(|c| c != '|' && c != ')') {
            let item = self.item()?;
            items.push(self.repeated(item)?);
        }
        Ok(Node::Cat(items))
    }

    fn repeated(&mut self, item: Node) -> Result<Node> {
        let (min, max) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.at += 1;
                let counts = self.until('}')?;
                self.at -= 1;
                match counts.split_once(',') {
                    Some((a, "")) => (a.parse()?, None),
                    Some((a, b)) => (a.parse()?, Some(b.parse()?)),
                    None => (counts.parse()?, Some(counts.parse()?)),
                }
            }
            _ => return Ok(item),
        };
        self.at += 1;
        let lazy = self.eat("?");
        Ok(Node::Repeat(Box::new(item), min, max, lazy))
    }

    /// The code point of so many hexadecimal digits.
    fn code(&mut self, digits: usize) -> Result<char> {
        let digits: String = (0..digits).map(|_| self.next()).collect::<Result<_>>()?;
        let code = u32::from_str_radix(&digits, 16)?;
        // ranges may end at a surrogate, which no text has
        Ok(char::from_u32(code).unwrap_or('\u{e000}'))
    }

    /// What follows a backslash: a character, or a class added to `set`.
    fn escaped(&mut self, set: &mut Set) -> Result<Option<char>> {
        match self.next()? {
            'd' => set.digit = true,
            'w' => set.word = true,
            's' => set.space = true,
            'S' => set.not_space = true,
            'p' => {
                self.next()?;
                match self.until('}')?.as_str() {
                    "L" => set.letter = true,
                    "Lu" => set.upper = true,
                    "Ll" => set.lower = true,
                    name => bail!("the class {name} is not supported"),
                }
            }
            'u' => return self.code(4).map(Some),
            'U' => return self.code(8).map(Some),
            'n' => return Ok(Some('\n')),
            't' => return Ok(Some('\t')),
            c if c.is_alphanumeric() => bail!("the escape \\{c} is not supported"),
            c => return Ok(Some(c)),
        }
        Ok(None)
    }

    fn class(&mut self) -> Result<Node> {
        let mut set = Set {
            negated: self.eat("^"),
            ..Set::default()
        };
        let first = self.at;
        loop {
            let low = match self.next()? {
                ']' if self.at - 1 > first => break,
                '\\' => match self.escaped(&mut set)? {
                    Some(c) => c,
                    None => continue,
                },
                c => c,
            };
            let ranged = self.peek() == Some('-')
                && self.pattern.get(self.at + 1).is_some_and(|&c| c != ']');
            let high = if ranged {
                self.at += 1;
                match self.next()? {
                    '\\' => {
                        let high = self.escaped(&mut set)?;
                        high.context("a range that ends in a class")?
                    }
                    c => c,
                }
            } else {
                low
            };
            set.ranges.push((low, high));
        }
        Ok(Node::One(set.finish()))
    }

    fn item(&mut self) -> Result<Node> {
        let mut set = Set::default();
        match self.next()? {
            '(' => return self.group(),
            '[' => return self.class(),
            '^' => return Ok(Node::Start),
            '$' => return Ok(Node::End),
            '.' => {
                set.ranges.push(('\n', '\n'));
                set.negated = true;
            }
            '\\' if self.eat("b") => return Ok(Node::WordEdge),
            '\\' => {
                let c = self.escaped(&mut set)?;
                set.ranges.extend(c.map(|c| (c, c)));
            }
            c => set.ranges.push((c, c)),
        }
        Ok(Node::One(set.finish()))
    }

    fn group(&mut self) -> Result<Node> {
        let looks = [
            ("?=", true, false),
            ("?!", true, true),
            ("?<=", false, false),
            ("?<!", false, true),
        ];
        let look = looks.into_iter().find(|(s, ..)| self.eat(s));
        let node = if self.eat("?:") {
            self.alternatives()?
        } else if let Some((_, ahead, negated)) = look {
            Node::Look {
                ahead,
                negated,
                body: Box::new(self.alternatives()?),
            }
        } else {
            ensure!(
                self.peek() != Some('?'),
                "a kind of group that is not supported"
            );
            self.groups += 1;
            Node::Group(self.groups, Box::new(self.alternatives()?))
        };
        ensure!(self.eat(")"), "unclosed group");
        Ok(node)
    }
}

#[derive(Debug)]
enum Step {
    One(Set),
    /// As many as possible of one set, giving back one at a time.
    Many(Set, usize, usize),
    Start,
    End,
    WordEdge,
    /// Try the first branch, then the second.
    Split(usize, usize),
    Jump(usize),
    Save(usize),
    /// A nested program that follows, ending in `Done`; the outer one goes on at `next`.
    Look {
        negated: bool,
        behind: usize,
        next: usize,
    },
    Done,
}

enum Undo {
    Branch(usize, usize),
    /// Step to go on at, fewest and most characters still to be tried.
    Fewer(usize, usize, usize),
    Slot(usize, usize),
}

const UNSET: usize = usize::MAX;

pub struct Pattern {
    steps: Vec<Step>,
    slots: usize,
}

impl Pattern {
    /// A pattern of this crate's own.
    pub fn new(pattern: &str) -> Self {
        Self::parse(pattern).expect("a valid pattern")
    }

    pub fn parse(pattern: &str) -> Result<Self> {
        // every class knows all scripts anyway
        let pattern = pattern.strip_prefix("(?u)").unwrap_or(pattern);
        let chars: Vec<char> = pattern.chars().collect();
        let mut parser = Parser {
            pattern: &chars,
            at: 0,
            groups: 0,
        };
        let node = parser.alternatives()?;
        ensure!(parser.at == chars.len(), "an unopened group");
        let mut out = Self {
            steps: vec![],
            slots: 2 * (parser.groups + 1),
        };
        out.emit(node)?;
        out.steps.push(Step::Done);
        Ok(out)
    }

    fn emit(&mut self, node: Node) -> Result<()> {
        match node {
            Node::One(set) => self.steps.push(Step::One(set)),
            Node::Start => self.steps.push(Step::Start),
            Node::End => self.steps.push(Step::End),
            Node::WordEdge => self.steps.push(Step::WordEdge),
            Node::Cat(items) => {
                for item in items {
                    self.emit(item)?;
                }
            }
            Node::Alt(items) => {
                let mut ends = vec![];
                let last = items.len() - 1;
                for (i, item) in items.into_iter().enumerate() {
                    let split = self.steps.len();
                    if i < last {
                        self.steps.push(Step::Split(split + 1, 0));
                    }
                    self.emit(item)?;
                    if i < last {
                        ends.push(self.steps.len());
                        self.steps.push(Step::Jump(0));
                        self.steps[split] = Step::Split(split + 1, self.steps.len());
                    }
                }
                let end = self.steps.len();
                ends.into_iter()
                    .for_each(|e| self.steps[e] = Step::Jump(end));
            }
            Node::Repeat(body, min, max, lazy) => self.emit_repeat(*body, min, max, lazy)?,
            Node::Group(index, body) => {
                self.steps.push(Step::Save(2 * index));
                self.emit(*body)?;
                self.steps.push(Step::Save(2 * index + 1));
            }
            Node::Look {
                ahead,
                negated,
                body,
            } => {
                let behind = if ahead { 0 } else { body.width()? };
                let at = self.steps.len();
                self.steps.push(Step::Done);
                self.emit(*body)?;
                self.steps.push(Step::Done);
                self.steps[at] = Step::Look {
                    negated,
                    behind,
                    next: self.steps.len(),
                };
            }
        }
        Ok(())
    }

    fn emit_repeat(
        &mut self,
        body: Node,
        min: usize,
        max: Option<usize>,
        lazy: bool,
    ) -> Result<()> {
        let body = match body {
            Node::One(set) if !lazy => {
                let max = max.unwrap_or(usize::MAX);
                self.steps.push(Step::Many(set, min, max));
                return Ok(());
            }
            body => body,
        };
        // the body once, then its steps copied with their targets moved
        let from = self.steps.len();
        self.emit(body)?;
        let once: Vec<Step> = self.steps.drain(from..).collect();
        let copy = |steps: &mut Vec<Step>| {
            let shift = steps.len() - from;
            steps.extend(once.iter().map(|s| s.moved(shift)));
        };
        let choice = |on: usize, out: usize| {
            if lazy {
                Step::Split(out, on)
            } else {
                Step::Split(on, out)
            }
        };
        for _ in 0..min {
            copy(&mut self.steps);
        }
        match max {
            None => {
                let split = self.steps.len();
                self.steps.push(Step::Done);
                copy(&mut self.steps);
                self.steps.push(Step::Jump(split));
                self.steps[split] = choice(split + 1, self.steps.len());
            }
            Some(max) => {
                let mut splits = vec![];
                for _ in min..max {
                    splits.push(self.steps.len());
                    self.steps.push(Step::Done);
                    copy(&mut self.steps);
                }
                let end = self.steps.len();
                for at in splits {
                    self.steps[at] = choice(at + 1, end);
                }
            }
        }
        Ok(())
    }

    fn run(&self, start: usize, text: &[char], at: usize, slots: &mut [usize]) -> Option<usize> {
        let (mut step, mut at) = (start, at);
        let mut undo: Vec<Undo> = vec![];
        loop {
            let ok = match &self.steps[step] {
                Step::Done => return Some(at),
                Step::One(set) => {
                    let ok = text.get(at).is_some_and(|&c| set.has(c));
                    at += 1;
                    step += 1;
                    ok
                }
                Step::Many(set, min, max) => {
                    let most = text[at..].iter().take(*max);
                    let n = most.take_while(|&&c| set.has(c)).count();
                    step += 1;
                    if n > *min {
                        undo.push(Undo::Fewer(step, at + min, at + n - 1));
                    }
                    at += n;
                    n >= *min
                }
                Step::Start => {
                    step += 1;
                    at == 0
                }
                Step::End => {
                    step += 1;
                    at == text.len() || at + 1 == text.len() && text[at] == '\n'
                }
                Step::WordEdge => {
                    step += 1;
                    let word = |i: usize| text.get(i).is_some_and(|&c| is_word_char(c));
                    (at > 0 && word(at - 1)) != word(at)
                }
                Step::Split(first, second) => {
                    undo.push(Undo::Branch(*second, at));
                    step = *first;
                    true
                }
                Step::Jump(to) => {
                    step = *to;
                    true
                }
                Step::Save(slot) => {
                    undo.push(Undo::Slot(*slot, slots[*slot]));
                    slots[*slot] = at;
                    step += 1;
                    true
                }
                Step::Look {
                    negated,
                    behind,
                    next,
                } => {
                    // groups set inside a look-around are not kept: no pattern here reads one
                    let found = at >= *behind && {
                        let mut inner = slots.to_vec();
                        self.run(step + 1, text, at - behind, &mut inner).is_some()
                    };
                    step = *next;
                    found != *negated
                }
            };
            if ok {
                continue;
            }
            loop {
                match undo.pop()? {
                    Undo::Slot(slot, old) => slots[slot] = old,
                    Undo::Branch(to, place) => {
                        (step, at) = (to, place);
                        break;
                    }
                    Undo::Fewer(to, least, most) => {
                        if most > least {
                            undo.push(Undo::Fewer(to, least, most - 1));
                        }
                        (step, at) = (to, most);
                        break;
                    }
                }
            }
        }
    }

    fn try_at<'t>(&self, text: &'t [char], at: usize) -> Option<Match<'t>> {
        let mut slots = vec![UNSET; self.slots];
        let end = self.run(0, text, at, &mut slots)?;
        (slots[0], slots[1]) = (at, end);
        Some(Match { text, slots })
    }

    fn search_from<'t>(&self, text: &'t [char], from: usize) -> Option<Match<'t>> {
        (from..=text.len()).find_map(|at| self.try_at(text, at))
    }

    pub fn search<'t>(&self, text: &'t [char]) -> Option<Match<'t>> {
        self.search_from(text, 0)
    }

    pub fn is_in(&self, text: &[char]) -> bool {
        self.search(text).is_some()
    }

    /// Every match, left to right. No pattern here matches an empty text.
    pub fn all<'t>(&'t self, text: &'t [char]) -> impl Iterator<Item = Match<'t>> {
        let mut from = 0;
        std::iter::from_fn(move || {
            let found = self.search_from(text, from)?;
            from = found.end().max(found.start() + 1);
            Some(found)
        })
    }
}

impl Step {
    fn moved(&self, by: usize) -> Step {
        match self {
            Step::One(set) => Step::One(set.clone()),
            Step::Many(set, min, max) => Step::Many(set.clone(), *min, *max),
            Step::Start => Step::Start,
            Step::End => Step::End,
            Step::WordEdge => Step::WordEdge,
            Step::Split(a, b) => Step::Split(a + by, b + by),
            Step::Jump(to) => Step::Jump(to + by),
            Step::Save(slot) => Step::Save(*slot),
            Step::Look {
                negated,
                behind,
                next,
            } => Step::Look {
                negated: *negated,
                behind: *behind,
                next: next + by,
            },
            Step::Done => Step::Done,
        }
    }
}

pub struct Match<'t> {
    text: &'t [char],
    slots: Vec<usize>,
}

impl Match<'_> {
    pub fn start(&self) -> usize {
        self.slots[0]
    }

    pub fn end(&self) -> usize {
        self.slots[1]
    }

    pub fn range(&self) -> Range<usize> {
        self.start()..self.end()
    }

    /// Text of a group, empty when it took no part.
    pub fn get(&self, group: usize) -> String {
        let (a, b) = (self.slots[2 * group], self.slots[2 * group + 1]);
        if b == UNSET {
            return String::new();
        }
        self.text[a..b].iter().collect()
    }
}

/// A pattern built once, on first use.
macro_rules! rx {
    ($pattern:expr) => {{
        static P: std::sync::OnceLock<$crate::pattern::Pattern> = std::sync::OnceLock::new();
        P.get_or_init(|| $crate::pattern::Pattern::new($pattern))
    }};
}
pub(crate) use rx;

#[cfg(test)]
mod tests {
    use super::*;

    fn found(pattern: &str, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let pattern = Pattern::parse(pattern).unwrap();
        pattern.all(&chars).map(|m| m.get(0)).collect()
    }

    #[test]
    fn patterns_match_like_python() {
        assert_eq!(found(r"a+?b?", "aab"), ["a", "ab"]);
        assert_eq!(
            found(r"\p{L}*?\p{Ll}(?=\p{Lu})", "helloWorldX"),
            ["hello", "World"]
        );
        assert_eq!(
            found(r"(?<=[a-z])\.|x{2,3}", "a.B.xxxxx"),
            [".", "xxx", "xx"]
        );
        assert_eq!(found(r"[^\s\d]+$", "a1 b2 cé"), ["cé"]);
        assert_eq!(
            found(r"(?u)[\U000000e0-\U000000ff\U0001F600]", "eé😀"),
            ["é", "😀"]
        );
        assert_eq!(found(r"\bto\b|2$", "to top 2"), ["to", "2"]);
    }

    #[test]
    fn what_is_not_supported_is_an_error() {
        for pattern in [
            r"(?P<a>b)",
            r"\1",
            r"(a",
            r"a)",
            r"\p{Han}",
            "[a",
            r"(?<=a+)b",
        ] {
            assert!(Pattern::parse(pattern).is_err(), "{pattern}");
        }
    }
}
