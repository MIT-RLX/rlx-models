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

//! A small backtracking matcher for the regular expressions of the reference text code.
//!
//! The rules rely on Python's `re`: look-behind, back references, conditional groups and
//! its choice between alternatives. Texts are `[char]`. Patterns are constants of this crate
//! (plus escaped table entries), so a malformed one is a bug and panics.

use std::ops::Range;

/// One character: what a pattern position may match.
#[derive(Clone, Debug, Default)]
struct Set {
    ranges: Vec<(char, char)>,
    digit: bool,
    word: bool,
    space: bool,
    not_space: bool,
    negated: bool,
    ignore_case: bool,
    /// The answer for each ASCII character.
    ascii: u128,
}

impl Set {
    fn one(c: char, ignore_case: bool) -> Self {
        Self {
            ranges: vec![(c, c)],
            ignore_case,
            ..Self::default()
        }
        .finish()
    }

    fn listed(&self, c: char) -> bool {
        self.ranges.iter().any(|&(a, b)| a <= c && c <= b)
            || self.digit && is_digit(c)
            || self.word && is_word_char(c)
            || self.space && is_space(c)
            || self.not_space && !is_space(c)
    }

    fn slow(&self, c: char) -> bool {
        let found = self.listed(c)
            || self.ignore_case
                && (c.to_lowercase().any(|l| self.listed(l))
                    || c.to_uppercase().any(|u| self.listed(u)));
        found != self.negated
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
    Repeat(Box<Node>, usize, Option<usize>),
    Group(usize, Box<Node>),
    Look {
        ahead: bool,
        negated: bool,
        body: Box<Node>,
    },
    Back(usize),
    /// The body only when the group took part in the match.
    When(usize, Box<Node>),
}

impl Node {
    /// Characters a look-behind body takes; Python wants a fixed number too.
    fn width(&self) -> usize {
        match self {
            Node::One(_) => 1,
            Node::Cat(items) => items.iter().map(Node::width).sum(),
            Node::Alt(items) => {
                let width = items[0].width();
                assert!(items.iter().all(|i| i.width() == width), "look-behind");
                width
            }
            Node::Repeat(body, min, max) => {
                assert_eq!(Some(*min), *max, "look-behind");
                body.width() * min
            }
            Node::Group(_, body) => body.width(),
            Node::Start | Node::End | Node::WordEdge | Node::Look { .. } => 0,
            Node::Back(_) | Node::When(..) => panic!("look-behind"),
        }
    }
}

struct Parser<'p> {
    pattern: &'p [char],
    at: usize,
    ignore_case: bool,
    names: Vec<(String, usize)>,
    groups: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.pattern.get(self.at).copied()
    }

    fn eat(&mut self, text: &str) -> bool {
        let n = text.chars().count();
        let found = self.pattern[self.at..].len() >= n
            && text
                .chars()
                .eq(self.pattern[self.at..self.at + n].iter().copied());
        if found {
            self.at += n;
        }
        found
    }

    fn until(&mut self, end: char) -> String {
        let from = self.at;
        while self.pattern[self.at] != end {
            self.at += 1;
        }
        self.at += 1;
        self.pattern[from..self.at - 1].iter().collect()
    }

    fn alternatives(&mut self) -> Node {
        let mut items = vec![self.sequence()];
        while self.eat("|") {
            items.push(self.sequence());
        }
        if items.len() == 1 {
            items.remove(0)
        } else {
            Node::Alt(items)
        }
    }

    fn sequence(&mut self) -> Node {
        let mut items = vec![];
        while self.peek().is_some_and(|c| c != '|' && c != ')') {
            let item = self.item();
            items.push(self.repeated(item));
        }
        Node::Cat(items)
    }

    fn repeated(&mut self, item: Node) -> Node {
        let (min, max) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.at += 1;
                let counts = self.until('}');
                self.at -= 1;
                let number = |s: &str| s.parse().expect("repeat count");
                match counts.split_once(',') {
                    Some((a, "")) => (number(a), None),
                    Some((a, b)) => (number(a), Some(number(b))),
                    None => (number(&counts), Some(number(&counts))),
                }
            }
            _ => return item,
        };
        self.at += 1;
        Node::Repeat(Box::new(item), min, max)
    }

    fn one(&self, c: char) -> Node {
        Node::One(Set::one(c, self.ignore_case))
    }

    fn escaped(&mut self, set: &mut Set) {
        let c = self.pattern[self.at];
        self.at += 1;
        match c {
            'd' => set.digit = true,
            'w' => set.word = true,
            's' => set.space = true,
            'S' => set.not_space = true,
            'n' => set.ranges.push(('\n', '\n')),
            't' => set.ranges.push(('\t', '\t')),
            c if c.is_alphanumeric() => panic!("escape \\{c}"),
            c => set.ranges.push((c, c)),
        }
    }

    fn class(&mut self) -> Node {
        let mut set = Set {
            ignore_case: self.ignore_case,
            negated: self.eat("^"),
            ..Set::default()
        };
        let first = self.at;
        loop {
            let c = self.pattern[self.at];
            self.at += 1;
            match c {
                ']' if self.at - 1 > first => break,
                '\\' => self.escaped(&mut set),
                c => {
                    let low = c;
                    let high = if self.peek() == Some('-') && self.pattern[self.at + 1] != ']' {
                        self.at += 2;
                        self.pattern[self.at - 1]
                    } else {
                        low
                    };
                    set.ranges.push((low, high));
                }
            }
        }
        Node::One(set.finish())
    }

    fn item(&mut self) -> Node {
        let c = self.pattern[self.at];
        self.at += 1;
        match c {
            '(' => self.group(),
            '[' => self.class(),
            '^' => Node::Start,
            '$' => Node::End,
            '.' => {
                let set = Set {
                    ranges: vec![('\n', '\n')],
                    negated: true,
                    ..Set::default()
                };
                Node::One(set.finish())
            }
            '\\' if self.eat("b") => Node::WordEdge,
            '\\' if self.peek().is_some_and(|c| ('1'..='9').contains(&c)) => {
                self.at += 1;
                Node::Back(self.pattern[self.at - 1] as usize - '0' as usize)
            }
            '\\' => {
                let mut set = Set {
                    ignore_case: self.ignore_case,
                    ..Set::default()
                };
                self.escaped(&mut set);
                Node::One(set.finish())
            }
            c => self.one(c),
        }
    }

    fn named(&self, name: &str) -> usize {
        let found = self.names.iter().find(|(n, _)| n == name);
        found.expect("group name").1
    }

    fn group(&mut self) -> Node {
        let case = self.ignore_case;
        let look = |ahead, negated| (ahead, negated);
        let node = if self.eat("?:") {
            self.alternatives()
        } else if self.eat("?-i:") {
            self.ignore_case = false;
            self.alternatives()
        } else if self.eat("?P=") {
            let name = self.until(')');
            return Node::Back(self.named(&name));
        } else if self.eat("?(") {
            let name = self.until(')');
            Node::When(self.named(&name), Box::new(self.alternatives()))
        } else if let Some((ahead, negated)) = [
            ("?=", look(true, false)),
            ("?!", look(true, true)),
            ("?<=", look(false, false)),
            ("?<!", look(false, true)),
        ]
        .into_iter()
        .find_map(|(s, kind)| self.eat(s).then_some(kind))
        {
            Node::Look {
                ahead,
                negated,
                body: Box::new(self.alternatives()),
            }
        } else {
            self.groups += 1;
            let index = self.groups;
            if self.eat("?P<") {
                let name = self.until('>');
                self.names.push((name, index));
            }
            Node::Group(index, Box::new(self.alternatives()))
        };
        assert!(self.eat(")"), "unclosed group");
        self.ignore_case = case;
        node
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
    Back(usize),
    /// Go on after the jump target unless the group is set.
    When(usize, usize),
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
    names: Vec<(String, usize)>,
    slots: usize,
}

impl Pattern {
    pub fn new(pattern: &str) -> Self {
        Self::build(pattern, false)
    }

    pub fn ignore_case(pattern: &str) -> Self {
        Self::build(pattern, true)
    }

    fn build(pattern: &str, ignore_case: bool) -> Self {
        let chars: Vec<char> = pattern.chars().collect();
        let mut parser = Parser {
            pattern: &chars,
            at: 0,
            ignore_case,
            names: vec![],
            groups: 0,
        };
        let node = parser.alternatives();
        assert_eq!(parser.at, chars.len(), "unbalanced pattern {pattern}");
        let mut out = Self {
            steps: vec![],
            slots: 2 * (parser.groups + 1),
            names: parser.names,
        };
        out.emit(node);
        out.steps.push(Step::Done);
        out
    }

    fn emit(&mut self, node: Node) {
        match node {
            Node::One(set) => self.steps.push(Step::One(set)),
            Node::Start => self.steps.push(Step::Start),
            Node::End => self.steps.push(Step::End),
            Node::WordEdge => self.steps.push(Step::WordEdge),
            Node::Back(group) => self.steps.push(Step::Back(group)),
            Node::Cat(items) => items.into_iter().for_each(|i| self.emit(i)),
            Node::Alt(items) => {
                let mut ends = vec![];
                let last = items.len() - 1;
                for (i, item) in items.into_iter().enumerate() {
                    let split = self.steps.len();
                    if i < last {
                        self.steps.push(Step::Split(split + 1, 0));
                    }
                    self.emit(item);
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
            Node::Repeat(body, min, max) => self.emit_repeat(*body, min, max),
            Node::Group(index, body) => {
                self.steps.push(Step::Save(2 * index));
                self.emit(*body);
                self.steps.push(Step::Save(2 * index + 1));
            }
            Node::When(group, body) => {
                let at = self.steps.len();
                self.steps.push(Step::When(group, 0));
                self.emit(*body);
                self.steps[at] = Step::When(group, self.steps.len());
            }
            Node::Look {
                ahead,
                negated,
                body,
            } => {
                let behind = if ahead { 0 } else { body.width() };
                let at = self.steps.len();
                self.steps.push(Step::Done);
                self.emit(*body);
                self.steps.push(Step::Done);
                self.steps[at] = Step::Look {
                    negated,
                    behind,
                    next: self.steps.len(),
                };
            }
        }
    }

    fn emit_repeat(&mut self, body: Node, min: usize, max: Option<usize>) {
        if let Node::One(set) = body {
            self.steps
                .push(Step::Many(set, min, max.unwrap_or(usize::MAX)));
            return;
        }
        // the body once, then its steps copied with their targets moved
        let from = self.steps.len();
        self.emit(body);
        let once: Vec<Step> = self.steps.drain(from..).collect();
        let copy = |steps: &mut Vec<Step>| {
            let shift = steps.len() - from;
            steps.extend(once.iter().map(|s| s.moved(shift)));
        };
        for _ in 0..min {
            copy(&mut self.steps);
        }
        match max {
            None => {
                let split = self.steps.len();
                self.steps.push(Step::Split(split + 1, 0));
                copy(&mut self.steps);
                self.steps.push(Step::Jump(split));
                self.steps[split] = Step::Split(split + 1, self.steps.len());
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
                    self.steps[at] = Step::Split(at + 1, end);
                }
            }
        }
    }

    fn run(
        &self,
        start: usize,
        text: &[char],
        at: usize,
        slots: &mut [usize],
        whole: bool,
    ) -> Option<usize> {
        let (mut step, mut at) = (start, at);
        let mut undo: Vec<Undo> = vec![];
        loop {
            let ok = match &self.steps[step] {
                Step::Done => {
                    if !whole || at == text.len() {
                        return Some(at);
                    }
                    false
                }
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
                Step::Back(group) => {
                    step += 1;
                    let (a, b) = (slots[2 * group], slots[2 * group + 1]);
                    let same = b != UNSET && text[at..].starts_with(&text[a..b]);
                    if same {
                        at += b - a;
                    }
                    same
                }
                Step::When(group, other) => {
                    step = if slots[2 * group + 1] != UNSET {
                        step + 1
                    } else {
                        *other
                    };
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
                        self.run(step + 1, text, at - behind, &mut inner, false)
                            .is_some()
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

    fn try_at<'t>(&'t self, text: &'t [char], at: usize, whole: bool) -> Option<Match<'t>> {
        let mut slots = vec![UNSET; self.slots];
        let end = self.run(0, text, at, &mut slots, whole)?;
        (slots[0], slots[1]) = (at, end);
        Some(Match {
            pattern: self,
            text,
            slots,
        })
    }

    /// A match that begins at the start of `text`.
    pub fn at_start<'t>(&'t self, text: &'t [char]) -> Option<Match<'t>> {
        self.try_at(text, 0, false)
    }

    pub fn full<'t>(&'t self, text: &'t [char]) -> Option<Match<'t>> {
        self.try_at(text, 0, true)
    }

    fn search_from<'t>(&'t self, text: &'t [char], from: usize) -> Option<Match<'t>> {
        (from..=text.len()).find_map(|at| self.try_at(text, at, false))
    }

    pub fn search<'t>(&'t self, text: &'t [char]) -> Option<Match<'t>> {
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

    /// `text` with every match replaced by what `said` returns for it.
    pub fn sub(&self, text: &[char], mut said: impl FnMut(&Match<'_>) -> String) -> Vec<char> {
        let mut out = Vec::with_capacity(text.len());
        let mut from = 0;
        for found in self.all(text) {
            out.extend_from_slice(&text[from..found.start()]);
            out.extend(said(&found).chars());
            from = found.end();
        }
        out.extend_from_slice(&text[from..]);
        out
    }

    /// The pieces of `text` between the matches.
    pub fn split(&self, text: &[char]) -> Vec<Vec<char>> {
        let mut out = vec![];
        let mut from = 0;
        for found in self.all(text) {
            out.push(text[from..found.start()].to_vec());
            from = found.end();
        }
        out.push(text[from..].to_vec());
        out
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
            Step::Back(group) => Step::Back(*group),
            Step::When(group, to) => Step::When(*group, to + by),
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
    pattern: &'t Pattern,
    pub text: &'t [char],
    slots: Vec<usize>,
}

impl<'t> Match<'t> {
    pub fn start(&self) -> usize {
        self.slots[0]
    }

    pub fn end(&self) -> usize {
        self.slots[1]
    }

    pub fn span(&self, group: usize) -> Option<Range<usize>> {
        let (a, b) = (self.slots[2 * group], self.slots[2 * group + 1]);
        (b != UNSET).then_some(a..b)
    }

    pub fn has(&self, group: usize) -> bool {
        self.span(group).is_some()
    }

    /// Text of a group, empty when it took no part.
    pub fn get(&self, group: usize) -> String {
        self.maybe(group).unwrap_or_default()
    }

    pub fn maybe(&self, group: usize) -> Option<String> {
        self.span(group).map(|r| self.text[r].iter().collect())
    }

    pub fn whole(&self) -> String {
        self.get(0)
    }

    fn index(&self, name: &str) -> Option<usize> {
        let mut names = self.pattern.names.iter();
        names.find(|(n, _)| n == name).map(|&(_, i)| i)
    }

    /// Text of a named group; `None` also when the pattern has no such group.
    pub fn name(&self, name: &str) -> Option<String> {
        self.maybe(self.index(name)?)
    }

    pub fn name_start(&self, name: &str) -> Option<usize> {
        self.span(self.index(name)?).map(|r| r.start)
    }

    /// The text before the match.
    pub fn before(&self) -> &'t [char] {
        &self.text[..self.start()]
    }

    /// The text after the match.
    pub fn after(&self) -> &'t [char] {
        &self.text[self.end()..]
    }
}

/// A pattern built once, on first use.
macro_rules! rx {
    ($pattern:expr) => {{
        static P: std::sync::OnceLock<$crate::pattern::Pattern> = std::sync::OnceLock::new();
        P.get_or_init(|| $crate::pattern::Pattern::new($pattern.as_ref()))
    }};
    (i $pattern:expr) => {{
        static P: std::sync::OnceLock<$crate::pattern::Pattern> = std::sync::OnceLock::new();
        P.get_or_init(|| $crate::pattern::Pattern::ignore_case($pattern.as_ref()))
    }};
}
pub(crate) use rx;
