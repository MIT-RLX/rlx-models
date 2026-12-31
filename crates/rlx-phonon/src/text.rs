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

//! Text to chunks of tokens, as the reference runtime plans them: whole sentences grouped up
//! to a token budget, and longer sentences cut at a clause mark or a word.

use anyhow::{Result, bail};
use rlx_core::sentencepiece::SentencePiece;

/// Sentences are grouped into chunks of up to this many tokens.
pub const MAX_TOKENS_PER_CHUNK: usize = 50;
/// A sentence of more tokens than this is cut.
const MAX_TOKENS: usize = 200;

const SENTENCE_ENDS: [&str; 9] = [".", "!", "...", "?", "。", "！", "？", "।", "؟"];

/// One piece of text, spoken in one go.
#[derive(Debug, Clone)]
pub struct Chunk {
    /// Before the capital letter and the full stop.
    text: String,
    /// What the tokens spell.
    pub prepared: String,
    pub tokens: Vec<u32>,
    /// Frames to make after the end-of-speech one.
    pub frames_after_eos: usize,
}

impl Chunk {
    fn new(text: String, tok: &SentencePiece) -> Result<Self> {
        let (prepared, frames_after_eos) = prepare(&text);
        let tokens = tok.encode(&prepared);
        Ok(Self {
            text,
            prepared,
            tokens,
            frames_after_eos,
        })
    }

    /// The most frames the chunk may take: three tokens a second, and two seconds more.
    pub fn frame_budget(&self, frame_rate: f64) -> usize {
        ((self.tokens.len() as f64 / 3.0 + 2.0) * frame_rate).ceil() as usize
    }
}

/// Collapse whitespace, start with a capital and end with a mark. Also how many frames to make
/// after the end of speech, more for a short text.
fn prepare(text: &str) -> (String, usize) {
    let words: Vec<&str> = text.split_whitespace().collect();
    let frames_after_eos = if words.len() <= 4 { 3 } else { 1 };
    let text = words.join(" ");
    let mut chars = text.chars();
    let mut out: String = chars
        .next()
        .into_iter()
        .flat_map(char::to_uppercase)
        .collect();
    out.push_str(chars.as_str());
    if out.ends_with(char::is_alphanumeric) {
        out.push('.');
    }
    (out, frames_after_eos)
}

/// Split `text`, already normalized, into chunks.
pub fn chunks(tok: &SentencePiece, text: &str, max_tokens: usize) -> Result<Vec<Chunk>> {
    let mut todo = Vec::new();
    for text in group_sentences(tok, text, max_tokens)?.into_iter().rev() {
        todo.push(Chunk::new(text, tok)?);
    }
    if todo.is_empty() {
        bail!("nothing to say: the text is empty");
    }
    let mut out = Vec::new();
    while let Some(chunk) = todo.pop() {
        if chunk.tokens.len() <= MAX_TOKENS {
            out.push(chunk);
            continue;
        }
        let words: Vec<&str> = chunk.text.split_whitespace().collect();
        let (a, b) = if words.len() >= 2 {
            let (a, b) = words.split_at(cut(&words, MAX_TOKENS.div_ceil(4), tok)?);
            (a.join(" "), b.join(" "))
        } else {
            let chars: Vec<char> = chunk.text.chars().collect();
            if chars.len() < 2 {
                bail!("a single character takes {} tokens", chunk.tokens.len());
            }
            let (a, b) = chars.split_at(chars.len() / 2);
            (a.iter().collect(), b.iter().collect())
        };
        todo.push(Chunk::new(b, tok)?);
        todo.push(Chunk::new(a, tok)?);
    }
    Ok(out)
}

/// Sentences, grouped while they fit `max_tokens`. One longer than that stays whole.
fn group_sentences(tok: &SentencePiece, text: &str, max_tokens: usize) -> Result<Vec<String>> {
    let tokens = tok.encode(prepare(text).0.trim());
    let mut starts = vec![0];
    let mut after_end = false;
    for (i, &t) in tokens.iter().enumerate() {
        if SENTENCE_ENDS.contains(&tok.decode(&[t])?.trim()) {
            after_end = true;
        } else {
            if after_end {
                starts.push(i);
            }
            after_end = false;
        }
    }
    starts.push(tokens.len());

    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut count = 0;
    for w in starts.windows(2) {
        let (n, sentence) = (w[1] - w[0], tok.decode(&tokens[w[0]..w[1]])?);
        if current.is_empty() {
            (current, count) = (sentence, n);
        } else if count + n > max_tokens {
            out.push(current.trim().to_string());
            (current, count) = (sentence, n);
        } else {
            current.push(' ');
            current.push_str(&sentence);
            count += n;
        }
    }
    if !current.is_empty() {
        out.push(current.trim().to_string());
    }
    Ok(out)
}

/// Where to cut `words`: after the sentence end nearest the middle that leaves `min_side`
/// tokens on each side, else after such a clause mark, else after the word nearest the middle.
fn cut(words: &[&str], min_side: usize, tok: &SentencePiece) -> Result<usize> {
    let mut ends = Vec::with_capacity(words.len());
    let mut total = 0;
    for word in words {
        total += tok.encode(word).len();
        ends.push(total);
    }
    let inner = || ends[..words.len() - 1].iter().copied().enumerate();
    let imbalance = |&(_, end): &(usize, usize)| end.abs_diff(total - end);
    let closers = ['"', '\'', ')', ']', '”', '’', '»', '」', '』', '）'];
    let after = |marks: &[char]| {
        inner()
            .filter(|&(i, end)| {
                words[i].trim_end_matches(closers).ends_with(marks)
                    && end >= min_side
                    && total - end >= min_side
            })
            .min_by_key(imbalance)
    };
    let at = after(&['.', '!', '?', '。', '！', '？', '।', '؟'])
        .or_else(|| after(&[',', ';', ':', '、', '，', '；', '：', '،', '؛']))
        .or_else(|| inner().min_by_key(imbalance));
    Ok(at.map_or(1, |(i, _)| i + 1))
}
