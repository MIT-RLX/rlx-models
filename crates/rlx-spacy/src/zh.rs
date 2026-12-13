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

//! spaCy's Chinese tokenizer with its `pkuseg` segmenter (`spacy.zh.ChineseTokenizer`,
//! `spacy-pkuseg` 1.0): a linear-chain CRF over characters — `feature_extractor.pyx`'s
//! node features (character n-grams, dictionary words of length 2–6 starting or ending at
//! the character, word-pair features) scored by `weights.npz`, decoded by
//! `inference.pyx`'s `run_viterbi` — between the user dictionary's forced words
//! (`Preprocesser`) and the merge of known multi-word runs (`Postprocesser`); then
//! `spacy.util.get_words_and_spaces`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::tokenizer::Token;

const WORD_MAX: usize = 6;
const WORD_MIN: usize = 2;
const NUM: &str = "0123456789.几二三四五六七八九十千万亿兆零１２３４５６７８９０％";
const LETTER: &str = "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｇｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ／・－";

/// `Preprocesser`'s trie of user-dictionary words.
#[derive(Default)]
struct Trie {
    children: HashMap<char, Trie>,
    is_word: bool,
}

pub struct Pkuseg {
    feature_to_idx: HashMap<String, usize>,
    unigram: HashSet<String>,
    /// Per tag index, whether it begins a word (`"B" in tag`).
    begins: Vec<bool>,
    n_tag: usize,
    n_feature: usize,
    w: Vec<f64>,
    user: Trie,
    do_process: bool,
    common: HashSet<String>,
    other: HashSet<String>,
}

/// The arrays of an uncompressed `.npz` (`np.savez`): name → (shape, raw little-endian data).
fn read_npz(path: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<u8>)>> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    let mut out = HashMap::new();
    let mut p = 0;
    while p + 30 <= b.len() && b[p..p + 4] == [0x50, 0x4b, 0x03, 0x04] {
        let u16le = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize;
        let u32le = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
        ensure!(
            u16le(p + 8) == 0,
            "{}: compressed npz members are not supported",
            path.display()
        );
        let (mut size, name_len, extra_len) = (u32le(p + 18), u16le(p + 26), u16le(p + 28));
        let name = String::from_utf8_lossy(&b[p + 30..p + 30 + name_len]).to_string();
        // zip64: the size is in the extra field
        if size == 0xFFFF_FFFF {
            let mut e = p + 30 + name_len;
            while e + 4 <= p + 30 + name_len + extra_len {
                if u16le(e) == 1 {
                    size = u64::from_le_bytes(b[e + 4..e + 12].try_into()?) as usize;
                    break;
                }
                e += 4 + u16le(e + 2);
            }
        }
        let data = &b[p + 30 + name_len + extra_len..p + 30 + name_len + extra_len + size];
        // the .npy inside
        let hl = u16::from_le_bytes([data[8], data[9]]) as usize;
        let header = std::str::from_utf8(&data[10..10 + hl])?;
        let shape: Vec<usize> = header
            .split("'shape': (")
            .nth(1)
            .and_then(|s| s.split(')').next())
            .context("npy shape")?
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        out.insert(
            name.trim_end_matches(".npy").to_string(),
            (shape, data[10 + hl..].to_vec()),
        );
        p += 30 + name_len + extra_len + size;
    }
    Ok(out)
}

fn strs(v: &rmpv::Value) -> Result<Vec<String>> {
    v.as_array()
        .context("a list")?
        .iter()
        .map(|s| s.as_str().map(str::to_string).context("a string"))
        .collect()
}

/// `get_slice_str(nodes, start, length, all_len)` over normalised characters.
fn slice(nodes: &[String], start: i64, len: usize) -> String {
    let n = nodes.len() as i64;
    if start < 0 || start >= n || start + len as i64 > n {
        return String::new();
    }
    nodes[start as usize..start as usize + len].concat()
}

/// Python `str.isspace()` of a string.
fn is_space(s: &str) -> bool {
    !s.is_empty() && s.chars().all(crate::tokenizer::py_isspace)
}

impl Pkuseg {
    /// The segmenter of a spaCy `zh` pipeline directory (`tokenizer/pkuseg_model`,
    /// `tokenizer/pkuseg_processors`).
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tok = model_dir.join("tokenizer");
        let raw = std::fs::read(tok.join("pkuseg_model/features.msgpack"))?;
        let v = rmpv::decode::read_value(&mut raw.as_slice())?;
        let get = |k: &str| {
            v.as_map()
                .and_then(|m| {
                    m.iter()
                        .find(|(kk, _)| kk.as_str() == Some(k))
                        .map(|(_, x)| x)
                })
                .with_context(|| format!("features.msgpack: {k}"))
        };
        let unigram: HashSet<String> = strs(get("unigram")?)?.into_iter().collect();
        let feature_to_idx: HashMap<String, usize> = get("feature_to_idx")?
            .as_map()
            .context("feature_to_idx")?
            .iter()
            .map(|(k, i)| {
                Ok((
                    k.as_str().context("feature")?.to_string(),
                    i.as_u64().context("index")? as usize,
                ))
            })
            .collect::<Result<_>>()?;
        let tags = get("tag_to_idx")?.as_map().context("tag_to_idx")?;
        let mut begins = vec![false; tags.len()];
        for (t, i) in tags {
            begins[i.as_u64().context("tag index")? as usize] =
                t.as_str().context("tag")?.contains('B');
        }
        let npz = read_npz(&tok.join("pkuseg_model/weights.npz"))?;
        let (_, sizes) = npz.get("sizes").context("weights.npz: sizes")?;
        let (wshape, wraw) = npz.get("w").context("weights.npz: w")?;
        let as_i64 =
            |b: &[u8], i: usize| i64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
        let (n_tag, n_feature) = (as_i64(sizes, 0) as usize, as_i64(sizes, 1) as usize);
        let w: Vec<f64> = wraw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        ensure!(
            w.len() == n_tag * (n_feature + n_tag) && wshape.first() == Some(&w.len()),
            "weights.npz: {} weights for {n_tag} tags × {n_feature} features",
            w.len()
        );
        // (user_dict, do_process, common_words, other_words)
        let raw = std::fs::read(tok.join("pkuseg_processors"))?;
        let p = rmpv::decode::read_value(&mut raw.as_slice())?;
        let p = p.as_array().context("pkuseg_processors")?;
        ensure!(p.len() == 4, "pkuseg_processors: 4 fields");
        let mut user = Trie::default();
        for entry in p[0].as_array().context("user_dict")? {
            let word = match entry {
                rmpv::Value::Array(a) => a
                    .first()
                    .and_then(|w| w.as_str())
                    .context("user word")?
                    .trim()
                    .to_string(),
                e => e.as_str().context("user word")?.trim().to_string(),
            };
            let mut node = &mut user;
            for c in word.chars() {
                node = node.children.entry(c).or_default();
            }
            node.is_word = true;
        }
        Ok(Self {
            feature_to_idx,
            unigram,
            begins,
            n_tag,
            n_feature,
            w,
            user,
            do_process: p[1].as_bool().context("do_process")?,
            common: strs(&p[2])?.into_iter().collect(),
            other: strs(&p[3])?.into_iter().collect(),
        })
    }

    /// `Preprocesser.solve`: the user dictionary's matches split out (`true`). As upstream,
    /// a match ended by a mismatching character runs up to that character.
    fn solve(&self, txt: &[char]) -> Vec<(Vec<char>, bool)> {
        let l = txt.len();
        let (mut out, mut last, mut i) = (Vec::new(), 0usize, 0usize);
        while i < l {
            let mut now = &self.user;
            let mut j = i;
            let mut found = false;
            let mut last_word: Option<usize> = None;
            loop {
                let Some(next) = now.children.get(&txt[j]) else {
                    found = last_word.is_some();
                    break;
                };
                now = next;
                if now.is_word {
                    last_word = Some(j);
                }
                j += 1;
                if j == l {
                    if let Some(lw) = last_word {
                        j = lw + 1;
                        found = true;
                    }
                    break;
                }
            }
            if found {
                if last != i {
                    out.push((txt[last..i].to_vec(), false));
                }
                out.push((txt[i..j].to_vec(), true));
                last = j;
                i = j;
            } else {
                i += 1;
            }
        }
        if last < l {
            out.push((txt[last..].to_vec(), false));
        }
        out
    }

    /// `__get_node_features_idx` of character `i`.
    fn node_features(&self, i: usize, nodes: &[String]) -> Vec<usize> {
        let mut flist = vec![0usize];
        let n = nodes.len();
        let push = |f: String, flist: &mut Vec<usize>| {
            if let Some(&k) = self.feature_to_idx.get(&f) {
                flist.push(k);
            }
        };
        let c = &nodes[i];
        push(format!("c.{c}"), &mut flist);
        if i > 0 {
            let p = &nodes[i - 1];
            push(format!("c-1.{p}"), &mut flist);
            push(format!("c-1c.{p}.{c}"), &mut flist);
        }
        if i + 1 < n {
            let x = &nodes[i + 1];
            push(format!("c1.{x}"), &mut flist);
            push(format!("cc1.{c}.{x}"), &mut flist);
        }
        if i > 1 {
            let pp = &nodes[i - 2];
            push(format!("c-2.{pp}"), &mut flist);
            push(format!("c-2c-1.{pp}.{}", nodes[i - 1]), &mut flist);
        }
        if i + 2 < n {
            push(format!("c2.{}", nodes[i + 2]), &mut flist);
        }
        let ii = i as i64;
        let list = |off: &dyn Fn(usize) -> i64,
                    feature: Option<&str>,
                    flist: &mut Vec<usize>|
         -> Vec<String> {
            (WORD_MIN..=WORD_MAX)
                .rev()
                .map(|l| {
                    let tmp = slice(nodes, off(l), l);
                    if self.unigram.contains(&tmp) {
                        if let Some(&k) =
                            feature.and_then(|f| self.feature_to_idx.get(&format!("{f}{tmp}")))
                        {
                            flist.push(k);
                        }
                        tmp
                    } else {
                        "**noWord".to_string()
                    }
                })
                .collect()
        };
        let pre_in = list(&|l| ii - l as i64 + 1, Some("w-1."), &mut flist);
        let post_in = list(&|_| ii, Some("w1."), &mut flist);
        let pre_ex = list(&|l| ii - l as i64, None, &mut flist);
        let post_ex = list(&|_| ii + 1, None, &mut flist);
        for pre in &pre_ex {
            for post in &post_in {
                if let Some(&k) = self.feature_to_idx.get(&format!("ww.l.{pre}*{post}")) {
                    flist.push(k);
                }
            }
        }
        for pre in &pre_in {
            for post in &post_ex {
                if let Some(&k) = self.feature_to_idx.get(&format!("ww.r.{pre}*{post}")) {
                    flist.push(k);
                }
            }
        }
        flist
    }

    /// `pkuseg._cut`: one run of text through the CRF.
    fn cut_run(&self, text: &[char]) -> Vec<String> {
        // normalize_text: keyword rename, then numbers / full-width letters folded
        let nodes: Vec<String> = text
            .iter()
            .map(|&c| {
                let c = if "-._,|/*:".contains(c) { '&' } else { c };
                if NUM.contains(c) {
                    "**Num".to_string()
                } else if LETTER.contains(c) {
                    "**Letter".to_string()
                } else {
                    c.to_string()
                }
            })
            .collect();
        let n = nodes.len();
        if n == 0 {
            return Vec::new();
        }
        let t = self.n_tag;
        // getLogYY: node scores in feature order, edge scores from 1
        let mut node = vec![0f64; n * t];
        for i in 0..n {
            for f in self.node_features(i, &nodes) {
                for s in 0..t {
                    node[i * t + s] += self.w[f * t + s] * 1.0;
                }
            }
        }
        let backoff = self.n_feature * t;
        let mut edge = vec![1f64; t * t]; // [s_pre, s]
        for s in 0..t {
            for sp in 0..t {
                edge[sp * t + s] += self.w[backoff + s * t + sp] * 1.0;
            }
        }
        // run_viterbi: backward over positions, ties to the later y_pre
        let mut best = vec![0f64; n * t];
        let mut pre = vec![0usize; n * t];
        best[(n - 1) * t..].copy_from_slice(&node[(n - 1) * t..]);
        for i in (0..n - 1).rev() {
            for y in 0..t {
                let mut first = true;
                for yp in 0..t {
                    let sc = best[(i + 1) * t + yp] + node[i * t + y] + edge[y * t + yp];
                    if first || sc >= best[i * t + y] {
                        best[i * t + y] = sc;
                        pre[i * t + y] = yp;
                        first = false;
                    }
                }
            }
        }
        let mut tag = 0;
        for y in 1..t {
            if best[tag] < best[y] {
                tag = y;
            }
        }
        let mut states = vec![tag];
        for i in 1..n {
            tag = pre[(i - 1) * t + tag];
            states.push(tag);
        }
        let mut words: Vec<String> = Vec::new();
        let mut cur = String::new();
        for (k, (&s, &c)) in states.iter().zip(text).enumerate() {
            if k > 0 && self.begins[s] {
                words.push(std::mem::take(&mut cur));
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            words.push(cur);
        }
        words
    }

    /// `Postprocesser.post_process(sent, check_seperated=True)`.
    fn post_process(&self, mut sent: Vec<String>) -> Vec<String> {
        if !self.do_process {
            return sent;
        }
        let known = |w: &String| self.common.contains(w) || self.other.contains(w);
        for m in (2..8).rev() {
            if sent.len() < m {
                continue;
            }
            let mut end = sent.len() - m;
            let mut i = 0;
            while i < end + 1 {
                let merged: String = sent[i..i + m].concat();
                let do_seg = if self.common.contains(&merged) {
                    true
                } else if self.other.contains(&merged) {
                    !sent[i..i + m].iter().all(known)
                } else {
                    false
                };
                if do_seg {
                    sent.splice(i..i + m, [merged]);
                    i += 1;
                    // `end = len(sent) - m` (negative ends the loop)
                    if sent.len() < m {
                        break;
                    }
                    end = sent.len() - m;
                } else {
                    i += 1;
                }
            }
        }
        sent
    }

    /// `pkuseg.cut(text)`: the words of `text` (stripped, split on whitespace).
    pub fn cut(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for piece in text
            .split(crate::tokenizer::py_isspace)
            .filter(|p| !p.is_empty())
        {
            let chars: Vec<char> = piece.chars().collect();
            for (run, is_user) in self.solve(&chars) {
                if is_user {
                    out.push(run.iter().collect());
                } else {
                    out.extend(self.post_process(self.cut_run(&run)));
                }
            }
        }
        out
    }

    /// `ChineseTokenizer.__call__`: pkuseg's words, then `get_words_and_spaces`.
    pub fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        words_and_spaces(&self.cut(text), text)
    }
}

/// `spacy.util.get_words_and_spaces` as tokens (with their character offsets).
pub fn words_and_spaces(words: &[String], text: &str) -> Result<Vec<Token>> {
    let squeeze = |s: &str| s.split(crate::tokenizer::py_isspace).collect::<String>();
    if squeeze(&words.concat()) != squeeze(text) {
        bail!("the words do not reproduce the text (E194)");
    }
    let t: Vec<char> = text.chars().collect();
    let mut out: Vec<Token> = Vec::new();
    let mut pos = 0usize;
    for word in words.iter().filter(|w| !is_space(w)) {
        let wc: Vec<char> = word.chars().collect();
        let start = (pos..=t.len().saturating_sub(wc.len()))
            .find(|&s| t[s..s + wc.len()] == wc[..])
            .context("a word missing from the text (E194)")?;
        if start > pos {
            out.push(Token {
                text: t[pos..start].iter().collect(),
                whitespace: false,
                norm: None,
                idx: pos,
            });
            pos = start;
        }
        out.push(Token {
            text: word.clone(),
            whitespace: false,
            norm: None,
            idx: pos,
        });
        pos += wc.len();
        if pos < t.len() && t[pos] == ' ' {
            out.last_mut().expect("a token").whitespace = true;
            pos += 1;
        }
    }
    if pos < t.len() {
        out.push(Token {
            text: t[pos..].iter().collect(),
            whitespace: false,
            norm: None,
            idx: pos,
        });
    }
    Ok(out)
}
