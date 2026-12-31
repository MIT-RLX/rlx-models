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

//! The recogniser: encoder, search (greedy or beam, RNN-T or TDT), live stream and languages.
//!
//! The search and the languages' rules are adapted from the authors' runtime
//! (github.com/dkaraush/tinyasr, GPL-3.0).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, anyhow, bail, ensure};
use rlx_runtime::Device;

use crate::fbank::{BINS, Fbank};
use crate::net::{self, Decoder, Encoder, HEAD_FRAMES, Head, Inputs, Net, Target};
use crate::pack::{Emb, Lin, Pack, Tensor};

/// Tokens in a row without moving on: RNN-T per frame (greedy), TDT with duration 0.
const RNNT_MOST: usize = 3;
const TDT_MOST: usize = 5;
/// Hypotheses the decoder and the joiner take together (or one).
const GROUP: usize = 4;
/// Encoder graphs are made for these numbers of 20 ms frames (3, 6, 10, 16, 25 and 30 s), above
/// them for multiples of the last.
const LENGTHS: [usize; 6] = [148, 300, 500, 800, 1240, 1520];
/// Decoder states kept, some 5 kB each.
const SEEN: usize = 1000;
/// FNV-1a, 128 bits.
const HASH: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
/// Feature frames of the shortest sound the full pass takes (0.16 s).
const SHORTEST: usize = 16;

/// A recognised token, the 40 ms frame it was written at and its log-probability.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Token {
    pub id: u32,
    pub frame: u32,
    pub logp: f32,
}

/// A language of the model and how its text is written, from the file.
#[derive(Clone, Debug)]
pub(crate) struct LangInfo {
    pub code: String,
    /// The full stop a sentence gets when the model wrote none.
    pub full_stop: char,
    /// What « » are shown as.
    pub quotes: Option<(char, char)>,
    /// Letters only this language writes.
    pub own: String,
    pub units: Units,
    /// Marks that end a sentence besides the usual ones.
    pub ends: String,
    /// Marks dropped before an added full stop besides the usual ones.
    pub trim: String,
}

/// How a word is cut into timed units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Units {
    Word,
    /// A unit per character (Chinese).
    Char,
    /// Syllables (Khmer).
    Khmer,
}

impl LangInfo {
    pub fn new(code: &str) -> LangInfo {
        LangInfo {
            code: code.into(),
            full_stop: '.',
            quotes: None,
            own: String::new(),
            units: Units::Word,
            ends: String::new(),
            trim: String::new(),
        }
    }
}

/// The languages of a TZF1 or TZF2 file, whose rules are not in the file.
fn legacy_langs(p: &Pack, n: usize) -> Result<Vec<LangInfo>> {
    const KNOWN: [&str; 9] = ["en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km"];
    let codes: Vec<&str> = if p.cfg.contains_key("lang.0") {
        (0..n)
            .map(|k| Ok(KNOWN[p.c(&format!("lang.{k}"), 0, KNOWN.len() - 1)?]))
            .collect::<Result<_>>()?
    } else {
        match n {
            3 => vec!["en", "ru", "uk"],
            4 => vec!["en", "es", "it", "pt"],
            _ => bail!("a file that does not name its {n} languages"),
        }
    };
    let rules = |c: &str| {
        let mut l = LangInfo::new(c);
        match c {
            "uk" => l.own = "ґҐ".into(),
            "km" => (l.full_stop, l.quotes, l.units) = ('។', Some(('“', '”')), Units::Khmer),
            _ => {}
        }
        l
    };
    Ok(codes.into_iter().map(rules).collect())
}

fn langs(p: &Pack, n: usize) -> Result<Vec<LangInfo>> {
    if p.text.is_empty() {
        return legacy_langs(p, n);
    }
    let one = |k: usize| -> Result<LangInfo> {
        let get = |key: &str| p.text.get(&format!("lang.{k}{key}"));
        let code = get("").filter(|c| !c.is_empty());
        let mut l = LangInfo::new(code.ok_or_else(|| anyhow!("setting lang.{k} is missing"))?);
        let owned = |key: &str| get(key).cloned().unwrap_or_default();
        l.full_stop = owned(".full_stop").chars().next().unwrap_or('.');
        let quotes: Vec<char> = owned(".quotes").chars().collect();
        if let [a, b, ..] = quotes[..] {
            l.quotes = Some((a, b));
        }
        l.own = owned(".own");
        l.ends = owned(".ends");
        l.trim = owned(".trim");
        let syllables = p.cfg.get(&format!("lang.{k}.syllables"));
        l.units = match get(".units").map(String::as_str) {
            Some("char") => Units::Char,
            Some("khmer") => Units::Khmer,
            Some("word") => Units::Word,
            Some(u) => bail!("unknown lang.{k}.units {u:?}"),
            None if syllables.is_some_and(|&v| v != 0) => Units::Khmer,
            None => Units::Word,
        };
        Ok(l)
    };
    (0..n).map(one).collect()
}

/// Speech starts above the first probability and ends at or below the second.
fn vad_thresholds(text: &BTreeMap<String, String>) -> Result<(f32, f32)> {
    let get = |k: &str| -> Result<Option<f32>> {
        let Some(s) = text.get(k) else {
            return Ok(None);
        };
        let v: f32 = s.parse().map_err(|_| anyhow!("setting {k} is {s:?}"))?;
        ensure!((0.0..=1.0).contains(&v), "setting {k} is {v}");
        Ok(Some(v))
    };
    let on = get("vad_on")?;
    let off = get("vad_off")?.unwrap_or(on.map_or(0.35, |v| v * 0.7));
    let on = on.unwrap_or(0.5);
    ensure!(off <= on, "vad_off {off} is above vad_on {on}");
    Ok((on, off))
}

/// The tokens each language may write: the shared ones, the first block (unless the file keeps
/// it to the first language) and its own block, without pieces that have a letter only another
/// language writes.
fn allowed(p: &Pack, langs: &[LangInfo], vocab: usize) -> Result<Vec<Vec<u32>>> {
    let shared = p.c("shared", 0, 1 << 16)?;
    let size = p.c("lang_size", 0, 1 << 16)?;
    ensure!(
        shared + size > 0 && shared + langs.len() * size <= vocab,
        "{} blocks of {size} tokens after {shared} shared ones, but {vocab} rows",
        langs.len()
    );
    let first_all = p.cfg.get("first_block_all").is_none_or(|&v| v != 0);
    let mut out = Vec::new();
    for (k, l) in langs.iter().enumerate() {
        let theirs: BTreeSet<char> = langs
            .iter()
            .flat_map(|o| o.own.chars())
            .filter(|&c| !l.own.contains(c))
            .collect();
        let first = if first_all || k == 0 {
            shared + size
        } else {
            shared
        };
        let mine = if k == 0 {
            0..0
        } else {
            shared + k * size..shared + (k + 1) * size
        };
        let ok = |&i: &usize| {
            let piece = p.pieces.get(i);
            !piece.is_some_and(|p| p.chars().any(|c| theirs.contains(&c)))
        };
        let ids: Vec<u32> = (0..first)
            .chain(mine)
            .filter(ok)
            .map(|i| i as u32)
            .collect();
        ensure!(ids.first() == Some(&0), "language {} has no blank", l.code);
        out.push(ids);
    }
    Ok(out)
}

pub(crate) struct Model {
    enc: Encoder,
    dec: Decoder,
    emb: Emb,
    head: Option<Head>,
    enc_proj: Lin,
    /// The joiner's output rows and their biases, all languages.
    out: Tensor,
    out_bias: Vec<f32>,
    dur: Option<Lin>,
    lang_enc: Vec<Vec<f32>>,
    lang_dec: Vec<Vec<f32>>,
    ids: Vec<Vec<u32>>,
    pub pieces: Vec<String>,
    pub langs: Vec<LangInfo>,
    pub vad: (f32, f32),
    fbank: Fbank,
    to: Target,
    wholes: BTreeMap<usize, Net>,
    live: Option<Net>,
    decoders: BTreeMap<usize, Net>,
    /// Decoder states by [`Decoding::key`]: a beam search asks for the same text at many frames,
    /// and a live stream decodes its open sentence again and again.
    seen: HashMap<u128, Decoding>,
    joiners: BTreeMap<(usize, usize), Net>,
    head_net: Option<Net>,
}

/// An encoder's output: `t` frames of 40 ms, and the same projected for the joiner.
pub(crate) struct Encoded {
    pub t: usize,
    pub enc: Vec<f32>,
    proj: Vec<f32>,
}

/// A decoder's state after some tokens.
#[derive(Clone)]
struct Decoding {
    /// The last tokens.
    ctx: Vec<u32>,
    /// A hash of what the state depends on: the language and all tokens so far (the last ones,
    /// without an LSTM).
    key: u128,
    /// Its output projected for the joiner, and before that without the language.
    out: Arc<Vec<f32>>,
    y: Arc<Vec<f32>>,
    h: Arc<Vec<f32>>,
    c: Arc<Vec<f32>>,
}

/// Where a greedy search stopped.
#[derive(Clone)]
struct Greedy {
    dec: Decoding,
    /// TDT: frames of the next chunk already jumped over, and zero durations in a row.
    skip: usize,
    run: usize,
}

#[derive(Clone)]
struct Hyp {
    dec: Decoding,
    logp: f32,
    toks: Vec<Token>,
    /// The last token has not gone through the decoder yet.
    pending: bool,
}

impl Hyp {
    fn same(&self, o: &Hyp) -> bool {
        self.toks.len() == o.toks.len() && self.toks.iter().zip(&o.toks).all(|(a, b)| a.id == b.id)
    }
}

fn hash(key: u128, id: u32) -> u128 {
    (key ^ u128::from(id)).wrapping_mul(0x0100_0000_0000_0000_0000_013b)
}

/// Adds `h`, or its probability to the hypothesis with the same text.
fn merge(list: &mut Vec<Hyp>, h: Hyp) {
    match list.iter_mut().find(|o| o.same(&h)) {
        Some(o) => {
            let (a, b) = (o.logp.max(h.logp), o.logp.min(h.logp));
            o.logp = a + (1.0 + (b - a).exp()).ln();
        }
        None => list.push(h),
    }
}

fn log_softmax(v: &mut [f32]) {
    let m = v.iter().copied().fold(f32::MIN, f32::max);
    let s = m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
    v.iter_mut().for_each(|x| *x -= s);
}

/// The first of the largest values from `from` on.
fn argmax(v: &[f32], from: usize) -> usize {
    (from..v.len()).fold(from, |a, j| if v[j] > v[a] { j } else { a })
}

/// Puts `v` in `list`, best first, at most `most` long.
fn insert<T: Copy>(list: &mut Vec<(f32, T)>, most: usize, v: (f32, T)) {
    if list.len() < most || v.0 > list[list.len() - 1].0 {
        let at = list.iter().position(|o| v.0 > o.0).unwrap_or(list.len());
        list.insert(at, v);
        list.truncate(most);
    }
}

fn refs(v: &Inputs) -> Vec<(&str, &[f32])> {
    v.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect()
}

impl Model {
    pub fn new(mut p: Pack, device: Device) -> Result<Model> {
        let enc = Encoder::load(&mut p)?;
        let n = p.c("n_langs", 1, 256)?;
        let langs = langs(&p, n)?;
        let vectors = |p: &mut Pack, name: &str, d: usize| -> Result<Vec<Vec<f32>>> {
            let t = p.take(name)?;
            ensure!(
                t.dims.len() == 2 && t.dims[0] >= n && t.dims[1] == d,
                "tensor {name} is {:?}, expected {n} rows of {d}",
                t.dims
            );
            Ok(t.f32()
                .chunks_exact(d)
                .take(n)
                .map(<[f32]>::to_vec)
                .collect())
        };
        let lang_enc = vectors(&mut p, "lang_embed.weight", enc.d0)?;
        let (rows, d, emb) = p.emb("decoder.embedding.weight")?;
        let lang_dec = if p.has("lang_dec.weight") {
            vectors(&mut p, "lang_dec.weight", d)?
        } else {
            vec![vec![0.0; d]; n]
        };
        let dec = Decoder::load(&mut p, d)?;
        let enc_proj = p.lin("joiner.encoder_proj", true, Some(dec.width()), enc.dim)?;
        let out = p.take("joiner.output_linear.weight")?;
        let vocab = out.dims.first().copied().unwrap_or(0);
        ensure!(
            out.dims[..] == [vocab, dec.width()] && vocab <= rows,
            "tensor joiner.output_linear.weight is {:?}, expected up to {rows} rows of {}",
            out.dims,
            dec.width()
        );
        let out_bias = p.vec("joiner.output_linear.bias", &[vocab])?;
        let dur = if p.has("joiner.duration_linear.weight") {
            let l = p.lin("joiner.duration_linear", true, None, dec.width())?;
            ensure!(l.n >= 2, "{} durations", l.n);
            Some(l)
        } else {
            None
        };
        let head = Head::load(&mut p, enc.dim, d)?;
        let ids = allowed(&p, &langs, vocab)?;
        let vad = vad_thresholds(&p.text)?;
        // heads that only training uses
        p.tensors
            .retain(|k, _| !k.starts_with("simple_am_proj.") && !k.starts_with("simple_lm_proj."));
        ensure!(
            p.tensors.is_empty(),
            "tensors this model has no place for: {:?}",
            p.tensors.keys().take(8).collect::<Vec<_>>()
        );
        static MODELS: AtomicUsize = AtomicUsize::new(0);
        let scope = format!("tinyasr-{}", MODELS.fetch_add(1, Ordering::Relaxed));
        Ok(Model {
            enc,
            dec,
            emb,
            head,
            enc_proj,
            out,
            out_bias,
            dur,
            lang_enc,
            lang_dec,
            ids,
            pieces: p.pieces,
            langs,
            vad,
            fbank: Fbank::new(),
            to: Target { device, scope },
            wholes: BTreeMap::new(),
            live: None,
            decoders: BTreeMap::new(),
            seen: HashMap::new(),
            joiners: BTreeMap::new(),
            head_net: None,
        })
    }

    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// What the target of this model's graphs is, for graphs beside them.
    pub fn target(&self) -> Target {
        self.to.clone()
    }

    // -------------------------------------------------------------------- encoder

    /// The full-context encoder output of `audio`; none if it is too short.
    pub fn encode(&mut self, audio: &[f32], lang: usize) -> Result<Option<Encoded>> {
        let t = Fbank::num_frames(audio.len());
        if t < SHORTEST {
            return Ok(None);
        }
        let feats = self.fbank.frames(audio, 0, t);
        let t = self.length(&feats);
        self.encode_feats(&feats, lang, false, t).map(Some)
    }

    /// The graph length for `feats`.
    fn length(&self, feats: &[f32]) -> usize {
        let tc = Encoder::frames(feats.len() / BINS);
        let last = LENGTHS[LENGTHS.len() - 1];
        let t = LENGTHS.into_iter().find(|&t| t >= tc);
        t.unwrap_or(tc.div_ceil(last) * last)
            .next_multiple_of(self.enc.step())
    }

    /// Runs the graph for `t` frames.
    fn encode_feats(
        &mut self,
        feats: &[f32],
        lang: usize,
        chunked: bool,
        t: usize,
    ) -> Result<Encoded> {
        let tc = Encoder::frames(feats.len() / BINS);
        let inputs = self.enc.inputs(t, feats, &self.lang_enc[lang], chunked);
        let net = match self.wholes.entry(t) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(self.enc.whole(t, &self.enc_proj, &self.to)?)
            }
        };
        let mut out = net.run(&refs(&inputs));
        let te = tc.div_ceil(self.enc.out_ds);
        let (mut proj, mut enc) = (out.swap_remove(1), out.swap_remove(0));
        enc.truncate(te * self.enc.dim);
        proj.truncate(te * self.enc_proj.n);
        Ok(Encoded { t: te, enc, proj })
    }

    // -------------------------------------------------------------------- decoder and joiner

    /// Adds a token; the state is stale until [`Self::advance`].
    fn append(&self, dec: &mut Decoding, id: u32, lang: usize) {
        dec.ctx.remove(0);
        dec.ctx.push(id);
        dec.key = if self.dec.hidden > 0 {
            hash(dec.key, id)
        } else {
            let k = hash(HASH, lang as u32);
            dec.ctx.iter().fold(k, |k, &i| hash(k, i))
        };
    }

    /// Takes the last token of each `ctx` in.
    fn advance(&mut self, decs: &mut [&mut Decoding], lang: usize) -> Result<()> {
        if self.seen.len() > SEEN {
            self.seen.clear();
        }
        let mut new = vec![];
        for dec in decs.iter_mut() {
            match self.seen.get(&dec.key) {
                Some(d) => **dec = d.clone(),
                None => new.push(&mut **dec),
            }
        }
        self.decode(&mut new, lang)?;
        for dec in new {
            self.seen.insert(dec.key, dec.clone());
        }
        Ok(())
    }

    fn decode(&mut self, decs: &mut [&mut Decoding], lang: usize) -> Result<()> {
        let (d, c, h, j) = (
            self.dec.dim,
            self.dec.context,
            self.dec.hidden,
            self.dec.width(),
        );
        for decs in decs.chunks_mut(GROUP) {
            let n = if decs.len() == 1 { 1 } else { GROUP };
            let mut emb = vec![0.0; n * c * d];
            let (mut hs, mut cs) = (vec![0.0; n * h], vec![0.0; n * h]);
            for (i, dec) in decs.iter().enumerate() {
                for (k, &id) in dec.ctx.iter().enumerate() {
                    let at = (i * c + k) * d;
                    self.emb.row(id as usize, &mut emb[at..at + d]);
                }
                hs[i * h..(i + 1) * h].copy_from_slice(&dec.h);
                cs[i * h..(i + 1) * h].copy_from_slice(&dec.c);
            }
            if !self.decoders.contains_key(&n) {
                self.decoders.insert(n, self.dec.build(n, &self.to)?);
            }
            let net = self.decoders.get_mut(&n).expect("just made");
            let mut inputs = vec![("emb", &emb[..]), ("lang", &self.lang_dec[lang][..])];
            if h > 0 {
                inputs.extend([("h", &hs[..]), ("c", &cs[..])]);
            }
            let out = net.run(&inputs);
            let row = |v: &[f32], i: usize, w: usize| Arc::new(v[i * w..(i + 1) * w].to_vec());
            for (i, dec) in decs.iter_mut().enumerate() {
                dec.out = row(&out[0], i, j);
                dec.y = row(&out[1], i, d);
                if h > 0 {
                    dec.h = row(&out[2], i, h);
                    dec.c = row(&out[3], i, h);
                }
            }
        }
        Ok(())
    }

    /// The decoder before the first token: it has seen blanks.
    fn start(&mut self, lang: usize) -> Result<Decoding> {
        let empty = Arc::new(vec![]);
        let zeros = Arc::new(vec![0.0; self.dec.hidden]);
        let mut dec = Decoding {
            ctx: vec![0; self.dec.context],
            key: hash(HASH, lang as u32),
            out: empty.clone(),
            y: empty,
            h: zeros.clone(),
            c: zeros,
        };
        self.advance(&mut [&mut dec], lang)?;
        Ok(dec)
    }

    /// Scores of the language's tokens and of the durations (none without TDT) on one frame, a
    /// row for each decoder.
    fn joint(
        &mut self,
        frame: &[f32],
        decs: &[&Decoding],
        lang: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let j = self.dec.width();
        let (vn, dn) = (self.ids[lang].len(), self.dur.as_ref().map_or(0, |d| d.n));
        let (mut tokens, mut durs) = (vec![], vec![]);
        for decs in decs.chunks(GROUP) {
            let n = if decs.len() == 1 { 1 } else { GROUP };
            if !self.joiners.contains_key(&(lang, n)) {
                let name = format!("joiner.output_linear.weight.{lang}");
                let ids = &self.ids[lang];
                let mut out = self.out.layer(name, j, ids);
                out.b = Some(Arc::new(
                    ids.iter().map(|&i| self.out_bias[i as usize]).collect(),
                ));
                let net = net::joiner(n, &out, self.dur.as_ref(), &self.to)?;
                self.joiners.insert((lang, n), net);
            }
            let mut rows = vec![0.0; n * j];
            for (r, d) in rows.chunks_exact_mut(j).zip(decs) {
                r.copy_from_slice(&d.out);
            }
            let net = self.joiners.get_mut(&(lang, n)).expect("just made");
            let out = net.run(&[("dec", &rows), ("enc", frame)]);
            tokens.extend(&out[0][..decs.len() * vn]);
            if dn > 0 {
                durs.extend(&out[1][..decs.len() * dn]);
            }
        }
        Ok((tokens, durs))
    }

    // -------------------------------------------------------------------- search

    fn step(&mut self, dec: &mut Decoding, id: u32, lang: usize) -> Result<()> {
        self.append(dec, id, lang);
        self.advance(&mut [dec], lang)
    }

    /// Greedy search over `t` projected frames, on from `g`; the first is frame `frame0`.
    fn greedy(
        &mut self,
        proj: &[f32],
        g: &mut Greedy,
        lang: usize,
        frame0: usize,
    ) -> Result<Vec<Token>> {
        let j = self.dec.width();
        let t = proj.len() / j;
        let mut toks = Vec::new();
        let mut i = g.skip;
        let mut here = 0;
        while i < t {
            let (mut s, d) = self.joint(&proj[i * j..(i + 1) * j], &[&g.dec], lang)?;
            let best = argmax(&s, 0);
            let id = self.ids[lang][best];
            if id != 0 {
                log_softmax(&mut s);
                let frame = (frame0 + i) as u32;
                toks.push(Token {
                    id,
                    frame,
                    logp: s[best],
                });
                self.step(&mut g.dec, id, lang)?;
            }
            if d.is_empty() {
                here += 1;
                if id == 0 || here == RNNT_MOST {
                    (i, here) = (i + 1, 0);
                }
            } else if id == 0 {
                // a blank always moves on
                g.run = 0;
                i += argmax(&d, 1);
            } else {
                let mut by = argmax(&d, 0);
                g.run = if by == 0 { g.run + 1 } else { 0 };
                if g.run >= TDT_MOST {
                    (by, g.run) = (1, 0);
                }
                i += by;
            }
        }
        g.skip = i - t;
        Ok(toks)
    }

    /// The tokens of an encoder output: beam search, or greedy with a beam of 1.
    pub fn search(&mut self, e: &Encoded, lang: usize, beam: usize) -> Result<Vec<Token>> {
        let dec = self.start(lang)?;
        if beam <= 1 {
            let mut g = Greedy {
                dec,
                skip: 0,
                run: 0,
            };
            return self.greedy(&e.proj, &mut g, lang, 0);
        }
        let first = Hyp {
            dec,
            logp: 0.0,
            toks: vec![],
            pending: false,
        };
        let hyps = if self.dur.is_some() {
            self.beam_tdt(e, first, lang, beam)?
        } else {
            self.beam_rnnt(e, first, lang, beam)?
        };
        let best = hyps.into_iter().max_by(|a, b| a.logp.total_cmp(&b.logp));
        Ok(best.map(|h| h.toks).unwrap_or_default())
    }

    /// Runs the decoder for the hypotheses that have a new token.
    fn catch_up(&mut self, hyps: &mut [Hyp], lang: usize) -> Result<()> {
        let mut decs = vec![];
        for h in hyps.iter_mut().filter(|h| h.pending) {
            h.pending = false;
            let id = h.toks[h.toks.len() - 1].id;
            self.append(&mut h.dec, id, lang);
            decs.push(&mut h.dec);
        }
        self.advance(&mut decs, lang)
    }

    fn joint_all(
        &mut self,
        frame: &[f32],
        hyps: &[Hyp],
        lang: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let decs: Vec<&Decoding> = hyps.iter().map(|h| &h.dec).collect();
        self.joint(frame, &decs, lang)
    }

    /// icefall's modified beam search: a token at most per frame.
    fn beam_rnnt(&mut self, e: &Encoded, first: Hyp, lang: usize, beam: usize) -> Result<Vec<Hyp>> {
        let j = self.dec.width();
        let mut hyps = vec![first];
        for i in 0..e.t {
            let (mut s, _) = self.joint_all(&e.proj[i * j..(i + 1) * j], &hyps, lang)?;
            let vn = s.len() / hyps.len();
            let mut best: Vec<(f32, (usize, usize))> = Vec::with_capacity(beam + 1);
            for (h, s) in s.chunks_exact_mut(vn).enumerate() {
                log_softmax(s);
                for (k, v) in s.iter().enumerate() {
                    insert(&mut best, beam, (hyps[h].logp + v, (h, k)));
                }
            }
            let mut next: Vec<Hyp> = Vec::with_capacity(best.len());
            for &(logp, (h, k)) in &best {
                let id = self.ids[lang][k];
                let mut n = Hyp {
                    logp,
                    ..hyps[h].clone()
                };
                if id != 0 {
                    n.toks.push(Token {
                        id,
                        frame: i as u32,
                        logp: s[h * vn + k],
                    });
                    n.pending = true;
                }
                merge(&mut next, n);
            }
            self.catch_up(&mut next, lang)?;
            hyps = next;
        }
        Ok(hyps)
    }

    /// Beam search over tokens and durations: hypotheses wait at the frame they jumped to.
    fn beam_tdt(&mut self, e: &Encoded, first: Hyp, lang: usize, beam: usize) -> Result<Vec<Hyp>> {
        let (j, t) = (self.dec.width(), e.t);
        let dn = self.dur.as_ref().map_or(0, |d| d.n);
        // the last place is for those past the end
        let mut at: Vec<Vec<Hyp>> = vec![vec![]; t + 1];
        at[0].push(first);
        for i in 0..t {
            let frame = &e.proj[i * j..(i + 1) * j];
            let mut cur = std::mem::take(&mut at[i]);
            for _ in 0..=TDT_MOST {
                if cur.is_empty() {
                    break;
                }
                // the best `beam`, by selection: equal ones stay in order
                let keep = beam.min(cur.len());
                for a in 0..keep {
                    let mut best = a;
                    for m in a + 1..cur.len() {
                        if cur[m].logp > cur[best].logp {
                            best = m;
                        }
                    }
                    cur.swap(a, best);
                }
                cur.truncate(keep);
                self.catch_up(&mut cur, lang)?;
                let (mut s, mut d) = self.joint_all(frame, &cur, lang)?;
                let vn = s.len() / cur.len();
                let mut stay: Vec<Hyp> = vec![];
                let rows = s.chunks_exact_mut(vn).zip(d.chunks_exact_mut(dn));
                for (h, (s, d)) in cur.iter().zip(rows) {
                    log_softmax(s);
                    log_softmax(d);
                    let mut top: Vec<(f32, usize)> = Vec::with_capacity(beam + 1);
                    for (k, &v) in s.iter().enumerate() {
                        insert(&mut top, beam, (v, k));
                    }
                    let mut best: Vec<(f32, (usize, usize))> = Vec::with_capacity(beam + 1);
                    for &(v, k) in &top {
                        // a blank always moves on
                        let from = usize::from(self.ids[lang][k] == 0);
                        for (by, l) in d.iter().enumerate().skip(from) {
                            insert(&mut best, beam, (h.logp + v + l, (k, by)));
                        }
                    }
                    for &(logp, (k, by)) in &best {
                        let id = self.ids[lang][k];
                        let mut n = Hyp { logp, ..h.clone() };
                        if id != 0 {
                            n.toks.push(Token {
                                id,
                                frame: i as u32,
                                logp: s[k],
                            });
                            n.pending = true;
                        }
                        merge(
                            if by == 0 {
                                &mut stay
                            } else {
                                &mut at[(i + by).min(t)]
                            },
                            n,
                        );
                    }
                }
                cur = stay;
            }
            // still here after that many zero durations: on by a frame
            self.catch_up(&mut cur, lang)?;
            for h in cur {
                merge(&mut at[i + 1], h);
            }
        }
        Ok(at.pop().unwrap_or_default())
    }

    // -------------------------------------------------------------------- end of turn

    /// P(the speaker has finished) at the end of an encoder output; none without the head.
    pub fn finished(&mut self, e: &Encoded, lang: usize) -> Result<Option<f32>> {
        if self.head.is_none() || e.t == 0 {
            return Ok(None);
        }
        let mut g = Greedy {
            dec: self.start(lang)?,
            skip: 0,
            run: 0,
        };
        let toks = self.greedy(&e.proj, &mut g, lang, 0)?;
        if toks.iter().any(|t| t.id == crate::text::EOU_TOKEN) {
            // the head was trained on the text without the token
            g.dec = self.start(lang)?;
            for t in toks.iter().filter(|t| t.id != crate::text::EOU_TOKEN) {
                self.step(&mut g.dec, t.id, lang)?;
            }
        }
        let d = self.enc.dim;
        let n = e.t.min(HEAD_FRAMES);
        let mut enc = vec![0.0; (HEAD_FRAMES - n) * d];
        enc.extend(&e.enc[(e.t - n) * d..e.t * d]);
        let mask: Vec<f32> = (0..HEAD_FRAMES)
            .map(|i| if i < HEAD_FRAMES - n { f32::MIN } else { 0.0 })
            .collect();
        if self.head_net.is_none() {
            let head = self.head.as_ref().map(|h| h.build(&self.to));
            self.head_net = head.transpose()?;
        }
        let net = self.head_net.as_mut().expect("just made");
        let p = net.run(&[("enc", &enc), ("mask", &mask), ("dec", &g.dec.y)]);
        Ok(Some(p[0][0]))
    }
}

// ------------------------------------------------------------------------------ live

/// The streaming pass: audio in, tokens out chunk by chunk.
pub(crate) struct Stream {
    lang: usize,
    /// Samples from `audio0` on, feature frames from `feat0` on.
    audio: Vec<f32>,
    audio0: usize,
    feats: Vec<f32>,
    feat0: usize,
    nfeat: usize,
    chunks: usize,
    states: Inputs,
    /// Zapformer: the features of the sliding window.
    window: Vec<f32>,
    search: Greedy,
    /// The encoder's output, for tests.
    pub keep: Option<Vec<f32>>,
}

impl Stream {
    pub fn new(m: &mut Model, lang: usize) -> Result<Stream> {
        Ok(Stream {
            lang,
            audio: vec![],
            audio0: 0,
            feats: vec![],
            feat0: 0,
            nfeat: 0,
            chunks: 0,
            states: if m.enc.cached() {
                m.enc.states()
            } else {
                vec![]
            },
            window: vec![],
            search: Greedy {
                dec: m.start(lang)?,
                skip: 0,
                run: 0,
            },
            keep: None,
        })
    }

    /// Feature frames a chunk reads, and those it moves on by.
    fn sizes(m: &Model) -> (usize, usize) {
        (2 * m.enc.chunk + 13, 2 * m.enc.chunk)
    }

    /// The tokens of the chunks `x` completed.
    pub fn accept(&mut self, m: &mut Model, x: &[f32]) -> Result<Vec<Token>> {
        self.audio.extend_from_slice(x);
        let ready = Fbank::num_ready(self.audio0 + self.audio.len());
        self.take(m, ready)
    }

    /// The rest, with silence after it. A session does without: it decodes the end again.
    #[cfg(test)]
    pub fn finish(&mut self, m: &mut Model) -> Result<Vec<Token>> {
        let pad = vec![0.0; (Stream::sizes(m).0 * 160).max(16000)];
        let mut out = self.accept(m, &pad)?;
        let all = Fbank::num_frames(self.audio0 + self.audio.len());
        out.extend(self.take(m, all)?);
        Ok(out)
    }

    fn take(&mut self, m: &mut Model, ready: usize) -> Result<Vec<Token>> {
        if ready > self.nfeat {
            let f = m
                .fbank
                .frames_at(&self.audio, self.audio0, self.nfeat, ready);
            self.feats.extend(f);
            self.nfeat = ready;
        }
        let (win, step) = Stream::sizes(m);
        let mut out = Vec::new();
        while self.chunks * step + win <= self.nfeat {
            let s = (self.chunks * step - self.feat0) * BINS;
            let feats = self.feats[s..s + win * BINS].to_vec();
            out.extend(self.chunk(m, feats)?);
            self.chunks += 1;
        }
        // only what later frames and chunks read stays
        let f0 = self.chunks * step;
        if f0 > self.feat0 {
            self.feats.drain(..(f0 - self.feat0) * BINS);
            self.feat0 = f0;
        }
        let a0 = (self.nfeat * 160).saturating_sub(120);
        if a0 > self.audio0 {
            self.audio.drain(..a0 - self.audio0);
            self.audio0 = a0;
        }
        Ok(out)
    }

    fn chunk(&mut self, m: &mut Model, feats: Vec<f32>) -> Result<Vec<Token>> {
        let (win, step) = Stream::sizes(m);
        let out = m.enc.chunk / m.enc.out_ds;
        let (enc, proj) = if m.enc.cached() {
            let mut inputs = m.enc.live_keys(self.chunks * m.enc.chunk);
            inputs.push(("feats".into(), feats));
            inputs.push(("lang".into(), m.lang_enc[self.lang].clone()));
            if m.live.is_none() {
                m.live = Some(m.enc.live(&m.enc_proj, &m.to)?);
            }
            let net = m.live.as_mut().expect("just made");
            let mut all = refs(&inputs);
            all.extend(refs(&self.states));
            let mut r = net.run(&all).into_iter();
            let (enc, proj) = (r.next(), r.next());
            for ((_, old), new) in self.states.iter_mut().zip(r) {
                *old = new;
            }
            (enc.unwrap_or_default(), proj.unwrap_or_default())
        } else {
            // the last `left + chunk` frames once more, each seeing its own chunk
            let new = if self.window.is_empty() {
                0
            } else {
                win - step
            };
            self.window.extend(&feats[new * BINS..]);
            let most = (2 * (m.enc.left + m.enc.chunk) + 16) * BINS;
            self.window.drain(..self.window.len().saturating_sub(most));
            let t = m.length(&self.window);
            let e = m.encode_feats(&self.window, self.lang, true, t)?;
            let from = e.t.saturating_sub(out);
            let (d, j) = (m.enc.dim, m.enc_proj.n);
            (e.enc[from * d..].to_vec(), e.proj[from * j..].to_vec())
        };
        if let Some(k) = &mut self.keep {
            k.extend(enc);
        }
        m.greedy(&proj, &mut self.search, self.lang, self.chunks * out)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
