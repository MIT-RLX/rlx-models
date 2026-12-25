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

//! The checkpoint's tokenizer: BART's byte-level BPE (`tokenizer.json`, or
//! `vocab.json` with `merges.txt`), or mBART's unigram model
//! (`tokenizer.json` or `sentencepiece.bpe.model`) with language codes.

use crate::config::{BartConfig, Family};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::sentencepiece::SentencePiece;
use serde_json::Value;
use std::path::Path;
use tokenizers::models::bpe::BPE;
use tokenizers::models::unigram::Unigram;
use tokenizers::normalizers::{NormalizerWrapper, Precompiled, Replace, Strip};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
use tokenizers::{AddedToken, Tokenizer};

const BOS: &str = "<s>";
const PAD: &str = "<pad>";
const EOS: &str = "</s>";
const UNK: &str = "<unk>";
const MASK: &str = "<mask>";

/// Languages of the first mBART in vocabulary order; mBART-50 appends to them.
const MBART_LANGS: [&str; 25] = [
    "ar_AR", "cs_CZ", "de_DE", "en_XX", "es_XX", "et_EE", "fi_FI", "fr_XX", "gu_IN", "hi_IN",
    "it_IT", "ja_XX", "kk_KZ", "ko_KR", "lt_LT", "lv_LV", "my_MM", "ne_NP", "nl_XX", "ro_RO",
    "ru_RU", "si_LK", "tr_TR", "vi_VN", "zh_CN",
];
const MBART50_LANGS: [&str; 27] = [
    "af_ZA", "az_AZ", "bn_IN", "fa_IR", "he_IL", "hr_HR", "id_ID", "ka_GE", "km_KH", "mk_MK",
    "ml_IN", "mn_MN", "mr_IN", "pl_PL", "ps_AF", "pt_XX", "sv_SE", "sw_KE", "ta_IN", "te_IN",
    "th_TH", "tl_XX", "uk_UA", "ur_PK", "xh_ZA", "gl_ES", "sl_SI",
];

/// Where the special tokens go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// `<s> text </s>`, pairs as `<s> a </s></s> b </s>`.
    Bart,
    /// `text </s> language`.
    MBart,
    /// `language text </s>`.
    MBart50,
}

pub struct BartTokenizer {
    tk: Tokenizer,
    layout: Layout,
    bos: u32,
    eos: u32,
    /// Source language (mBART).
    lang: u32,
    max_len: usize,
    /// `clean_up_tokenization_spaces`: undo the space before punctuation.
    clean_up: bool,
}

fn json(path: &Path) -> Result<Value> {
    if !path.is_file() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&std::fs::read_to_string(path)?)
        .with_context(|| format!("bart: parsing {}", path.display()))
}

/// `vocab.json` and `merges.txt` as transformers' `RobertaTokenizer` builds
/// them. `lstrip`: `<mask>` swallows the space before it.
fn from_vocab(dir: &Path, lstrip: bool) -> Result<Tokenizer> {
    let (vocab, merges) = (dir.join("vocab.json"), dir.join("merges.txt"));
    ensure!(
        vocab.is_file() && merges.is_file(),
        "bart: no tokenizer.json, and no vocab.json with merges.txt in {}",
        dir.display()
    );
    let name = |p: &Path| p.to_str().map(str::to_string).context("non-UTF-8 path");
    let bpe = BPE::from_file(&name(&vocab)?, &name(&merges)?)
        .build()
        .map_err(|e| anyhow!("bart: {}: {e}", vocab.display()))?;
    let mut tk = Tokenizer::new(bpe);
    tk.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    tk.with_decoder(Some(ByteLevel::default()));
    add_specials(&mut tk, [BOS, PAD, EOS, UNK].map(|t| (t, false)))?;
    add_specials(&mut tk, [(MASK, lstrip)])?;
    Ok(tk)
}

fn add_specials<'a>(
    tk: &mut Tokenizer,
    tokens: impl IntoIterator<Item = (&'a str, bool)>,
) -> Result<()> {
    for (t, lstrip) in tokens {
        ensure!(
            tk.token_to_id(t).is_some(),
            "bart: {t} is not in the vocabulary"
        );
        tk.add_special_tokens(&[AddedToken::from(t, true).lstrip(lstrip)]);
    }
    Ok(())
}

/// fairseq's vocabulary over a SentencePiece unigram model: four special
/// tokens instead of its three, then the pieces, the languages and `<mask>`.
fn from_sentencepiece(path: &Path, vocab_size: usize) -> Result<Tokenizer> {
    let sp = SentencePiece::open(path)?;
    let base = sp.len() + 1;
    let langs: Vec<&str> = match vocab_size.checked_sub(base + 1) {
        Some(0) => Vec::new(),
        Some(25) => MBART_LANGS.to_vec(),
        Some(52) => [&MBART_LANGS[..], &MBART50_LANGS[..]].concat(),
        _ => bail!(
            "bart: {} has {} pieces, which with 0, 25 or 52 languages does not make a vocabulary of {vocab_size}",
            path.display(),
            sp.len()
        ),
    };
    let mut vocab: Vec<(String, f64)> = [BOS, PAD, EOS, UNK].map(|t| (t.to_string(), 0.0)).into();
    vocab.extend(
        sp.pieces()[3..]
            .iter()
            .map(|p| (p.piece.clone(), p.score as f64)),
    );
    vocab.extend(langs.iter().map(|l| (l.to_string(), 0.0)));
    vocab.push((MASK.to_string(), 0.0));
    let err = |e: tokenizers::Error| anyhow!("bart: {}: {e}", path.display());
    let mut tk = Tokenizer::new(Unigram::from(vocab, Some(3), false).map_err(err)?);

    let mut steps: Vec<NormalizerWrapper> = Vec::new();
    let charsmap = &sp.normalizer_spec().precompiled_charsmap;
    if !charsmap.is_empty() {
        let map = Precompiled::from(charsmap).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        steps.push(map.into());
    }
    // The later classes split at whitespace instead of collapsing it.
    let split_words = langs.len() != 52;
    if !split_words {
        steps.push(Strip::new(false, true).into());
        let runs = tokenizers::normalizers::replace::ReplacePattern::Regex(" {2,}".into());
        steps.push(Replace::new(runs, " ").map_err(err)?.into());
    }
    tk.with_normalizer(Some(tokenizers::normalizers::Sequence::new(steps)));
    let metaspace = Metaspace::new('▁', PrependScheme::Always, true);
    let mut pre: Vec<PreTokenizerWrapper> = Vec::new();
    if split_words {
        pre.push(WhitespaceSplit.into());
    }
    pre.push(metaspace.clone().into());
    tk.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::sequence::Sequence::new(
        pre,
    )));
    tk.with_decoder(Some(metaspace));
    let all = [BOS, PAD, EOS, UNK, MASK].into_iter().chain(langs);
    add_specials(&mut tk, all.map(|t| (t, false)))?;
    Ok(tk)
}

impl BartTokenizer {
    /// Load from a model directory. mBART starts out with English as the
    /// source language, as in transformers.
    pub fn load(dir: &Path, cfg: &BartConfig) -> Result<Self> {
        let config = json(&dir.join("tokenizer_config.json"))?;
        let file = dir.join("tokenizer.json");
        let mut tk = if file.is_file() {
            Tokenizer::from_file(&file).map_err(|e| anyhow!("bart: {}: {e}", file.display()))?
        } else if cfg.family == Family::MBart {
            let spm = dir.join("sentencepiece.bpe.model");
            ensure!(
                spm.is_file(),
                "bart: no tokenizer.json or sentencepiece.bpe.model in {}",
                dir.display()
            );
            from_sentencepiece(&spm, cfg.vocab_size)?
        } else {
            let map = json(&dir.join("special_tokens_map.json"))?;
            let lstrip = [&map, &config]
                .iter()
                .any(|v| v["mask_token"]["lstrip"] == true);
            from_vocab(dir, lstrip)?
        };
        // Truncation, padding and the special tokens are applied here.
        tk.with_padding(None);
        tk.with_truncation(None)
            .map_err(|e| anyhow!("bart: tokenizer: {e}"))?;
        let id = |t: &str| {
            tk.token_to_id(t)
                .with_context(|| format!("bart: the tokenizer has no {t}"))
        };
        let layout = if tk.token_to_id(MBART50_LANGS[26]).is_some() {
            Layout::MBart50
        } else if tk.token_to_id("en_XX").is_some() {
            Layout::MBart
        } else {
            Layout::Bart
        };
        let max_len = config["model_max_length"].as_f64().unwrap_or(f64::MAX);
        Ok(Self {
            layout,
            bos: id(BOS)?,
            eos: id(EOS)?,
            lang: tk.token_to_id("en_XX").unwrap_or_default(),
            // Saturates for the 1e30 that means "unlimited".
            max_len: max_len as usize,
            clean_up: config["clean_up_tokenization_spaces"] == true,
            tk,
        })
    }

    /// `model_max_length` of the tokenizer config; huge when there is none.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Whether the vocabulary has language codes (mBART).
    pub fn has_languages(&self) -> bool {
        self.layout != Layout::Bart
    }

    /// Whether the target language goes into `forced_bos_token_id` (mBART-50)
    /// rather than `decoder_start_token_id` (the first mBART).
    pub fn target_is_forced_bos(&self) -> bool {
        self.layout == Layout::MBart50
    }

    /// Token id of a language code such as `ro_RO`.
    pub fn lang_id(&self, code: &str) -> Result<u32> {
        ensure!(
            self.has_languages(),
            "bart: this checkpoint has no language codes"
        );
        let mut known: Vec<&str> = MBART_LANGS.to_vec();
        if self.layout == Layout::MBart50 {
            known.extend(MBART50_LANGS);
        }
        known
            .contains(&code)
            .then(|| self.tk.token_to_id(code))
            .flatten()
            .with_context(|| format!("bart: unknown language {code:?} (one of {known:?})"))
    }

    /// Language of the texts given to [`Self::encode`] from now on.
    pub fn set_source_language(&mut self, code: &str) -> Result<()> {
        self.lang = self.lang_id(code)?;
        Ok(())
    }

    fn body(&self, text: &str) -> Result<Vec<u32>> {
        let e = self.tk.encode(text, false);
        Ok(e.map_err(|e| anyhow!("bart: tokenizing: {e}"))?
            .get_ids()
            .to_vec())
    }

    /// Token ids of `text` with the special tokens the model expects.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_truncated(text, usize::MAX)
    }

    /// [`Self::encode`], cutting the end of the text to fit `max_len` tokens
    /// in all.
    pub fn encode_truncated(&self, text: &str, max_len: usize) -> Result<Vec<u32>> {
        ensure!(max_len > 2, "bart: no room for text in {max_len} tokens");
        let (before, after): (&[u32], &[u32]) = match self.layout {
            Layout::Bart => (&[self.bos], &[self.eos]),
            Layout::MBart => (&[], &[self.eos, self.lang]),
            Layout::MBart50 => (&[self.lang], &[self.eos]),
        };
        let body = self.body(text)?;
        let body = &body[..body.len().min(max_len - 2)];
        Ok([before, body, after].concat())
    }

    /// `<s> premise </s></s> hypothesis </s>`. When that is over `max_len`
    /// tokens the premise is cut, never the hypothesis.
    pub fn encode_pair(&self, premise: &str, hypothesis: &str, max_len: usize) -> Result<Vec<u32>> {
        ensure!(
            self.layout == Layout::Bart,
            "bart: pairs are not supported for mBART tokenizers"
        );
        let (a, b) = (self.body(premise)?, self.body(hypothesis)?);
        let room = max_len
            .checked_sub(b.len() + 4)
            .with_context(|| format!("bart: the hypothesis alone is over {max_len} tokens"))?;
        let a = &a[..a.len().min(room)];
        let (bos, eos) = (self.bos, self.eos);
        Ok([&[bos], a, &[eos, eos], &b, &[eos]].concat())
    }

    /// Text of `ids`, special tokens dropped.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let text = self
            .tk
            .decode(ids, true)
            .map_err(|e| anyhow!("bart: decoding: {e}"))?;
        if !self.clean_up {
            return Ok(text);
        }
        // `clean_up_tokenization`, in its order.
        Ok([
            (" .", "."),
            (" ?", "?"),
            (" !", "!"),
            (" ,", ","),
            (" ' ", "'"),
            (" n't", "n't"),
            (" 'm", "'m"),
            (" 's", "'s"),
            (" 've", "'ve"),
            (" 're", "'re"),
        ]
        .iter()
        .fold(text, |t, (from, to)| t.replace(from, to)))
    }
}
