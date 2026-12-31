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

//! Prompts to UMT5-XXL states: text cleaning, tokenizer and encoder.
//!
//! The encoder is run in groups of layers: a group is read, compiled, applied
//! to every prompt and dropped, so its weights are never all in memory. Only
//! real tokens are encoded; a masked pad token cannot change them.

use anyhow::{Context, Result, ensure};
use rlx_core::sentencepiece::SentencePiece;
use rlx_gguf::{GgufFile, MetaValue};
use rlx_ir::HirGraphExt;
use rlx_ir::op::{MaskKind, Op};
use rlx_runtime::Device;
use rlx_t5::T5Config;
use rlx_t5::bias::{MASKED, encoder_bias};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

use crate::config::TEXT_LEN;
use crate::graph::{Builder, Node, run};
use crate::weights::Store;

/// Names of U+00A0 to U+00FF. HTML reads most of them without a semicolon.
const LATIN1: &str = "nbsp iexcl cent pound curren yen brvbar sect uml copy ordf laquo not shy reg \
    macr deg plusmn sup2 sup3 acute micro para middot cedil sup1 ordm raquo frac14 frac12 frac34 \
    iquest Agrave Aacute Acirc Atilde Auml Aring AElig Ccedil Egrave Eacute Ecirc Euml Igrave \
    Iacute Icirc Iuml ETH Ntilde Ograve Oacute Ocirc Otilde Ouml times Oslash Ugrave Uacute Ucirc \
    Uuml Yacute THORN szlig agrave aacute acirc atilde auml aring aelig ccedil egrave eacute ecirc \
    euml igrave iacute icirc iuml eth ntilde ograve oacute ocirc otilde ouml divide oslash ugrave \
    uacute ucirc uuml yacute thorn yuml";

const NAMED: [(&str, char); 5] = [
    ("quot", '"'),
    ("amp", '&'),
    ("lt", '<'),
    ("gt", '>'),
    ("QUOT", '"'),
];

/// Names that need their semicolon.
const NAMED_STRICT: [(&str, char); 16] = [
    ("apos", '\''),
    ("ndash", '\u{2013}'),
    ("mdash", '\u{2014}'),
    ("lsquo", '\u{2018}'),
    ("rsquo", '\u{2019}'),
    ("sbquo", '\u{201A}'),
    ("ldquo", '\u{201C}'),
    ("rdquo", '\u{201D}'),
    ("bdquo", '\u{201E}'),
    ("bull", '\u{2022}'),
    ("hellip", '\u{2026}'),
    ("prime", '\u{2032}'),
    ("euro", '\u{20AC}'),
    ("trade", '\u{2122}'),
    ("minus", '\u{2212}'),
    ("ensp", '\u{2002}'),
];

/// What Windows-1252 has at 0x80 to 0x9F, which HTML gives those references.
const CP1252: [u32; 32] = [
    0x20AC, 0x81, 0x201A, 0x192, 0x201E, 0x2026, 0x2020, 0x2021, 0x2C6, 0x2030, 0x160, 0x2039,
    0x152, 0x8D, 0x17D, 0x8F, 0x90, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x2DC,
    0x2122, 0x161, 0x203A, 0x153, 0x9D, 0x17E, 0x178,
];

fn latin1(name: &str) -> Option<char> {
    let i = LATIN1.split_whitespace().position(|n| n == name)?;
    char::from_u32(0xA0 + i as u32)
}

fn numeric_reference(n: u32) -> Option<char> {
    match n {
        0 => Some('\u{FFFD}'),
        0x80..=0x9F => char::from_u32(CP1252[n as usize - 0x80]),
        0x1..=0x8 | 0xB | 0xE..=0x1F | 0x7F | 0xFDD0..=0xFDEF => None,
        n if n <= 0x10_FFFF && n & 0xFFFE == 0xFFFE => None,
        n => Some(char::from_u32(n).unwrap_or('\u{FFFD}')),
    }
}

/// The text of the reference at the start of `s` (after `&`) and the bytes it
/// spans.
fn reference(s: &str) -> Option<(Option<char>, usize)> {
    if let Some(r) = s.strip_prefix('#') {
        let (digits, radix, skip) = match r.strip_prefix(['x', 'X']) {
            Some(h) => (h, 16, 2),
            None => (r, 10, 1),
        };
        let len = digits
            .bytes()
            .take_while(|b| (*b as char).is_digit(radix))
            .count();
        if len == 0 {
            return None;
        }
        let n = u32::from_str_radix(&digits[..len], radix).unwrap_or(u32::MAX);
        let end = skip + len;
        return Some((
            numeric_reference(n),
            end + usize::from(s[end..].starts_with(';')),
        ));
    }
    let len = s
        .bytes()
        .take(32)
        .take_while(u8::is_ascii_alphanumeric)
        .count();
    let find = |name: &str| {
        let hit = NAMED.iter().find(|(n, _)| *n == name).map(|(_, c)| *c);
        hit.or_else(|| latin1(name))
    };
    if s[len..].starts_with(';') {
        let strict = NAMED_STRICT.iter().find(|(n, _)| *n == &s[..len]);
        if let Some(c) = find(&s[..len]).or(strict.map(|(_, c)| *c)) {
            return Some((Some(c), len + 1));
        }
    }
    (2..=len)
        .rev()
        .find_map(|n| find(&s[..n]).map(|c| (Some(c), n)))
}

/// Python's `html.unescape` for numeric, Latin-1 and the common named
/// references.
fn unescape(s: &str) -> Cow<'_, str> {
    if !s.contains('&') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        match reference(rest) {
            Some((c, n)) => {
                out.extend(c);
                rest = &rest[n..];
            }
            None => out.push('&'),
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// Drop `ESC [ digits letter` terminal sequences.
fn strip_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find("\u{1b}[") {
        let tail = &rest[at + 2..];
        let n = tail
            .bytes()
            .take_while(|b| b.is_ascii_digit() || *b == b';')
            .count();
        if tail.as_bytes().get(n).is_some_and(u8::is_ascii_alphabetic) {
            out.push_str(&rest[..at]);
            rest = &tail[n + 1..];
        } else {
            out.push_str(&rest[..at + 2]);
            rest = tail;
        }
    }
    out + rest
}

/// One round of ftfy's fixes, without the repair of wrongly decoded text.
fn fix(s: &str, html: bool) -> String {
    let s = if html { unescape(s) } else { Cow::Borrowed(s) };
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        // Windows-1252 bytes read as Latin-1.
        let c = match c {
            '\u{80}'..='\u{9F}' => char::from_u32(CP1252[c as usize - 0x80]).unwrap_or(c),
            c => c,
        };
        let spelled = match c {
            'Ĳ' => "IJ",
            'ĳ' => "ij",
            'ŉ' => "ʼn",
            'Ǳ' => "DZ",
            'ǲ' => "Dz",
            'ǳ' => "dz",
            'Ǆ' => "DŽ",
            'ǅ' => "Dž",
            'ǆ' => "dž",
            'Ǉ' => "LJ",
            'ǈ' => "Lj",
            'ǉ' => "lj",
            'Ǌ' => "NJ",
            'ǋ' => "Nj",
            'ǌ' => "nj",
            'ﬀ' => "ff",
            'ﬁ' => "fi",
            'ﬂ' => "fl",
            'ﬃ' => "ffi",
            'ﬄ' => "ffl",
            'ﬅ' => "ſt",
            'ﬆ' => "st",
            _ => "",
        };
        match c {
            _ if !spelled.is_empty() => out.push_str(spelled),
            '\u{3000}' => out.push(' '),
            '\u{FF01}'..='\u{FFEF}' => out.extend(std::iter::once(c).nfkc()),
            _ => out.push(c),
        }
    }
    let out: String = out
        .chars()
        .map(|c| match c {
            '\u{02BC}' | '\u{2018}'..='\u{201B}' => '\'',
            '\u{201C}'..='\u{201F}' => '"',
            c => c,
        })
        .collect();
    let out = out
        .replace("\r\n", "\n")
        .replace(['\r', '\u{2028}', '\u{2029}'], "\n");
    strip_escapes(&out)
        .chars()
        .filter(|c| {
            !matches!(c, '\0'..='\u{8}' | '\u{B}' | '\u{E}'..='\u{1F}' | '\u{7F}'
                | '\u{206A}'..='\u{206F}' | '\u{FFF9}'..='\u{FFFC}' | '\u{FEFF}')
        })
        .nfc()
        .collect()
}

/// Rounds of [`fix`] on a line. Each removes one level of nested escapes, so
/// without a bound the time grows with the square of the prompt.
const MAX_ROUNDS: usize = 32;

/// `WanPipeline.prompt_clean`: ftfy, two rounds of HTML unescaping, and runs of
/// whitespace to single spaces. Mojibake is left as it is.
pub fn clean(prompt: &str) -> String {
    let mut text = String::with_capacity(prompt.len());
    // Text with a tag in it is taken for HTML and keeps its references.
    let mut html = true;
    for line in prompt.split_inclusive('\n') {
        html &= !line.contains('<');
        let mut line = line.to_string();
        for _ in 0..MAX_ROUNDS {
            let next = fix(&line, html);
            if next == line {
                break;
            }
            line = next;
        }
        text.push_str(&line);
    }
    let text = unescape(&text).into_owned();
    let text = unescape(&text);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// UMT5's SentencePiece model.
pub struct Tokenizer {
    sp: SentencePiece,
    eos: u32,
}

impl Tokenizer {
    fn new(sp: SentencePiece) -> Result<Self> {
        let eos = sp.eos_id().context("the tokenizer has no </s>")?;
        Ok(Self { sp, eos })
    }

    /// `spiece.model`, `tokenizer.json` or a directory with one of them.
    pub fn open(path: &Path) -> Result<Self> {
        if !path.is_dir() {
            return Self::new(SentencePiece::open(path)?);
        }
        let file = ["spiece.model", "tokenizer.json"]
            .iter()
            .map(|f| path.join(f))
            .find(|p| p.is_file())
            .with_context(|| format!("{} has no spiece.model or tokenizer.json", path.display()))?;
        Self::new(SentencePiece::open(file)?)
    }

    /// The tokenizer an encoder file carries: Comfy-Org's `spiece_model` tensor
    /// or a GGUF vocabulary.
    pub fn embedded(store: &Store) -> Result<Self> {
        if let Some(model) = store.blob("spiece_model") {
            return Self::new(SentencePiece::from_bytes(model)?);
        }
        let g = store
            .gguf()
            .filter(|g| g.metadata.contains_key("tokenizer.ggml.tokens"));
        let g = g.with_context(|| {
            format!(
                "{} carries no tokenizer; give spiece.model or tokenizer.json",
                store.path().display()
            )
        })?;
        Self::new(SentencePiece::from_bytes(&model_proto(g)?)?)
    }

    /// Token ids of a cleaned prompt, `</s>` last, at most [`TEXT_LEN`].
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self.sp.encode(text);
        ids.truncate(TEXT_LEN - 1);
        ids.push(self.eos);
        ids
    }

    pub fn vocab_size(&self) -> usize {
        self.sp.len()
    }
}

/// A protobuf field of wire type 2.
fn field(out: &mut Vec<u8>, number: u8, bytes: &[u8]) {
    out.push(number << 3 | 2);
    let mut n = bytes.len();
    while n >= 0x80 {
        out.push(n as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
    out.extend_from_slice(bytes);
}

/// The SentencePiece model a GGUF vocabulary was made from. UMT5 has no
/// normalization table; one that is there is used.
fn model_proto(g: &GgufFile) -> Result<Vec<u8>> {
    let list = |key: &str| {
        g.metadata
            .get(key)
            .and_then(MetaValue::as_array)
            .with_context(|| format!("GGUF tokenizer: no `{key}` list"))
    };
    let kind = g
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(MetaValue::as_str);
    ensure!(
        kind == Some("t5"),
        "GGUF tokenizer: model {kind:?} is not the unigram `t5`"
    );
    let tokens = list("tokenizer.ggml.tokens")?;
    let scores = list("tokenizer.ggml.scores")?;
    let types = list("tokenizer.ggml.token_type")?;
    ensure!(
        tokens.len() == scores.len() && tokens.len() == types.len(),
        "GGUF tokenizer: {} tokens, {} scores, {} types",
        tokens.len(),
        scores.len(),
        types.len()
    );
    let mut out = Vec::new();
    for ((token, score), kind) in tokens.iter().zip(scores).zip(types) {
        let token = token
            .as_str()
            .context("GGUF tokenizer: a token is not text")?;
        let MetaValue::F32(score) = score else {
            anyhow::bail!("GGUF tokenizer: a score is not f32");
        };
        let kind = kind
            .as_u32()
            .filter(|k| (1..=6).contains(k))
            .context("GGUF tokenizer: a token type is not 1 to 6")?;
        let mut piece = Vec::with_capacity(token.len() + 12);
        field(&mut piece, 1, token.as_bytes());
        piece.push(2 << 3 | 5);
        piece.extend(score.to_le_bytes());
        piece.extend([3 << 3, kind as u8]);
        field(&mut out, 1, &piece);
    }
    // TrainerSpec: model_type unigram, and byte_fallback (field 35) for a
    // vocabulary with byte pieces.
    let bytes = types.iter().any(|t| t.as_u32() == Some(6));
    field(&mut out, 2, &[3 << 3, 1, 0x98, 0x02, u8::from(bytes)]);
    let table: Option<Vec<u8>> = g
        .metadata
        .get("tokenizer.ggml.precompiled_charsmap")
        .and_then(MetaValue::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u32().map(|b| b as u8))
                .collect()
        });
    // NormalizerSpec: add_dummy_prefix, no remove_extra_whitespaces, escape.
    let mut normalizer = vec![3 << 3, 1, 4 << 3, 0, 5 << 3, 1];
    if let Some(t) = &table {
        field(&mut normalizer, 2, t);
    }
    field(&mut out, 3, &normalizer);
    Ok(out)
}

/// The UMT5 encoder's configuration, from its tensor shapes; `config.json`
/// beside them, if there, must agree and adds the values shapes do not show.
pub fn encoder_config(store: &Store) -> Result<T5Config> {
    let ix = store.index();
    let matrix = |name: &str| -> Result<(usize, usize)> {
        match *ix.shape(name)? {
            [a, b] => Ok((a, b)),
            ref s => anyhow::bail!("`{name}` has shape {s:?}, expected a matrix"),
        }
    };
    let (vocab, d_model) = matrix("shared.weight")?;
    let layer = "encoder.block.0.layer";
    let table = matrix(&format!(
        "{layer}.0.SelfAttention.relative_attention_bias.weight"
    ));
    let (buckets, heads) = table.context("not a UMT5 encoder")?;
    let (inner, _) = matrix(&format!("{layer}.0.SelfAttention.q.weight"))?;
    let (d_ff, _) = matrix(&format!("{layer}.1.DenseReluDense.wi_0.weight"))?;
    let layers = ix.layers("encoder.block.")?;
    ensure!(
        heads > 0 && inner % heads == 0,
        "{inner} query channels do not divide into {heads} heads"
    );
    let inferred = T5Config::from_json(
        &serde_json::json!({
            "model_type": "umt5", "vocab_size": vocab, "d_model": d_model, "d_kv": inner / heads,
            "d_ff": d_ff, "num_layers": layers, "num_heads": heads,
            "relative_attention_num_buckets": buckets, "relative_attention_max_distance": 128,
            "layer_norm_epsilon": 1e-6, "feed_forward_proj": "gated-gelu"
        })
        .to_string(),
    )?;
    let path = store.path().join("config.json");
    if !path.is_file() {
        return Ok(inferred);
    }
    let cfg = T5Config::from_file(&path)?;
    ensure!(
        cfg.family == rlx_t5::Family::Umt5 && cfg.gated && cfg.act == rlx_t5::Act::GeluNew,
        "{} is not a UMT5 configuration",
        path.display()
    );
    let key = |c: &T5Config| {
        [
            c.vocab_size,
            c.d_model,
            c.d_kv,
            c.d_ff,
            c.num_layers,
            c.num_heads,
            c.relative_attention_num_buckets,
        ]
    };
    ensure!(
        key(&cfg) == key(&inferred),
        "{} says {:?}, the tensors {:?}",
        path.display(),
        key(&cfg),
        key(&inferred)
    );
    Ok(cfg)
}

const NORM: [&str; 2] = ["layer.0.layer_norm", "layer.1.layer_norm"];

/// Every tensor of the encoder with its shape.
pub fn encoder_tensors(cfg: &T5Config) -> BTreeMap<String, Vec<usize>> {
    let (d, inner) = (cfg.d_model, cfg.d_kv * cfg.num_heads);
    let mut t = BTreeMap::new();
    t.insert("shared.weight".to_string(), vec![cfg.vocab_size, d]);
    t.insert("encoder.final_layer_norm.weight".to_string(), vec![d]);
    for i in 0..cfg.num_layers {
        let p = format!("encoder.block.{i}");
        let a = format!("{p}.layer.0.SelfAttention");
        let f = format!("{p}.layer.1.DenseReluDense");
        for n in ["q", "k", "v"] {
            t.insert(format!("{a}.{n}.weight"), vec![inner, d]);
        }
        t.insert(format!("{a}.o.weight"), vec![d, inner]);
        t.insert(
            format!("{a}.relative_attention_bias.weight"),
            vec![cfg.relative_attention_num_buckets, cfg.num_heads],
        );
        for n in ["wi_0", "wi_1"] {
            t.insert(format!("{f}.{n}.weight"), vec![cfg.d_ff, d]);
        }
        t.insert(format!("{f}.wo.weight"), vec![d, cfg.d_ff]);
        for n in NORM {
            t.insert(format!("{p}.{n}.weight"), vec![d]);
        }
    }
    t
}

struct Net<'a, 'c> {
    b: Builder<'a>,
    cfg: &'c T5Config,
    len: usize,
    zero: Node,
}

impl Net<'_, '_> {
    fn norm(&mut self, x: Node, key: &str) -> Result<Node> {
        let gamma = self
            .b
            .weight(&format!("{key}.weight"), &[self.cfg.d_model])?;
        let (zero, eps) = (self.zero, self.cfg.layer_norm_epsilon);
        Ok(self.b.g().rms_norm(x, gamma, zero, eps))
    }

    fn layer(&mut self, i: usize, x: Node) -> Result<Node> {
        let (heads, kv, len) = (self.cfg.num_heads, self.cfg.d_kv, self.len);
        let p = format!("encoder.block.{i}");
        let a = format!("{p}.layer.0.SelfAttention");
        let f = format!("{p}.layer.1.DenseReluDense");
        let bias = self.b.input(&format!("bias{i}"), &[1, heads, len, len]);

        let h = self.norm(x, &format!("{p}.{}", NORM[0]))?;
        let q = self.b.matmul(h, &format!("{a}.q"))?;
        let k = self.b.matmul(h, &format!("{a}.k"))?;
        let v = self.b.matmul(h, &format!("{a}.v"))?;
        let op = Op::Attention {
            num_heads: heads,
            head_dim: kv,
            v_head_dim: None,
            mask_kind: MaskKind::Bias,
            // T5 does not divide the scores by sqrt(d_kv).
            score_scale: Some(1.0),
            attn_logit_softcap: None,
        };
        let h = {
            let mut g = self.b.g();
            let shape = g.shape(q).clone();
            g.add_node(op, vec![q, k, v, bias], shape)
        };
        let h = self.b.matmul(h, &format!("{a}.o"))?;
        let x = self.b.g().add(x, h);

        let h = self.norm(x, &format!("{p}.{}", NORM[1]))?;
        let gate = self.b.matmul(h, &format!("{f}.wi_0"))?;
        let up = self.b.matmul(h, &format!("{f}.wi_1"))?;
        let h = {
            let mut g = self.b.g();
            let gate = g.gelu_approx(gate);
            g.mul(gate, up)
        };
        let h = self.b.matmul(h, &format!("{f}.wo"))?;
        Ok(self.b.g().add(x, h))
    }
}

/// Encode each prompt's ids to `[512, d_model]`, zero past its last token.
/// `max_bytes` bounds the stored weights held at once (one layer at least).
pub fn encode(
    store: &Store,
    cfg: &T5Config,
    prompts: &[Vec<u32>],
    device: Device,
    max_bytes: usize,
) -> Result<Vec<Vec<f32>>> {
    store.index().expect(&encoder_tensors(cfg))?;
    let len = prompts.iter().map(Vec::len).max().unwrap_or(0);
    ensure!(
        prompts.iter().all(|p| (1..=TEXT_LEN).contains(&p.len())),
        "a prompt must have 1 to {TEXT_LEN} tokens"
    );
    let d = cfg.d_model;
    let mut hidden = prompts
        .iter()
        .map(|ids| {
            let mut x = store.rows("shared.weight", ids)?;
            x.resize(len * d, 0.0);
            Ok(x)
        })
        .collect::<Result<Vec<_>>>()?;

    let layer_bytes = |i: usize| -> usize {
        let prefix = format!("encoder.block.{i}.");
        let of = store.index().tensors.range(prefix.clone()..);
        of.take_while(|(k, _)| k.starts_with(&prefix))
            .map(|(k, _)| store.stored_bytes(k))
            .sum()
    };
    let mut from = 0;
    while from < cfg.num_layers {
        let mut to = from + 1;
        let mut used = layer_bytes(from);
        while to < cfg.num_layers && used + layer_bytes(to) <= max_bytes {
            used += layer_bytes(to);
            to += 1;
        }
        let mut b = Builder::new("umt5_layers", store);
        let mut x = b.input("x", &[1, len, d]);
        let zero = b.value("zero", vec![0.0; d], &[d]);
        let mut n = Net { b, cfg, len, zero };
        for i in from..to {
            x = n.layer(i, x)?;
        }
        if to == cfg.num_layers {
            x = n.norm(x, "encoder.final_layer_norm")?;
        }
        let mut graph = n.b.compile(vec![x], device)?;

        let mut biases = Vec::new();
        for i in from..to {
            let key =
                format!("encoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight");
            biases.push((
                format!("bias{i}"),
                encoder_bias(cfg, &store.load(&key)?, len),
            ));
        }
        for (ids, x) in prompts.iter().zip(&mut hidden) {
            let own;
            let mine = if ids.len() == len {
                &biases
            } else {
                own = biases
                    .iter()
                    .map(|(name, b)| (name.clone(), hide_keys(b, len, ids.len())))
                    .collect();
                &own
            };
            let mut inputs = vec![("x", x.as_slice())];
            inputs.extend(mine.iter().map(|(n, b)| (n.as_str(), b.as_slice())));
            let out = run(&mut graph, &inputs)?;
            *x = out.into_iter().next().context("no encoder output")?;
        }
        from = to;
    }
    for (ids, x) in prompts.iter().zip(&mut hidden) {
        x.truncate(ids.len() * d);
        ensure!(
            x.iter().all(|v| v.is_finite()),
            "the text encoder produced non-finite values"
        );
        x.resize(TEXT_LEN * d, 0.0);
    }
    Ok(hidden)
}

/// `bias` with the keys from `real` on masked.
fn hide_keys(bias: &[f32], len: usize, real: usize) -> Vec<f32> {
    let mut out = bias.to_vec();
    for row in out.chunks_mut(len) {
        row[real..].fill(MASKED);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected strings are the output of diffusers' `prompt_clean` with ftfy 6.3.1.
    #[test]
    fn prompts_are_cleaned_like_the_reference() {
        for (from, to) in [
            ("  a\t cat \n\n runs ", "a cat runs"),
            ("\u{201C}Hi\u{201D} it\u{2019}s ﬁne", "\"Hi\" it's fine"),
            ("ＦＵＬＬ　width！", "FULL width!"),
            ("a &amp; b &lt;i&gt;", "a & b <i>"),
            ("&amp;amp;amp; x", "& x"),
            ("caf&eacute; cafe\u{301}", "caf\u{e9} caf\u{e9}"),
            ("&#x41;&#66;&notit; &unknown;", "AB\u{ac}it; &unknown;"),
            ("red\u{1b}[31m text\u{0}\u{feff}", "red text"),
            ("一只猫，走路。", "一只猫,走路。"),
            ("ĳs Ǆ İ ß", "ijs DŽ İ ß"),
            ("", ""),
            ("&", "&"),
            ("a\u{85}b", "a…b"),
            ("&rsquo;x&rdquo;", "'x\""),
            ("<b> &rsquo;x", "<b> \u{2019}x"),
            ("&#150; &#0; &#x110000;", "\u{2013} \u{fffd} \u{fffd}"),
            (
                "1 < 2 &amp; \u{201C}3\u{201D}\nnext &ldquo;",
                "1 < 2 & \"3\" next \u{201C}",
            ),
            ("&quot;&copy2&frac12;", "\"\u{a9}2\u{bd}"),
        ] {
            assert_eq!(clean(from), to, "{from:?}");
        }
    }

    /// One level per round, and two at the end.
    #[test]
    fn nested_escapes_take_a_bounded_time() {
        let deep = |n: usize| format!("&{}", "amp;".repeat(n));
        assert_eq!(clean(&deep(MAX_ROUNDS)), "&");
        assert_eq!(clean(&deep(1000)), deep(1000 - MAX_ROUNDS - 2));
    }

    #[test]
    fn masked_keys_are_the_last_columns() {
        assert_eq!(
            hide_keys(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], 3, 2),
            [1.0, 2.0, MASKED, 4.0, 5.0, MASKED, 7.0, 8.0, MASKED]
        );
    }
}
