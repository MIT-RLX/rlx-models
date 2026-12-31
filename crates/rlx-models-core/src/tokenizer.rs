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

//! Text tokenizers for language models: a HuggingFace `tokenizer.json`
//! beside the weights, or the byte-level BPE embedded in a GGUF's metadata
//! (`tokenizer.ggml.{tokens, merges, token_type, pre}`) — GPT-2, Qwen, LFM2 /
//! LFM3, Llama 3 and other byte-level vocabularies. Parsed once per path and
//! cached. The functions that need the `tokenizers` crate are behind this
//! crate's `tokenizer` feature; without it they return an error.

// `Context` is only in scope for the `.with_context` calls inside the gated
// loaders below, so it is unused — and a hard error under `-D warnings` — in
// the default build.
#[cfg(feature = "tokenizer")]
use anyhow::Context;
use anyhow::Result;
use std::path::{Path, PathBuf};

/// Resolve a tokenizer path: explicit `--tokenizer`, sibling of the
/// GGUF weights, or `tokenizer.json` in the weights directory.
pub fn resolve_tokenizer_path(weights: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if weights.is_dir() {
        let in_dir = weights.join("tokenizer.json");
        if in_dir.is_file() {
            return Some(in_dir);
        }
    }
    let sibling = weights.with_extension("tokenizer.json");
    if sibling.is_file() {
        return Some(sibling);
    }
    weights
        .parent()
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.is_file())
}

/// Path-keyed cache of parsed tokenizers. Building a `tokenizers::Tokenizer`
/// means reading + parsing a multi-MB `tokenizer.json` (or rebuilding a BPE from
/// GGUF metadata). Streaming decode calls the detokenizer **once per generated
/// token**, so doing that per call dominated decode latency (device-independent,
/// ~10-50×). Cache it so the parse happens once per file.
#[cfg(feature = "tokenizer")]
pub fn cached_tokenizer(
    key: &Path,
    build: impl FnOnce() -> Result<tokenizers::Tokenizer>,
) -> Result<std::sync::Arc<tokenizers::Tokenizer>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<tokenizers::Tokenizer>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(tok) = cache.lock().unwrap().get(key) {
        return Ok(tok.clone());
    }
    let tok = Arc::new(build()?);
    cache.lock().unwrap().insert(key.to_path_buf(), tok.clone());
    Ok(tok)
}

/// Encode `text` to token ids using a HuggingFace tokenizer file.
#[cfg(feature = "tokenizer")]
pub fn encode_prompt(tokenizer_path: &Path, text: &str) -> Result<Vec<u32>> {
    let tok = cached_tokenizer(tokenizer_path, || {
        let data = std::fs::read_to_string(tokenizer_path)
            .with_context(|| format!("read tokenizer {}", tokenizer_path.display()))?;
        tokenizers::Tokenizer::from_bytes(data.as_bytes())
            .map_err(|e| anyhow::anyhow!("parse tokenizer.json: {e}"))
    })?;
    let enc = tok
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

#[cfg(not(feature = "tokenizer"))]
pub fn encode_prompt(_tokenizer_path: &Path, _text: &str) -> Result<Vec<u32>> {
    anyhow::bail!("tokenizer support not compiled in — rebuild with feature `tokenizer`")
}

/// Encode with an optional explicit path; falls back to GGUF
/// embedded vocab via [`encode_prompt_from_gguf`] when no
/// `tokenizer.json` is found.
pub fn encode_prompt_auto(weights: &Path, explicit: Option<&Path>, text: &str) -> Result<Vec<u32>> {
    if let Some(path) = resolve_tokenizer_path(weights, explicit) {
        return encode_prompt(&path, text);
    }
    let is_gguf = weights
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false);
    if is_gguf {
        return encode_prompt_from_gguf(weights, text);
    }
    anyhow::bail!(
        "no tokenizer found for {:?}. Pass --tokenizer <path> or place \
         tokenizer.json next to the file",
        weights
    )
}

/// Tokenize using the BPE vocab + merges embedded in the
/// GGUF metadata under `tokenizer.ggml.{tokens, merges}`. Suitable for
/// GPT-2 / Qwen / Llama / Mistral byte-level-BPE tokenizers; rejects
/// SPM tokenizers (the GGUF `tokenizer.ggml.model = "llama"` family)
/// with a clear error since those need a sentencepiece reconstruction
/// the `tokenizers` crate doesn't support from raw vocab arrays.
#[cfg(feature = "tokenizer")]
pub fn encode_prompt_from_gguf(weights: &Path, text: &str) -> Result<Vec<u32>> {
    // Build the BPE tokenizer from GGUF metadata ONCE per weights path and cache
    // it. Re-opening the (multi-GB) GGUF and rebuilding a ~150K-entry BPE + merges
    // on every call cost ~3s — paid per prompt, which dominated multimodal TTFT
    // (the VLM `assemble` re-tokenizes inside the runner on every image). The
    // `cached_tokenizer` map keys on the path, so repeated turns reuse the parse.
    let tok = cached_tokenizer(weights, || build_gguf_tokenizer(weights))?;
    let enc = tok
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// The `tokenizer.json` a GGUF's metadata describes (`build_gguf_tokenizer`):
/// what a package exported from the GGUF alone tokenizes with.
#[cfg(feature = "tokenizer")]
pub fn gguf_tokenizer_json(weights: &Path) -> Result<Vec<u8>> {
    let tok = build_gguf_tokenizer(weights)?;
    tok.to_string(false)
        .map(String::into_bytes)
        .map_err(|e| anyhow::anyhow!("serialize tokenizer: {e}"))
}

/// Reconstruct a byte-level-BPE `Tokenizer` from the vocab + merges embedded in
/// GGUF metadata (`tokenizer.ggml.{tokens, merges, token_type}`). Expensive
/// (opens the GGUF, parses a large vocab) — callers should go through
/// [`cached_tokenizer`] so this runs once per file.
#[cfg(feature = "tokenizer")]
pub fn build_gguf_tokenizer(weights: &Path) -> Result<tokenizers::Tokenizer> {
    use rlx_gguf::{GgufFile, MetaValue};
    use tokenizers::AddedToken;
    use tokenizers::Tokenizer;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    // Header only: the vocabulary lives in the metadata, and `from_path` would
    // read every tensor into memory as well (the whole checkpoint, ~1 GB for a
    // 2B model, just to build a tokenizer).
    let raw =
        GgufFile::header_from_path(weights).with_context(|| format!("open GGUF {weights:?}"))?;
    let model_kind = raw
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(MetaValue::as_str)
        .unwrap_or("gpt2");
    if model_kind == "llama" || model_kind == "no_vocab" {
        anyhow::bail!(
            "GGUF tokenizer.ggml.model = `{model_kind}` (SentencePiece family) — \
             not yet supported in the vocab-only fallback; provide a tokenizer.json"
        );
    }

    let tokens_meta = raw
        .metadata
        .get("tokenizer.ggml.tokens")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing tokenizer.ggml.tokens"))?;
    let tokens: Vec<String> = match tokens_meta {
        MetaValue::Array(a) => a
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => anyhow::bail!("tokenizer.ggml.tokens not an array"),
    };
    if tokens.is_empty() {
        anyhow::bail!("tokenizer.ggml.tokens is empty");
    }
    let merges_meta = raw
        .metadata
        .get("tokenizer.ggml.merges")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing tokenizer.ggml.merges"))?;
    let merges_raw: Vec<String> = match merges_meta {
        MetaValue::Array(a) => a
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => anyhow::bail!("tokenizer.ggml.merges not an array"),
    };

    let vocab: tokenizers::models::bpe::Vocab = tokens
        .iter()
        .enumerate()
        .map(|(i, tok)| (tok.clone(), i as u32))
        .collect();
    let merges: Vec<(String, String)> = merges_raw
        .iter()
        .filter_map(|line| {
            let mut it = line.splitn(2, ' ');
            Some((it.next()?.to_string(), it.next()?.to_string()))
        })
        .collect();

    let pre = raw
        .metadata
        .get("tokenizer.ggml.pre")
        .and_then(MetaValue::as_str);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(matches!(pre, Some("qwen35" | "qwen4")) || is_o200k_pre(pre))
        .build()
        .map_err(|e| anyhow::anyhow!("build BPE from GGUF vocab: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    // Qwen's tokenizer.json splits with its own regex and then byte-level
    // encodes without GPT-2's split; GPT-2's regex leaves runs like "\n\n"
    // as two tokens where Qwen has one (198 198 vs 271). Other vocabularies
    // keep the GPT-2 split they were built around.
    let qwen = qwen_split_regex(pre);
    let split = qwen.or_else(|| is_o200k_pre(pre).then_some(O200K_SPLIT_REGEX));
    match split {
        Some(regex) => {
            tok.with_pre_tokenizer(Some(qwen_pre_tokenizer(regex)?));
        }
        None => {
            tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        }
    }
    // Qwen's tokenizer.json always declares an NFC normalizer; most GGUFs
    // do not carry `normalizer.nfc`, so the pre-tokenizer implies it.
    if qwen.is_some()
        || matches!(
            raw.metadata.get("tokenizer.ggml.normalizer.nfc"),
            Some(MetaValue::Bool(true))
        )
    {
        tok.with_normalizer(Some(tokenizers::normalizers::unicode::NFC));
    }
    // Also set the byte-level DECODER. The pre-tokenizer alone is enough to
    // ENCODE, but this same tokenizer is cached by path and reused by
    // `decode_ids_from_gguf` (same `cached_tokenizer` key = the weights path).
    // Without a decoder, `.decode()` leaves raw byte-level markers (`Ġ`/`Ċ`) in
    // the output. Adding it is a no-op for encoding, so one cached instance
    // serves both directions regardless of which path populates the cache first.
    tok.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::new(
        false, true, true,
    )));

    // Register CONTROL tokens (chat-template markers like <|im_start|>, <|im_end|>,
    // <|endoftext|>) as added/special tokens so the pre-tokenizer doesn't byte-level
    // split them into single characters. Without this, the model never sees the
    // chat-template signals and produces gibberish for any instruct prompt.
    //
    // GGUF stores per-token category in `tokenizer.ggml.token_type` (parallel to
    // `tokenizer.ggml.tokens`). The GGUF spec uses:
    //   1 = NORMAL, 2 = UNKNOWN, 3 = CONTROL, 4 = USER_DEFINED,
    //   5 = UNUSED, 6 = BYTE
    // Both CONTROL (3) and USER_DEFINED (4) should bypass BPE splitting.
    if let Some(MetaValue::Array(arr)) = raw.metadata.get("tokenizer.ggml.token_type") {
        let mut added: Vec<AddedToken> = Vec::new();
        for (idx, meta) in arr.iter().enumerate() {
            let Some(kind) = meta.as_u32() else { continue };
            if kind != 3 && kind != 4 {
                continue;
            }
            let Some(text) = tokens.get(idx) else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            added.push(AddedToken::from(text.clone(), kind == 3).normalized(false));
        }
        if !added.is_empty() {
            tok.add_special_tokens(&added);
        }
    }

    Ok(tok)
}

/// Qwen2's pre-tokenizer split, as written in its `tokenizer.json`.
pub const QWEN2_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5's: Qwen2's with combining marks (`\p{M}`) kept inside words.
pub const QWEN35_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The o200k split, as written in Muse's and Inkling 2's `tokenizer.json`.
pub const O200K_SPLIT_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Whether a GGUF `tokenizer.ggml.pre` names the o200k split. A piece that is
/// itself a token is taken whole, as these models' `tokenizer.json` says
/// (`ignore_merges`); llama.cpp does so for `inkling2` only.
#[cfg(feature = "tokenizer")]
fn is_o200k_pre(pre: Option<&str>) -> bool {
    matches!(pre, Some("gpt-4o" | "llama4" | "inkling2"))
}

/// The split regex for a GGUF `tokenizer.ggml.pre`, when it is a Qwen one.
pub fn qwen_split_regex(pre: Option<&str>) -> Option<&'static str> {
    match pre? {
        "qwen2" => Some(QWEN2_SPLIT_REGEX),
        "qwen35" | "qwen4" => Some(QWEN35_SPLIT_REGEX),
        _ => None,
    }
}

/// Qwen's pre-tokenizer: an isolating regex split, then byte-level encoding
/// with no further split (the `Sequence` Qwen's `tokenizer.json` declares).
#[cfg(feature = "tokenizer")]
pub fn qwen_pre_tokenizer(regex: &str) -> Result<tokenizers::pre_tokenizers::PreTokenizerWrapper> {
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::pre_tokenizers::sequence::Sequence;
    use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
    let split = Split::new(
        SplitPattern::Regex(regex.to_owned()),
        tokenizers::SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow::anyhow!("Qwen split regex: {e}"))?;
    Ok(Sequence::new(vec![
        split.into(),
        ByteLevel::new(false, false, false).into(),
    ])
    .into())
}

#[cfg(not(feature = "tokenizer"))]
pub fn encode_prompt_from_gguf(_weights: &Path, _text: &str) -> Result<Vec<u32>> {
    anyhow::bail!("GGUF vocab-only tokenization needs feature `tokenizer`")
}

/// Decode `ids` back to text via the HF tokenizer at `tokenizer_path`.
/// `skip_special_tokens=true` drops `<|im_end|>` / `<|endoftext|>` etc.
#[cfg(feature = "tokenizer")]
pub fn decode_ids(tokenizer_path: &Path, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
    let tok = cached_tokenizer(tokenizer_path, || {
        let data = std::fs::read_to_string(tokenizer_path)
            .with_context(|| format!("read tokenizer {}", tokenizer_path.display()))?;
        tokenizers::Tokenizer::from_bytes(data.as_bytes())
            .map_err(|e| anyhow::anyhow!("parse tokenizer.json: {e}"))
    })?;
    tok.decode(ids, skip_special_tokens)
        .map_err(|e| anyhow::anyhow!("detokenize: {e}"))
}

#[cfg(not(feature = "tokenizer"))]
pub fn decode_ids(
    _tokenizer_path: &Path,
    _ids: &[u32],
    _skip_special_tokens: bool,
) -> Result<String> {
    anyhow::bail!("tokenizer support not compiled in — rebuild with feature `tokenizer`")
}

/// Mirror of [`encode_prompt_from_gguf`] for detokenization — uses the
/// GGUF-embedded byte-level BPE vocab to reconstruct text from ids.
#[cfg(feature = "tokenizer")]
pub fn decode_ids_from_gguf(
    weights: &Path,
    ids: &[u32],
    skip_special_tokens: bool,
) -> Result<String> {
    // Same cached, byte-level-BPE tokenizer as the encode path — `build_gguf_tokenizer`
    // now sets both the pre-tokenizer and the byte-level decoder, so a single cached
    // instance (keyed by the weights path) serves encode AND decode. Keeping this in
    // one builder prevents the two directions from drifting (an earlier split let the
    // encode-built, decoder-less tokenizer win the cache and leak `Ġ`/`Ċ` markers).
    let tok = cached_tokenizer(weights, || build_gguf_tokenizer(weights))?;
    tok.decode(ids, skip_special_tokens)
        .map_err(|e| anyhow::anyhow!("detokenize: {e}"))
}

#[cfg(not(feature = "tokenizer"))]
pub fn decode_ids_from_gguf(
    _weights: &Path,
    _ids: &[u32],
    _skip_special_tokens: bool,
) -> Result<String> {
    anyhow::bail!("GGUF vocab-only detokenization needs feature `tokenizer`")
}

/// Mirror of [`encode_prompt_auto`] for detokenization.
pub fn decode_ids_auto(
    weights: &Path,
    explicit: Option<&Path>,
    ids: &[u32],
    skip_special_tokens: bool,
) -> Result<String> {
    if let Some(path) = resolve_tokenizer_path(weights, explicit) {
        return decode_ids(&path, ids, skip_special_tokens);
    }
    let is_gguf = weights
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false);
    if is_gguf {
        return decode_ids_from_gguf(weights, ids, skip_special_tokens);
    }
    anyhow::bail!(
        "no tokenizer found for {:?}. Pass an explicit path or place \
         tokenizer.json next to the file",
        weights
    )
}

#[cfg(all(test, feature = "tokenizer"))]
mod tests {
    use super::*;

    /// A digit run splits in threes and a contraction stays with its word, both
    /// unlike GPT-2's split.
    #[test]
    fn o200k_split() {
        use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
        assert!(is_o200k_pre(Some("inkling2")) && !is_o200k_pre(Some("gpt-2")));
        let mut p = PreTokenizedString::from("Don't pay 12345 a/b\n\nOK");
        qwen_pre_tokenizer(O200K_SPLIT_REGEX)
            .unwrap()
            .pre_tokenize(&mut p)
            .unwrap();
        let got: Vec<_> = p
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
        assert_eq!(
            got,
            ["Don't", "Ġpay", "Ġ", "123", "45", "Ġa", "/b", "ĊĊ", "OK"]
        );
    }

    /// Against the checkpoint's own `tokenizer.json`.
    #[test]
    fn gguf_tokenizer_matches_tokenizer_json() {
        let (Ok(gguf), Ok(json)) = (
            std::env::var("GGUF_TOKENIZER_PATH"),
            std::env::var("GGUF_TOKENIZER_JSON"),
        ) else {
            eprintln!("skip: set GGUF_TOKENIZER_PATH and GGUF_TOKENIZER_JSON");
            return;
        };
        let a = build_gguf_tokenizer(Path::new(&gguf)).unwrap();
        let b = tokenizers::Tokenizer::from_file(json).unwrap();
        for text in [
            "Don't pay 1234567 for a/b//c\n\n\n  OK?!\r\n",
            "fn main() {\n    let x = \"héllo\"; // ünïcode\n}",
            "日本語のテキスト, русский текст, हिन्दी, 한국어 🙂🙃",
            "<|start|>user<|message|>I'LL see<|eot|>",
            "   leading\tand trailing   ",
        ] {
            let ids = |t: &tokenizers::Tokenizer| t.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(ids(&a), ids(&b), "{text:?}");
        }
    }

    /// Regression: `encode_prompt_from_gguf` and `decode_ids_from_gguf` share one
    /// path-keyed cached tokenizer. Encode runs first (during prefill) and used to
    /// populate the cache with a *decoder-less* tokenizer, so decode leaked raw
    /// byte-level markers (`Ġ`/`Ċ`). `build_gguf_tokenizer` now sets the byte-level
    /// decoder too, so a single cached instance round-trips cleanly regardless of
    /// which direction touches the cache first. Encode-then-decode here mirrors the
    /// real order and asserts no markers survive.
    #[test]
    fn gguf_tokenizer_roundtrips_without_bytelevel_markers() {
        // Any byte-level-BPE GGUF (the test was written against Fara1.5-4B).
        let Ok(gguf) = std::env::var("GGUF_TOKENIZER_PATH") else {
            eprintln!("skip: set GGUF_TOKENIZER_PATH to a byte-level-BPE GGUF");
            return;
        };
        let path = std::path::Path::new(&gguf);
        let text = "The animal in the photo is a black puppy.";
        // Encode FIRST — this is what populates the shared cache in the real path.
        let ids = encode_prompt_from_gguf(path, text).expect("encode via GGUF vocab");
        assert!(!ids.is_empty(), "encode produced no ids");
        let decoded = decode_ids_from_gguf(path, &ids, true).expect("decode via GGUF vocab");
        assert!(
            !decoded.contains('Ġ') && !decoded.contains('Ċ'),
            "byte-level markers leaked into decode: {decoded:?}"
        );
        assert!(
            decoded.contains("puppy"),
            "round-trip lost content: {decoded:?}"
        );
    }
}
