// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// Licensed under GNU GPL v3. See top-level LICENSE.

//! DeBERTa / DeBERTa-v2 encoders in the browser (`rlx-deberta`):
//! EdgeCoder-Multilingual-61M, EdgeCoder-31M and other checkpoints with
//! `config.json`, `model.safetensors` and `tokenizer.json`. Mean-pooled
//! features, and the replaced-token-detection head where the checkpoint has
//! one (the 61M's `rtd_head`) — on the CPU (SIMD), WebGPU or WebGL.

use std::cell::RefCell;
use std::rc::Rc;

use wasm_bindgen::prelude::*;

use crate::{Files, js_err, parse_backend};

/// A DeBERTa encoder opened from a page's files.
#[wasm_bindgen]
pub struct DebertaEncoder {
    inner: Rc<RefCell<rlx_deberta::Deberta>>,
}

#[wasm_bindgen]
impl DebertaEncoder {
    /// Consumes the checkpoint's files (`config.json`, `model.safetensors`,
    /// `tokenizer.json`) from `files`. `backend`: `"cpu"` (default),
    /// `"webgpu"` (after `init_webgpu()`; then use the `*_async` methods) or
    /// `"webgl"`.
    #[wasm_bindgen(constructor)]
    pub fn new(files: &mut Files, backend: Option<String>) -> Result<DebertaEncoder, JsError> {
        let device = parse_backend(backend.as_deref())?;
        let m = rlx_deberta::Deberta::open_source(&files.take_source(), device).map_err(js_err)?;
        Ok(DebertaEncoder {
            inner: Rc::new(RefCell::new(m)),
        })
    }

    /// Feature width (the hidden size).
    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.borrow().config().hidden_size
    }

    /// Vocabulary size (251,000 for the multilingual 61M, 128,100 for the 31M).
    #[wasm_bindgen(getter)]
    pub fn vocab_size(&self) -> usize {
        self.inner.borrow().config().vocab_size
    }

    /// Encoder layers.
    #[wasm_bindgen(getter)]
    pub fn layers(&self) -> usize {
        self.inner.borrow().config().num_hidden_layers
    }

    /// The checkpoint has a replaced-token-detection head.
    #[wasm_bindgen(getter)]
    pub fn has_rtd(&self) -> bool {
        self.inner.borrow().has_rtd_head()
    }

    /// Mean-pooled, L2-normalized last hidden state of every text, `dim`
    /// values each, concatenated (CPU or WebGL backend).
    pub fn embed(&mut self, texts: Vec<String>) -> Result<Vec<f32>, JsError> {
        let v = self
            .inner
            .borrow_mut()
            .embed_texts(&texts)
            .map_err(js_err)?;
        Ok(v.concat())
    }

    /// Each token of every text and its probability of having been
    /// replaced, as a JSON array of `{"tokens": […], "probabilities": […]}`
    /// (`[CLS]` / `[SEP]` included), one forward pass for all texts (CPU or
    /// WebGL backend).
    pub fn replaced_tokens(&mut self, texts: Vec<String>) -> Result<String, JsError> {
        let mut m = self.inner.borrow_mut();
        let ids = texts
            .iter()
            .map(|t| m.tokenize(t))
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(js_err)?;
        let logits = m.replaced_token_logits_batch(&ids).map_err(js_err)?;
        Ok(rtd_json(&m, &ids, &logits))
    }

    /// Compile now the graph `sequences` texts of up to `tokens` tokens use
    /// (`rtd`: the replaced-token head, else features), so the first such
    /// call runs at once. Each (head, batch bucket, length bucket) is its
    /// own graph, and compiling one takes far longer than running it.
    pub fn warm(&mut self, rtd: bool, sequences: usize, tokens: usize) -> Result<(), JsError> {
        let head = if rtd {
            rlx_deberta::Head::ReplacedTokenDetection
        } else {
            rlx_deberta::Head::None
        };
        self.inner
            .borrow_mut()
            .warm(head, sequences, tokens)
            .map_err(js_err)
    }
}

/// `[{"tokens", "probabilities"}]` for each text's `ids` and RTD logits.
fn rtd_json(m: &rlx_deberta::Deberta, ids: &[Vec<u32>], logits: &[Vec<f32>]) -> String {
    let out: Vec<serde_json::Value> = ids
        .iter()
        .zip(logits)
        .map(|(ids, logits)| {
            let tokens: Vec<String> = ids
                .iter()
                .map(|&id| m.token_text(id).unwrap_or_default())
                .collect();
            let p: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
            serde_json::json!({"tokens": tokens, "probabilities": p})
        })
        .collect();
    serde_json::Value::Array(out).to_string()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl DebertaEncoder {
    /// Like `embed`, as a Promise of a `Float32Array` — required on WebGPU.
    /// Works on every backend.
    #[allow(clippy::await_holding_refcell_ref)]
    pub fn embed_async(&self, texts: Vec<String>) -> js_sys::Promise {
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let mut m = inner
                .try_borrow_mut()
                .map_err(|_| JsValue::from_str("a call is already in flight"))?;
            let err = |e: anyhow::Error| JsValue::from_str(&format!("{e:#}"));
            let ids = texts
                .iter()
                .map(|t| m.tokenize(t))
                .collect::<anyhow::Result<Vec<_>>>()
                .map_err(err)?;
            let v = m.embed_batch_async(&ids).await.map_err(err)?;
            Ok(js_sys::Float32Array::from(v.concat().as_slice()).into())
        })
    }

    /// Like `replaced_tokens`, as a Promise of the JSON string — required
    /// on WebGPU. Works on every backend.
    #[allow(clippy::await_holding_refcell_ref)]
    pub fn replaced_tokens_async(&self, texts: Vec<String>) -> js_sys::Promise {
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let mut m = inner
                .try_borrow_mut()
                .map_err(|_| JsValue::from_str("a call is already in flight"))?;
            let err = |e: anyhow::Error| JsValue::from_str(&format!("{e:#}"));
            let ids = texts
                .iter()
                .map(|t| m.tokenize(t))
                .collect::<anyhow::Result<Vec<_>>>()
                .map_err(err)?;
            let seqs: Vec<rlx_deberta::Encoded> = ids.iter().map(|i| i.clone().into()).collect();
            let logits = m
                .forward_async(&seqs, rlx_deberta::Head::ReplacedTokenDetection)
                .await
                .map_err(err)?;
            Ok(JsValue::from_str(&rtd_json(&m, &ids, &logits)))
        })
    }
}
