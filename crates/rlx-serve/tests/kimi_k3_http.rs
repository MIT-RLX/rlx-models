// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! A Kimi-K3 reply (think channel, response channel, XTML tool call) through
//! the chat endpoint, streamed in pieces that cut through the markers and not
//! streamed: `reasoning_content`, `content` and `tool_calls` come out split
//! and no marker text reaches the client.

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use rlx_serve::build_router;
use rlx_serve::engine::{ChatTurn, Engine, FinishReason, GenRequest, ModelCard, StreamItem};
use std::sync::Arc;
use tower::ServiceExt;

const REPLY: &str = "Need the tool.<|close|>think<|sep|><|open|>response<|sep|>Checking.\
<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>\
<|open|>argument key=\"city\" type=\"string\"<|sep|>Hangzhou<|close|>argument<|sep|>\
<|close|>call<|sep|><|close|>tools<|sep|>";

struct KimiMock;

impl Engine for KimiMock {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard { id: "kimi".into() }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3, 4])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    /// The prompt ends with the template's generation prompt (thinking on).
    fn decode_token(&self, id: u32) -> String {
        match id {
            1 => "<|open|>message role=\"assistant\"",
            2 => "<|sep|>",
            3 => "<|open|>think",
            _ => "<|sep|>",
        }
        .into()
    }
    fn run(&self, _req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        let chars: Vec<char> = REPLY.chars().collect();
        for (i, piece) in chars.chunks(5).enumerate() {
            if !emit(StreamItem::Token {
                id: i as u32,
                text: piece.iter().collect(),
                logprob: None,
            }) {
                return;
            }
        }
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 4,
            completion_tokens: chars.len().div_ceil(5),
        });
    }
}

fn request(stream: bool) -> Request<Body> {
    let body = serde_json::json!({
        "model": "kimi",
        "stream": stream,
        "messages": [{"role": "user", "content": "Hangzhou weather?"}],
    });
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn non_streaming_splits_channels_and_calls() {
    let resp = build_router(Arc::new(KimiMock), 8)
        .oneshot(request(false))
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "Need the tool.");
    assert_eq!(m["content"], "Checking.");
    assert_eq!(m["tool_calls"][0]["function"]["name"], "get_weather");
    let args: serde_json::Value = serde_json::from_str(
        m["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args, serde_json::json!({"city": "Hangzhou"}));
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn streaming_splits_channels_and_calls() {
    let resp = build_router(Arc::new(KimiMock), 8)
        .oneshot(request(true))
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let (mut reasoning, mut content, mut calls, mut finish) =
        (String::new(), String::new(), Vec::new(), String::new());
    for line in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line == "[DONE]" {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let c = &v["choices"][0];
        let d = &c["delta"];
        for (k, out) in [
            ("reasoning_content", &mut reasoning),
            ("content", &mut content),
        ] {
            if let Some(s) = d[k].as_str() {
                assert!(!s.contains("<|"), "marker leaked into {k}: {s:?}");
                out.push_str(s);
            }
        }
        if let Some(tc) = d["tool_calls"].as_array() {
            calls.extend(tc.iter().cloned());
        }
        if let Some(f) = c["finish_reason"].as_str() {
            finish = f.into();
        }
    }
    assert_eq!(reasoning, "Need the tool.");
    assert_eq!(content, "Checking.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["index"], 0);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(finish, "tool_calls");
}
