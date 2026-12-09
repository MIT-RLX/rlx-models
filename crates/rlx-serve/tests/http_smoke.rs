// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! HTTP-level smoke test of the OpenAI endpoints, driven by a mock engine
//! so it needs no model or tokenizer.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use rlx_serve::build_router;
use rlx_serve::engine::{ChatTurn, Engine, FinishReason, GenRequest, ModelCard, StreamItem};
use std::sync::Arc;
use tower::ServiceExt;

struct MockEngine;

impl Engine for MockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard { id: "mock".into() }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        let n = req.max_tokens.min(2);
        for i in 0..n {
            if !emit(StreamItem::Token {
                id: 100 + i as u32,
                text: "hi ".into(),
                logprob: None,
            }) {
                return;
            }
        }
        emit(StreamItem::Done {
            finish_reason: FinishReason::Length,
            prompt_tokens: 3,
            completion_tokens: n,
        });
    }
}

fn app() -> axum::Router {
    build_router(Arc::new(MockEngine), 8)
}

async fn body_json(resp: axum::response::Response) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_ok() {
    let resp = app()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn models_lists_mock() {
    let resp = app()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "mock");
}

#[tokio::test]
async fn chat_non_streaming_assembles_content() {
    let payload = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    let resp = app()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["content"], "hi hi ");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn chat_streaming_emits_sse_chunks() {
    let payload = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true}"#;
    let resp = app()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    // SSE frames for the role delta, content deltas, and a terminal [DONE].
    assert!(text.contains("chat.completion.chunk"));
    assert!(text.contains("\"content\":\"hi \""));
    assert!(text.contains("[DONE]"));
}

/// Emits a Hermes-style tool call as the assistant's content.
struct ToolMockEngine;
impl Engine for ToolMockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard { id: "tool".into() }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, _req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        emit(StreamItem::Token {
            id: 1,
            text: r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#
                .into(),
            logprob: None,
        });
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
        });
    }
}

#[tokio::test]
async fn chat_surfaces_tool_calls() {
    let app = build_router(Arc::new(ToolMockEngine), 8);
    let payload = r#"{"model":"tool","messages":[{"role":"user","content":"weather?"}]}"#;
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let tc = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    // arguments is a JSON-encoded string.
    let args: serde_json::Value =
        serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Paris");
}

#[tokio::test]
async fn completions_endpoint_returns_text() {
    let payload = r#"{"model":"mock","prompt":"once upon","max_tokens":2}"#;
    let resp = app()
        .oneshot(
            Request::post("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], "hi hi ");
}

struct MetricsMockEngine;

impl Engine for MetricsMockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard {
            id: "spec-mock".into(),
        }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3, 4, 5])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3, 4, 5])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        let n = req.max_tokens.min(3);
        for i in 0..n {
            if !emit(StreamItem::Token {
                id: 200 + i as u32,
                text: "ok ".into(),
                logprob: None,
            }) {
                return;
            }
        }
        emit(StreamItem::Metrics(rlx_serve::StreamMetrics {
            cached_tokens: 4,
            prompt_ms: 10.0,
            predicted_ms: 20.0,
            draft_n: Some(8),
            draft_n_accepted: Some(6),
        }));
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 5,
            completion_tokens: n,
        });
    }
}

#[tokio::test]
async fn chat_accepts_large_payload_over_2mib() {
    assert_eq!(rlx_serve::MAX_BODY_BYTES, 64 * 1024 * 1024);
    // 3.5 MiB content — clears Axum's default 2 MiB limit under our 64 MiB cap.
    let big_content = "x".repeat(3_500_000);
    let payload = serde_json::json!({
        "model": "mock",
        "messages": [{"role": "user", "content": big_content}],
        "max_tokens": 1
    })
    .to_string();
    assert!(payload.len() > 2 * 1024 * 1024);

    let resp = app()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["message"]["content"], "hi ");
}

#[tokio::test]
async fn chat_streaming_include_usage_emits_cached_tokens_and_timings() {
    let app = build_router(Arc::new(MetricsMockEngine), 8);
    let payload = serde_json::json!({
        "model": "spec-mock",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();

    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();

    let events: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(events.last().copied(), Some("[DONE]"));

    let json_chunks: Vec<serde_json::Value> = events
        .iter()
        .filter(|&&e| e != "[DONE]")
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    // Penultimate chunk (before [DONE]) carries choices: [], usage + cached_tokens, and timings.
    let final_usage_chunk = json_chunks.last().unwrap();
    assert_eq!(final_usage_chunk["choices"].as_array().unwrap().len(), 0);
    assert_eq!(final_usage_chunk["usage"]["prompt_tokens"], 5);
    assert_eq!(final_usage_chunk["usage"]["completion_tokens"], 2);
    assert_eq!(final_usage_chunk["usage"]["total_tokens"], 7);
    assert_eq!(
        final_usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"],
        4
    );
    let timings = &final_usage_chunk["timings"];
    assert_eq!(timings["prompt_n"], 5);
    assert_eq!(timings["predicted_n"], 2);
    assert_eq!(timings["prompt_ms"], 10.0);
    assert_eq!(timings["predicted_ms"], 20.0);
    assert_eq!(timings["prompt_per_second"], 500.0);
    assert_eq!(timings["predicted_per_second"], 100.0);
    assert_eq!(timings["draft_n"], 8);
    assert_eq!(timings["draft_n_accepted"], 6);

    // Finish-reason chunk immediately preceded the usage-only chunk.
    let finish_chunk = &json_chunks[json_chunks.len() - 2];
    assert_eq!(finish_chunk["choices"][0]["finish_reason"], "stop");
    assert!(finish_chunk.get("usage").is_none());
}

#[tokio::test]
async fn chat_streaming_without_include_usage_attaches_timings_to_finish_chunk() {
    let app = build_router(Arc::new(MetricsMockEngine), 8);
    let payload = serde_json::json!({
        "model": "spec-mock",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": true
    })
    .to_string();

    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let json_chunks: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|&e| e != "[DONE]")
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let last = json_chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert!(last.get("usage").is_none());
    assert_eq!(last["timings"]["predicted_per_second"], 100.0);
    assert_eq!(last["timings"]["draft_n"], 8);
}
