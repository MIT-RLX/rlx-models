// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Axum handlers for the OpenAI-compatible endpoints.

use crate::engine::{GenRequest, StreamItem, StreamMetrics};
use crate::openai::*;
use crate::sampling_map::to_sample_opts;
use crate::{ApiError, AppState, gen_id, now_unix};
use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use std::convert::Infallible;
use std::time::Instant;
use tokio_stream::wrappers::ReceiverStream;

pub async fn health() -> &'static str {
    "ok"
}

pub async fn models(State(st): State<AppState>) -> Json<ModelList> {
    let created = now_unix();
    let data = st
        .backend
        .model_cards()
        .into_iter()
        .map(|c| ModelEntry {
            id: c.id,
            object: "model",
            created,
            owned_by: "rlx",
        })
        .collect();
    Json(ModelList {
        object: "list",
        data,
    })
}

/// Build an SSE chunk event with optional usage/timings metadata.
fn chunk_event_full(
    id: &str,
    created: u64,
    model: &str,
    choices: Vec<ChatChunkChoice>,
    usage: Option<Usage>,
    timings: Option<Timings>,
) -> Event {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices,
        usage,
        timings,
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

/// Build the SSE chunk event for one delta.
fn chunk_event(id: &str, created: u64, model: &str, delta: Delta, finish: Option<String>) -> Event {
    chunk_event_full(
        id,
        created,
        model,
        vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason: finish,
        }],
        None,
        None,
    )
}

fn build_timings(
    metrics: Option<StreamMetrics>,
    t_start: Instant,
    t_first_tok: Option<Instant>,
    t_done: Instant,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> (usize, Timings) {
    let cached_tokens = metrics.map_or(0, |m| m.cached_tokens);
    let (prompt_ms, predicted_ms, draft_n, draft_n_accepted) = match metrics {
        Some(m) => (m.prompt_ms, m.predicted_ms, m.draft_n, m.draft_n_accepted),
        None => {
            let first = t_first_tok.unwrap_or(t_done);
            let p_ms = first.duration_since(t_start).as_secs_f64() * 1000.0;
            let d_ms = t_done.duration_since(first).as_secs_f64() * 1000.0;
            (p_ms, d_ms, None, None)
        }
    };
    let timings = Timings::from_durations(
        prompt_tokens,
        prompt_ms,
        completion_tokens,
        predicted_ms,
        draft_n,
        draft_n_accepted,
    );
    (cached_tokens, timings)
}

pub async fn chat_completions(
    State(st): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let engine = st
        .backend
        .resolve(&req.model)
        .ok_or_else(|| ApiError::bad_request(format!("unknown model: {}", req.model)))?;
    req.validate_tools().map_err(ApiError::bad_request)?;
    let prompt_ids = engine
        .encode_chat(&req.compacted_turns())
        .map_err(|e| ApiError::bad_request(format!("encode chat: {e}")))?;
    let (opts, bias) = to_sample_opts(&req.sampling(), req.logit_bias.as_ref());
    let want_lp = req.want_logprobs();
    let genreq = GenRequest {
        prompt_ids,
        opts,
        bias,
        max_tokens: req.max_tokens.unwrap_or(st.default_max_tokens),
        stop_ids: engine.eos_ids(),
        stop_strings: req
            .stop
            .clone()
            .map(StopField::into_vec)
            .unwrap_or_default(),
        want_logprobs: want_lp,
    };
    let model = req.model.clone();

    // Kimi-K3 prompts end in its channel markers; then whether the reply
    // starts inside the think channel.
    let tail: String = genreq.prompt_ids[genreq.prompt_ids.len().saturating_sub(4)..]
        .iter()
        .map(|&t| engine.decode_token(t))
        .collect();
    let kimi = tail
        .contains("<|sep|>")
        .then(|| rlx_text::kimi_k3::KimiStream::prompt_opens_think(&tail));

    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let eng = engine.clone();
        tokio::task::spawn_blocking(move || {
            let id = gen_id("chatcmpl");
            let created = now_unix();
            let t_start = Instant::now();
            let mut t_first_tok: Option<Instant> = None;
            let mut stream_metrics: Option<StreamMetrics> = None;
            let _ = tx.blocking_send(Ok(chunk_event(
                &id,
                created,
                &model,
                Delta {
                    role: Some("assistant"),
                    ..Delta::default()
                },
                None,
            )));
            // Kimi-K3 replies are split into channels as they arrive.
            let mut kimi = kimi.map(rlx_text::kimi_k3::KimiStream::new);
            let send_delta = |d: rlx_text::kimi_k3::StreamDelta| -> bool {
                let some = |s: String| (!s.is_empty()).then_some(s);
                if d.reasoning.is_empty() && d.content.is_empty() {
                    return true;
                }
                tx.blocking_send(Ok(chunk_event(
                    &id,
                    created,
                    &model,
                    Delta {
                        content: some(d.content),
                        reasoning_content: some(d.reasoning),
                        ..Delta::default()
                    },
                    None,
                )))
                .is_ok()
            };
            let mut emit = |item: StreamItem| -> bool {
                match item {
                    StreamItem::Token { text, .. } => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        match kimi.as_mut() {
                            Some(k) => send_delta(k.push(&text)),
                            None => tx
                                .blocking_send(Ok(chunk_event(
                                    &id,
                                    created,
                                    &model,
                                    Delta {
                                        content: Some(text),
                                        ..Delta::default()
                                    },
                                    None,
                                )))
                                .is_ok(),
                        }
                    }
                    StreamItem::Metrics(m) => {
                        stream_metrics = Some(m);
                        true
                    }
                    StreamItem::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                    } => {
                        let t_done = Instant::now();
                        let (cached_tokens, timings) = build_timings(
                            stream_metrics,
                            t_start,
                            t_first_tok,
                            t_done,
                            prompt_tokens,
                            completion_tokens,
                        );
                        let mut finish = finish_reason.as_str().to_string();
                        if let Some(k) = kimi.take() {
                            let (d, calls) = k.finish();
                            send_delta(d);
                            if !calls.is_empty() {
                                let out = tool_calls_out(&calls, "call");
                                let _ = tx.blocking_send(Ok(chunk_event(
                                    &id,
                                    created,
                                    &model,
                                    Delta {
                                        tool_calls: Some(
                                            out.into_iter()
                                                .enumerate()
                                                .map(|(i, call)| ToolCallDelta {
                                                    index: i as u32,
                                                    call,
                                                })
                                                .collect(),
                                        ),
                                        ..Delta::default()
                                    },
                                    None,
                                )));
                                finish = "tool_calls".into();
                            }
                        }
                        if include_usage {
                            let _ = tx.blocking_send(Ok(chunk_event(
                                &id,
                                created,
                                &model,
                                Delta::default(),
                                Some(finish),
                            )));
                            let _ = tx.blocking_send(Ok(chunk_event_full(
                                &id,
                                created,
                                &model,
                                Vec::new(),
                                Some(Usage::new(prompt_tokens, completion_tokens, cached_tokens)),
                                Some(timings),
                            )));
                        } else {
                            let _ = tx.blocking_send(Ok(chunk_event_full(
                                &id,
                                created,
                                &model,
                                vec![ChatChunkChoice {
                                    index: 0,
                                    delta: Delta::default(),
                                    finish_reason: Some(finish),
                                }],
                                None,
                                Some(timings),
                            )));
                        }
                        let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
                        true
                    }
                    StreamItem::Error(e) => {
                        let _ = tx
                            .blocking_send(Ok(Event::default()
                                .data(format!("{{\"error\":{{\"message\":{e:?}}}}}"))));
                        false
                    }
                }
            };
            eng.run(&genreq, &mut emit);
        });
        return Ok(Sse::new(ReceiverStream::new(rx)).into_response());
    }

    // Non-streaming: collect on a blocking worker, then assemble.
    let eng = engine.clone();
    let t_start = Instant::now();
    let (items, t_first_tok, t_done) = tokio::task::spawn_blocking(move || {
        let mut v = Vec::new();
        let mut first_tok: Option<Instant> = None;
        eng.run(&genreq, &mut |it| {
            if matches!(it, StreamItem::Token { .. }) && first_tok.is_none() {
                first_tok = Some(Instant::now());
            }
            v.push(it);
            true
        });
        (v, first_tok, Instant::now())
    })
    .await
    .map_err(|e| ApiError::internal(format!("join: {e}")))?;

    let mut content = String::new();
    let mut lp_content = Vec::new();
    let mut finish = "stop".to_string();
    let mut stream_metrics: Option<StreamMetrics> = None;
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    for it in items {
        match it {
            StreamItem::Token { text, logprob, .. } => {
                if let Some(lp) = &logprob {
                    lp_content.push(logprob_entry(lp, &text, &|id| engine.decode_token(id)));
                }
                content.push_str(&text);
            }
            StreamItem::Metrics(m) => stream_metrics = Some(m),
            StreamItem::Done {
                finish_reason,
                prompt_tokens: pt,
                completion_tokens: ct,
            } => {
                finish = finish_reason.as_str().to_string();
                prompt_tokens = pt;
                completion_tokens = ct;
            }
            StreamItem::Error(e) => return Err(ApiError::internal(e)),
        }
    }
    let (cached_tokens, timings) = build_timings(
        stream_metrics,
        t_start,
        t_first_tok,
        t_done,
        prompt_tokens,
        completion_tokens,
    );
    let usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
    let logprobs = want_lp.map(|_| LogprobsBlock {
        content: lp_content,
    });

    // Kimi-K3 replies carry their channels as markers: report the response
    // channel as content and the think channel as `reasoning_content`.
    let (content, reasoning_content, parsed) =
        if kimi.is_some() || rlx_text::kimi_k3::is_kimi_output(&content) {
            let mut k = rlx_text::kimi_k3::KimiStream::new(kimi == Some(true));
            let first = k.push(&content);
            let (rest, calls) = k.finish();
            let reasoning = first.reasoning + &rest.reasoning;
            (
                first.content + &rest.content,
                (!reasoning.is_empty()).then_some(reasoning),
                calls,
            )
        } else {
            // Detect tool calls in the completed text and surface them OpenAI-style.
            let parsed = rlx_text::tool_parse::detect_and_parse(&content);
            (content, None, parsed)
        };
    let (tool_calls, finish) = if parsed.is_empty() {
        (None, finish)
    } else {
        (
            Some(tool_calls_out(&parsed, "call")),
            "tool_calls".to_string(),
        )
    };

    Ok(Json(ChatCompletionResponse {
        id: gen_id("chatcmpl"),
        object: "chat.completion",
        created: now_unix(),
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: RespMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason: finish,
            logprobs,
        }],
        usage,
        timings: Some(timings),
    })
    .into_response())
}

pub async fn completions(
    State(st): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Json<CompletionResponse>, ApiError> {
    let engine = st
        .backend
        .resolve(&req.model)
        .ok_or_else(|| ApiError::bad_request(format!("unknown model: {}", req.model)))?;
    let prompt_ids = engine
        .encode_text(&req.prompt)
        .map_err(|e| ApiError::bad_request(format!("encode prompt: {e}")))?;
    let (opts, bias) = to_sample_opts(&req.sampling(), req.logit_bias.as_ref());
    let genreq = GenRequest {
        prompt_ids,
        opts,
        bias,
        max_tokens: req.max_tokens.unwrap_or(st.default_max_tokens),
        stop_ids: engine.eos_ids(),
        stop_strings: req
            .stop
            .clone()
            .map(StopField::into_vec)
            .unwrap_or_default(),
        want_logprobs: None,
    };
    let model = req.model.clone();

    let eng = engine.clone();
    let items = tokio::task::spawn_blocking(move || {
        let mut v = Vec::new();
        eng.run(&genreq, &mut |it| {
            v.push(it);
            true
        });
        v
    })
    .await
    .map_err(|e| ApiError::internal(format!("join: {e}")))?;

    let mut text = String::new();
    let mut finish = "stop".to_string();
    let mut cached_tokens = 0usize;
    let mut usage = Usage::new(0, 0, 0);
    for it in items {
        match it {
            StreamItem::Token { text: t, .. } => text.push_str(&t),
            StreamItem::Metrics(m) => cached_tokens = m.cached_tokens,
            StreamItem::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            } => {
                finish = finish_reason.as_str().to_string();
                usage = Usage::new(prompt_tokens, completion_tokens, cached_tokens);
            }
            StreamItem::Error(e) => return Err(ApiError::internal(e)),
        }
    }

    Ok(Json(CompletionResponse {
        id: gen_id("cmpl"),
        object: "text_completion",
        created: now_unix(),
        model,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason: finish,
        }],
        usage,
    }))
}
