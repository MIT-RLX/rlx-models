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

//! # rlx-lastkv — LastKV language models for RLX
//!
//! Port of the language-model half of *Last Layer KV Cache is All You Need*
//! ([`ZefanCai/LastKV-LLM-8B-Base`](https://huggingface.co/ZefanCai/LastKV-LLM-8B-Base),
//! architecture `CustomRecurrentMarinAKV254ReuseKVForCausalLM`).
//!
//! The network is Llama-3 8B shaped (GQA, SwiGLU, RMSNorm, Llama-3 RoPE
//! scaling) with per-head q/k RMSNorm applied **after** RoPE. What differs is
//! the KV cache, which is a recurrence over 1024-token chunks:
//!
//! * completed chunks older than the previous one keep **only the final
//!   layer's** K/V, shared by every layer (values scaled by a learned
//!   per-(layer, kv-head) `deep_v_scale`);
//! * the previous chunk blends each layer's own K/V with that final-layer K/V
//!   through a learned per-head `σ(prev_chunk_alphas)`;
//! * the current chunk keeps every layer's own K/V until its boundary.
//!
//! Because layer 0 of chunk *c* reads the final layer of chunks before *c*,
//! chunks run strictly in sequence; within a chunk, tokens run in parallel.
//! History costs one layer's K/V per token instead of one per layer per token.
//!
//! | module | what |
//! |---|---|
//! | [`config`] | `config.json` → validated [`LastKvConfig`] |
//! | [`step`] | the compiled step graph — one graph, every position |
//! | [`cache`] | host-side cache: the reference `LastKVCache` in fixed buffers |
//! | [`source`] | lazy mmap weight source; BF16 stays BF16 |
//! | [`runner`] | [`LastKvRunner`]: checkpoint dir in, logits out ([`rlx_runtime::LmRunner`]) |
//! | [`nvs`] | the novel-view-synthesis model (`LastKV-NVS-*`) |
//! | [`video`] | the video-generation model (causal Wan 2.1 with the LastKV cache) |
//! | [`synth`] | tiny config + synthetic weights for tests |
//!
//! ```no_run
//! use rlx_lastkv::{LastKvRunner, RunnerOptions};
//! use rlx_runtime::Device;
//!
//! let mut run = LastKvRunner::open("LastKV-LLM-8B-Base", RunnerOptions::new(Device::Cpu))?;
//! let ids = run.generate_greedy(&[128000, 791, 1401], 16, |_| true)?;
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod cache;
pub mod config;
pub mod nvs;
pub mod runner;
pub mod source;
pub mod step;
pub mod synth;
pub mod video;

pub use cache::LastKvState;
pub use config::LastKvConfig;
pub use runner::{LastKvRunner, RunnerOptions, is_lastkv_dir};
pub use step::{StepDims, StepLayout, build_lastkv_step_flow};
