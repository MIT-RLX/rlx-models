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

//! The language model of Qwen3.5: the hidden states after its last norm.
//!
//! rlx-qwen35 reads the settings. The graph is this crate's, so that every published file stays in
//! the precision it is stored in and only one copy of the weights is in memory.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_gguf::GgufFile;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, MaskKind};
use rlx_ir::{DType, NodeId, Shape};
use rlx_qwen35::Qwen35Config;
use rlx_runtime::{CompiledGraph, Device};
pub use rlx_z_image::Caption;
use rlx_z_image::Checkpoint;
use rlx_z_image::graph::{Builder, run};

const F32: DType = DType::F32;
/// Added to the squared length of queries and keys.
const L2_EPS: f32 = 1e-6;

/// The names of a GGUF to those of transformers.
fn rename(name: &str) -> String {
    let top = match name {
        "token_embd.weight" => "embed_tokens.weight",
        "output_norm.weight" => "norm.weight",
        "output.weight" => "lm_head.weight",
        _ => "",
    };
    if !top.is_empty() {
        return top.to_string();
    }
    let Some((block, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return name.to_string();
    };
    let rest = match rest {
        "attn_norm.weight" => "input_layernorm.weight",
        "post_attention_norm.weight" | "ffn_norm.weight" => "post_attention_layernorm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
        "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
        "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_a" => "linear_attn.decay",
        other => other,
    };
    format!("layers.{block}.{rest}")
}

/// An open text encoder.
pub struct TextEncoder {
    ck: Checkpoint,
    device: Device,
    vocab: usize,
    hidden: usize,
    ffn: usize,
    layers: usize,
    eps: f32,
    rope_theta: f64,
    /// Values of a head that turn with the position.
    rotary: usize,
    /// A GGUF: norms have their 1 added, and value head `i` goes with key head `i` modulo their
    /// number, not with `i` divided by the ratio.
    gguf: bool,
}

impl TextEncoder {
    /// Open a directory with `config.json`, a GGUF or a `.safetensors` file. The last has no
    /// settings; it is taken to have those of the published models.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let prefixes = ["model.language_model.", "language_model.", "model."];
        let ck = Checkpoint::open(path, &prefixes, rename)?;
        let json = path.join("config.json");
        let gguf = ck.has("layers.0.linear_attn.decay");
        let cfg = if json.is_file() {
            Some(Qwen35Config::from_hf_config_json(&json)?)
        } else if gguf {
            let file = GgufFile::from_path_mmap(path)?;
            Some(Qwen35Config::from_gguf(&file)?)
        } else {
            None
        };
        let mut layers = ck.count("layers");
        // Blocks that only guess the token after the next one.
        while layers > 0 && ck.has(&format!("layers.{}.nextn.eh_proj.weight", layers - 1)) {
            layers -= 1;
        }
        ensure!(layers > 0, "{}: not a Qwen3.5 model", path.display());
        let side = |name: &str, i: usize| -> Result<usize> {
            let shape = ck.shape(name)?;
            let n = shape.get(i).copied().filter(|&n| n > 0);
            n.with_context(|| format!("{name} has shape {shape:?}"))
        };
        let (eps, rope_theta, rotary) = match &cfg {
            Some(c) => (c.rms_norm_eps as f32, c.rope_theta, c.rope_dim_count),
            None => (1e-6, 1e7, 64),
        };
        ensure!(
            rope_theta.is_finite() && rope_theta > 1.0 && rotary.is_multiple_of(2),
            "{}: rotary positions of {rotary} values with base {rope_theta}",
            path.display()
        );
        Ok(Self {
            vocab: side("embed_tokens.weight", 0)?,
            hidden: side("embed_tokens.weight", 1)?,
            ffn: side("layers.0.mlp.gate_proj.weight", 0)?,
            layers,
            eps,
            rope_theta,
            rotary,
            gguf,
            ck,
            device,
        })
    }

    /// Size of a hidden state.
    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
    }

    /// Encode prompts given as token ids.
    pub fn encode(&self, prompts: &[Vec<u32>]) -> Result<Vec<Caption>> {
        ensure!(
            prompts.iter().all(|p| !p.is_empty()),
            "a prompt without tokens"
        );
        let Some(len) = prompts.iter().map(Vec::len).max() else {
            return Ok(Vec::new());
        };
        // Before the long work.
        for ids in prompts {
            if let Some(id) = ids.iter().find(|&&i| i as usize >= self.vocab) {
                anyhow::bail!("token {id} of a vocabulary of {}", self.vocab);
            }
        }
        let hidden = self.hidden;
        let mut graph = self.compile(len)?;
        let mut out = Vec::with_capacity(prompts.len());
        for ids in prompts {
            let mut x = self
                .ck
                .rows("embed_tokens.weight", self.vocab, hidden, ids)?;
            // No token sees a later one, so what follows the prompt does not matter.
            x.resize(len * hidden, 0.0);
            let mut states = run(&mut graph, &[("embeds", &x)], len * hidden)?;
            states.truncate(ids.len() * hidden);
            ensure!(
                states.iter().all(|v| v.is_finite()),
                "the text encoder returned numbers that are not finite"
            );
            out.push(Caption {
                len: ids.len(),
                states,
            });
        }
        Ok(out)
    }

    /// Tensors of the file that are not used, with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| {
            let block = name.strip_prefix("layers.").and_then(|r| r.split_once('.'));
            let block = block.and_then(|(i, _)| i.parse::<usize>().ok());
            match name {
                "lm_head.weight" => Some("after the hidden states that are used"),
                _ if name.starts_with("visual.") || name.contains(".visual.") => {
                    Some("of the vision tower")
                }
                _ if name.starts_with("mtp.") || name.contains(".mtp.") => {
                    Some("guesses the token after the next one")
                }
                _ if block.is_some_and(|i| i >= self.layers) => {
                    Some("guesses the token after the next one")
                }
                _ => None,
            }
        })
    }

    fn compile(&self, len: usize) -> Result<CompiledGraph> {
        let (b, out) = self.build(len)?;
        b.compile(self.device, vec![out]).context("text encoder")
    }

    fn build(&self, len: usize) -> Result<(Builder<'_>, NodeId)> {
        let mut b = Builder::new("qwen3_5_text_encoder", &self.ck);
        let mut x = b.input("embeds", &[1, len, self.hidden]);
        for i in 0..self.layers {
            let p = format!("layers.{i}");
            let h = self.norm(&mut b, x, &format!("{p}.input_layernorm.weight"))?;
            let h = if self.ck.has(&format!("{p}.linear_attn.in_proj_qkv.weight")) {
                self.linear_attention(&mut b, h, &format!("{p}.linear_attn"))
            } else {
                self.attention(&mut b, h, &format!("{p}.self_attn"))
            };
            x = b.g.add(x, h.with_context(|| p.clone())?);
            let h = self.norm(&mut b, x, &format!("{p}.post_attention_layernorm.weight"))?;
            let gate = b.linear(h, &format!("{p}.mlp.gate_proj"), self.ffn, false)?;
            let up = b.linear(h, &format!("{p}.mlp.up_proj"), self.ffn, false)?;
            let gate = b.g.silu(gate);
            let h = b.g.mul(gate, up);
            let h = b.linear(h, &format!("{p}.mlp.down_proj"), self.hidden, false)?;
            x = b.g.add(x, h);
        }
        let x = self.norm(&mut b, x, "norm.weight")?;
        let x = b.own(x);
        Ok((b, x))
    }

    /// RMSNorm whose scale is stored less 1, except in a GGUF.
    fn norm(&self, b: &mut Builder, x: NodeId, name: &str) -> Result<NodeId> {
        let d = b.dims(x).pop().unwrap_or(0);
        let mut w = self.ck.floats(name, &[d])?;
        if !self.gguf {
            w.iter_mut().for_each(|v| *v += 1.0);
        }
        Ok(rms_norm(b, x, w, self.eps))
    }

    /// Rows and columns of a matrix.
    fn sides(&self, name: &str) -> Result<[usize; 2]> {
        match *self.ck.shape(name)? {
            [r, c] if r > 0 && c > 0 => Ok([r, c]),
            ref shape => anyhow::bail!("{name} has shape {shape:?}"),
        }
    }

    /// Causal attention with a gate on its output.
    fn attention(&self, b: &mut Builder, x: NodeId, p: &str) -> Result<NodeId> {
        let len = b.dims(x)[1];
        let d = self.ck.shape(&format!("{p}.q_norm.weight"))?;
        let d = d.first().copied().unwrap_or(0);
        ensure!(
            d >= self.rotary && d.is_multiple_of(2),
            "{p}: heads of {d} values, of which {} turn",
            self.rotary
        );
        let [q_rows, _] = self.sides(&format!("{p}.q_proj.weight"))?;
        let [kv_rows, _] = self.sides(&format!("{p}.k_proj.weight"))?;
        let (n, kv) = (q_rows / (2 * d), kv_rows / d);
        ensure!(
            n > 0 && kv > 0 && q_rows == 2 * n * d && kv_rows == kv * d && n.is_multiple_of(kv),
            "{p}: {q_rows} and {kv_rows} outputs for heads of {d}"
        );
        // Each head's query is followed by its gate.
        let both = b.linear(x, &format!("{p}.q_proj"), q_rows, false)?;
        let both = b.reshape(both, &[1, len, n, 2 * d]);
        let part = |b: &mut Builder, i: usize| {
            let t = b.g.narrow_(both, 3, i * d, d);
            b.reshape(t, &[1, len, n * d])
        };
        let (q, gate) = (part(b, 0), part(b, 1));
        let k = b.linear(x, &format!("{p}.k_proj"), kv_rows, false)?;
        let v = b.linear(x, &format!("{p}.v_proj"), kv_rows, false)?;
        let [cos, sin] = self.rope(len, d);
        let [cos, sin] = [cos, sin].map(|t| b.values(t, &[len, d / 2]));
        let turned = |b: &mut Builder, x: NodeId, heads: usize, name: &str| {
            let x = b.reshape(x, &[1, len, heads, d]);
            let x = self.norm(b, x, &format!("{p}.{name}.weight"))?;
            // Rank 3: see `Builder::positioned`.
            let x = b.reshape(x, &[1, len, heads * d]);
            anyhow::Ok(b.g.rope_n(x, cos, sin, d, self.rotary))
        };
        let q = turned(b, q, n, "q_norm")?;
        let k = turned(b, k, kv, "k_norm")?;
        let mut repeated = |x: NodeId| {
            let x = b.reshape(x, &[1, len, kv, d]);
            let x = grouped(b, x, n / kv);
            b.reshape(x, &[1, len, n * d])
        };
        let (k, v) = (repeated(k), repeated(v));
        let out = Shape::new(&[1, len, n * d], F32);
        let y = b.g.attention_kind(q, k, v, n, d, MaskKind::Causal, out);
        let gate = b.g.sigmoid(gate);
        let y = b.g.mul(y, gate);
        b.linear(y, &format!("{p}.o_proj"), self.hidden, false)
    }

    /// Cosines and sines of text positions, `[tokens, head size / 2]`. Text has the same position
    /// on all axes of the multimodal rotary embedding.
    fn rope(&self, len: usize, head: usize) -> [Vec<f32>; 2] {
        let angle = |i: usize, p: usize| {
            if i >= self.rotary / 2 {
                return 0.0;
            }
            let freq = 1.0 / self.rope_theta.powf((2 * i) as f64 / self.rotary as f64);
            p as f32 * freq as f32
        };
        let table = |f: fn(f32) -> f32| {
            (0..len)
                .flat_map(|p| (0..head / 2).map(move |i| f(angle(i, p))))
                .collect()
        };
        [table(f32::cos), table(f32::sin)]
    }

    /// Gated DeltaNet: linear attention with a state that decays and is corrected.
    fn linear_attention(&self, b: &mut Builder, x: NodeId, p: &str) -> Result<NodeId> {
        let len = b.dims(x)[1];
        let one = |name: &str| -> Result<usize> {
            let shape = self.ck.shape(&format!("{p}.{name}"))?;
            Ok(shape.iter().product())
        };
        let (d, n) = (one("norm.weight")?, one("dt_bias")?);
        let [rows, _] = self.sides(&format!("{p}.in_proj_qkv.weight"))?;
        let value = n * d;
        let key = rows.saturating_sub(value) / 2;
        let keys = key.checked_div(d).unwrap_or(0);
        ensure!(
            keys > 0 && rows == 2 * keys * d + value && n.is_multiple_of(keys),
            "{p}: {rows} channels for {n} heads of {d}"
        );
        let qkv = b.linear(x, &format!("{p}.in_proj_qkv"), rows, false)?;
        let qkv = self.convolution(b, qkv, &format!("{p}.conv1d.weight"), rows)?;
        let qkv = b.g.silu(qkv);
        let mut part = |start: usize, heads: usize| {
            let t = b.g.narrow_(qkv, 2, start, heads * d);
            b.reshape(t, &[1, len, heads, d])
        };
        let (q, k, v) = (part(0, keys), part(key, keys), part(2 * key, n));
        let mut unit = |x: NodeId| {
            let sq = b.g.mul(x, x);
            let sum = b.g.sum(sq, vec![3], true);
            let eps = b.scalar(L2_EPS);
            let sum = b.g.add(sum, eps);
            let inv = b.g.rsqrt(sum);
            let x = b.g.mul(x, inv);
            if n == keys {
                x
            } else if self.gguf {
                b.g.concat_(vec![x; n / keys], 2)
            } else {
                grouped(b, x, n / keys)
            }
        };
        let (q, k) = (unit(q), unit(k));

        let beta = b.linear(x, &format!("{p}.in_proj_b"), n, false)?;
        let beta = b.g.sigmoid(beta);
        let a = b.linear(x, &format!("{p}.in_proj_a"), n, false)?;
        let bias = b.tensor(&format!("{p}.dt_bias"), &[n])?;
        let a = b.g.add(a, bias);
        let a =
            b.g.activation(Activation::Softplus, a, Shape::new(&[1, len, n], F32));
        // Of a GGUF, -exp(A_log).
        let decay = if self.gguf {
            self.ck.floats(&format!("{p}.decay"), &[n])?
        } else {
            let log = self.ck.floats(&format!("{p}.A_log"), &[n])?;
            log.iter().map(|v| -v.exp()).collect()
        };
        let decay = b.values(decay, &[n]);
        let g = b.g.mul(a, decay);
        let out = Shape::new(&[1, len, n, d], F32);
        let y = b.g.gated_delta_net(q, k, v, g, beta, d, out);

        let z = b.linear(x, &format!("{p}.in_proj_z"), value, false)?;
        let z = b.g.silu(z);
        let w = self.ck.floats(&format!("{p}.norm.weight"), &[d])?;
        let y = rms_norm(b, y, w, self.eps);
        let y = b.reshape(y, &[1, len, value]);
        let y = b.g.mul(y, z);
        b.linear(y, &format!("{p}.out_proj"), self.hidden, false)
    }

    /// A causal convolution of each channel by itself.
    fn convolution(&self, b: &mut Builder, x: NodeId, name: &str, rows: usize) -> Result<NodeId> {
        let len = b.dims(x)[1];
        let size: usize = self.ck.shape(name)?.iter().product();
        let taps = size / rows;
        ensure!(
            (1..=64).contains(&taps),
            "{name} has {taps} taps for each of {rows} channels"
        );
        let w = self.ck.floats(name, &[rows, taps])?;
        let zeros = b.values(vec![0.0; (taps - 1) * rows], &[1, taps - 1, rows]);
        let padded = b.g.concat_(vec![zeros, x], 1);
        let mut sum = None;
        for t in 0..taps {
            let tap: Vec<f32> = w.iter().skip(t).step_by(taps).copied().collect();
            let tap = b.values(tap, &[rows]);
            let late = b.g.narrow_(padded, 1, t, len);
            let y = b.g.mul(late, tap);
            sum = Some(match sum {
                Some(s) => b.g.add(s, y),
                None => y,
            });
        }
        sum.context("no taps")
    }
}

fn rms_norm(b: &mut Builder, x: NodeId, scale: Vec<f32>, eps: f32) -> NodeId {
    let d = scale.len();
    let scale = b.values(scale, &[d]);
    let zero = b.values(vec![0.0; d], &[d]);
    b.g.rms_norm(x, scale, zero, eps)
}

/// `times` copies of each head of `[1, T, heads, dim]` next to each other.
fn grouped(b: &mut Builder, x: NodeId, times: usize) -> NodeId {
    if times == 1 {
        return x;
    }
    let d = b.dims(x);
    let x = b.reshape(x, &[d[0], d[1], d[2], 1, d[3]]);
    let x = b.expand(x, &[d[0], d[1], d[2], times, d[3]]);
    b.reshape(x, &[d[0], d[1], d[2] * times, d[3]])
}
