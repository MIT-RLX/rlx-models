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

//! The Qwen3 text encoder: the hidden states that go into the last layer.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::RopeStyle;
use rlx_runtime::{CompiledGraph, Device};

use crate::checkpoint::Checkpoint;
use crate::config::TextConfig;
use crate::graph::{Builder, Heads, Mask, run};

/// A prompt as the transformer takes it: `[len, dim]`.
#[derive(Clone, Debug)]
pub struct Caption {
    pub len: usize,
    pub states: Vec<f32>,
}

/// GGUF names to those of transformers; others lose the `model.` in front.
fn rename(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("blk.") {
        let mut out = format!("layers.{rest}");
        for (from, to) in [
            (".attn_q.", ".self_attn.q_proj."),
            (".attn_k.", ".self_attn.k_proj."),
            (".attn_v.", ".self_attn.v_proj."),
            (".attn_output.", ".self_attn.o_proj."),
            (".attn_q_norm.", ".self_attn.q_norm."),
            (".attn_k_norm.", ".self_attn.k_norm."),
            (".attn_norm.", ".input_layernorm."),
            (".ffn_norm.", ".post_attention_layernorm."),
            (".ffn_gate.", ".mlp.gate_proj."),
            (".ffn_up.", ".mlp.up_proj."),
            (".ffn_down.", ".mlp.down_proj."),
        ] {
            out = out.replace(from, to);
        }
        return out;
    }
    match name {
        "token_embd.weight" => "embed_tokens.weight".into(),
        "output_norm.weight" => "norm.weight".into(),
        "output.weight" => "lm_head.weight".into(),
        _ => name.strip_prefix("model.").unwrap_or(name).into(),
    }
}

/// An open text encoder.
pub struct TextEncoder {
    ck: Checkpoint,
    cfg: TextConfig,
    device: Device,
    /// Layers that are run.
    layers: usize,
}

/// What pictures in a prompt add to it (Qwen3-VL).
#[derive(Clone, Debug, Default)]
pub struct Pictures {
    /// The embedding of every position that is a picture's, `[n, dim]`.
    pub embeds: Vec<f32>,
    /// Added at those positions after the first layers, one entry a layer.
    pub deepstack: Vec<Vec<f32>>,
    /// Token id at those positions.
    pub token: u32,
}

/// Token ids, and for Qwen3-VL the pictures between them.
#[derive(Clone, Debug, Default)]
pub struct Prompt {
    pub ids: Vec<u32>,
    /// Time, height and width of every token; without, they count up together.
    pub positions: Option<Vec<[usize; 3]>>,
    pub pictures: Option<Pictures>,
}

impl TextEncoder {
    /// Open a directory with `config.json`, or a single file, whose settings follow from its
    /// tensors unless `cfg` is given.
    pub fn open(path: &Path, cfg: Option<TextConfig>, device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &[], rename)?;
        let json = path.join("config.json");
        let cfg = match cfg {
            Some(cfg) => cfg,
            None if json.is_file() => TextConfig::from_file(&json)?,
            None => TextConfig::infer(&ck)?,
        };
        let layers = cfg.n_layers - 1;
        Ok(Self {
            ck,
            cfg,
            device,
            layers,
        })
    }

    /// Open the language model of Qwen3-VL, for the states after its last layer, before the norm.
    pub fn open_vl(path: &Path, device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &["model.language_model."], rename)?;
        let json = path.join("config.json");
        let cfg = if json.is_file() {
            TextConfig::from_file(&json)?
        } else {
            TextConfig {
                rope_theta: 5_000_000.0,
                ..TextConfig::infer(&ck)?
            }
        };
        let layers = cfg.n_layers;
        Ok(Self {
            ck,
            cfg,
            device,
            layers,
        })
    }

    pub fn config(&self) -> &TextConfig {
        &self.cfg
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
    }

    /// Encode prompts given as token ids.
    pub fn encode(&self, prompts: &[Vec<u32>]) -> Result<Vec<Caption>> {
        let prompt = |ids: &Vec<u32>| Prompt {
            ids: ids.clone(),
            ..Prompt::default()
        };
        self.encode_prompts(&prompts.iter().map(prompt).collect::<Vec<_>>())
    }

    /// Encode prompts that may have pictures in them.
    pub fn encode_prompts(&self, prompts: &[Prompt]) -> Result<Vec<Caption>> {
        let hidden = self.cfg.hidden_size;
        ensure!(
            prompts.iter().all(|p| !p.ids.is_empty()),
            "a prompt without tokens"
        );
        let Some(len) = prompts.iter().map(|p| p.ids.len()).max() else {
            return Ok(Vec::new());
        };
        let pictures = |p: &Prompt| p.pictures.as_ref().map_or(0, |p| p.deepstack.len());
        let stacks = prompts.iter().map(pictures).max().unwrap_or(0);
        ensure!(stacks <= self.layers, "{stacks} levels of picture features");
        let mut graph = self.compile(len, stacks)?;
        let mut out = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let ids = &prompt.ids;
            let vocab = self.cfg.vocab_size;
            let mut x = self.ck.rows("embed_tokens.weight", vocab, hidden, ids)?;
            // No token sees a later one, so what follows the prompt does not matter.
            x.resize(len * hidden, 0.0);
            let mut deep = vec![vec![0f32; len * hidden]; stacks];
            if let Some(p) = &prompt.pictures {
                let at: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] == p.token).collect();
                let put = |to: &mut [f32], from: &[f32]| -> Result<()> {
                    ensure!(
                        from.len() == at.len() * hidden,
                        "{} values for {} picture tokens",
                        from.len(),
                        at.len()
                    );
                    for (&i, row) in at.iter().zip(from.chunks_exact(hidden)) {
                        to[i * hidden..][..hidden].copy_from_slice(row);
                    }
                    Ok(())
                };
                put(&mut x, &p.embeds)?;
                for (to, from) in deep.iter_mut().zip(&p.deepstack) {
                    put(to, from)?;
                }
            }
            let mut at: Vec<[usize; 3]> = match &prompt.positions {
                Some(p) => p.clone(),
                None => (0..ids.len()).map(|i| [i; 3]).collect(),
            };
            ensure!(at.len() == ids.len(), "{} positions", at.len());
            at.resize(len, [0; 3]);
            let (cos, sin) = self.rope(&at);
            let names: Vec<String> = (0..stacks).map(|i| format!("deepstack{i}")).collect();
            let mut inputs = vec![("embeds", &x[..]), ("cos", &cos), ("sin", &sin)];
            inputs.extend(names.iter().zip(&deep).map(|(n, v)| (n.as_str(), &v[..])));
            let mut states = run(&mut graph, &inputs, len * hidden)?;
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
        let last = format!("layers.{}.", self.layers);
        self.ck.unused(|name| match name {
            "norm.weight" | "lm_head.weight" => Some("after the hidden states that are used"),
            "rope_freqs.weight" => Some("rotary frequencies are computed"),
            _ if name.starts_with("visual.") => Some("of the vision tower"),
            _ if name.starts_with(&last) => Some("the last layer is not run"),
            _ => None,
        })
    }

    /// Cosines and sines, `[tokens, head size / 2]`. As Qwen3-VL's: the frequencies take turns
    /// between time, height and width until one of them runs out, and the rest are of time.
    fn rope(&self, at: &[[usize; 3]]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let half = c.head_dim / 2;
        // mrope_section [24, 20, 20] of the published head size of 128.
        let turns = half * 20 / 64 * 3;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for pos in at {
            for i in 0..half {
                // As transformers: the frequencies and the angles in f32.
                let freq = 1.0 / c.rope_theta.powf((2 * i) as f64 / c.head_dim as f64);
                let p = if i < turns { pos[i % 3] } else { pos[0] };
                let angle = f64::from(p as f32 * freq as f32);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        (cos, sin)
    }

    fn compile(&self, len: usize, stacks: usize) -> Result<CompiledGraph> {
        let (b, out) = self.build(len, stacks)?;
        b.compile(self.device, vec![out]).context("text encoder")
    }

    fn build(&self, len: usize, stacks: usize) -> Result<(Builder<'_>, NodeId)> {
        let c = &self.cfg;
        let mut b = Builder::new("qwen3_text_encoder", &self.ck);
        let mut x = b.input("embeds", &[1, len, c.hidden_size]);
        let half = c.head_dim / 2;
        let heads = Heads {
            count: c.n_heads,
            dim: c.head_dim,
            cos: b.input("cos", &[len, half]),
            sin: b.input("sin", &[len, half]),
            style: RopeStyle::NeoX,
        };
        for i in 0..self.layers {
            let p = format!("layers.{i}");
            let a = format!("{p}.self_attn");
            let h = b.rms_norm(x, &format!("{p}.input_layernorm.weight"), c.norm_eps)?;
            let kv = c.n_kv_heads * c.head_dim;
            let qkv = [
                b.linear(h, &format!("{a}.q_proj"), c.n_heads * c.head_dim, false)?,
                b.linear(h, &format!("{a}.k_proj"), kv, false)?,
                b.linear(h, &format!("{a}.v_proj"), kv, false)?,
            ];
            let norms = [format!("{a}.q_norm.weight"), format!("{a}.k_norm.weight")];
            let norms = [norms[0].as_str(), norms[1].as_str()];
            let h = b.attention(qkv, norms, c.norm_eps, &heads, &Mask::Causal)?;
            let h = b.linear(h, &format!("{a}.o_proj"), c.hidden_size, false)?;
            x = b.g.add(x, h);

            let norm = format!("{p}.post_attention_layernorm.weight");
            let h = b.rms_norm(x, &norm, c.norm_eps)?;
            let m = format!("{p}.mlp");
            let gate = b.linear(h, &format!("{m}.gate_proj"), c.intermediate_size, false)?;
            let up = b.linear(h, &format!("{m}.up_proj"), c.intermediate_size, false)?;
            let gate = b.g.silu(gate);
            let h = b.g.mul(gate, up);
            let h = b.linear(h, &format!("{m}.down_proj"), c.hidden_size, false)?;
            x = b.g.add(x, h);
            if i < stacks {
                let deep = b.input(&format!("deepstack{i}"), &[1, len, c.hidden_size]);
                x = b.g.add(x, deep);
            }
        }
        let x = b.own(x);
        Ok((b, x))
    }
}
