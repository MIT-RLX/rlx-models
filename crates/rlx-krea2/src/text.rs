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

//! The text encoder, the language model of Qwen3-VL: its states after several of its layers.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::RopeStyle;
use rlx_runtime::Device;
use rlx_z_image::TextConfig;
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::graph::{Builder, Heads, Mask};

use crate::vision::Features;

/// The states of a prompt, `[len, layers, dim]`.
#[derive(Clone, Debug)]
pub struct States {
    pub len: usize,
    pub values: Vec<f32>,
}

/// Token ids and what goes with them.
#[derive(Clone, Debug)]
pub struct Prompt {
    pub ids: Vec<u32>,
    /// Time, height and width of every token.
    pub positions: Vec<[usize; 3]>,
    /// Which tokens are of pictures.
    pub pictures: Vec<usize>,
}

/// GGUF names to those of transformers; others lose the `model.` in front.
fn rename(name: &str) -> String {
    let Some(rest) = name.strip_prefix("blk.") else {
        return match name {
            "token_embd.weight" => "embed_tokens.weight".into(),
            "output_norm.weight" => "norm.weight".into(),
            "output.weight" => "lm_head.weight".into(),
            _ => name.strip_prefix("model.").unwrap_or(name).into(),
        };
    };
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
    out
}

/// An open text encoder.
pub struct TextEncoder {
    ck: Checkpoint,
    cfg: TextConfig,
    device: Device,
    /// The states are those after so many layers.
    taps: Vec<usize>,
}

impl TextEncoder {
    /// Open a directory with `config.json`, or a single file, whose settings follow from its
    /// tensors. The states are read after each number of layers in `taps`.
    pub fn open(path: &Path, taps: &[usize], device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &["model.language_model.", "language_model."], rename)?;
        let json = path.join("config.json");
        let cfg = if json.is_file() {
            TextConfig::from_file(&json)?
        } else {
            TextConfig {
                rope_theta: 5_000_000.0,
                ..TextConfig::infer(&ck)?
            }
        };
        ensure!(
            taps.is_sorted_by(|a, b| a < b)
                && taps.first().is_some_and(|&t| t > 0)
                // The last state of transformers has a norm that the others have not.
                && taps.last().is_some_and(|&t| t < cfg.n_layers),
            "states after layers {taps:?} of a text encoder with {}",
            cfg.n_layers
        );
        Ok(Self {
            ck,
            cfg,
            device,
            taps: taps.to_vec(),
        })
    }

    pub fn config(&self) -> &TextConfig {
        &self.cfg
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
    }

    /// Encode prompts, all about the same pictures.
    pub fn encode(&self, prompts: &[Prompt], pictures: &Features) -> Result<Vec<States>> {
        let hidden = self.cfg.hidden_size;
        let Some(len) = prompts.iter().map(|p| p.ids.len()).max() else {
            return Ok(Vec::new());
        };
        for p in prompts {
            ensure!(!p.ids.is_empty(), "a prompt without tokens");
            ensure!(
                p.positions.len() == p.ids.len()
                    && p.pictures.iter().all(|&i| i < p.ids.len())
                    && std::iter::once(&pictures.embeds)
                        .chain(&pictures.deepstack)
                        .all(|f| f.len() == p.pictures.len() * hidden),
                "{} picture tokens in a prompt, {} values for them",
                p.pictures.len(),
                pictures.embeds.len()
            );
        }
        let stacks = pictures.deepstack.len();
        ensure!(
            stacks < self.layers(),
            "{stacks} levels of picture features"
        );
        let (b, outputs) = self.build(len, stacks)?;
        let mut graph = b.compile(self.device, outputs).context("text encoder")?;
        let names: Vec<String> = (0..stacks).map(|i| format!("deepstack{i}")).collect();
        let mut out = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let ids = &prompt.ids;
            let vocab = self.cfg.vocab_size;
            // No token sees a later one, so what follows the prompt does not matter.
            let mut x = self.ck.rows("embed_tokens.weight", vocab, hidden, ids)?;
            x.resize(len * hidden, 0.0);
            let put = |to: &mut [f32], from: &[f32]| {
                for (&i, row) in prompt.pictures.iter().zip(from.chunks_exact(hidden)) {
                    to[i * hidden..][..hidden].copy_from_slice(row);
                }
            };
            put(&mut x, &pictures.embeds);
            let mut deep = vec![vec![0f32; len * hidden]; stacks];
            for (to, from) in deep.iter_mut().zip(&pictures.deepstack) {
                put(to, from);
            }
            let mut at = prompt.positions.clone();
            at.resize(len, [0; 3]);
            let (cos, sin) = self.rope(&at);
            let mut inputs = vec![("embeds", &x[..]), ("cos", &cos), ("sin", &sin)];
            inputs.extend(names.iter().zip(&deep).map(|(n, v)| (n.as_str(), &v[..])));
            let states = graph.run(&inputs);
            ensure!(
                states.len() == self.taps.len() && states.iter().all(|s| s.len() == len * hidden),
                "the text encoder returned {} states",
                states.len()
            );
            let mut values = Vec::with_capacity(ids.len() * states.len() * hidden);
            for i in 0..ids.len() {
                for s in &states {
                    values.extend_from_slice(&s[i * hidden..][..hidden]);
                }
            }
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "the text encoder returned numbers that are not finite"
            );
            out.push(States {
                len: ids.len(),
                values,
            });
        }
        Ok(out)
    }

    /// Layers that are run.
    fn layers(&self) -> usize {
        self.taps.last().copied().unwrap_or(0)
    }

    /// Tensors of the file that are not used, with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        let run = self.layers();
        self.ck.unused(|name| {
            let layer = name
                .strip_prefix("layers.")
                .and_then(|n| n.split('.').next())
                .and_then(|n| n.parse::<usize>().ok());
            match name {
                "norm.weight" | "lm_head.weight" => Some("after the states that are used"),
                _ if name.starts_with("visual.") => Some("of the vision tower"),
                _ if layer.is_some_and(|l| l >= run) => Some("after the states that are used"),
                _ => None,
            }
        })
    }

    /// Cosines and sines, `[tokens, head size / 2]`: the frequencies take turns between time,
    /// height and width until one of them runs out, and the rest are of time.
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

    fn build(&self, len: usize, stacks: usize) -> Result<(Builder<'_>, Vec<NodeId>)> {
        let c = &self.cfg;
        let mut b = Builder::new("krea2_text_encoder", &self.ck);
        let mut x = b.input("embeds", &[1, len, c.hidden_size]);
        let half = c.head_dim / 2;
        let heads = Heads {
            count: c.n_heads,
            dim: c.head_dim,
            cos: b.input("cos", &[len, half]),
            sin: b.input("sin", &[len, half]),
            style: RopeStyle::NeoX,
        };
        let mut taps = Vec::with_capacity(self.taps.len());
        for i in 0..self.layers() {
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
            // As transformers has it: the state of a layer is without the picture features that
            // are added after it.
            if self.taps.contains(&(i + 1)) {
                taps.push(b.own(x));
            }
            if i < stacks {
                let deep = b.input(&format!("deepstack{i}"), &[1, len, c.hidden_size]);
                x = b.g.add(x, deep);
            }
        }
        Ok((b, taps))
    }
}
