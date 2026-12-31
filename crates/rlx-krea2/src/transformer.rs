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

//! The diffusion transformer: one stream of text, picture and reference tokens.
//!
//! Text does not see the time before it is in the stream, so each prompt goes through the layers
//! that prepare it once ([`Context`]), in a graph that is dropped before the one of the steps is
//! compiled.

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_runtime::{CompiledGraph, Device};
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::graph::Mask;

use crate::config::TransformerConfig;
use crate::lora::Lora;
use crate::names::{PREFIXES, rename};
use crate::net::{Heads, Net};
use crate::text::States;

/// A prompt as the steps take it, `[len, dim]`.
#[derive(Clone, Debug)]
pub struct Context {
    len: usize,
    states: Vec<f32>,
}

/// Pictures the transformer sees next to the one it draws: their sizes in tokens, and the tokens
/// of all of them.
#[derive(Clone, Debug, Default)]
pub struct References {
    pub sizes: Vec<[usize; 2]>,
    pub tokens: Vec<f32>,
}

/// What the graph of the steps is compiled for.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Size {
    text: usize,
    image: usize,
    references: usize,
    /// Some prompts are shorter.
    masked: bool,
}

/// An open transformer.
pub struct Transformer {
    ck: Checkpoint,
    cfg: TransformerConfig,
    loras: Vec<Lora>,
    device: Device,
    time: Option<CompiledGraph>,
    steps: Option<(Size, CompiledGraph)>,
}

fn area(size: &[usize; 2]) -> usize {
    size[0] * size[1]
}

impl Transformer {
    /// Open a directory with `config.json`, or a single file, whose settings follow from its
    /// tensors.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &PREFIXES, rename)?;
        let json = path.join("config.json");
        let cfg = if json.is_file() {
            TransformerConfig::from_file(&json)?
        } else {
            TransformerConfig::infer(&ck)?
        };
        Ok(Self {
            ck,
            cfg,
            loras: Vec::new(),
            device,
            time: None,
            steps: None,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    /// Hold matrices stored in f32 or f16 in bf16.
    pub fn floats_as_bf16(&mut self, on: bool) {
        self.ck.floats_as_bf16(on);
        (self.time, self.steps) = (None, None);
    }

    /// Add the LoRA of a file, with this strength (1 is as trained).
    pub fn add_lora(&mut self, path: &Path, strength: f32) -> Result<()> {
        let lora = Lora::open(path, strength, &self.ck)?;
        self.loras.push(lora);
        (self.time, self.steps) = (None, None);
        Ok(())
    }

    /// Prepare prompts, given as the states of the text encoder.
    pub fn contexts(&mut self, prompts: &[States]) -> Result<Vec<Context>> {
        let c = &self.cfg;
        let Some(len) = prompts.iter().map(|p| p.len).max() else {
            return Ok(Vec::new());
        };
        for p in prompts {
            ensure!(
                p.len > 0 && p.values.len() == p.len * c.text_taps * c.text_dim,
                "{} values for {} tokens of {} x {}",
                p.values.len(),
                p.len,
                c.text_taps,
                c.text_dim
            );
        }
        let masked = prompts.iter().any(|p| p.len < len);
        let (net, out) = self.build_context(len, masked)?;
        let graph = net.b.compile(self.device, vec![out]);
        let mut graph = graph.context("text layers of the transformer")?;
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            let mut values = p.values.clone();
            values.resize(len * c.text_taps * c.text_dim, 0.0);
            let seen = seen(p.len, len, 0);
            let mut inputs = vec![("text", &values[..])];
            if masked {
                inputs.push(("seen", &seen));
            }
            let mut states = run(&mut graph, &inputs, &[len * c.dim()])?.remove(0);
            states.truncate(p.len * c.dim());
            out.push(Context { len: p.len, states });
        }
        Ok(out)
    }

    fn build_context(&self, len: usize, masked: bool) -> Result<(Net<'_>, NodeId)> {
        let c = &self.cfg;
        let mut net = Net::new("krea2_text", &self.ck, &self.loras);
        // Every token is a sequence of its states in the text encoder.
        let mut x = net.b.input("text", &[len, c.text_taps, c.text_dim]);
        for i in 0..c.n_layerwise {
            let name = format!("text_fusion.layerwise_blocks.{i}");
            x = self.text_block(&mut net, x, &name, &Mask::All)?;
        }
        let x = net.b.g.transpose_(x, vec![0, 2, 1]);
        let x = net.linear(x, "text_fusion.projector", 1, false)?;
        let mut x = net.b.reshape(x, &[1, len, c.text_dim]);
        let mask = match masked {
            true => Mask::Keys(net.b.input("seen", &[1, len])),
            false => Mask::All,
        };
        for i in 0..c.n_refiner {
            let name = format!("text_fusion.refiner_blocks.{i}");
            x = self.text_block(&mut net, x, &name, &mask)?;
        }
        let x = net.norm(x, "txt_in.norm.weight", c.eps)?;
        let x = net.linear(x, "txt_in.linear_1", c.dim(), true)?;
        let x = net.b.g.gelu_approx(x);
        let x = net.linear(x, "txt_in.linear_2", c.dim(), true)?;
        let x = net.b.own(x);
        Ok((net, x))
    }

    fn text_block(&self, net: &mut Net, x: NodeId, name: &str, mask: &Mask) -> Result<NodeId> {
        let c = &self.cfg;
        let heads = Heads {
            count: c.text_heads,
            kv: c.text_kv_heads,
            dim: c.text_dim / c.text_heads,
        };
        let h = net.norm(x, &format!("{name}.norm1.weight"), c.eps)?;
        let h = net.attention(h, &format!("{name}.attn"), heads, c.eps, None, mask)?;
        let x = net.b.g.add(x, h);
        let h = net.norm(x, &format!("{name}.norm2.weight"), c.eps)?;
        let h = net.feed_forward(h, &format!("{name}.ff"), c.text_ff_dim)?;
        Ok(net.b.g.add(x, h))
    }

    /// The embedding of the time `t` (1 is noise) for the last layer and for the blocks.
    fn time(&mut self, t: f32) -> Result<[Vec<f32>; 2]> {
        let dim = self.cfg.dim();
        if self.time.is_none() {
            let mut net = Net::new("krea2_time", &self.ck, &self.loras);
            let x = net.b.input("time", &[1, self.cfg.time_dim]);
            let x = net.linear(x, "time_embed.linear_1", dim, true)?;
            let x = net.b.g.gelu_approx(x);
            let x = net.linear(x, "time_embed.linear_2", dim, true)?;
            let y = net.b.g.gelu_approx(x);
            let y = net.linear(y, "time_mod_proj", 6 * dim, true)?;
            let outputs = vec![net.b.own(x), net.b.own(y)];
            let graph = net.b.compile(self.device, outputs);
            self.time = Some(graph.context("time embedding")?);
        }
        let graph = self.time.as_mut().context("time embedding")?;
        let x = time_embedding(t, self.cfg.time_dim);
        run(graph, &[("time", &x)], &[dim, 6 * dim])?
            .try_into()
            .map_err(|_| anyhow::anyhow!("time embedding"))
    }

    /// The graph for steps of a picture of `image` tokens with any of `prompts`.
    pub fn prepare(
        &mut self,
        image: [usize; 2],
        references: &References,
        prompts: &[Context],
    ) -> Result<()> {
        let text = prompts.iter().map(|p| p.len).max().context("no prompt")?;
        self.time(0.0)?;
        self.compile_steps(Size {
            text,
            image: area(&image),
            references: references.sizes.iter().map(area).sum(),
            masked: prompts.iter().any(|p| p.len < text),
        })
    }

    fn compile_steps(&mut self, size: Size) -> Result<()> {
        if self.steps.as_ref().is_some_and(|(s, _)| *s == size) {
            return Ok(());
        }
        self.steps = None;
        let (net, out) = self.build_steps(&size)?;
        let graph = net.b.compile(self.device, vec![out]);
        self.steps = Some((size, graph.context("transformer")?));
        Ok(())
    }

    fn build_steps(&self, size: &Size) -> Result<(Net<'_>, NodeId)> {
        let c = &self.cfg;
        let dim = c.dim();
        let own = size.text + size.image;
        let len = own + size.references;
        let mut net = Net::new("krea2", &self.ck, &self.loras);
        let x = net.b.input("latents", &[1, len - size.text, c.in_channels]);
        let x = net.linear(x, "img_in", dim, true)?;
        let text = net.b.input("text", &[1, size.text, dim]);
        let mut x = net.b.g.concat_(vec![text, x], 1);
        // The references are not noisy: their time is 0.
        let mut times = vec![(0, own, net.b.input("blocks", &[1, 6, dim]))];
        if size.references > 0 {
            let still = net.b.input("still", &[1, 6, dim]);
            times.push((own, size.references, still));
        }
        let rope = ["cos", "sin"].map(|n| net.b.input(n, &[len, c.head_dim / 2]));
        let mask = match size.masked {
            true => Mask::Keys(net.b.input("seen", &[1, len])),
            false => Mask::All,
        };
        let heads = Heads {
            count: c.n_heads,
            kv: c.n_kv_heads,
            dim: c.head_dim,
        };
        for i in 0..c.n_layers {
            let name = format!("transformer_blocks.{i}");
            let table = self.table(&mut net, &name, 6)?;
            let factors: Vec<Factors> = times
                .iter()
                .map(|&(start, len, time)| Factors {
                    start,
                    len,
                    values: net.b.g.add(time, table),
                })
                .collect();
            let h = net.norm(x, &format!("{name}.norm1.weight"), c.eps)?;
            let h = modulate(&mut net, h, &factors, [Some(0), Some(1)]);
            let h = net.attention(h, &format!("{name}.attn"), heads, c.eps, Some(rope), &mask)?;
            let h = modulate(&mut net, h, &factors, [Some(2), None]);
            x = net.b.g.add(x, h);
            let h = net.norm(x, &format!("{name}.norm2.weight"), c.eps)?;
            let h = modulate(&mut net, h, &factors, [Some(3), Some(4)]);
            let h = net.feed_forward(h, &format!("{name}.ff"), c.ff_dim)?;
            let h = modulate(&mut net, h, &factors, [Some(5), None]);
            x = net.b.g.add(x, h);
        }
        let x = net.b.g.narrow_(x, 1, size.text, size.image);
        let x = net.norm(x, "final_layer.norm.weight", c.eps)?;
        let last = net.b.input("last", &[1, 1, dim]);
        let table = self.table(&mut net, "final_layer", 2)?;
        let factors = Factors {
            start: 0,
            len: size.image,
            values: net.b.g.add(last, table),
        };
        let x = modulate(&mut net, x, &[factors], [Some(0), Some(1)]);
        let x = net.linear(x, "final_layer.linear", c.in_channels, true)?;
        let x = net.b.own(x);
        Ok((net, x))
    }

    /// The learned part of `n` factors, `[1, n, dim]`; the original files have it in one row.
    fn table(&self, net: &mut Net, layer: &str, n: usize) -> Result<NodeId> {
        let (name, dim) = (format!("{layer}.scale_shift_table"), self.cfg.dim());
        let values = match self.ck.shape(&name)?.len() {
            1 => self.ck.floats(&name, &[n * dim])?,
            _ => self.ck.floats(&name, &[n, dim])?,
        };
        Ok(net.b.values(values, &[1, n, dim]))
    }

    /// The velocity of the picture `latents`, `[tokens, channels]`, at the time `t` (1 is noise).
    pub fn predict(
        &mut self,
        latents: &[f32],
        image: [usize; 2],
        t: f32,
        references: &References,
        prompt: &Context,
    ) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let n = area(&image);
        let others: usize = references.sizes.iter().map(area).sum();
        for (what, got, want) in [
            ("picture", latents.len(), n * c.in_channels),
            ("reference", references.tokens.len(), others * c.in_channels),
            ("prompt", prompt.states.len(), prompt.len * c.dim()),
        ] {
            ensure!(got == want, "{got} values for a {what} of {want}");
        }
        ensure!(n > 0 && prompt.len > 0, "nothing to draw");
        let fits = |s: &&Size| {
            (s.image, s.references) == (n, others)
                && (s.text == prompt.len || s.masked && s.text > prompt.len)
        };
        let room = self.steps.as_ref().map(|(s, _)| s).filter(fits).cloned();
        let size = room.unwrap_or(Size {
            text: prompt.len,
            image: n,
            references: others,
            masked: false,
        });
        let [last, blocks] = self.time(t)?;
        let [_, still] = match others {
            0 => [Vec::new(), Vec::new()],
            _ => self.time(0.0)?,
        };
        let text = size.text;
        let seen = seen(prompt.len, text, n + others);
        let masked = size.masked;
        self.compile_steps(size)?;

        let (cos, sin) = rope(&c, &positions(text, image, &references.sizes));
        let mut states = prompt.states.clone();
        states.resize(text * c.dim(), 0.0);
        let patches = [latents, &references.tokens].concat();
        let mut inputs = vec![
            ("latents", &patches[..]),
            ("text", &states),
            ("blocks", &blocks),
            ("last", &last),
            ("cos", &cos),
            ("sin", &sin),
        ];
        if others > 0 {
            inputs.push(("still", &still));
        }
        if masked {
            inputs.push(("seen", &seen));
        }
        let (_, graph) = self.steps.as_mut().context("transformer")?;
        Ok(run(graph, &inputs, &[n * c.in_channels])?.remove(0))
    }

    /// Tensors of the file that are not used, with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.ck.unused(|name| match name {
            "last.down.weight" | "last.up.weight" => Some("not used by the published code either"),
            _ => None,
        })
    }
}

/// The factors of a run of tokens, `[1, n, dim]`.
struct Factors {
    start: usize,
    len: usize,
    values: NodeId,
}

/// Scale each run of tokens with its own factor, then shift it. A scale with a shift is stored
/// less one.
fn modulate(net: &mut Net, x: NodeId, runs: &[Factors], at: [Option<usize>; 2]) -> NodeId {
    let b = &mut net.b;
    let mut out = Vec::with_capacity(runs.len());
    for run in runs {
        let part = match runs.len() {
            1 => x,
            _ => b.g.narrow_(x, 1, run.start, run.len),
        };
        let [scale, shift] = at.map(|at| at.map(|i| b.g.narrow_(run.values, 1, i, 1)));
        let mut y = part;
        if let Some(mut s) = scale {
            if shift.is_some() {
                let one = b.scalar(1.0);
                s = b.g.add(s, one);
            }
            y = b.g.mul(y, s);
        }
        if let Some(s) = shift {
            y = b.g.add(y, s);
        }
        out.push(y);
    }
    match out[..] {
        [one] => one,
        _ => b.g.concat_(out, 1),
    }
}

/// 1 for the keys that are seen: `own` tokens of a text with room for `text`, and `rest` after it.
fn seen(own: usize, text: usize, rest: usize) -> Vec<f32> {
    let one = |i: usize| f32::from(u8::from(i < own || i >= text));
    (0..text + rest).map(one).collect()
}

/// The outputs of a run, checked against their sizes.
fn run(
    graph: &mut CompiledGraph,
    inputs: &[(&str, &[f32])],
    sizes: &[usize],
) -> Result<Vec<Vec<f32>>> {
    let out = graph.run(inputs);
    let got: Vec<usize> = out.iter().map(Vec::len).collect();
    ensure!(
        got == sizes,
        "a graph returned {got:?} values, not {sizes:?}"
    );
    Ok(out)
}

/// Frame, row and column of every token: text is at the origin, the picture on frame 0, and each
/// reference on a frame of its own.
fn positions(text: usize, image: [usize; 2], references: &[[usize; 2]]) -> Vec<[usize; 3]> {
    let mut at = vec![[0; 3]; text];
    for (frame, &[h, w]) in std::iter::once(&image).chain(references).enumerate() {
        at.extend((0..h * w).map(|i| [frame, i / w, i % w]));
    }
    at
}

/// Cosines and sines, `[tokens, head size / 2]`.
fn rope(c: &TransformerConfig, at: &[[usize; 3]]) -> (Vec<f32>, Vec<f32>) {
    let freqs = c.axes_dims.map(|d| -> Vec<f64> {
        let one = |i: usize| 1.0 / c.rope_theta.powf((2 * i) as f64 / d as f64);
        (0..d / 2).map(one).collect()
    });
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for pos in at {
        for (&p, freqs) in pos.iter().zip(&freqs) {
            for f in freqs {
                let (s, c) = (p as f64 * f).sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }
    }
    (cos, sin)
}

fn time_embedding(t: f32, dim: usize) -> Vec<f32> {
    // As published, in f32.
    let half = dim / 2;
    let angle = |i: usize| {
        let freq = (-(10_000f64.ln() as f32) * i as f32 / half as f32).exp();
        t * 1000.0 * freq
    };
    let cos = (0..half).map(|i| angle(i).cos());
    cos.chain((0..half).map(|i| angle(i).sin())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_have_their_own_frames() {
        let want = [
            [0; 3],
            [0, 0, 0],
            [0, 0, 1],
            [1, 0, 0],
            [1, 1, 0],
            [2, 0, 0],
        ];
        assert_eq!(positions(1, [1, 2], &[[2, 1], [1, 1]]), want);
        assert_eq!(seen(1, 3, 2), [1.0, 0.0, 0.0, 1.0, 1.0]);
    }
}
