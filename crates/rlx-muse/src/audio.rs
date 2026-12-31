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

//! Muse Spark's audio tower: raw 24 kHz samples to one text row per 1920.
//!
//! Four stages each fold consecutive steps into channels, project them, and
//! run residual blocks of a causal depthwise convolution, an RMS norm and a
//! GELU MLP. There is no attention, so a long recording is encoded in pieces
//! that overlap by the convolutions' reach, all through one graph.

use crate::builder::{Built, Gb, Packing, Profile, compile};
use crate::source::{Meta, MuseSource, rms_normalize};
use anyhow::{Result, anyhow, bail};
use rlx_gguf::MetaValue;
use rlx_runtime::{CompiledGraph, Device};
use rlx_tensor::{Tensor, rlx_expr};

pub const SAMPLE_RATE: usize = 24_000;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    pub widths: Vec<usize>,
    pub folds: Vec<usize>,
    pub depths: Vec<usize>,
    pub kernel: usize,
    pub eps: f32,
}

impl AudioConfig {
    pub fn from_source(src: &MuseSource) -> Result<Self> {
        let cfg = match src.meta() {
            Meta::Hf(root) => {
                let c = root
                    .get("audio_config")
                    .ok_or_else(|| anyhow!("muse: this checkpoint has no audio tower"))?;
                let list = |k: &str| -> Result<Vec<usize>> {
                    c.get(k)
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_u64())
                                .map(|v| v as usize)
                                .collect()
                        })
                        .ok_or_else(|| anyhow!("muse: audio_config has no `{k}`"))
                };
                Self {
                    widths: list("hidden_sizes")?,
                    folds: list("patch_sizes")?,
                    depths: list("depths")?,
                    kernel: c
                        .get("conv_kernel_size")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| anyhow!("muse: audio_config has no `conv_kernel_size`"))?
                        as usize,
                    eps: c
                        .get("rms_norm_eps")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1e-6) as f32,
                }
            }
            Meta::Gguf(m) => {
                if m.get("clip.audio.projector_type")
                    .and_then(MetaValue::as_str)
                    != Some("muse-spark-audio")
                {
                    bail!("muse: {} has no Muse audio tower", src.path().display());
                }
                let list = |k: &str| -> Result<Vec<usize>> {
                    match m.get(&format!("clip.audio.{k}")) {
                        Some(MetaValue::Array(a)) => Ok(a
                            .iter()
                            .filter_map(MetaValue::as_u32)
                            .map(|v| v as usize)
                            .collect()),
                        _ => bail!("muse: mmproj has no clip.audio.{k}"),
                    }
                };
                Self {
                    widths: list("hidden_sizes")?,
                    folds: list("patch_sizes")?,
                    depths: list("depths")?,
                    kernel: m
                        .get("clip.audio.conv_kernel_size")
                        .and_then(MetaValue::as_u32)
                        .ok_or_else(|| anyhow!("muse: mmproj has no clip.audio.conv_kernel_size"))?
                        as usize,
                    eps: match m.get("clip.audio.attention.layer_norm_epsilon") {
                        Some(MetaValue::F32(e)) => *e,
                        _ => 1e-6,
                    },
                }
            }
        };
        let n = cfg.widths.len();
        if n == 0 || cfg.folds.len() != n || cfg.depths.len() != n || cfg.kernel == 0 {
            bail!("muse: malformed audio tower {cfg:?}");
        }
        Ok(cfg)
    }

    pub fn samples_per_token(&self) -> usize {
        self.folds.iter().product()
    }

    /// Tokens before a token that its value depends on.
    pub fn reach(&self) -> usize {
        let mut stride = 1;
        let mut samples = 0;
        for (f, d) in self.folds.iter().zip(&self.depths) {
            stride *= f;
            samples += d * (self.kernel - 1) * stride;
        }
        samples.div_ceil(self.samples_per_token())
    }

    /// Every canonical tensor with its shape; `mlp` = MLP width over stage
    /// width, `out` = the text width.
    pub fn expected_tensors(&self, mlp: usize, out: usize) -> Vec<(String, Vec<usize>)> {
        let mut v = Vec::new();
        let (mut block, mut c) = (0, 1);
        let stages = self.widths.iter().zip(&self.folds).zip(&self.depths);
        for (stage, ((&w, &f), &d)) in stages.enumerate() {
            v.push((format!("a.patch.{stage}.weight"), vec![w, c * f]));
            v.push((format!("a.patch.{stage}.bias"), vec![w]));
            v.push((format!("a.patch.{stage}.norm.weight"), vec![w]));
            for _ in 0..d {
                v.push((format!("a.conv1d.{block}.weight"), vec![w, 1, self.kernel]));
                v.push((format!("a.conv1d.{block}.bias"), vec![w]));
                v.push((format!("a.conv1d.{block}.norm.weight"), vec![w]));
                v.push((format!("a.blk.{block}.ffn_up.weight"), vec![w * mlp, w]));
                v.push((format!("a.blk.{block}.ffn_up.bias"), vec![w * mlp]));
                v.push((format!("a.blk.{block}.ffn_down.weight"), vec![w, w * mlp]));
                v.push((format!("a.blk.{block}.ffn_down.bias"), vec![w]));
                block += 1;
            }
            c = w;
        }
        v.push(("a.pre_ln.weight".into(), vec![c]));
        v.push(("mm.a.fc.weight".into(), vec![out, c]));
        v.push(("mm.a.fc.bias".into(), vec![out]));
        v.push(("a.post_ln.weight".into(), vec![out]));
        v
    }
}

const PCM: &str = "pcm";

fn build(cfg: &AudioConfig, src: &MuseSource, packing: Packing, tokens: usize) -> Result<Built> {
    let mut b = Gb::new("muse_audio", src, packing);
    let mut t = tokens * cfg.samples_per_token();
    let mut c = 1;
    let mut x = b.declare(PCM, &[t, 1]);
    let lin = |b: &mut Gb<'_>, key: &str, x: &Tensor| -> Result<Tensor> {
        let y = b.lin(&format!("{key}.weight"), x)?;
        let z = b.w(&format!("{key}.bias"))?;
        Ok(rlx_expr!(y + z))
    };
    let mut block = 0;
    for (s, ((&w, &f), &depth)) in cfg
        .widths
        .iter()
        .zip(&cfg.folds)
        .zip(&cfg.depths)
        .enumerate()
    {
        t /= f;
        let folded = x.reshape([t as i64, (f * c) as i64]);
        c = w;
        let y = lin(&mut b, &format!("a.patch.{s}"), &folded)?;
        x = b.rms_w(&format!("a.patch.{s}.norm.weight"), &y, cfg.eps)?;
        for _ in 0..depth {
            let key = format!("a.conv1d.{block}");
            // Time along the height axis: a one-row image would be taken for a
            // one-dimensional convolution on the CPU.
            let (nchw, back, p) = (
                [1, w as i64, t as i64, 1],
                [t as i64, w as i64],
                [1usize, 0],
            );
            let kernel =
                b.w(&format!("{key}.weight"))?
                    .reshape([w as i64, 1, cfg.kernel as i64, 1]);
            let y = x
                .transpose(p)
                .reshape(nchw)
                .pad(2, cfg.kernel - 1, 0, 0.0)
                .conv2d(&kernel, [cfg.kernel, 1], [1, 1], [0, 0], [1, 1], w)
                .reshape([w as i64, t as i64])
                .transpose(p)
                .reshape(back);
            let z = b.w(&format!("{key}.bias"))?;
            let y = b.rms_w(&format!("{key}.norm.weight"), &rlx_expr!(y + z), cfg.eps)?;
            let y = lin(&mut b, &format!("a.blk.{block}.ffn_up"), &y)?;
            let y = lin(
                &mut b,
                &format!("a.blk.{block}.ffn_down"),
                &rlx_expr!(gelu(y)),
            )?;
            x = rlx_expr!(x + y);
            block += 1;
        }
    }
    let x = b.rms_w("a.pre_ln.weight", &x, cfg.eps)?;
    let x = lin(&mut b, "mm.a.fc", &x)?;
    let x = b.rms_w("a.post_ln.weight", &x, cfg.eps)?;
    Ok(b.finish(&[&x]))
}

pub struct AudioTower {
    pub cfg: AudioConfig,
    graph: CompiledGraph,
    tokens: usize,
}

impl AudioTower {
    /// The tower in `src` (an mmproj GGUF or an HF directory).
    pub fn new(src: &MuseSource, device: Device) -> Result<Self> {
        Self::with_piece(src, device, 128)
    }

    /// [`Self::new`] with `tokens` per graph run (more than [`AudioConfig::reach`]).
    pub fn with_piece(src: &MuseSource, device: Device, tokens: usize) -> Result<Self> {
        let cfg = AudioConfig::from_source(src)?;
        if tokens <= cfg.reach() {
            bail!("muse: audio pieces need more than {} tokens", cfg.reach());
        }
        let built = build(&cfg, src, Packing::for_device(device), tokens)?;
        Ok(Self {
            graph: compile(built, src, device, Profile::Encoder)?,
            cfg,
            tokens,
        })
    }

    /// Text rows of mono 24 kHz `pcm`, one per started 1920 samples.
    pub fn encode(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        if pcm.is_empty() {
            bail!("muse: empty recording");
        }
        let per = self.cfg.samples_per_token();
        let total = pcm.len().div_ceil(per);
        let (piece, reach) = (self.tokens, self.cfg.reach());
        let mut out = Vec::new();
        let mut done = 0;
        while done < total {
            // The convolutions see zeros before the recording, not silence run
            // through the earlier stages, so only the first piece starts cold.
            let start = done.saturating_sub(reach);
            let mut x = vec![0f32; piece * per];
            let have = &pcm[start * per..pcm.len().min((start + piece) * per)];
            x[..have.len()].copy_from_slice(have);
            let y = self.graph.run(&[(PCM, &x)]).remove(0);
            let w = y.len() / piece;
            let end = (start + piece).min(total);
            out.extend_from_slice(&y[(done - start) * w..(end - start) * w]);
            done = end;
        }
        let w = out.len() / total;
        for r in out.chunks_mut(w) {
            rms_normalize(r, 1e-5);
        }
        Ok(out)
    }
}
