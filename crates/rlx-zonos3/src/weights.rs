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

//! Checkpoint tensors by one set of names, from the three published formats: the transformers
//! package's safetensors, ggml-org's GGUF pair and Zyphra's own GGUF pair.
//!
//! The formats store the same weights cut up and transformed differently. Names here follow
//! the finest cut, so that every format maps onto them by slicing rows, without copying.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, anyhow, bail};
use rlx_gguf::{GgmlType, GgufFile};
use rlx_ir::quant::QuantScheme;
use safetensors::{Dtype, SafeTensors};

use crate::graph::{read_f32, to_bytes};

/// GGUF block formats with a matmul kernel.
const PACKED: [(GgmlType, QuantScheme); 5] = [
    (GgmlType::Q8_0, QuantScheme::GgufQ8_0),
    (GgmlType::Q4_0, QuantScheme::GgufQ4_0),
    (GgmlType::Q4K, QuantScheme::GgufQ4K),
    (GgmlType::Q5K, QuantScheme::GgufQ5K),
    (GgmlType::Q6K, QuantScheme::GgufQ6K),
];

/// How a tensor's values are stored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    F32,
    F16,
    Bf16,
    /// GGUF blocks along the last axis.
    Packed(QuantScheme),
}

impl Kind {
    /// The bytes of `n` values.
    pub fn bytes(self, n: usize) -> Result<usize> {
        let (n, size) = match self {
            Kind::F32 => (n, 4),
            Kind::F16 | Kind::Bf16 => (n, 2),
            Kind::Packed(s) => {
                let block = s.gguf_block_size() as usize;
                if !n.is_multiple_of(block) {
                    bail!("{n} values in blocks of {block}");
                }
                (n / block, s.gguf_block_bytes() as usize)
            }
        };
        n.checked_mul(size).context("too many values")
    }

    pub fn decode(self, raw: &[u8], n: usize) -> Result<Vec<f32>> {
        Ok(match self {
            Kind::F32 => read_f32(raw),
            Kind::F16 => raw.chunks_exact(2).map(f16_to_f32).collect(),
            Kind::Bf16 => raw.chunks_exact(2).map(bf16_to_f32).collect(),
            Kind::Packed(s) => {
                let (dtype, _) = (PACKED.iter().find(|p| p.1 == s))
                    .ok_or_else(|| anyhow!("{s:?} is not supported"))?;
                rlx_gguf::dequant_typed(*dtype, raw, n, "tensor").map_err(|e| anyhow!("{e}"))?
            }
        })
    }
}

pub fn bf16_to_f32(b: &[u8]) -> f32 {
    half::bf16::from_le_bytes([b[0], b[1]]).to_f32()
}

pub fn f16_to_f32(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// A tensor: pieces of a file, or computed values, one after the other.
#[derive(Debug, Clone)]
pub struct Tensor<'a> {
    pub shape: Vec<usize>,
    pub kind: Kind,
    parts: Vec<Cow<'a, [u8]>>,
}

impl<'a> Tensor<'a> {
    pub fn from_f32(shape: &[usize], data: &[f32]) -> Self {
        Self {
            shape: shape.to_vec(),
            kind: Kind::F32,
            parts: vec![Cow::Owned(to_bytes(data))],
        }
    }

    pub fn bytes(&self) -> Cow<'_, [u8]> {
        match &self.parts[..] {
            [one] => Cow::Borrowed(one),
            many => Cow::Owned(many.concat()),
        }
    }

    pub fn f32(&self) -> Result<Vec<f32>> {
        self.kind.decode(&self.bytes(), self.shape.iter().product())
    }

    fn reshaped(mut self, shape: &[usize]) -> Result<Self> {
        if self.shape.iter().product::<usize>() != shape.iter().product::<usize>() {
            bail!("{:?} is not {shape:?}", self.shape);
        }
        self.shape = shape.to_vec();
        Ok(self)
    }

    /// Without axes of length one, as long as there are more than `rank`.
    fn squeezed(mut self, rank: usize) -> Self {
        while self.shape.len() > rank
            && let Some(unit) = self.shape.iter().position(|&d| d == 1)
        {
            self.shape.remove(unit);
        }
        self
    }

    /// Rows `at..at + len` of the first axis; with `drop` one row, without that axis.
    fn rows(&self, at: usize, len: usize, drop: bool) -> Result<Self> {
        let [Cow::Borrowed(raw)] = &self.parts[..] else {
            bail!("only a tensor of the file can be cut");
        };
        let all = *self.shape.first().context("a scalar")?;
        if at + len > all || !raw.len().is_multiple_of(all) {
            bail!("rows {at}..{} of {:?}", at + len, self.shape);
        }
        let row = raw.len() / all;
        let mut shape = self.shape.clone();
        shape[0] = len;
        if drop {
            shape.remove(0);
        }
        Ok(Self {
            shape,
            kind: self.kind,
            parts: vec![Cow::Borrowed(&raw[at * row..(at + len) * row])],
        })
    }

    /// The first or second half of the second axis.
    fn half(&self, second: bool) -> Result<Self> {
        let [n, rows, cols] = self.shape[..] else {
            bail!("{:?} is not a bank", self.shape);
        };
        let len = rows / 2;
        let mut out = Self {
            shape: vec![n, len, cols],
            kind: self.kind,
            parts: Vec::with_capacity(n),
        };
        for i in 0..n {
            let one = self.rows(i, 1, true)?;
            let part = one.rows(if second { len } else { 0 }, len, false)?;
            out.parts.extend(part.parts);
        }
        Ok(out)
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Result<Self> {
        let data: Vec<f32> = self.f32()?.into_iter().map(f).collect();
        Ok(Self::from_f32(&self.shape, &data))
    }
}

/// Refuse a shape with an axis of no length: it says nothing about the others, which can be of
/// any length then.
fn check_shape(shape: &[usize]) -> Result<()> {
    if shape.is_empty() || shape.contains(&0) {
        bail!("a tensor of shape {shape:?}");
    }
    Ok(())
}

/// The sizes needed to cut tensors that hold several.
#[derive(Debug, Clone)]
pub struct Cuts {
    pub gdn_inner: usize,
    pub gdn_heads: usize,
    /// Rows of the text table, then of each condition table.
    pub text_rows: usize,
    pub conditions: Vec<usize>,
    pub codebooks: usize,
    /// Rows of each of the codec head's outputs.
    pub head_outs: Vec<usize>,
}

#[derive(Default)]
pub struct Weights<'a> {
    tensors: BTreeMap<String, Tensor<'a>>,
    used: RefCell<BTreeSet<String>>,
}

/// Why a tensor is not read, when there is a reason.
fn unused_reason(name: &str) -> Option<&'static str> {
    if name.starts_with("?head.window.") {
        Some("the Hann window, which is computed")
    } else if name == "?res.bias" {
        Some("the sum of the residual codebooks' biases, which are added one by one")
    } else if name.starts_with("spk.") {
        Some("the speaker encoder, read when a clip is given")
    } else if name.starts_with("voice.") {
        Some("a voice, read when it is asked for")
    } else {
        None
    }
}

impl<'a> Weights<'a> {
    /// From the bytes of a transformers package's `model.safetensors`.
    pub fn safetensors(bytes: &'a [u8], cuts: &Cuts) -> Result<Self> {
        let mut out = Self::default();
        let file = SafeTensors::deserialize(bytes).context("safetensors")?;
        for (name, view) in file.tensors() {
            let kind = match view.dtype() {
                Dtype::F32 => Kind::F32,
                Dtype::F16 => Kind::F16,
                Dtype::BF16 => Kind::Bf16,
                // The test fixtures' codes.
                Dtype::I32 | Dtype::I64 => continue,
                other => bail!("{name}: {other:?} is not supported"),
            };
            check_shape(view.shape()).with_context(|| name.clone())?;
            let t = Tensor {
                shape: view.shape().to_vec(),
                kind,
                parts: vec![Cow::Borrowed(view.data())],
            };
            out.add_package(&name, t, cuts)
                .with_context(|| name.clone())?;
        }
        out.fold()?;
        Ok(out)
    }

    /// Add the tensors of a GGUF file, `file` being the header of `bytes`.
    pub fn add_gguf(&mut self, file: &GgufFile, bytes: &'a [u8], cuts: &Cuts) -> Result<()> {
        for t in file.tensors.values() {
            check_shape(&t.shape).with_context(|| t.name.clone())?;
            let kind = match t.dtype {
                GgmlType::F32 => Kind::F32,
                GgmlType::F16 => Kind::F16,
                GgmlType::BF16 => Kind::Bf16,
                other => Kind::Packed(
                    (PACKED.iter().find(|p| p.0 == other))
                        .ok_or_else(|| anyhow!("{}: {other:?} is not supported", t.name))?
                        .1,
                ),
            };
            let values = t.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
            let len = kind.bytes(values.unwrap_or(usize::MAX));
            let len = len.with_context(|| t.name.clone())?;
            let raw = (file.data_offset().checked_add(t.offset))
                .and_then(|start| usize::try_from(start).ok())
                .and_then(|start| bytes.get(start..start.checked_add(len)?))
                .ok_or_else(|| anyhow!("{} runs past the end of the file", t.name))?;
            let tensor = Tensor {
                // GGUF lists the innermost dimension first.
                shape: t.shape.iter().rev().copied().collect(),
                kind,
                parts: vec![Cow::Borrowed(raw)],
            };
            self.add_named_gguf(&t.name, tensor, cuts)
                .with_context(|| t.name.clone())?;
        }
        self.fold()
    }

    fn put(&mut self, name: impl Into<String>, t: Tensor<'a>) -> Result<()> {
        let name = name.into();
        if self.tensors.contains_key(&name) {
            bail!("{name} is there twice");
        }
        self.tensors.insert(name, t);
        Ok(())
    }

    /// Cut the rows of `t` into tables of the given lengths.
    fn put_cut<S: Into<String>>(
        &mut self,
        t: &Tensor<'a>,
        pieces: impl IntoIterator<Item = (S, usize)>,
    ) -> Result<()> {
        let mut at = 0;
        for (name, len) in pieces {
            self.put(name, t.rows(at, len, false)?)?;
            at += len;
        }
        if at != t.shape[0] {
            bail!("{:?} has rows left after {at}", t.shape);
        }
        Ok(())
    }

    /// One tensor a row.
    fn put_rows(&mut self, t: &Tensor<'a>, name: impl Fn(usize) -> String) -> Result<()> {
        for i in 0..t.shape[0] {
            self.put(name(i), t.rows(i, 1, true)?)?;
        }
        Ok(())
    }

    /// A tensor of the transformers package.
    fn add_package(&mut self, name: &str, t: Tensor<'a>, cuts: &Cuts) -> Result<()> {
        if let Some(rest) = name.strip_prefix("lm.") {
            return self.add_package_lm(rest, t, cuts);
        }
        if let Some(rest) = name.strip_prefix("codec.") {
            return self.add_package_codec(rest, t);
        }
        if let Some(rest) = name.strip_prefix("speaker_encoder.") {
            return self.add_package_speaker(rest, t);
        }
        self.put(format!("?{name}"), t)
    }

    fn add_package_lm(&mut self, name: &str, t: Tensor<'a>, cuts: &Cuts) -> Result<()> {
        if let Some(rest) = name.strip_prefix("layers.") {
            let (layer, part) = rest.split_once('.').context("a layer's part")?;
            let blk = |part: &str| format!("blk.{layer}.{part}");
            let experts = "feed_forward.experts.";
            return match part {
                "attention_norm.weight" => self.put(blk("attn_norm"), t),
                "ffn_norm.weight" => self.put(blk("ffn_norm"), t),
                "attention.in_proj.weight" => self.put_in_proj(layer, &t, cuts),
                "attention.conv.weight" => self.put(blk("ssm.conv"), t.squeezed(2)),
                "attention.out_weight" => self.put(blk("ssm.norm"), t),
                "attention.A_log" => self.put(blk("ssm.a"), t.map(|x| -x.exp())?),
                "attention.dt_bias" => self.put(blk("ssm.dt"), t),
                "attention.wo.weight" => self.put(blk("attn_output"), t),
                "attention.wq.weight" => self.put(blk("attn.q"), t),
                "attention.wkv.weight" => {
                    self.put_rows(&t, |i| blk(["attn.k", "attn.v"].get(i).unwrap_or(&"?kv")))
                }
                "attention.temp" => {
                    let heads = t.shape.iter().product();
                    self.put(blk("attn.temp"), t.map(f32::abs)?.reshaped(&[heads])?)
                }
                "attention.gater.weight" => self.put(blk("attn.gater"), t),
                "feed_forward.w_in.weight" => self.put_rows(&t, |i| {
                    blk(["ffn.up", "ffn.gate"].get(i).unwrap_or(&"?ffn"))
                }),
                "feed_forward.w_out.weight" => self.put(blk("ffn.down"), t),
                "feed_forward.latent_down.weight" => self.put(blk("latent.down"), t),
                "feed_forward.latent_up.weight" => self.put(blk("latent.up"), t),
                "feed_forward.router.router_linear.weight" => self.put(blk("router.linear"), t),
                "feed_forward.router.rmsnorm_eda.weight" => self.put(blk("router.norm"), t),
                "feed_forward.router.balancing_biases" => {
                    self.put(blk("router_bias"), t.map(|x| -x)?)
                }
                _ if part.strip_prefix(experts) == Some("gate_up_proj") => {
                    self.put(blk("exps.gate"), t.half(false)?)?;
                    self.put(blk("exps.up"), t.half(true)?)
                }
                _ if part.strip_prefix(experts) == Some("down_proj") => {
                    self.put(blk("exps.down"), t)
                }
                _ => self.put(format!("?lm.{name}"), t),
            };
        }
        let index = |prefix: &str| -> Option<usize> {
            name.strip_prefix(prefix)?
                .strip_suffix(".weight")?
                .parse()
                .ok()
        };
        if let Some(i) = index("multi_embedder.embedders.") {
            return match i {
                i if i == cuts.codebooks => self.put("text_embd", t),
                i => self.put(format!("audio_embd.{i}"), t),
            };
        }
        if let Some(i) = index("condition_embeddings.") {
            return self.put(format!("cond_embd.{i}"), t);
        }
        match name {
            "out_norm.weight" => self.put("output_norm", t),
            "multi_output.weight" => self.put("output", t),
            "block_attnres_queries" => self.put_rows(&t, |i| format!("res.{i}")),
            "speaker_projection.weight" => self.put("speaker_proj.weight", t),
            "speaker_projection.bias" => self.put("speaker_proj.bias", t),
            _ => self.put(format!("?lm.{name}"), t),
        }
    }

    /// The gated DeltaNet's one input projection, into its parts.
    fn put_in_proj(&mut self, layer: &str, t: &Tensor<'a>, cuts: &Cuts) -> Result<()> {
        let (inner, heads) = (cuts.gdn_inner, cuts.gdn_heads);
        let parts = [
            ("qkv", 3 * inner),
            ("gate", inner),
            ("alpha", heads),
            ("beta", heads),
        ];
        let named = parts.map(|(p, n)| (format!("blk.{layer}.ssm.{p}"), n));
        self.put_cut(t, named)
    }

    fn add_package_codec(&mut self, name: &str, t: Tensor<'a>) -> Result<()> {
        let to = if let Some(rest) = name.strip_prefix("quantizers.") {
            let (i, part) = rest.split_once('.').context("a quantizer's part")?;
            let book = match i.parse::<usize>()? {
                0 => "sem".to_string(),
                i => format!("res.{}", i - 1),
            };
            let part = match part {
                "codebook" => "codebook",
                "out_proj.weight" => "proj",
                "out_proj.bias" => "bias",
                _ => bail!("not a quantizer's tensor"),
            };
            format!("{book}.{part}")
        } else if let Some(rest) = name.strip_prefix("semantic_head.") {
            // The projection after the blocks has no part name.
            match rest.split_once('.') {
                Some((_, p @ ("weight" | "bias"))) => format!("sem_head.out.{p}"),
                Some((i, p)) => format!("sem_head.{i}.{}", convnext(p)),
                None => bail!("not a part of the semantic head"),
            }
        } else if let Some(rest) = name.strip_prefix("stages.") {
            // Odd entries of the list are the parameterless un-patching.
            let (i, part) = rest.split_once('.').context("a stage's part")?;
            let i = i.parse::<usize>()? / 2;
            match part {
                "input_proj.weight" => format!("stage.{i}.in"),
                "output_proj.weight" => format!("stage.{i}.out"),
                _ => {
                    let rest = part.strip_prefix("layers.").context("a layer")?;
                    let (l, part) = rest.split_once('.').context("a layer's part")?;
                    let part = match part {
                        "qkv.weight" => "qkv",
                        "attention_out.weight" => "wo",
                        "attention_scale" => "attn_scale",
                        "ffn.0.weight" => "ffn1",
                        "ffn.3.weight" => "ffn2",
                        other => other,
                    };
                    format!("stage.{i}.{l}.{part}")
                }
            }
        } else if let Some(rest) = name.strip_prefix("head.blocks.") {
            let (i, part) = rest.split_once('.').context("a block's part")?;
            format!("head.{i}.{}", convnext(part))
        } else if let Some(rest) = name.strip_prefix("head.outs.") {
            format!("head.out.{rest}")
        } else {
            match name {
                "head.norm.weight" | "head.norm.bias" => name.to_string(),
                "head.mixer.weight" => "mixer".to_string(),
                "to_external_kernel" => "resample".to_string(),
                _ => return self.put(format!("?codec.{name}"), t),
            }
        };
        let squeeze = name.contains("dwconv.weight") || to == "mixer" || to == "resample";
        let t = if squeeze { t.squeezed(2) } else { t };
        self.put(format!("codec.{to}"), t)
    }

    fn add_package_speaker(&mut self, name: &str, t: Tensor<'a>) -> Result<()> {
        let mut to = name.replace("feature_extractor.", "fe.");
        for (from, with) in [
            ("fe.head.0.", "fe.head.conv."),
            ("fe.head.1.", "fe.head.bn."),
            ("fe.mect_block", "fe.b"),
            (".cnn_block.", ".cnn."),
            (".conv_pw", ".pw"),
            (".shortcut.0.", ".sc."),
            (".shortcut.1.", ".sc.bn."),
            (".reduce_conv.0.", ".reduce."),
            (".reduce_conv.1.", ".reduce.bn."),
            (".reduce_project.0.", ".rproj."),
            (".reduce_project.1.", ".rproj.ln."),
            (".pos_conv.pos_conv.0.", ".pos.dw."),
            (".pos_conv.pos_conv.1.", ".pos.bn."),
            (".pos_conv.pos_conv.3.", ".pos.pw."),
            (".transformer.attention.out_proj.", ".attn.o."),
            (".transformer.attention.q_proj.", ".attn.q."),
            (".transformer.attention.k_proj.", ".attn.k."),
            (".transformer.attention.v_proj.", ".attn.v."),
            (".transformer.layer_norm.", ".ln1."),
            (".transformer.final_layer_norm.", ".ln2."),
            (
                ".transformer.feed_forward.intermediate_dense.token_moe.",
                ".moe.",
            ),
            (".transformer.feed_forward.output_dense.", ".ffn_out."),
            (".expansion_project.0.", ".eproj."),
            ("fe.dense3.inputs_weights", "fe.dense_w"),
            ("encoding_layers.linear1.", "pool.l1."),
            ("encoding_layers.linear2.", "pool.l2."),
        ] {
            to = to.replace(from, with);
        }
        // Grouped convolutions, one weight an input channel of a group.
        if let Some(conv) =
            (to.strip_suffix(".weight")).filter(|n| n.ends_with(".conv1") || n.ends_with(".conv2"))
        {
            let [out, inputs, h, w] = t.shape[..] else {
                bail!("{:?} is not a 2-D convolution", t.shape);
            };
            let data = t.f32()?;
            for i in 0..inputs {
                let part: Vec<f32> = (data.chunks_exact(h * w).skip(i).step_by(inputs))
                    .flatten()
                    .copied()
                    .collect();
                let part = Tensor::from_f32(&[out, 1, h, w], &part);
                self.put(format!("spk.{conv}.w{i}"), part)?;
            }
            return Ok(());
        }
        if to == "fe.dense_w" {
            // The stages' weights before their softmax. ggml-org's file has them after it.
            let [_, stages, ..] = t.shape[..] else {
                bail!("{:?} is not a weight for each stage", t.shape);
            };
            let logits = t.f32()?;
            let width = logits.len() / stages.max(1);
            let share = |i: usize| {
                let of_all = logits.iter().skip(i % width).step_by(width);
                1.0 / of_all.map(|x| (x - logits[i]).exp()).sum::<f32>()
            };
            let shares: Vec<f32> = (0..logits.len()).map(share).collect();
            let shares = Tensor::from_f32(&[stages, width], &shares);
            return self.put(format!("spk.{to}"), shares);
        }
        let one_dimensional = [
            ".rproj.weight",
            ".pos.dw.weight",
            ".pos.pw.weight",
            ".eproj.weight",
        ]
        .iter()
        .any(|s| to.ends_with(s))
            || to.starts_with("pool.");
        let t = if one_dimensional { t.squeezed(0) } else { t };
        self.put(format!("spk.{to}"), t)
    }

    /// A tensor of any of the GGUF files. Their names do not collide.
    fn add_named_gguf(&mut self, name: &str, t: Tensor<'a>, cuts: &Cuts) -> Result<()> {
        if let Some(rest) = name.strip_prefix("blk.") {
            let (layer, part) = rest.split_once('.').context("a layer's part")?;
            return self.add_gguf_layer(layer, part.trim_end_matches(".weight"), t, cuts);
        }
        if let Some(rest) = name.strip_prefix("a.spk.") {
            return match rest.strip_prefix("proj.") {
                Some(part) => self.put(format!("speaker_proj.{part}"), t),
                None => self.put(format!("spk.{rest}"), t),
            };
        }
        if let Some(rest) = name.strip_prefix("a.gen.wav.") {
            return self.add_mmproj_codec(rest, t, cuts);
        }
        let plain = name.trim_end_matches(".weight");
        match plain {
            "output_norm" | "output" | "text_embd" => self.put(plain, t),
            "attnres_q" => self.put_rows(&t, |i| format!("res.{i}")),
            "output_res_score" => self.put("res.last", t),
            "token_embd" => {
                let conditions = (cuts.conditions.iter().enumerate())
                    .map(|(i, &n)| (format!("cond_embd.{i}"), n));
                let text = [("text_embd".to_string(), cuts.text_rows)];
                self.put_cut(&t, text.into_iter().chain(conditions))
            }
            "a.gen.code.out_embd" => {
                let rows = t.shape[0] / cuts.codebooks;
                self.put_cut(
                    &t,
                    (0..cuts.codebooks).map(|i| (format!("audio_embd.{i}"), rows)),
                )
            }
            "a.gen.code.head" => self.put("output", t),
            _ if plain.starts_with("audio_embd.") || plain.starts_with("cond_embd.") => {
                self.put(plain, t)
            }
            _ if name.starts_with("speaker_proj.") || name.starts_with("voice.") => {
                self.put(name, t)
            }
            _ => self.add_codec_gguf(name, t),
        }
    }

    fn add_gguf_layer(
        &mut self,
        layer: &str,
        part: &str,
        t: Tensor<'a>,
        cuts: &Cuts,
    ) -> Result<()> {
        let to = match part {
            "attn_norm" | "ffn_norm" | "attn_output" => part,
            // ggml-org's names.
            "attn_res_score" | "ffn_res_score" => {
                let i = 2 * layer.parse::<usize>()? + usize::from(part == "ffn_res_score");
                return self.put(format!("res.{i}"), t);
            }
            "attn_qkv" => "ssm.qkv",
            "ssm_alpha" => "ssm.alpha",
            "ssm_beta" => "ssm.beta",
            "ssm_a" => "ssm.a",
            "ssm_dt.bias" => "ssm.dt",
            "ssm_conv1d" => "ssm.conv",
            "ssm_norm" => "ssm.norm",
            "ssm_out" => "attn_output",
            "ffn_gate_inp" => "router",
            "exp_probs_b.bias" => "router_bias",
            "attn_q_norm" => {
                // One value a head, repeated over the head's width.
                let [heads, width] = t.shape[..] else {
                    bail!("{:?} is not a row for each head", t.shape);
                };
                let all = t.f32()?;
                let each: Vec<f32> = all.iter().step_by(width).copied().collect();
                if (all.chunks_exact(width).zip(&each)).any(|(row, x)| row.iter().any(|y| y != x)) {
                    bail!("a head's values differ");
                }
                let t = Tensor::from_f32(&[heads], &each);
                return self.put(format!("blk.{layer}.attn.temp"), t);
            }
            // Zyphra's names.
            "gdn_in" => return self.put_in_proj(layer, &t, cuts),
            "gdn_norm" => "ssm.norm",
            "gdn_A_log" => {
                return self.put(format!("blk.{layer}.ssm.a"), t.map(|x| -x.exp())?);
            }
            "gdn_dt_bias" => "ssm.dt",
            "gdn_conv" => "ssm.conv",
            "router" => "router.linear",
            "router_norm" => "router.norm",
            "router_bias" => return self.put(format!("blk.{layer}.router_bias"), t.map(|x| -x)?),
            "attn_temp" => return self.put(format!("blk.{layer}.attn.temp"), t.map(f32::abs)?),
            // Both.
            // A recurrent layer's output gate or an attention layer's head gates.
            "attn_gate" if t.shape[0] == cuts.gdn_inner => "ssm.gate",
            "attn_gate" => "attn.gater",
            "attn_q" => "attn.q",
            "attn_k" => "attn.k",
            "attn_v" => "attn.v",
            "ffn_up" => "ffn.up",
            "ffn_gate" => "ffn.gate",
            "ffn_down" => "ffn.down",
            "ffn_gate_exps" => "exps.gate",
            "ffn_up_exps" => "exps.up",
            "ffn_down_exps" => "exps.down",
            "ffn_latent_down" => "latent.down",
            "ffn_latent_up" => "latent.up",
            _ => return self.put(format!("?blk.{layer}.{part}"), t),
        };
        self.put(format!("blk.{layer}.{to}"), t)
    }

    fn add_mmproj_codec(&mut self, name: &str, t: Tensor<'a>, cuts: &Cuts) -> Result<()> {
        let books = cuts.codebooks - 1;
        match name {
            "res.table" => {
                let rows = t.shape[0] / books;
                self.put_cut(
                    &t,
                    (0..books).map(|i| (format!("codec.res.{i}.table"), rows)),
                )
            }
            "res.bias" => self.put_rows(&t, |i| format!("codec.res.{i}.bias")),
            "head.out.weight" | "head.out.bias" => {
                let part = &name["head.out.".len()..];
                let outs = cuts.head_outs.iter().enumerate();
                self.put_cut(
                    &t,
                    outs.map(|(i, &n)| (format!("codec.head.out.{i}.{part}"), n)),
                )
            }
            "mixer.weight" => self.put("codec.mixer", t),
            "resample.weight" => self.put("codec.resample", t),
            "sem.table" | "sem.bias" => self.put(format!("codec.{name}"), t),
            _ => {
                let name = match name.strip_prefix("sem.") {
                    Some(rest) => format!("sem_head.{rest}"),
                    None => name.to_string(),
                };
                let name = stage_name(&name.replace(".blk.", "."));
                self.put(format!("codec.{name}"), t)
            }
        }
    }

    /// Zyphra's decoder file.
    fn add_codec_gguf(&mut self, name: &str, t: Tensor<'a>) -> Result<()> {
        let known = ["sem.", "sem_head.", "stage.", "head."];
        let name = match name {
            "res.bias" => return self.put("?res.bias", t),
            "head.mixer.weight" => "mixer".to_string(),
            "resample.kernel" => "resample".to_string(),
            _ if name.starts_with("res.") => name.to_string(),
            _ if known.iter().any(|k| name.starts_with(k)) && !name.starts_with("head.window") => {
                stage_name(&zyphra_layer(name))
            }
            _ => return self.put(format!("?{name}"), t),
        };
        self.put(format!("codec.{name}"), t)
    }

    /// Combine what one format stores in several tensors and another in one: batch norms into a
    /// scale and a shift, the router's norm into its weight.
    fn fold(&mut self) -> Result<()> {
        let names = |s: &Self, suffix: &str| -> Vec<String> {
            (s.tensors.keys())
                .filter_map(|k| k.strip_suffix(suffix).map(str::to_string))
                .collect()
        };
        let take = |s: &mut Self, name: String| -> Result<Vec<f32>> {
            (s.tensors
                .remove(&name)
                .with_context(|| format!("the checkpoint has no {name}")))?
            .f32()
        };
        for bn in names(self, ".running_var") {
            let var = take(self, format!("{bn}.running_var"))?;
            let mean = take(self, format!("{bn}.running_mean"))?;
            let weight = take(self, format!("{bn}.weight"))?;
            let bias = take(self, format!("{bn}.bias"))?;
            if [mean.len(), weight.len(), bias.len()] != [var.len(); 3] {
                bail!("the parts of the batch norm {bn} differ in length");
            }
            let scale: Vec<f32> = (weight.iter().zip(&var))
                .map(|(w, v)| w / (v + 1e-5).sqrt())
                .collect();
            let shift: Vec<f32> = (bias.iter().zip(&mean).zip(&scale))
                .map(|((b, m), s)| b - m * s)
                .collect();
            let n = [scale.len()];
            self.put(format!("{bn}.scale"), Tensor::from_f32(&n, &scale))?;
            self.put(format!("{bn}.shift"), Tensor::from_f32(&n, &shift))?;
        }
        for router in names(self, ".router.linear") {
            let linear = (self.tensors.get(&format!("{router}.router.linear")))
                .context("a router")?
                .clone();
            self.tensors.remove(&format!("{router}.router.linear"));
            let norm = take(self, format!("{router}.router.norm"))?;
            if linear.shape.last() != Some(&norm.len()) {
                let (n, shape) = (norm.len(), linear.shape);
                bail!("{router}.router.norm has {n} values for a router of {shape:?}");
            }
            let mut data = linear.f32()?;
            for row in data.chunks_exact_mut(norm.len()) {
                row.iter_mut().zip(&norm).for_each(|(x, n)| *x *= n);
            }
            let t = Tensor::from_f32(&linear.shape, &data);
            self.put(format!("{router}.router"), t)?;
        }
        Ok(())
    }

    /// The last mixing query has its own name in one format.
    pub fn name_last_query(&mut self, index: usize) -> Result<()> {
        match self.tensors.remove("res.last") {
            Some(t) => self.put(format!("res.{index}"), t),
            None => Ok(()),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// The tensor `name`, which must have `shape`.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<&Tensor<'a>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("the checkpoint has no {name}"))?;
        if t.shape != shape {
            bail!("{name} is {:?}, the config asks for {shape:?}", t.shape);
        }
        self.used.borrow_mut().insert(name.to_string());
        Ok(t)
    }

    /// [`Self::get`] in f32.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.get(name, shape)?
            .f32()
            .with_context(|| name.to_string())
    }

    /// Check that every tensor was read or has a known reason not to be.
    pub fn check_all_used(&self) -> Result<()> {
        let used = self.used.borrow();
        let left: Vec<&String> = self
            .tensors
            .keys()
            .filter(|k| !used.contains(*k) && unused_reason(k).is_none())
            .collect();
        if !left.is_empty() {
            bail!("the checkpoint has tensors this model does not know: {left:?}");
        }
        Ok(())
    }

    /// Tensors not read, with the reason.
    pub fn unused(&self) -> Vec<(String, &'static str)> {
        let used = self.used.borrow();
        self.tensors
            .keys()
            .filter(|k| !used.contains(*k))
            .map(|k| (k.clone(), unused_reason(k).unwrap_or("unknown")))
            .collect()
    }
}

/// The GGUF files' names for the parts of a ConvNeXt block.
fn convnext(part: &str) -> String {
    part.replace("dwconv.", "dw.").replace("pwconv", "pw")
}

/// `stage.1.l0.qkv` as `stage.1.0.qkv`.
fn zyphra_layer(name: &str) -> String {
    let mut parts: Vec<&str> = name.split('.').collect();
    if let ["stage", _, layer, ..] = &mut parts[..] {
        *layer = layer.strip_prefix('l').unwrap_or(layer);
    }
    parts.join(".")
}

/// Drop the `.weight` of a transformer stage's matrices, but not of its norms.
fn stage_name(name: &str) -> String {
    match name.strip_suffix(".weight") {
        Some(short) if name.starts_with("stage.") && !short.contains(".norm") => short.to_string(),
        _ => name.to_string(),
    }
}
