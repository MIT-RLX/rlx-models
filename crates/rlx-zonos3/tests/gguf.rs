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

//! The language model's weights under the names of the two GGUF layouts.

mod common;

use std::io::Cursor;

use common::{FIXTURES, Reference, close};
use rlx_core::AssetSource;
use rlx_gguf::{GgmlType, GgufFile, GgufWriter, MetaValue};
use rlx_runtime::Device;
use rlx_zonos3::checkpoint::Checkpoint;
use rlx_zonos3::config::Config;
use rlx_zonos3::lm::Lm;
use rlx_zonos3::tokenizer::Tokenizer;
use rlx_zonos3::weights::Weights;

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    GgmlOrg,
    Zyphra,
}

struct Source<'a> {
    r: Reference<'a>,
    cfg: Config,
}

impl Source<'_> {
    fn read(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let name = format!("lm.{name}");
        (self.r.shape(&name), self.r.f32(&name))
    }

    /// Tensors as a converter writes them, outermost dimension first.
    fn tensors(&self, layout: Layout) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let ours = layout == Layout::GgmlOrg;
        let cfg = &self.cfg.lm;
        let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut put = |name: String, shape: &[usize], x: &[f32]| {
            out.push((name, shape.to_vec(), x.to_vec()));
        };
        let d = cfg.dim;
        let embedders: Vec<_> = (0..=cfg.n_codebooks)
            .map(|i| self.read(&format!("multi_embedder.embedders.{i}.weight")))
            .collect();
        let (audio, text) = embedders.split_at(cfg.n_codebooks);
        let conditions: Vec<_> = (0..cfg.conditions.len())
            .map(|i| self.read(&format!("condition_embeddings.{i}.weight")))
            .collect();
        let joined = |tables: &[&(Vec<usize>, Vec<f32>)]| {
            let all: Vec<f32> = tables.iter().flat_map(|t| t.1.clone()).collect();
            (vec![all.len() / d, d], all)
        };
        let (queries, q) = self.read("block_attnres_queries");
        let (_, norm) = self.read("out_norm.weight");
        let (heads, head) = self.read("multi_output.weight");
        put("output_norm.weight".into(), &[d], &norm);
        if ours {
            let all: Vec<_> = text.iter().chain(&conditions).collect();
            let (shape, x) = joined(&all);
            put("token_embd.weight".into(), &shape, &x);
            let (shape, x) = joined(&audio.iter().collect::<Vec<_>>());
            put("a.gen.code.out_embd.weight".into(), &shape, &x);
            put("a.gen.code.head.weight".into(), &heads, &head);
            put("output_res_score.weight".into(), &[d], &q[q.len() - d..]);
        } else {
            for (i, (shape, x)) in audio.iter().enumerate() {
                put(format!("audio_embd.{i}.weight"), shape, x);
            }
            put("text_embd.weight".into(), &text[0].0, &text[0].1);
            for (i, (shape, x)) in conditions.iter().enumerate() {
                put(format!("cond_embd.{i}.weight"), shape, x);
            }
            put("output.weight".into(), &heads, &head);
            put("attnres_q.weight".into(), &queries, &q);
        }
        let speaker = if ours { "a.spk.proj" } else { "speaker_proj" };
        for part in ["weight", "bias"] {
            let (shape, x) = self.read(&format!("speaker_projection.{part}"));
            put(format!("{speaker}.{part}"), &shape, &x);
        }

        for l in 0..cfg.n_layers {
            let read = |part: &str| self.read(&format!("layers.{l}.{part}"));
            let blk = |part: &str| format!("blk.{l}.{part}");
            for (from, to) in [("attention_norm", "attn_norm"), ("ffn_norm", "ffn_norm")] {
                let (shape, x) = read(&format!("{from}.weight"));
                put(blk(&format!("{to}.weight")), &shape, &x);
            }
            if ours {
                put(blk("attn_res_score.weight"), &[d], &q[2 * l * d..][..d]);
                put(
                    blk("ffn_res_score.weight"),
                    &[d],
                    &q[(2 * l + 1) * d..][..d],
                );
            }
            let (out_shape, wo) = read("attention.wo.weight");
            if cfg.uses_gdn(l) {
                let (shape, x) = read("attention.in_proj.weight");
                let (_, a) = read("attention.A_log");
                let (n, dt) = read("attention.dt_bias");
                let (conv, taps) = read("attention.conv.weight");
                let conv = [conv[0], conv[2]];
                let (width, norm) = read("attention.out_weight");
                if ours {
                    let mut at = 0;
                    for (name, rows) in [
                        ("attn_qkv", 3 * cfg.gdn_inner()),
                        ("attn_gate", cfg.gdn_inner()),
                        ("ssm_alpha", cfg.gdn_heads),
                        ("ssm_beta", cfg.gdn_heads),
                    ] {
                        let part = &x[at * d..(at + rows) * d];
                        put(blk(&format!("{name}.weight")), &[rows, d], part);
                        at += rows;
                    }
                    let a: Vec<f32> = a.iter().map(|x| -x.exp()).collect();
                    put(blk("ssm_a"), &n, &a);
                    put(blk("ssm_dt.bias"), &n, &dt);
                    put(blk("ssm_conv1d.weight"), &conv, &taps);
                    put(blk("ssm_norm.weight"), &width, &norm);
                    put(blk("ssm_out.weight"), &out_shape, &wo);
                } else {
                    put(blk("gdn_in.weight"), &shape, &x);
                    put(blk("gdn_A_log"), &n, &a);
                    put(blk("gdn_dt_bias"), &n, &dt);
                    put(blk("gdn_conv.weight"), &conv, &taps);
                    put(blk("gdn_norm.weight"), &width, &norm);
                    put(blk("attn_output.weight"), &out_shape, &wo);
                }
            } else {
                put(blk("attn_output.weight"), &out_shape, &wo);
                let (shape, x) = read("attention.wq.weight");
                put(blk("attn_q.weight"), &shape, &x);
                let (shape, x) = read("attention.wkv.weight");
                let half = x.len() / 2;
                put(blk("attn_k.weight"), &shape[1..], &x[..half]);
                put(blk("attn_v.weight"), &shape[1..], &x[half..]);
                let (shape, x) = read("attention.gater.weight");
                put(blk("attn_gate.weight"), &shape, &x);
                let (_, x) = read("attention.temp");
                if ours {
                    let wide: Vec<f32> = (x.iter())
                        .flat_map(|x| vec![x.abs(); cfg.head_dim])
                        .collect();
                    put(blk("attn_q_norm.weight"), &[x.len(), cfg.head_dim], &wide);
                } else {
                    put(blk("attn_temp"), &[x.len()], &x);
                }
            }
            if l == 0 {
                let (shape, x) = read("feed_forward.w_in.weight");
                let half = x.len() / 2;
                put(blk("ffn_up.weight"), &shape[1..], &x[..half]);
                put(blk("ffn_gate.weight"), &shape[1..], &x[half..]);
                let (shape, x) = read("feed_forward.w_out.weight");
                put(blk("ffn_down.weight"), &shape, &x);
                continue;
            }
            let (shape, x) = read("feed_forward.experts.gate_up_proj");
            let (rows, width) = (shape[1] / 2, shape[2]);
            for (i, name) in ["ffn_gate_exps", "ffn_up_exps"].into_iter().enumerate() {
                let half: Vec<f32> = (x.chunks_exact(rows * width).skip(i).step_by(2))
                    .flatten()
                    .copied()
                    .collect();
                put(
                    blk(&format!("{name}.weight")),
                    &[shape[0], rows, width],
                    &half,
                );
            }
            let (shape, x) = read("feed_forward.experts.down_proj");
            put(blk("ffn_down_exps.weight"), &shape, &x);
            for part in ["latent_down", "latent_up"] {
                let (shape, x) = read(&format!("feed_forward.{part}.weight"));
                put(blk(&format!("ffn_{part}.weight")), &shape, &x);
            }
            let (shape, linear) = read("feed_forward.router.router_linear.weight");
            let (_, norm) = read("feed_forward.router.rmsnorm_eda.weight");
            let (n, bias) = read("feed_forward.router.balancing_biases");
            if ours {
                let folded: Vec<f32> = (linear.iter().zip(norm.iter().cycle()))
                    .map(|(x, n)| x * n)
                    .collect();
                let bias: Vec<f32> = bias.iter().map(|x| -x).collect();
                put(blk("ffn_gate_inp.weight"), &shape, &folded);
                put(blk("exp_probs_b.bias"), &n, &bias);
            } else {
                put(blk("router.weight"), &shape, &linear);
                put(blk("router_norm.weight"), &[d], &norm);
                put(blk("router_bias"), &n, &bias);
            }
        }
        out
    }
}

/// A GGUF file, with `packed` for the matrices whose rows are whole blocks.
fn file(tensors: &[(String, Vec<usize>, Vec<f32>)], packed: GgmlType) -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.set_arch("zonos3");
    for (name, shape, x) in tensors {
        let fits = shape.len() > 1 && shape[shape.len() - 1].is_multiple_of(32);
        let dtype = if fits { packed } else { GgmlType::F32 };
        let shape = shape.iter().rev().copied().collect();
        let bytes = rlx_gguf::quantize(x, dtype).expect("values");
        w.add_tensor_bytes(name, shape, dtype, bytes)
            .expect("a tensor");
    }
    let mut out = Cursor::new(Vec::new());
    w.write(&mut out).expect("a file");
    out.into_inner()
}

#[test]
fn both_layouts_hold_the_packages_weights() {
    for (name, bytes) in FIXTURES {
        let r = Reference::new(bytes);
        let cfg = Config::parse(&r.meta["config"]).expect("a config");
        let package = r.package();
        let last = 2 * cfg.lm.n_layers;
        let mut want =
            Weights::safetensors(&package["model.safetensors"], &cfg.cuts()).expect("weights");
        want.name_last_query(last).expect("a query");
        let source = Source { r, cfg };
        for layout in [Layout::GgmlOrg, Layout::Zyphra] {
            let bytes = file(&source.tensors(layout), GgmlType::F32);
            let header = GgufFile::header_from_bytes(&bytes).expect("a header");
            let mut got = Weights::default();
            got.add_gguf(&header, &bytes, &source.cfg.cuts())
                .expect("weights");
            got.name_last_query(last).expect("a query");
            let mut compared = 0;
            for key in want
                .names()
                .filter(|k| !k.starts_with("codec.") && !k.starts_with("spk."))
            {
                let shape = want.shape(key).expect("a shape");
                let (a, b) = (got.f32(key, shape), want.f32(key, shape));
                assert_eq!(a.expect("a tensor"), b.expect("a tensor"), "{name} {key}");
                compared += 1;
            }
            assert_eq!(
                got.names().count(),
                compared,
                "{name}: nothing else is there"
            );
            assert!(compared > 40, "{compared}");
        }
    }
}

/// The packed kernels, against the same values unpacked.
#[test]
fn packed_weights_give_what_their_values_give() {
    let r = Reference::new(FIXTURES[0].1);
    let cfg = Config::parse(&r.meta["config"]).expect("a config");
    let rows = r.ints("lm.plain.rows");
    let source = Source { r, cfg };
    let cfg = &source.cfg;
    let logits = |bytes: &[u8]| {
        let header = GgufFile::header_from_bytes(bytes).expect("a header");
        let mut w = Weights::default();
        w.add_gguf(&header, bytes, &cfg.cuts()).expect("weights");
        w.name_last_query(2 * cfg.lm.n_layers).expect("a query");
        let mut lm = Lm::new(&cfg.lm, &w, Device::Cpu).expect("a model");
        let mut cache = lm.new_cache();
        let mut out = Vec::new();
        let rows = lm.embed(&rows).expect("rows");
        for part in rows.chunks(9 * cfg.lm.dim) {
            let hidden = lm.feed(&mut cache, part).expect("a step");
            out.extend(lm.logits(&hidden).expect("logits"));
        }
        out
    };
    let mut tensors = source.tensors(Layout::GgmlOrg);
    let exact = logits(&file(&tensors, GgmlType::F32));
    for (dtype, distance) in [(GgmlType::Q8_0, 1e-4), (GgmlType::Q4_0, 1e-2)] {
        let packed = logits(&file(&tensors, dtype));
        for (_, shape, x) in &mut tensors {
            if shape.len() > 1 && shape[shape.len() - 1].is_multiple_of(32) {
                let raw = rlx_gguf::quantize(x, dtype).expect("values");
                *x = rlx_gguf::dequant_typed(dtype, &raw, x.len(), "x").expect("values");
            }
        }
        let unpacked = logits(&file(&tensors, GgmlType::F32));
        close(&format!("{dtype:?}"), &packed, &unpacked, 3e-5);
        // It did use other weights.
        assert!(common::error(&packed, &exact) > distance);
    }
}

/// The names of the rows after the text's are not tokens a text can have.
#[test]
fn a_gguf_tokenizer_ends_where_the_text_does() {
    let words = |all: &[&str]| {
        MetaValue::Array(
            all.iter()
                .map(|s| MetaValue::String(s.to_string()))
                .collect(),
        )
    };
    let tokens = [
        "<|bos|>",
        "<|eos|>",
        "a",
        "b",
        "ab",
        "<|text_pad|>",
        "<|fmax_0|>",
        "<|fmax_unk|>",
    ];
    let mut w = GgufWriter::new();
    w.set_arch("zonos3");
    w.set_meta("tokenizer.ggml.pre", MetaValue::String("zonos3".into()));
    w.set_meta("tokenizer.ggml.tokens", words(&tokens));
    w.set_meta("tokenizer.ggml.merges", words(&["a b"]));
    w.set_meta("tokenizer.ggml.bos_token_id", MetaValue::U32(0));
    w.set_meta("tokenizer.ggml.eos_token_id", MetaValue::U32(1));
    let mut out = Cursor::new(Vec::new());
    w.write(&mut out).expect("a file");
    let header = GgufFile::header_from_bytes(&out.into_inner()).expect("a header");
    let tokenizer = Tokenizer::from_gguf(&header).expect("a tokenizer");
    assert_eq!(tokenizer.size(), 5);
    assert_eq!(tokenizer.encode("aba"), [0, 4, 2, 1]);
    // Spelled out, for there are no such tokens; the letters it does know are a and b.
    assert_eq!(tokenizer.encode("a<|fmax_0|>b"), [0, 2, 2, 3, 1]);
}

/// The second file of a pair is known by `zac` anywhere in its name.
#[test]
fn a_renamed_codec_file_is_found() {
    let bytes = |arch: &str| {
        let mut w = GgufWriter::new();
        w.set_arch(arch);
        let words = |all: &[&str]| {
            MetaValue::Array(
                all.iter()
                    .map(|s| MetaValue::String(s.to_string()))
                    .collect(),
            )
        };
        w.set_meta("tokenizer.ggml.pre", MetaValue::String("zonos3".into()));
        w.set_meta(
            "tokenizer.ggml.tokens",
            words(&["<|bos|>", "<|eos|>", "a", "b", "ab"]),
        );
        w.set_meta("tokenizer.ggml.merges", words(&["a b"]));
        w.set_meta("tokenizer.ggml.bos_token_id", MetaValue::U32(0));
        w.set_meta("tokenizer.ggml.eos_token_id", MetaValue::U32(1));
        let mut out = Cursor::new(Vec::new());
        w.write(&mut out).expect("a file");
        out.into_inner()
    };
    for codec in ["zac-keep2.gguf", "ZONOS3-zac-keep2.gguf"] {
        let files = [
            ("backbone-ptq.gguf".to_string(), bytes("zonos3")),
            (codec.to_string(), bytes("mossdual_istft")),
        ];
        let files = AssetSource::memory(files.into());
        for weights in [None, Some("backbone-ptq.gguf")] {
            let opened = Checkpoint::open(&files, weights).map(|_| ());
            opened.unwrap_or_else(|e| panic!("{codec}: {e:#}"));
        }
    }
}

/// One layout has the weights of the speaker encoder's stages before their softmax, the other
/// after it.
#[test]
fn the_speaker_encoders_stages_weigh_the_same_in_both_layouts() {
    let r = Reference::new(FIXTURES[0].1);
    let cfg = Config::parse(&r.meta["config"]).expect("a config");
    let name = "speaker_encoder.feature_extractor.dense3.inputs_weights";
    let (shape, logits) = (r.shape(name), r.f32(name));
    let (stages, width) = (shape[1], logits.len() / shape[1]);
    let mut shares: Vec<f32> = logits.iter().map(|x| x.exp()).collect();
    for i in 0..width {
        let total: f32 = shares.iter().skip(i).step_by(width).sum();
        shares[i..]
            .iter_mut()
            .step_by(width)
            .for_each(|x| *x /= total);
    }
    let tensor = ("a.spk.fe.dense_w".to_string(), vec![stages, width], shares);
    let bytes = file(&[tensor], GgmlType::F32);
    let header = GgufFile::header_from_bytes(&bytes).expect("a header");
    let mut gguf = Weights::default();
    gguf.add_gguf(&header, &bytes, &cfg.cuts())
        .expect("weights");
    let files = r.package();
    let package = Weights::safetensors(&files["model.safetensors"], &cfg.cuts()).expect("weights");
    let read = |w: &Weights| w.f32("spk.fe.dense_w", &[stages, width]).expect("shares");
    close("shares", &read(&gguf), &read(&package), 1e-6);
    assert!(common::error(&read(&package), &vec![1.0 / stages as f32; logits.len()]) > 1e-3);
}
