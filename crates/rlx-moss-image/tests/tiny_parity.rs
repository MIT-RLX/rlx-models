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

//! Small random models against the code of the published pipeline, transformers, diffusers and
//! ComfyUI (`scripts/moss_image_dump_reference.py tiny`).

mod common;

use std::path::{Path, PathBuf};

use common::*;
use rlx_gguf::{GgmlType, GgufWriter, MetaValue};
use rlx_moss_image::{
    Caption, Denoiser, Generator, Guidance, Latent, Lora, Maps, Schedule, Step, TextEncoder,
    Transformer, Vae, control_levels, denoise,
};
use rlx_runtime::Device;
use safetensors::Dtype;
use safetensors::tensor::TensorView;

const CPU: Device = Device::Cpu;
const SIZE: [usize; 2] = [4, 6];
const SIGMA: f32 = 0.7;

/// The measure of every comparison here must not lose a NaN, or an error before one.
#[test]
fn rel_err_keeps_nan() {
    let want = [1.0; 3];
    assert!(rel_err(&[5.0, f32::NAN, 1.0], &want).is_nan());
    assert!(rel_err(&[f32::NAN, 1.0, 1.0], &want).is_nan());
    assert_eq!(rel_err(&[1.0, 5.0, 2.0], &want), 4.0);
}

/// The transformer in the layout of the original repository.
fn original(dir: &TempDir) -> PathBuf {
    let path = dir.join("transformer");
    write_part(&path, TRANSFORMER, "diffusion_pytorch_model.safetensors");
    path
}

fn open(path: &Path, loras: Vec<Lora>) -> Transformer {
    Transformer::open(path, None, loras, CPU).unwrap()
}

fn caption(i: usize) -> Caption {
    let (r, name) = (Reference::new(TEXT), format!("hidden.{i}"));
    Caption {
        len: r.shape(&name)[0],
        states: r.f32s(&name),
    }
}

fn step<'a>(latent: &'a [f32], text: &'a [f32], skip: &'a [usize]) -> Step<'a> {
    Step {
        latent,
        control: &[],
        sigma: SIGMA,
        text,
        skip,
    }
}

/// The first case of the fixture: the model's output and the reference.
fn first_case(path: &Path) -> (Vec<f32>, Vec<f32>) {
    let r = Reference::new(TRANSFORMER);
    let model = open(path, Vec::new());
    let text = model.embed_text(&caption(0)).unwrap();
    let mut d = model.denoiser(SIZE, &[6], None, &[]).unwrap();
    assert!(model.unused().unwrap().len() <= 1);
    let y = d.predict(&step(&r.f32s("x"), &text, &[])).unwrap();
    (y, r.f32s("y.0"))
}

#[test]
fn text_encoder() {
    let dir = TempDir::new();
    write_part(&dir.0, TEXT, "model.safetensors");
    let r = Reference::new(TEXT);
    let model = TextEncoder::open(&dir.0, CPU).unwrap();
    // The three prompts differ in length and share one graph.
    let ids: Vec<_> = (0..3).map(|i| r.u32s(&format!("ids.{i}"))).collect();
    let got = model.encode(&ids).unwrap();
    for (i, c) in got.iter().enumerate() {
        assert_eq!(c.len, ids[i].len());
        let want = r.f32s(&format!("hidden.{i}"));
        assert_close(&format!("prompt {i}"), &c.states, &want);
    }
    assert_eq!(model.unused().unwrap(), Vec::<String>::new());
    // Bad input is an error, and the next call works.
    assert!(model.encode(&[vec![300]]).is_err());
    assert!(model.encode(&[vec![]]).is_err());
    let again = model.encode(&ids[..1]).unwrap();
    assert_close("again", &again[0].states, &r.f32s("hidden.0"));
}

/// ComfyUI's files have the language model under another prefix, next to parts that are not used.
#[test]
fn text_encoder_with_other_parts() {
    let dir = TempDir::new();
    let mut all = Tensors::new();
    for (name, t) in weights(TEXT) {
        all.insert(format!("model.language_model.{name}"), t);
    }
    for name in [
        "model.visual.pos_embed.weight",
        "mtp.fc.weight",
        "lm_head.weight",
    ] {
        all.insert(name.into(), (vec![2, 2], vec![0.0; 4]));
    }
    let file = dir.join("qwen.safetensors");
    write_safetensors(&file, &all);
    // Without settings the file is taken to be a published model, in which 64 values of a head
    // turn; the heads here have 32.
    let model = TextEncoder::open(&file, CPU).unwrap();
    assert!(model.encode(&[vec![1, 2]]).is_err());
    let config = metadata(TEXT, "config").to_string();
    std::fs::write(dir.join("config.json"), config).unwrap();
    let model = TextEncoder::open(&dir.0, CPU).unwrap();
    let r = Reference::new(TEXT);
    let got = model.encode(&[r.u32s("ids.2")]).unwrap();
    assert_close("prefixed", &got[0].states, &r.f32s("hidden.2"));
    assert_eq!(model.unused().unwrap().len(), 3);
}

#[test]
fn transformer() {
    let dir = TempDir::new();
    let r = Reference::new(TRANSFORMER);
    let model = open(&original(&dir), Vec::new());
    let texts: Vec<_> = (0..3)
        .map(|i| model.embed_text(&caption(i)).unwrap())
        .collect();
    for (i, t) in texts.iter().enumerate() {
        assert_close(&format!("text {i}"), t, &r.f32s(&format!("tokens.{i}")));
    }
    // One graph with room for the longest text and blocks that can be left out.
    let mut d = model.denoiser(SIZE, &[6, 41, 5], None, &[0, 1, 2]).unwrap();
    let x = r.f32s("x");
    let cases: [(usize, &[usize]); 4] = [(0, &[]), (2, &[]), (1, &[1]), (0, &[0, 2])];
    for (i, (text, skip)) in cases.into_iter().enumerate() {
        let y = d.predict(&step(&x, &texts[text], skip)).unwrap();
        assert_close(&format!("case {i}"), &y, &r.f32s(&format!("y.{i}")));
    }
    let mut d = model.denoiser([3, 1], &[6], None, &[]).unwrap();
    let top = r.f32s("x.top");
    let at = Step {
        sigma: 1.0,
        ..step(&top, &texts[0], &[])
    };
    assert_close("first step", &d.predict(&at).unwrap(), &r.f32s("y.top"));
    let unused = model.unused().unwrap();
    assert!(unused.len() == 1 && unused[0].starts_with("rope.bands"));

    // What does not fit the graph is an error, and the next call works.
    for bad in [
        step(&x, &texts[0], &[]),
        step(&top, &texts[1], &[]),
        step(&top, &texts[0], &[1]),
        step(&top, &texts[0][1..], &[]),
        Step { control: &x, ..at },
    ] {
        assert!(d.predict(&bad).is_err());
    }
    assert_close("again", &d.predict(&at).unwrap(), &r.f32s("y.top"));
    assert!(model.denoiser(SIZE, &[6], None, &[3]).is_err());
    assert!(model.denoiser(SIZE, &[], None, &[]).is_err());
    assert!(model.denoiser([0, 6], &[6], None, &[]).is_err());
    let mut short = caption(0);
    short.states.pop();
    assert!(model.embed_text(&short).is_err());
}

/// The weights as ComfyUI's files have them: queries, keys and values in one matrix.
fn fused(prefix: &str) -> Tensors {
    let mut from = weights(TRANSFORMER);
    from.remove("rope.bands");
    let mut out = Tensors::new();
    for i in 0..3 {
        let p = format!("layers.{i}.proj");
        let parts = ["q", "k", "v"].map(|n| from.remove(&format!("{p}.{n}.weight")).unwrap().1);
        let dim = parts[0].len().isqrt();
        let name = format!("{prefix}{p}.qkv.weight");
        out.insert(name, (vec![3 * dim, dim], parts.concat()));
    }
    out.extend(from.into_iter().map(|(n, t)| (format!("{prefix}{n}"), t)));
    out
}

#[test]
fn fused_single_file() {
    let dir = TempDir::new();
    let file = dir.join("moss.safetensors");
    write_safetensors(&file, &fused("model.diffusion_model."));
    let (got, want) = first_case(&file);
    assert_close("fused", &got, &want);
}

/// Reference pictures for the edit adapter, with separate and with fused matrices.
#[test]
fn edit_lora() {
    let dir = TempDir::new();
    let r = Reference::new(TRANSFORMER);
    let lora = write_lora(&dir.0, "edit");
    let file = dir.join("fused.safetensors");
    write_safetensors(&file, &fused(""));
    let refs = [[2, 3], [3, 2]]
        .iter()
        .enumerate()
        .map(|(i, &size)| Latent {
            size,
            values: r.f32s(&format!("ref.{i}")),
        });
    let refs: Vec<Latent> = refs.collect();
    let (x, want) = (r.f32s("x"), r.f32s("y.edit"));
    for path in [original(&dir), file] {
        let model = open(&path, vec![Lora::open(&lora, 1.0).unwrap()]);
        let text = model.embed_text(&caption(0)).unwrap();
        let states = || Some(model.references(&refs).unwrap());
        let mut d = model.denoiser(SIZE, &[6], states(), &[]).unwrap();
        model.unused().unwrap();
        let got = d.predict(&step(&x, &text, &[])).unwrap();
        assert_close("edit", &got, &want);
        // With a longer text in the graph.
        let mut d = model.denoiser(SIZE, &[6, 9], states(), &[]).unwrap();
        let got = d.predict(&step(&x, &text, &[])).unwrap();
        assert_close("edit, masked", &got, &want);
        // The references count.
        let mut d = model.denoiser(SIZE, &[6], None, &[]).unwrap();
        let got = d.predict(&step(&x, &text, &[])).unwrap();
        assert!(rel_err(&got, &want) > 1e-3);
        assert!(model.references(&[]).is_err());
    }
    // An adapter of another model is an error.
    let mut other = made(&metadata(TRANSFORMER, "loras")["edit"]);
    other.insert("blocks.0.lora_A".into(), (vec![1, 1], vec![0.0]));
    write_safetensors(&lora, &other);
    let model = open(&original(&dir), vec![Lora::open(&lora, 1.0).unwrap()]);
    model.denoiser(SIZE, &[6], None, &[]).unwrap();
    let e = format!("{:#}", model.unused().unwrap_err());
    assert!(e.contains("blocks.0.lora_A"), "{e}");
}

/// The control adapter widens the layer the latent image goes into.
#[test]
fn control_lora() {
    let dir = TempDir::new();
    let r = Reference::new(TRANSFORMER);
    let lora = write_lora(&dir.0, "control");
    let model = open(&original(&dir), vec![Lora::open(&lora, 0.5).unwrap()]);
    assert_eq!(model.controls(), 2);
    let text = model.embed_text(&caption(0)).unwrap();
    assert_close("text", &text, &r.f32s("tokens.control"));
    let mut d = model.denoiser(SIZE, &[6], None, &[]).unwrap();
    let unused = model.unused().unwrap();
    assert_eq!(unused.len(), 3, "{unused:?}");
    let (x, maps) = (r.f32s("x"), r.f32s("maps"));
    let off = step(&x, &text, &[]);
    let on = Step {
        control: &maps,
        ..off
    };
    assert_close("control", &d.predict(&on).unwrap(), &r.f32s("y.control"));
    let got = d.predict(&off).unwrap();
    assert_close("no control", &got, &r.f32s("y.uncontrolled"));
    let twice = ["control", "control"].map(|n| Lora::open(&write_lora(&dir.0, n), 1.0).unwrap());
    let e = Transformer::open(&original(&dir), None, twice.into(), CPU);
    assert!(e.is_err());
}

/// Write the matrices in `dtype` where whole blocks fit a row, and the same numbers in f32.
fn quantized(
    dir: &Path,
    tensors: &Tensors,
    dtype: GgmlType,
    keys: &[(&str, MetaValue)],
    arch: &str,
) -> (PathBuf, Tensors) {
    let mut w = GgufWriter::new();
    w.set_arch(arch);
    for (k, v) in keys {
        w.set_meta(*k, v.clone());
    }
    let mut plain = Tensors::new();
    let mut packed = 0;
    for (name, (shape, data)) in tensors {
        let block = if dtype == GgmlType::BF16 { 1 } else { 32 };
        let fits = shape.len() == 2 && shape[0] > 1 && shape[1].is_multiple_of(block);
        let t = if fits { dtype } else { GgmlType::F32 };
        packed += usize::from(fits);
        let bytes = rlx_gguf::quantize(data, t).unwrap();
        let back = rlx_gguf::dequant_typed(t, &bytes, data.len(), name).unwrap();
        plain.insert(name.clone(), (shape.clone(), back));
        let ggml = shape.iter().rev().copied().collect();
        w.add_tensor_bytes(name.clone(), ggml, t, bytes).unwrap();
    }
    assert!(packed > 10);
    let path = dir.join(format!("{dtype}.gguf"));
    w.write_to_path(&path).unwrap();
    (path, plain)
}

#[test]
fn transformer_gguf() {
    let dir = TempDir::new();
    let all = weights(TRANSFORMER);
    for dtype in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::BF16] {
        let (gguf, plain) = quantized(&dir.0, &all, dtype, &[], "moss_image");
        let file = dir.join("plain.safetensors");
        write_safetensors(&file, &plain);
        let (got, exact) = first_case(&gguf);
        let (want, _) = first_case(&file);
        assert_close(&format!("transformer {dtype}"), &got, &want);
        // Quantization changes the numbers: the test compares what it means to.
        assert!(rel_err(&got, &exact) > 1e-4, "{dtype}");
    }
}

/// The value heads of `v` in the order of a GGUF, along the rows (or the columns).
fn tiled(v: &(Vec<usize>, Vec<f32>), from: usize, columns: bool) -> (Vec<usize>, Vec<f32>) {
    // 2 key heads, 4 value heads; `from` rows before the values stay.
    let (keys, heads) = (2, 4);
    let (shape, data) = v;
    let rows = if columns { shape[1] } else { shape[0] };
    let size = (rows - from) / heads;
    let source = |r: usize| {
        if r < from {
            return r;
        }
        let (h, i) = ((r - from) / size, (r - from) % size);
        from + (h % keys * (heads / keys) + h / keys) * size + i
    };
    let width = data.len() / shape[0];
    let mut out = vec![0.0; data.len()];
    for r in 0..shape[0] {
        for c in 0..width {
            let (sr, sc) = if columns {
                (r, source(c))
            } else {
                (source(r), c)
            };
            out[r * width + c] = data[sr * width + sc];
        }
    }
    (shape.clone(), out)
}

/// The text encoder under the names of a GGUF, with its order of heads and its norms.
fn gguf_text() -> Tensors {
    let names = [
        ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
        ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
        ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
        ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
        ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
        ("linear_attn.dt_bias", "ssm_dt.bias"),
        ("linear_attn.A_log", "ssm_a"),
        ("linear_attn.norm.weight", "ssm_norm.weight"),
        ("linear_attn.out_proj.weight", "ssm_out.weight"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"),
        ("self_attn.q_norm", "attn_q_norm"),
        ("self_attn.k_norm", "attn_k_norm"),
        ("post_attention_layernorm", "post_attention_norm"),
        ("input_layernorm", "attn_norm"),
        ("mlp.gate_proj", "ffn_gate"),
        ("mlp.up_proj", "ffn_up"),
        ("mlp.down_proj", "ffn_down"),
        ("embed_tokens", "token_embd"),
    ];
    let mut out = Tensors::new();
    for (name, mut t) in weights(TEXT) {
        let end = name.rsplit_once("linear_attn.").map(|(_, e)| e.to_string());
        t = match end.as_deref() {
            Some("in_proj_qkv.weight" | "conv1d.weight") => tiled(&t, 64, false),
            Some("in_proj_z.weight" | "in_proj_a.weight" | "in_proj_b.weight" | "dt_bias") => {
                tiled(&t, 0, false)
            }
            Some("out_proj.weight") => tiled(&t, 0, true),
            Some("A_log") => {
                let (s, v) = tiled(&t, 0, false);
                (s, v.iter().map(|v| -v.exp()).collect())
            }
            _ => t,
        };
        if name.contains("norm") && !name.contains("linear_attn") {
            t.1.iter_mut().for_each(|v| *v += 1.0);
        }
        if name.contains("conv1d") {
            t.0.remove(1);
        }
        let mut name = name.replace("layers.", "blk.");
        for (from, to) in names {
            name = name.replace(from, to);
        }
        if name == "norm.weight" {
            name = "output_norm.weight".into();
        }
        out.insert(name, t);
    }
    out
}

#[test]
fn text_encoder_gguf() {
    let dir = TempDir::new();
    let u = |k, v| (k, MetaValue::U32(v));
    let keys = [
        u("qwen35.embedding_length", 64),
        u("qwen35.feed_forward_length", 96),
        u("qwen35.block_count", 3),
        u("qwen35.attention.head_count", 2),
        u("qwen35.attention.head_count_kv", 1),
        u("qwen35.rope.dimension_count", 8),
        ("qwen35.rope.freq_base", MetaValue::F32(1e7)),
        (
            "qwen35.attention.layer_norm_rms_epsilon",
            MetaValue::F32(1e-6),
        ),
    ];
    let r = Reference::new(TEXT);
    let ids = [r.u32s("ids.2")];
    let mut all = gguf_text();
    let encode = |all: &Tensors, dtype| {
        let (gguf, plain) = quantized(&dir.0, all, dtype, &keys, "qwen35");
        let model = TextEncoder::open(&gguf, CPU).unwrap();
        let states = model.encode(&ids).unwrap().remove(0).states;
        assert_eq!(model.unused().unwrap(), Vec::<String>::new());
        (states, plain)
    };
    let want = r.f32s("hidden.2");
    let (got, _) = encode(&all, GgmlType::F32);
    assert_close("heads in another order", &got, &want);
    let (got, plain) = encode(&all, GgmlType::Q8_0);
    assert!(rel_err(&got, &want) > 1e-4);
    all = plain;
    let (same, _) = encode(&all, GgmlType::F32);
    assert_close("text encoder Q8_0", &got, &same);
}

/// ComfyUI's int8 files: each run of 256 inputs is turned by a Hadamard matrix. Here 16, which
/// fits the small model.
#[test]
fn int8_convrot() {
    const TURN: usize = 16;
    let dir = TempDir::new();
    let h = rlx_z_image::checkpoint::hadamard(TURN);
    let (mut raw, mut plain) = (Vec::new(), Tensors::new());
    for (name, (shape, data)) in fused("") {
        let matrix = shape.len() == 2 && name.starts_with("layers.");
        if !matrix {
            let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.push((name.clone(), Dtype::F32, shape.clone(), bytes));
            plain.insert(name, (shape, data));
            continue;
        }
        // Turning twice changes nothing.
        let turn = |row: &[f32]| -> Vec<f32> {
            let dot = |x: &[f32], h: &[f32]| x.iter().zip(h).map(|(a, b)| a * b).sum::<f32>();
            let run = |x| h.chunks(TURN).map(move |h| dot(x, h));
            row.chunks(TURN).flat_map(run).collect()
        };
        let (mut codes, mut scales, mut back) = (Vec::new(), Vec::new(), Vec::new());
        for row in data.chunks(shape[1]) {
            let row = turn(row);
            let s = row.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            let q: Vec<f32> = row.iter().map(|v| (v / s).round()).collect();
            codes.extend(q.iter().map(|&v| v as i8 as u8));
            scales.extend(s.to_le_bytes());
            let row: Vec<f32> = q.iter().map(|v| v * s).collect();
            back.extend(turn(&row));
        }
        let layer = name.strip_suffix(".weight").unwrap().to_string();
        let conf = format!(
            r#"{{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": {TURN}}}"#
        );
        raw.push((name.clone(), Dtype::I8, shape.clone(), codes));
        raw.push((
            format!("{layer}.weight_scale"),
            Dtype::F32,
            vec![shape[0], 1],
            scales,
        ));
        raw.push((
            format!("{layer}.comfy_quant"),
            Dtype::U8,
            vec![conf.len()],
            conf.into(),
        ));
        plain.insert(name, (shape, back));
    }
    let views = raw.iter().map(|(name, t, shape, bytes)| {
        (
            name.as_str(),
            TensorView::new(*t, shape.clone(), bytes).unwrap(),
        )
    });
    let (file, same) = (dir.join("int8.safetensors"), dir.join("plain.safetensors"));
    safetensors::serialize_to_file(views, None, &file).unwrap();
    write_safetensors(&same, &plain);
    let ((got, exact), (want, _)) = (first_case(&file), first_case(&same));
    assert_close("int8", &got, &want);
    assert!(rel_err(&got, &exact) > 1e-4);
}

fn vae(dir: &TempDir) -> Vae {
    let path = dir.join("vae");
    write_part(&path, VAE, "diffusion_pytorch_model.safetensors");
    Vae::open(&path, CPU).unwrap()
}

fn decode(vae: &Vae, z: Vec<f32>, size: [usize; 2]) -> Vec<f32> {
    let mut out = Vec::new();
    vae.decode_each([z], size, |rgb| {
        out = rgb;
        Ok(())
    })
    .unwrap();
    out
}

/// The narrow decoder of MOSS-Image, and the one of FLUX.2 under the names of its own code.
#[test]
fn autoencoders() {
    let dir = TempDir::new();
    let r = Reference::new(VAE);
    let small = vae(&dir);
    let file = dir.join("vae/diffusion_pytorch_model.safetensors");
    let mut full = made(&metadata(VAE, "full_shapes"));
    full.insert("bn.num_batches_tracked".into(), (vec![1], vec![0.0]));
    write_safetensors(&file, &full);
    let wide = Vae::open(&dir.join("vae"), CPU).unwrap();
    assert_eq!((small.unused().len(), wide.unused().len()), (0, 1));
    let full = full.into_iter().map(|(n, t)| (ldm(&n), t)).collect();
    write_safetensors(&file, &full);
    let renamed = Vae::open(&dir.join("vae"), CPU).unwrap();
    for (vae, name) in [(small, "small"), (wide, "full"), (renamed, "full")] {
        assert_eq!(vae.channels(), 16);
        let got = decode(&vae, r.f32s("z"), [3, 2]);
        assert_close("decoder", &got, &r.f32s(&format!("{name}.decoded")));
        let got = vae.encode(&r.f32s("rgb"), [48, 32]).unwrap();
        assert_eq!(got.size, [3, 2]);
        assert_close("encoder", &got.values, &r.f32s(&format!("{name}.encoded")));
        assert!(vae.encode(&[0.0; 3 * 24 * 16], [24, 16]).is_err());
        assert!(vae.decode_each([vec![0.0; 5]], [1, 1], |_| Ok(())).is_err());
    }
}

/// The name of an autoencoder's tensor in the original code.
fn ldm(name: &str) -> String {
    let mut out = name.to_string();
    for i in 0..4 {
        let up = format!("up_blocks.{i}.");
        out = out.replace(&up, &format!("up.{}.", 3 - i));
    }
    for (from, to) in [
        ("down_blocks.", "down."),
        (".resnets.", ".block."),
        (".downsamplers.0.", ".downsample."),
        (".upsamplers.0.", ".upsample."),
        ("mid_block.block.0", "mid.block_1"),
        ("mid_block.block.1", "mid.block_2"),
        ("mid_block.attentions.0", "mid.attn_1"),
        ("group_norm", "norm"),
        ("to_q", "q"),
        ("to_k", "k"),
        ("to_v", "v"),
        ("to_out.0", "proj_out"),
        ("conv_shortcut", "nin_shortcut"),
        ("conv_norm_out", "norm_out"),
    ] {
        out = out.replace(from, to);
    }
    match out.split_once('.') {
        Some(("quant_conv", rest)) => format!("encoder.quant_conv.{rest}"),
        Some(("post_quant_conv", rest)) => format!("decoder.post_quant_conv.{rest}"),
        _ => out,
    }
}

#[test]
fn schedule() {
    let r = Reference::new(PIPELINE);
    for steps in [1, 2, 4, 30, 50, 999] {
        let got = Schedule::default().sigmas(steps);
        assert_eq!(got, r.f32s(&format!("sigmas.{steps}")), "{steps} steps");
    }
    let other = Schedule {
        shift: 3.0,
        training_shift: 2.0,
    };
    assert_eq!(other.sigmas(20), r.f32s("sigmas.shift3"));
    let got = control_levels([0.25, 0.6], 5.0);
    assert_close("control levels", &got, &r.f32s("levels"));
    assert_eq!(control_levels([0.0, 1.0], 5.0), [f32::INFINITY, 0.0]);
}

/// Denoising runs from their seed to the pixels.
#[test]
fn runs() {
    let dir = TempDir::new();
    let r = Reference::new(PIPELINE);
    let vae = vae(&dir);
    let model = open(&original(&dir), Vec::new());
    let texts: Vec<_> = (0..3)
        .map(|i| model.embed_text(&caption(i)).unwrap())
        .collect();
    let mut d: Denoiser = model.denoiser(SIZE, &[6, 5, 41], None, &[0, 1, 2]).unwrap();
    let sigmas = Schedule::default().sigmas(4);
    let guidance = |scale, negative_skip: &[usize]| Guidance {
        scale,
        negative_skip: negative_skip.to_vec(),
        ..Guidance::default()
    };
    let cases = [
        ("plain", 0, guidance(3.0, &[1])),
        ("unguided", 0, guidance(1.0, &[1])),
        (
            "skip",
            0,
            Guidance {
                skip: vec![0, 2],
                skip_scale: 1.5,
                skip_range: [0.25, 0.75],
                ..guidance(2.0, &[1])
            },
        ),
        (
            "skip_only",
            0,
            Guidance {
                skip: vec![0],
                skip_scale: 2.0,
                ..guidance(1.0, &[])
            },
        ),
        ("long", 2, guidance(3.0, &[])),
    ];
    for (name, text, g) in cases {
        let noise = Generator::new(42).randn(16 * 4 * 6);
        let both = [texts[text].as_slice(), texts[1].as_slice()];
        let maps = Maps::default();
        let mut steps = 0;
        let z = denoise(&mut d, noise, &sigmas, both, &maps, &g, |_| steps += 1).unwrap();
        assert_eq!(steps, 4);
        assert_close(name, &z, &r.f32s(&format!("{name}.latents")));
        let pixels = rlx_flux1::vae::rgb_to_u8(&decode(&vae, z, SIZE), 64, 96);
        let (max, _) = pixel_diff(&pixels, &r.bytes(&format!("{name}.image")));
        assert!(max <= 1, "{name}: pixels differ by {max}");
    }
}
