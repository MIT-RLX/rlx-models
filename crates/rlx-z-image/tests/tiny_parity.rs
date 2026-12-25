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

//! Every part against diffusers and transformers on small random models.

mod common;

use std::cell::RefCell;
use std::path::Path;

use common::*;
use rlx_gguf::{GgmlType, GgufWriter};
use rlx_ir::lowp_codec::{decode, encode};
use rlx_ir::quant::ScaledFormat;
use rlx_runtime::Device;
use rlx_z_image::{
    Caption, Generator, Guidance, Picture, Shift, TextConfig, TextEncoder, Transformer,
    TransformerConfig, Vae, denoise, picture_to_rgb,
};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::json;

const CPU: Device = Device::Cpu;

/// The measure of every comparison here must not lose a NaN, or an error before one.
#[test]
fn rel_err_keeps_nan() {
    let want = [1.0; 3];
    assert!(rel_err(&[5.0, f32::NAN, 1.0], &want).is_nan());
    assert!(rel_err(&[f32::NAN, 1.0, 1.0], &want).is_nan());
    assert_eq!(rel_err(&[1.0, 5.0, 2.0], &want), 4.0);
}

fn transformer(path: &Path) -> Transformer {
    let cfg = TransformerConfig::from_json(&metadata(TRANSFORMER, "config")).unwrap();
    Transformer::open(path, Some(cfg), CPU).unwrap()
}

fn caption(r: &Reference, name: &str) -> Caption {
    Caption {
        len: r.shape(name)[0],
        states: r.f32s(name),
    }
}

/// Case `i` of the transformer fixture: the model's output and the reference.
fn case(model: &mut Transformer, r: &Reference, i: usize) -> (Vec<f32>, Vec<f32>) {
    let x = format!("x.{i}");
    let shape = r.shape(&x);
    let t = r.f32s(&format!("t.{i}"))[0];
    let cap = caption(r, &format!("cap.{i}"));
    let y = model.predict(&r.f32s(&x), [shape[1], shape[2]], t, &cap);
    (y.unwrap(), r.f32s(&format!("y.{i}")))
}

/// The weights as the published single file names them: queries, keys and values in one matrix.
fn single_file(prefix: &str) -> Tensors {
    let mut from = weights(TRANSFORMER);
    let heads: Vec<String> = from
        .keys()
        .filter_map(|k| Some(k.strip_suffix(".to_q.weight")?.to_string()))
        .collect();
    let mut out = Tensors::new();
    for h in heads {
        let mut parts =
            ["q", "k", "v"].map(|p| from.remove(&format!("{h}.to_{p}.weight")).unwrap());
        let dim = parts[0].0[1];
        let all = parts
            .iter_mut()
            .flat_map(|p| std::mem::take(&mut p.1))
            .collect();
        out.insert(format!("{prefix}{h}.qkv.weight"), (vec![3 * dim, dim], all));
    }
    for (name, t) in from {
        let name = name
            .replace("all_final_layer.2-1.", "final_layer.")
            .replace("all_x_embedder.2-1.", "x_embedder.")
            .replace(".to_out.0.", ".out.")
            .replace(".norm_q.", ".q_norm.")
            .replace(".norm_k.", ".k_norm.");
        out.insert(format!("{prefix}{name}"), t);
    }
    out
}

#[test]
fn text_encoder() {
    let dir = TempDir::new();
    write_part(&dir.0, TEXT, "model.safetensors");
    let r = Reference::new(TEXT);
    let model = TextEncoder::open(&dir.0, None, CPU).unwrap();
    // The three prompts differ in length and share one graph.
    let ids: Vec<_> = (0..3).map(|i| r.u32s(&format!("ids.{i}"))).collect();
    let got = model.encode(&ids).unwrap();
    for (i, c) in got.iter().enumerate() {
        assert_eq!(c.len, ids[i].len());
        assert_close(
            &format!("prompt {i}"),
            &c.states,
            &r.f32s(&format!("hidden.{i}")),
        );
    }
    let unused = model.unused().unwrap();
    assert!(
        unused
            .iter()
            .all(|u| u.starts_with("layers.3.") || u.starts_with("norm."))
    );
    assert_eq!(unused.len(), 12);
    // Bad input is an error, and the next call works.
    assert!(model.encode(&[vec![300]]).is_err());
    assert!(model.encode(&[vec![]]).is_err());
    assert_close(
        "again",
        &model.encode(&ids[..1]).unwrap()[0].states,
        &r.f32s("hidden.0"),
    );
}

#[test]
fn transformer_diffusers_layout() {
    let dir = TempDir::new();
    write_part(&dir.0, TRANSFORMER, "diffusion_pytorch_model.safetensors");
    let r = Reference::new(TRANSFORMER);
    let mut model = Transformer::open(&dir.0, None, CPU).unwrap();
    for i in 0..4 {
        let (got, want) = case(&mut model, &r, i);
        assert_close(&format!("case {i}"), &got, &want);
    }
    assert_eq!(model.unused().unwrap(), Vec::<String>::new());
}

#[test]
fn transformer_single_file_layout() {
    let dir = TempDir::new();
    let r = Reference::new(TRANSFORMER);
    let mut tensors = single_file("model.diffusion_model.");
    tensors.insert(
        "model.diffusion_model.norm_final.weight".into(),
        (vec![96], vec![1.0; 96]),
    );
    tensors.insert("vae.decoder.conv_in.bias".into(), (vec![1], vec![0.0]));
    let file = dir.join("z.safetensors");
    write_safetensors(&file, &tensors);
    let mut model = transformer(&file);
    for i in 0..4 {
        let (got, want) = case(&mut model, &r, i);
        assert_close(&format!("case {i}"), &got, &want);
    }
    assert_eq!(model.unused().unwrap().len(), 2);
}

/// A caption in a graph with room for a longer one gives what it gives alone.
#[test]
fn shorter_captions_are_masked() {
    let dir = TempDir::new();
    write_part(&dir.0, TRANSFORMER, "diffusion_pytorch_model.safetensors");
    let r = Reference::new(TRANSFORMER);
    let mut model = Transformer::open(&dir.0, None, CPU).unwrap();
    model.prepare([8, 12], &[5, 40]).unwrap();
    let (got, want) = case(&mut model, &r, 0);
    assert_close("masked", &got, &want);
    model.prepare([6, 6], &[5, 40]).unwrap();
    let (got, want) = case(&mut model, &r, 2);
    assert_close("longest", &got, &want);
}

/// Write the matrices in `dtype` where whole blocks fit a row, and the same numbers in f32.
fn quantized(dir: &Path, tensors: &Tensors, dtype: GgmlType) -> (std::path::PathBuf, Tensors) {
    let mut w = GgufWriter::new();
    w.set_arch("lumina2");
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
fn gguf_matches_its_f32_values() {
    let dir = TempDir::new();
    let r = Reference::new(TRANSFORMER);
    for dtype in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::BF16] {
        let (gguf, plain) = quantized(&dir.0, &single_file(""), dtype);
        let file = dir.join("plain.safetensors");
        write_safetensors(&file, &plain);
        let (got, exact) = case(&mut transformer(&gguf), &r, 0);
        let (want, _) = case(&mut transformer(&file), &r, 0);
        assert_close(&format!("transformer {dtype}"), &got, &want);
        // Quantization changes the numbers: the test compares what it means to.
        assert!(rel_err(&got, &exact) > 1e-4, "{dtype}");
    }

    let text: Tensors = weights(TEXT)
        .into_iter()
        .map(|(name, t)| {
            let mut name = name.replace("layers.", "blk.");
            for (from, to) in [
                ("embed_tokens", "token_embd"),
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.o_proj", "attn_output"),
                ("self_attn.q_norm", "attn_q_norm"),
                ("self_attn.k_norm", "attn_k_norm"),
                ("input_layernorm", "attn_norm"),
                ("post_attention_layernorm", "ffn_norm"),
                ("mlp.gate_proj", "ffn_gate"),
                ("mlp.up_proj", "ffn_up"),
                ("mlp.down_proj", "ffn_down"),
            ] {
                name = name.replace(from, to);
            }
            if name == "norm.weight" {
                name = "output_norm.weight".into();
            }
            (name, t)
        })
        .collect();
    let r = Reference::new(TEXT);
    let cfg = TextConfig::from_json(&metadata(TEXT, "config")).unwrap();
    let (gguf, plain) = quantized(&dir.0, &text, GgmlType::Q8_0);
    let file = dir.join("text.safetensors");
    write_safetensors(&file, &plain);
    let ids = [r.u32s("ids.1")];
    let open = |p: &Path| TextEncoder::open(p, Some(cfg.clone()), CPU).unwrap();
    let got = open(&gguf).encode(&ids).unwrap();
    let want = open(&file).encode(&ids).unwrap();
    assert_close("text encoder Q8_0", &got[0].states, &want[0].states);
    assert!(rel_err(&got[0].states, &r.f32s("hidden.1")) > 1e-4);
}

/// A file cast to float8_e4m3fn as a whole: biases, norms and pad tokens too.
#[test]
fn fp8_matches_its_f32_values() {
    let dir = TempDir::new();
    let r = Reference::new(TRANSFORMER);
    let fp8 = ScaledFormat::F8E4M3;
    let (mut codes, mut plain) = (Vec::new(), Tensors::new());
    for (name, (shape, data)) in single_file("") {
        let c: Vec<u8> = data.iter().map(|&v| encode(fp8, v)).collect();
        let back = c.iter().map(|&c| decode(fp8, c)).collect();
        plain.insert(name.clone(), (shape.clone(), back));
        codes.push((name, shape, c));
    }
    let views = codes.iter().map(|(name, shape, c)| {
        let view = TensorView::new(Dtype::F8_E4M3, shape.clone(), c).unwrap();
        (name.as_str(), view)
    });
    let file = dir.join("fp8.safetensors");
    safetensors::serialize_to_file(views, None, &file).unwrap();
    let (got, exact) = case(&mut transformer(&file), &r, 0);
    let file = dir.join("plain.safetensors");
    write_safetensors(&file, &plain);
    let (want, _) = case(&mut transformer(&file), &r, 0);
    assert_close("transformer fp8", &got, &want);
    assert!(rel_err(&got, &exact) > 1e-4);
}

#[test]
fn f32_held_in_bf16() {
    let dir = TempDir::new();
    write_part(&dir.0, TRANSFORMER, "diffusion_pytorch_model.safetensors");
    let r = Reference::new(TRANSFORMER);
    let mut model = Transformer::open(&dir.0, None, CPU).unwrap();
    model.floats_as_bf16(true);
    let (got, want) = case(&mut model, &r, 0);
    let e = rel_err(&got, &want);
    assert!((1e-5..2e-2).contains(&e), "{e}");
}

fn vae(dir: &TempDir) -> Vae {
    write_part(&dir.0, VAE, "diffusion_pytorch_model.safetensors");
    Vae::open(&dir.0, None, CPU).unwrap()
}

#[test]
fn autoencoder() {
    let dir = TempDir::new();
    let vae = vae(&dir);
    let r = Reference::new(VAE);
    let z = r.f32s("z");
    let got = vae.decode(&[z.clone(), z], [6, 4]).unwrap();
    assert_close("decoder", &got[0], &r.f32s("decoded"));
    assert_eq!(got[0], got[1]);
    // One picture at a time: the first is handed over before the second is begun.
    let events = RefCell::new(Vec::new());
    let latents = [0, 1].map(|i| {
        let (events, z) = (&events, r.f32s("z"));
        std::iter::once_with(move || {
            events.borrow_mut().push(format!("latent {i}"));
            z
        })
    });
    vae.decode_each(latents.into_iter().flatten(), [6, 4], |rgb| {
        assert_eq!(rgb, got[0]);
        events.borrow_mut().push("picture".into());
        Ok(())
    })
    .unwrap();
    assert_eq!(
        events.take(),
        ["latent 0", "picture", "latent 1", "picture"]
    );
    let got = vae.encode(&r.f32s("rgb"), [48, 32]).unwrap();
    assert_close("encoder", &got, &r.f32s("moments"));
    assert!(vae.unused().is_empty());
    assert!(vae.encode(&[0.0; 3 * 20 * 8], [20, 8]).is_err());
}

#[test]
fn schedule_and_noise() {
    let r = Reference::new(PIPELINE);
    for steps in [1, 2, 8, 9] {
        for shift in [3, 6] {
            let shifted = Shift::Fixed(shift as f32).sigmas(steps, 1);
            let want = r.f32s(&format!("sigmas.{steps}.{shift}"));
            assert!(rel_err(&shifted, &want) < 1e-7, "{shifted:?} {want:?}");
        }
    }
    let dynamic = Shift::from_json(&json!({"use_dynamic_shifting": true})).unwrap();
    // The number of tokens whose shift is 0.8.
    let tokens = 256.0 + (0.8 - 0.5) * (4096.0 - 256.0) / (1.15 - 0.5);
    let got = dynamic.sigmas(8, tokens as usize);
    assert!(rel_err(&got, &r.f32s("sigmas.dynamic")) < 1e-4);

    for (n, seed) in [(48, 7), (37, (5 << 32) + 7)] {
        let got = Generator::new(seed).randn(n);
        assert_close("noise", &got, &r.f32s(&format!("randn.{n}")));
    }
}

/// Denoising runs of the diffusers pipelines, from their seed to the pixels.
#[test]
fn pipelines() {
    let dir = TempDir::new();
    write_part(
        &dir.join("t"),
        TRANSFORMER,
        "diffusion_pytorch_model.safetensors",
    );
    let mut model = Transformer::open(&dir.join("t"), None, CPU).unwrap();
    let vae = vae(&dir);
    let r = Reference::new(PIPELINE);
    let text = Reference::new(TEXT);
    let (short, long) = (caption(&text, "hidden.0"), caption(&text, "hidden.1"));
    let sigmas = |steps| Shift::default().sigmas(steps, 24);
    let check = |name: &str, runs: Vec<Vec<f32>>, size: [usize; 2]| {
        assert_close(name, &runs.concat(), &r.f32s(&format!("{name}.latents")));
        let images = vae.decode(&runs, size).unwrap();
        let pixels: Vec<u8> = images
            .iter()
            .flat_map(|i| rlx_flux1::vae::rgb_to_u8(i, 8 * size[0], 8 * size[1]))
            .collect();
        let (max, _) = pixel_diff(&pixels, &r.bytes(&format!("{name}.image")));
        assert!(max <= 1, "{name}: pixels differ by {max}");
    };
    let size = [8, 12];
    let n = 4 * 8 * 12;
    let noise = || Generator::new(42).randn(n);
    let off = Guidance::default();
    let z = denoise(
        &mut model,
        noise(),
        size,
        &sigmas(8),
        &short,
        None,
        &off,
        |_| (),
    )
    .unwrap();
    check("turbo", vec![z], size);

    let guided = Guidance { scale: 3.0, ..off };
    let limited = Guidance {
        normalization: Some(0.7),
        truncation: 0.4,
        ..guided
    };
    model.prepare(size, &[short.len, long.len]).unwrap();
    for (name, g) in [("cfg", guided), ("cfg_norm", limited)] {
        let neg = Some(&long);
        let z = denoise(
            &mut model,
            noise(),
            size,
            &sigmas(4),
            &short,
            neg,
            &g,
            |_| (),
        )
        .unwrap();
        check(name, vec![z], size);
    }
    let s = sigmas(4);
    assert!(denoise(&mut model, noise(), size, &s, &short, None, &guided, |_| ()).is_err());

    // Two pictures of one torch generator are drawn one after the other.
    let mut rng = Generator::new(42);
    let two = (0..2)
        .map(|_| {
            let z = rng.randn(n);
            denoise(&mut model, z, size, &sigmas(2), &long, None, &off, |_| ()).unwrap()
        })
        .collect();
    check("two", two, size);

    // The picture is resized to whole tokens, and three of eight steps are skipped.
    let shape = r.shape("picture");
    let picture = Picture {
        height: shape[0],
        width: shape[1],
        rgb: r.bytes("picture"),
    };
    let rgb = picture_to_rgb(&picture, 96, 64).unwrap();
    let moments = vae.encode(&rgb, [64, 96]).unwrap();
    let mut rng = Generator::new(42);
    let image = vae.sample(&moments, &mut rng);
    let s = &sigmas(8)[3..];
    let z = image.iter().zip(rng.randn(n));
    let z = z.map(|(x, e)| s[0] * e + (1.0 - s[0]) * x).collect();
    let z = denoise(&mut model, z, size, s, &short, None, &off, |_| ()).unwrap();
    check("img2img", vec![z], size);
}
