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

//! Checkpoint files: the names and shapes of the published ones (headers read
//! by HTTP range, no weights), every storage format, and broken files.

mod common;

use common::{Fixture, Shapes, Stored, TempDir, close, data, fixture_path, rel_err, stored};
use rlx_gguf::{GgmlType, GgufWriter, MetaValue};
use rlx_runtime::Device;
use rlx_wan::text::{self, Tokenizer};
use rlx_wan::weights::{Family, Raw, Repr, Store, index};
use rlx_wan::{Geometry, Options, Task, TransformerConfig, VaeConfig, WanPaths, WanPipeline};
use rlx_wan::{WanTransformer, names};
use safetensors::Dtype;
use std::collections::BTreeMap;
use std::path::Path;

type Header = BTreeMap<String, Raw>;

fn repr(dtype: &str) -> Repr {
    let ggml = |id| Repr::from_ggml(GgmlType::from_u32(id).unwrap());
    match dtype {
        "F32" => Repr::F32,
        "F16" => Repr::F16,
        "BF16" => Repr::Bf16,
        "F8_E4M3" => Repr::Fp8,
        "I8" => Repr::I8,
        "U8" => Repr::U8,
        "Q8_0" => ggml(8),
        "Q2_K" => ggml(10),
        "Q3_K" => ggml(11),
        "Q4_K" => ggml(12),
        "Q5_K" => ggml(13),
        "Q6_K" => ggml(14),
        _ => Repr::Other,
    }
}

/// `headers.list`: one paragraph per published file.
fn headers() -> BTreeMap<String, Header> {
    let text = std::fs::read_to_string(fixture_path("headers.list")).unwrap();
    let mut out: BTreeMap<String, Header> = BTreeMap::new();
    let mut key = String::new();
    for line in text.lines() {
        let w: Vec<&str> = line.split(' ').collect();
        if w[0] == "=" {
            key = w[1].to_string();
            continue;
        }
        let shape: Vec<usize> = match w[2] {
            "-" => vec![],
            s => s.split('x').map(|d| d.parse().unwrap()).collect(),
        };
        let raw = Raw {
            repr: repr(w[1]),
            shape,
        };
        let names: Vec<String> = match w.get(3) {
            None => vec![w[0].to_string()],
            Some(spans) => spans
                .split(',')
                .flat_map(|s| {
                    let (a, b) = s.split_once('-').unwrap();
                    a.parse::<usize>().unwrap()..=b.parse().unwrap()
                })
                .map(|n| w[0].replacen('#', &n.to_string(), 1))
                .collect(),
        };
        let file = out.entry(key.clone()).or_default();
        for n in names {
            assert!(file.insert(n, raw.clone()).is_none(), "{line}");
        }
    }
    out
}

fn published(
    in_channels: usize,
    out_channels: usize,
    heads: usize,
    layers: usize,
    ffn_dim: usize,
) -> TransformerConfig {
    TransformerConfig {
        in_channels,
        out_channels,
        heads,
        head_dim: 128,
        layers,
        ffn_dim,
        text_dim: 4096,
        freq_dim: 256,
        eps: 1e-6,
    }
}

#[test]
fn published_transformers_have_the_expected_tensors() {
    let mut files = headers();
    // The diffusers checkpoint is in two shards.
    let mut whole = files["d13a"].clone();
    whole.extend(files["d13b"].clone());
    files.insert("d13".into(), whole);
    let small = published(16, 16, 12, 30, 8960);
    let large = published(16, 16, 40, 40, 13824);
    let image = published(36, 16, 40, 40, 13824);
    let ti2v = published(48, 48, 24, 30, 14336);
    for (cfg, keys) in [
        (
            &small,
            &["c_t2v13", "c_t2v13bf", "d13", "g13q4", "g13q8"][..],
        ),
        (
            &large,
            &[
                "c_t2v14",
                "c_t2v14_fp8",
                "c_t2v14_fp8s",
                "g14",
                "c22_hi",
                "c22_lo",
                "c22_hi8",
                "c22_lo8",
                "g22hi",
                "g22lo",
            ],
        ),
        (&image, &["c22_ihi", "c22_ihi8", "c22_ilo8", "g22ihi"]),
        (&ti2v, &["c22_5b", "g5q2", "g5q4"]),
    ] {
        for key in keys {
            let ix =
                index(Family::Transformer, &files[*key]).unwrap_or_else(|e| panic!("{key}: {e}"));
            assert_eq!(&TransformerConfig::from_index(&ix).unwrap(), cfg, "{key}");
            ix.expect(&cfg.tensors())
                .unwrap_or_else(|e| panic!("{key}: {e}"));
            // Whatever is not read is a scale, a range or a marker.
            let used = ix.tensors.len()
                + ix.tensors.values().filter(|e| e.scale.is_some()).count()
                + ix.unused.len();
            assert_eq!(used, files[*key].len(), "{key}");
        }
    }
    let (v21, v22) = (VaeConfig::wan21(), VaeConfig::wan22());
    assert_eq!(Task::new(&small, &v21, 1).unwrap(), Task::T2v21);
    assert_eq!(Task::new(&large, &v21, 2).unwrap(), Task::T2vA14b);
    assert_eq!(Task::new(&image, &v21, 2).unwrap(), Task::I2vA14b);
    assert_eq!(Task::new(&ti2v, &v22, 1).unwrap(), Task::Ti2v5b);
    assert!(Task::new(&image, &v21, 1).is_err());
    assert!(Task::new(&small, &v22, 1).is_err());
}

#[test]
fn published_autoencoders_and_text_encoders_have_the_expected_tensors() {
    let files = headers();
    for (key, cfg) in [
        ("vae21", VaeConfig::wan21()),
        ("dvae21", VaeConfig::wan21()),
        ("vae22", VaeConfig::wan22()),
        ("dvae22", VaeConfig::wan22()),
    ] {
        let ix = index(Family::Vae, &files[key]).unwrap();
        assert_eq!(VaeConfig::from_index(&ix).unwrap(), cfg);
        ix.expect(&cfg.tensors())
            .unwrap_or_else(|e| panic!("{key}: {e}"));
        assert!(ix.unused.is_empty());
    }
    let cfg = rlx_t5::T5Config::from_json(
        r#"{"model_type": "umt5", "vocab_size": 256384, "d_model": 4096, "d_kv": 64,
            "d_ff": 10240, "num_layers": 24, "num_heads": 64}"#,
    )
    .unwrap();
    for key in ["te16", "te8", "gt5", "gt5m"] {
        let ix = index(Family::Umt5, &files[key]).unwrap_or_else(|e| panic!("{key}: {e}"));
        ix.expect(&text::encoder_tensors(&cfg))
            .unwrap_or_else(|e| panic!("{key}: {e}"));
    }
}

#[test]
fn other_wan_variants_are_refused() {
    let files = headers();
    for (key, want) in [
        ("c_i2v21", "CLIP image encoder"),
        ("c_vace", "VACE"),
        ("c22_funvace", "VACE"),
        ("c22_animate", "Animate"),
        ("c22_animrot", "Animate"),
        ("c22_s2v", "S2V"),
        ("c22_cam", "camera"),
        ("c22_functl", "Fun control"),
        ("c22_functl5", "Fun control"),
        ("terot", "int8"),
    ] {
        let family = match key {
            "terot" => Family::Umt5,
            _ => Family::Transformer,
        };
        let e = index(family, &files[key])
            .and_then(|ix| TransformerConfig::from_index(&ix))
            .unwrap_err();
        assert!(e.to_string().contains(want), "{key}: {e}");
    }
    // Fun-Inpaint 5B differs only in its input width. Fun-Inpaint A14B has the
    // very header of I2V-A14B and cannot be told from it.
    let ix = index(Family::Transformer, &files["c22_funinp5"]).unwrap();
    let cfg = TransformerConfig::from_index(&ix).unwrap();
    let e = Task::new(&cfg, &VaeConfig::wan22(), 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains("100 input channels"), "{e}");
}

/// `names.list` holds what diffusers' own converters make of each name.
#[test]
fn names_are_mapped_as_diffusers_maps_them() {
    let text = std::fs::read_to_string(fixture_path("names.list")).unwrap();
    let mut n = 0;
    for line in text.lines() {
        let w: Vec<&str> = line.split(' ').collect();
        let got = match w[0] {
            "vae" => names::vae(w[1]),
            _ => names::transformer(w[1]),
        };
        assert_eq!(got.as_deref(), Some(w[2]), "{}", w[1]);
        n += 1;
    }
    assert_eq!(n, 290);
}

const CONFIG: &str = r#"{"patch_size": [1, 2, 2], "num_attention_heads": 1,
    "attention_head_dim": 128, "in_channels": 16, "out_channels": 16, "text_dim": 128,
    "freq_dim": 128, "ffn_dim": 256, "num_layers": 2, "cross_attn_norm": true,
    "qk_norm": "rms_norm_across_heads", "eps": 1e-6}"#;

fn config() -> TransformerConfig {
    TransformerConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
}

fn velocity(path: &Path) -> Vec<f32> {
    let store = Store::open(path, Family::Transformer).unwrap();
    let cfg = TransformerConfig::from_index(store.index()).unwrap();
    assert_eq!(cfg, config());
    let geo = Geometry {
        frames: 2,
        height: 4,
        width: 4,
        timesteps: 1,
    };
    let mut net = WanTransformer::compile(&store, &cfg, geo, Device::Cpu, usize::MAX).unwrap();
    let text = net.embed_text(&data("text", 512 * 128)).unwrap();
    net.forward(&data("latents", 16 * 2 * 4 * 4), &[500.0], &text)
        .unwrap()
}

/// The names of the original repository, from those of diffusers.
fn original(name: &str) -> String {
    let text = std::fs::read_to_string(fixture_path("names.list")).unwrap();
    let block = |s: &str| s.replace("blocks.1.", "blocks.0.");
    let hit = text.lines().find_map(|l| {
        let w: Vec<&str> = l.split(' ').collect();
        (w[0] == "transformer" && w[2] == block(name)).then(|| w[1].to_string())
    });
    let hit = hit.unwrap_or_else(|| panic!("no original name for {name}"));
    if name.starts_with("blocks.1.") {
        hit.replace("blocks.0.", "blocks.1.")
    } else {
        hit
    }
}

fn floats(t: &Stored) -> Vec<f32> {
    let words = t.3.as_chunks::<4>().0;
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn is_matrix(t: &Stored) -> bool {
    t.2.len() == 2 && !t.0.contains("scale_shift_table")
}

/// Largest FP8 E4M3 magnitude.
const FP8_MAX: f32 = 448.0;

fn fp8(x: f32) -> u8 {
    static TABLE: std::sync::LazyLock<Vec<f32>> =
        std::sync::LazyLock::new(|| (0..0x7Fu8).map(fp8_value).collect());
    let table = &*TABLE;
    let near = |a: &usize, b: &usize| {
        let d = |i: usize| (table[i] - x.abs()).abs();
        d(*a).total_cmp(&d(*b))
    };
    let c = (0..table.len()).min_by(near).unwrap() as u8;
    if x < 0.0 { c | 0x80 } else { c }
}

fn fp8_value(c: u8) -> f32 {
    let (e, m) = (i32::from((c & 0x7F) >> 3), f32::from(c & 7));
    let v = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if c & 0x80 == 0 { v } else { -v }
}

#[test]
fn every_storage_format_computes_its_dequantized_values() {
    let dir = TempDir::new("formats");
    let base = stored(&config().tensors(), "");

    // Diffusers names in two shards with an index.
    let shards = dir.path("shards");
    std::fs::create_dir_all(&shards).unwrap();
    let mut map = serde_json::Map::new();
    for (n, half) in base.chunks(base.len() / 2 + 1).enumerate() {
        let name = format!("model-{n}.safetensors");
        common::write_safetensors(&shards.join(&name), half);
        map.extend(half.iter().map(|t| (t.0.clone(), name.clone().into())));
    }
    let ix = serde_json::json!({"metadata": {}, "weight_map": map});
    std::fs::write(shards.join("model.safetensors.index.json"), ix.to_string()).unwrap();
    let want = velocity(&shards);

    // Original names behind ComfyUI's prefix.
    let path = dir.path("comfy.safetensors");
    let renamed = |f: &dyn Fn(&Stored) -> Vec<Stored>| -> Vec<Stored> {
        base.iter()
            .flat_map(|t| {
                let mut t = t.clone();
                t.0 = format!("model.diffusion_model.{}", original(&t.0));
                f(&t)
            })
            .collect()
    };
    common::write_safetensors(&path, &renamed(&|t| vec![t.clone()]));
    assert_eq!(velocity(&path), want);

    // Half precision: the same numbers as f32 files holding the rounded values.
    for (dtype, name) in [(Dtype::F16, "f16"), (Dtype::BF16, "bf16")] {
        let bits = |v: f32| match dtype {
            Dtype::F16 => half::f16::from_f32(v).to_bits(),
            _ => half::bf16::from_f32(v).to_bits(),
        };
        let back = |b: u16| match dtype {
            Dtype::F16 => half::f16::from_bits(b).to_f32(),
            _ => half::bf16::from_bits(b).to_f32(),
        };
        let packed = renamed(&|t| {
            let bytes = floats(t)
                .iter()
                .flat_map(|v| bits(*v).to_le_bytes())
                .collect();
            vec![(t.0.clone(), dtype, t.2.clone(), bytes)]
        });
        let plain = renamed(&|t| {
            let v: Vec<f32> = floats(t).iter().map(|v| back(bits(*v))).collect();
            vec![(t.0.clone(), Dtype::F32, t.2.clone(), common::f32_bytes(&v))]
        });
        common::write_safetensors(&path, &packed);
        let got = velocity(&path);
        common::write_safetensors(&path, &plain);
        let plain = velocity(&path);
        close(name, &got, &plain, 1e-6);
        assert!(rel_err(&got, &want) > 1e-6, "{name} was not rounded");
    }

    // Scaled FP8, both generations of names, a scale per tensor and per row.
    for per_row in [false, true] {
        let scales = |t: &Stored| -> Vec<f32> {
            let v = floats(t);
            let rows = if per_row { t.2[0] } else { 1 };
            v.chunks(v.len() / rows)
                .map(|r| r.iter().fold(0.0f32, |m, x| m.max(x.abs())) / FP8_MAX)
                .collect()
        };
        let quantized = |t: &Stored| -> (Vec<u8>, Vec<f32>) {
            let (v, s) = (floats(t), scales(t));
            let row = v.len() / s.len();
            let codes: Vec<u8> = v
                .iter()
                .enumerate()
                .map(|(i, x)| fp8(x / s[i / row]))
                .collect();
            let back = codes.iter().enumerate();
            let back = back.map(|(i, c)| fp8_value(*c) * s[i / row]).collect();
            (codes, back)
        };
        let mut packed = renamed(&|t| {
            if !is_matrix(t) {
                return vec![t.clone()];
            }
            let s = scales(t);
            let stem = t.0.strip_suffix("weight").unwrap();
            let codes = (t.0.clone(), Dtype::F8_E4M3, t.2.clone(), quantized(t).0);
            if per_row {
                let note = br#"{"format": "float8_e4m3fn"}"#.to_vec();
                vec![
                    codes,
                    (
                        format!("{stem}weight_scale"),
                        Dtype::F32,
                        vec![s.len(), 1],
                        common::f32_bytes(&s),
                    ),
                    (
                        format!("{stem}comfy_quant"),
                        Dtype::U8,
                        vec![note.len()],
                        note,
                    ),
                ]
            } else {
                vec![
                    codes,
                    (
                        format!("{stem}scale_weight"),
                        Dtype::F32,
                        vec![],
                        common::f32_bytes(&s),
                    ),
                    (
                        format!("{stem}scale_input"),
                        Dtype::F32,
                        vec![],
                        common::f32_bytes(&[3.0]),
                    ),
                ]
            }
        });
        if !per_row {
            let mark = "model.diffusion_model.scaled_fp8".to_string();
            packed.push((mark, Dtype::F8_E4M3, vec![0], vec![]));
        }
        let plain = renamed(&|t| {
            if !is_matrix(t) {
                return vec![t.clone()];
            }
            let v = quantized(t).1;
            vec![(t.0.clone(), Dtype::F32, t.2.clone(), common::f32_bytes(&v))]
        });
        common::write_safetensors(&path, &packed);
        let got = velocity(&path);
        common::write_safetensors(&path, &plain);
        close("fp8_scaled", &got, &velocity(&path), 2e-6);
        // Widened on the host: whole, and a few rows (the text embedding).
        common::write_safetensors(&path, &packed);
        let store = Store::open(&path, Family::Transformer).unwrap();
        let name = "condition_embedder.time_embedder.linear_1.weight";
        let source = format!("model.diffusion_model.{}", original(name));
        let want = floats(plain.iter().find(|t| t.0 == source).unwrap());
        assert_eq!(store.load(name).unwrap(), want);
        let rows = store.rows(name, &[5, 0]).unwrap();
        assert_eq!(rows, [&want[5 * 128..6 * 128], &want[..128]].concat());
        assert!(store.rows(name, &[128]).is_err());
        drop(store);

        // The same file with another format in its note.
        for t in &mut packed {
            if t.0.ends_with("comfy_quant") {
                t.3 = br#"{"format": "nvfp4"}"#.to_vec();
                t.2 = vec![t.3.len()];
            }
        }
        common::write_safetensors(&path, &packed);
        let e = Store::open(&path, Family::Transformer).err();
        let refused = e.is_some_and(|e| format!("{e:#}").contains("nvfp4"));
        assert_eq!(refused, per_row);
    }

    // GGUF: Q8_0 matrices.
    let gguf = dir.path("q8.gguf");
    let mut w = GgufWriter::new();
    w.set_arch("wan");
    let mut plain = Vec::new();
    for t in &base {
        let v = floats(t);
        let name = original(&t.0);
        if is_matrix(t) {
            let bytes = rlx_gguf::quantize::quantize_q8_0(&v).unwrap();
            let back = rlx_gguf::dequant_typed(GgmlType::Q8_0, &bytes, v.len(), &name).unwrap();
            add_gguf(&mut w, &name, &t.2, GgmlType::Q8_0, bytes);
            plain.push((name, Dtype::F32, t.2.clone(), common::f32_bytes(&back)));
        } else {
            add_gguf(&mut w, &name, &t.2, GgmlType::F32, t.3.clone());
            plain.push((name, Dtype::F32, t.2.clone(), t.3.clone()));
        }
    }
    w.write_to_path(&gguf).unwrap();
    common::write_safetensors(&path, &plain);
    let got = velocity(&gguf);
    close("Q8_0", &got, &velocity(&path), 2e-6);
    assert!(rel_err(&got, &want) > 1e-5, "Q8_0 was not used");
}

/// Add a tensor as the converters do: dimensions reversed, a 5-D kernel
/// flattened with its shape noted.
fn add_gguf(w: &mut GgufWriter, name: &str, dims: &[usize], dtype: GgmlType, bytes: Vec<u8>) {
    let mut shape: Vec<usize> = dims.iter().rev().copied().collect();
    if shape.len() > 4 {
        let list = dims.iter().map(|d| MetaValue::I32(*d as i32)).collect();
        w.set_meta(
            format!("comfy.gguf.orig_shape.{name}"),
            MetaValue::Array(list),
        );
        shape = vec![dims.iter().product::<usize>() / 128, 128];
    }
    w.add_tensor_bytes(name, shape, dtype, bytes).unwrap();
}

/// `encoder.block.3.layer.1...` to the llama.cpp name.
fn llama_name(name: &str) -> String {
    let mut n = name.to_string();
    for (from, to) in [
        ("shared.", "token_embd."),
        ("encoder.final_layer_norm.", "enc.output_norm."),
        ("encoder.block.", "enc.blk."),
        (
            "layer.0.SelfAttention.relative_attention_bias.",
            "attn_rel_b.",
        ),
        ("layer.0.SelfAttention.", "attn_"),
        ("layer.0.layer_norm.", "attn_norm."),
        ("layer.1.DenseReluDense.wi_0.", "ffn_gate."),
        ("layer.1.DenseReluDense.wi_1.", "ffn_up."),
        ("layer.1.DenseReluDense.wo.", "ffn_down."),
        ("layer.1.layer_norm.", "ffn_norm."),
    ] {
        n = n.replace(from, to);
    }
    n
}

#[test]
fn a_gguf_text_encoder_brings_its_tokenizer() {
    use rlx_core::sentencepiece::{Piece, PieceType};
    let f = Fixture::tiny("umt5");
    let dir = TempDir::new("gguf-text");
    let spiece = dir.path("spiece.model");
    std::fs::write(&spiece, f.raw("spiece_model").2).unwrap();
    let sp = rlx_core::sentencepiece::SentencePiece::open(&spiece).unwrap();

    let mut w = GgufWriter::new();
    w.set_arch("t5encoder");
    w.set_meta("tokenizer.ggml.model", MetaValue::String("t5".into()));
    // The published vocabularies hold byte pieces too.
    let mut list = |key: &str, f: &dyn Fn(&Piece) -> MetaValue, byte: &dyn Fn(u8) -> MetaValue| {
        let bytes = (0..=255).map(byte);
        let values = sp.pieces().iter().map(f).chain(bytes).collect();
        w.set_meta(format!("tokenizer.ggml.{key}"), MetaValue::Array(values));
    };
    let kind = |p: &Piece| match p.kind {
        PieceType::Unknown => 2,
        PieceType::Control => 3,
        _ => 1,
    };
    let text = |p: &Piece| MetaValue::String(p.piece.clone());
    list("tokens", &text, &|b| {
        MetaValue::String(format!("<0x{b:02X}>"))
    });
    list("scores", &|p| MetaValue::F32(p.score), &|_| {
        MetaValue::F32(0.0)
    });
    list("token_type", &|p| MetaValue::I32(kind(p)), &|_| {
        MetaValue::I32(6)
    });
    let shapes: Shapes = f.shapes();
    for t in stored(&shapes, "") {
        let shape = t.2.iter().rev().copied().collect();
        w.add_tensor_bytes(llama_name(&t.0), shape, GgmlType::F32, t.3)
            .unwrap();
    }
    let path = dir.path("umt5.gguf");
    w.write_to_path(&path).unwrap();

    let store = Store::open(&path, Family::Umt5).unwrap();
    let tok = Tokenizer::embedded(&store).unwrap();
    // The reference vocabulary has no byte pieces: unknown letters are one id.
    let (mut ids, want) = (
        tok.encode(&text::clean(f.meta("prompt"))),
        f.ids("prompt_ids"),
    );
    let unknown = sp
        .pieces()
        .iter()
        .position(|p| p.kind == PieceType::Unknown);
    let first = sp.pieces().len() as u32;
    assert!(ids.contains(&(first + u32::from(b'A'))), "{ids:?}");
    for id in &mut ids {
        if *id >= first {
            *id = unknown.unwrap() as u32;
        }
    }
    assert_eq!(ids, want);
    assert_eq!(
        Tokenizer::open(&spiece).unwrap().encode("a cat"),
        tok.encode("a cat")
    );
    let cfg = text::encoder_config(&store).unwrap();
    let got = text::encode(&store, &cfg, &[ids], Device::Cpu, usize::MAX).unwrap();
    let want = f.f32s("prompt");
    close("GGUF text", &got[0][..want.len()], &want, 2e-5);
}

#[test]
fn broken_files_are_errors() {
    let dir = TempDir::new("broken");
    let base = stored(&config().tensors(), "");
    let path = dir.path("t.safetensors");
    let open = |path: &Path| -> Result<(), String> {
        let store = Store::open(path, Family::Transformer).map_err(|e| format!("{e:#}"))?;
        let cfg = TransformerConfig::from_index(store.index()).map_err(|e| format!("{e:#}"))?;
        store
            .index()
            .expect(&cfg.tensors())
            .map_err(|e| format!("{e:#}"))
    };
    common::write_safetensors(&path, &base);
    open(&path).unwrap();
    let whole = std::fs::read(&path).unwrap();
    for n in [0, 4, 9, 200, whole.len() / 2, whole.len() - 1] {
        std::fs::write(&path, &whole[..n]).unwrap();
        assert!(open(&path).is_err(), "cut at {n}");
    }
    assert!(open(&dir.path("absent.safetensors")).is_err());
    let empty = dir.path("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let e = open(&empty).unwrap_err();
    assert!(e.contains("no .safetensors or .gguf file"), "{e}");

    let gguf = dir.path("t.gguf");
    let mut w = GgufWriter::new();
    for t in &base {
        add_gguf(&mut w, &original(&t.0), &t.2, GgmlType::F32, t.3.clone());
    }
    w.write_to_path(&gguf).unwrap();
    open(&gguf).unwrap();
    let whole = std::fs::read(&gguf).unwrap();
    for n in [0, 3, 20, 60] {
        std::fs::write(&gguf, &whole[..n]).unwrap();
        assert!(open(&gguf).is_err(), "GGUF cut at {n}");
    }
    for n in [whole.len() / 2, whole.len() - 100] {
        std::fs::write(&gguf, &whole[..n]).unwrap();
        let e = open(&gguf).unwrap_err();
        assert!(e.contains("is cut short"), "GGUF cut at {n}: {e}");
    }

    let changed = |f: &dyn Fn(&mut Vec<Stored>), want: &str| {
        let mut t = base.clone();
        f(&mut t);
        common::write_safetensors(&path, &t);
        let e = open(&path).unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    };
    let at = |t: &[Stored], name: &str| t.iter().position(|x| x.0 == name).unwrap();
    changed(
        &|t| {
            let i = at(t, "blocks.1.attn2.to_k.bias");
            t.remove(i);
        },
        "`blocks.1.attn2.to_k.bias` is missing",
    );
    changed(
        &|t| {
            let i = at(t, "blocks.1.norm2.weight");
            t[i].2 = vec![2, 64];
        },
        "has shape [2, 64], expected [128]",
    );
    changed(
        &|t| {
            t.push((
                "blocks.0.attn1.norm_added_q.weight".into(),
                Dtype::F32,
                vec![1],
                vec![0; 4],
            ))
        },
        "not part of this model",
    );
    changed(
        &|t| t.push(("something.else".into(), Dtype::F32, vec![1], vec![0; 4])),
        "not a tensor of a Wan",
    );
    changed(
        &|t| {
            t.push((
                "blocks.7.attn1.to_q.bias".into(),
                Dtype::F32,
                vec![128],
                vec![0; 512],
            ))
        },
        "is missing",
    );
    // Not a tensor list of four thousand million layers.
    changed(
        &|t| {
            t.push((
                "blocks.4000000000.attn1.to_q.bias".into(),
                Dtype::F32,
                vec![128],
                vec![0; 512],
            ))
        },
        "4000000001 layers",
    );
}

#[test]
fn a_layer_count_beyond_the_file_is_an_error() {
    let dir = TempDir::new("layers");
    let (t, v) = (Fixture::tiny("transformer_t2v"), Fixture::tiny("vae21"));
    let open = |t: &serde_json::Value, v: &serde_json::Value| {
        let paths = WanPaths {
            transformer: dir.path("t"),
            vae: dir.path("v"),
            ..WanPaths::default()
        };
        std::fs::write(dir.path("t/config.json"), t.to_string()).unwrap();
        std::fs::write(dir.path("v/config.json"), v.to_string()).unwrap();
        WanPipeline::open(paths, Options::default())
            .map(drop)
            .map_err(|e| format!("{e:#}"))
    };
    common::write_component(&dir.path("t"), &t.config(), &t.shapes(), "");
    common::write_component(&dir.path("v"), &v.config(), &v.shapes(), "");
    open(&t.config(), &v.config()).unwrap();
    let many = |mut c: serde_json::Value, key: &str| {
        c[key] = 100_000.into();
        c
    };
    let e = open(&many(t.config(), "num_layers"), &v.config()).unwrap_err();
    assert!(e.contains("100000 layers"), "{e}");
    let e = open(&t.config(), &many(v.config(), "num_res_blocks")).unwrap_err();
    assert!(e.contains("100000 layers"), "{e}");
}

#[test]
fn a_model_directory_is_discovered() {
    let dir = TempDir::new("model-dir");
    let (t, v) = (Fixture::tiny("transformer_i2v"), Fixture::tiny("vae21"));
    common::write_component(&dir.path("transformer"), &t.config(), &t.shapes(), "");
    common::write_component(&dir.path("transformer_2"), &t.config(), &t.shapes(), "low:");
    common::write_component(&dir.path("vae"), &v.config(), &v.shapes(), "");
    std::fs::create_dir_all(dir.path("scheduler")).unwrap();
    let write = |name: &str, text: &str| std::fs::write(dir.path(name), text).unwrap();
    write("scheduler/scheduler_config.json", r#"{"flow_shift": 3.0}"#);
    let index = |class: &str, low: &str| {
        format!(
            r#"{{"_class_name": "{class}", "boundary_ratio": 0.9, "transformer_2": {low},
                "transformer": ["diffusers", "WanTransformer3DModel"]}}"#
        )
    };
    let pair = r#"["diffusers", "WanTransformer3DModel"]"#;
    write("model_index.json", &index("WanImageToVideoPipeline", pair));
    let paths = WanPaths::discover(&dir.path("")).unwrap();
    assert_eq!((paths.shift, paths.boundary), (Some(3.0), Some(0.9)));
    let pipe = WanPipeline::open(paths, Options::default()).unwrap();
    assert_eq!(pipe.task(), Task::I2vA14b);

    // The pair is needed; a listed component may be null.
    write(
        "model_index.json",
        &index("WanImageToVideoPipeline", "[null, null]"),
    );
    let paths = WanPaths::discover(&dir.path("")).unwrap();
    assert!(paths.transformer_low.is_none());
    assert!(WanPipeline::open(paths, Options::default()).is_err());
    write("model_index.json", &index("WanVACEPipeline", pair));
    let e = WanPaths::discover(&dir.path("")).unwrap_err().to_string();
    assert!(e.contains("WanVACEPipeline"), "{e}");
    write("model_index.json", "{");
    assert!(WanPaths::discover(&dir.path("")).is_err());
}

/// A model directory without its text encoder and tokenizer, and an encoder file
/// that has both.
#[test]
fn an_encoder_file_brings_its_tokenizer_to_a_model_directory() {
    let dir = TempDir::new("cli-dir");
    let (t, v, u) = (
        Fixture::tiny("transformer_t2v"),
        Fixture::tiny("vae21"),
        Fixture::tiny("umt5"),
    );
    common::write_component(&dir.path("transformer"), &t.config(), &t.shapes(), "");
    common::write_component(&dir.path("vae"), &v.config(), &v.shapes(), "");
    std::fs::create_dir_all(dir.path("scheduler")).unwrap();
    let write = |name: &str, text: &str| std::fs::write(dir.path(name), text).unwrap();
    write("scheduler/scheduler_config.json", r#"{"flow_shift": 3.0}"#);
    write("model_index.json", r#"{"_class_name": "WanPipeline"}"#);
    let mut tensors = stored(&u.shapes(), "");
    let (dtype, shape, bytes) = u.raw("spiece_model");
    tensors.push(("spiece_model".into(), dtype, shape, bytes));
    common::write_safetensors(&dir.path("umt5.safetensors"), &tensors);

    let p = |n: &str| dir.path(n).to_str().unwrap().to_string();
    let mut args = vec![
        "--model-dir".to_string(),
        p(""),
        "--output".into(),
        p("a.png"),
    ];
    let size = "--width 48 --height 32 --frames 1 --steps 1 --prompt cat";
    args.extend(size.split(' ').map(String::from));
    let e = rlx_wan::cli::run(&args).unwrap_err();
    assert!(format!("{e:#}").contains("text_encoder"), "{e:#}");
    args.extend(["--text-encoder".into(), p("umt5.safetensors")]);
    rlx_wan::cli::run(&args).unwrap();
    assert!(dir.path("a.png").is_file());
}

#[test]
fn the_command_line_writes_a_clip() {
    let dir = TempDir::new("cli");
    let (t, v, u) = (
        Fixture::tiny("transformer_t2v"),
        Fixture::tiny("vae21"),
        Fixture::tiny("umt5"),
    );
    common::write_component(&dir.path("t"), &t.config(), &t.shapes(), "");
    common::write_component(&dir.path("v"), &v.config(), &v.shapes(), "");
    common::write_component(&dir.path("u"), &u.config(), &u.shapes(), "");
    std::fs::write(dir.path("u/spiece.model"), u.raw("spiece_model").2).unwrap();
    let p = |n: &str| dir.path(n).to_str().unwrap().to_string();
    let run = |more: &[&str]| {
        let mut args: Vec<String> = ["--transformer", &p("t"), "--vae", &p("v")]
            .iter()
            .map(|s| s.to_string())
            .collect();
        args.extend([
            "--text-encoder".into(),
            p("u"),
            "--tokenizer".into(),
            p("u"),
        ]);
        let size = "--width 48 --height 32 --frames 5 --steps 2 --prompt cat --seed 3";
        args.extend(size.split(' ').map(String::from));
        args.extend(more.iter().map(|s| s.to_string()));
        rlx_wan::cli::run(&args)
    };
    run(&["--output", &p("a.avi"), "--save-latents", &p("a.f32")]).unwrap();
    assert_eq!(
        std::fs::metadata(dir.path("a.f32")).unwrap().len(),
        4 * 4 * 2 * 4 * 6
    );
    let avi = std::fs::read(dir.path("a.avi")).unwrap();
    assert!(avi.len() > 5 * 48 * 32 * 3 && avi.starts_with(b"RIFF"));
    run(&["--output", &p("frames")]).unwrap();
    // The first PNG is the first AVI frame (bottom row first, blue first).
    let png = rlx_wan::Picture::open(&dir.path("frames/frame_0000.png")).unwrap();
    assert_eq!((png.width, png.height), (48, 32));
    let at = avi.windows(4).position(|w| w == b"00db").unwrap() + 8;
    let first = &png.rgb[31 * 48 * 3..][..3];
    assert_eq!([avi[at + 2], avi[at + 1], avi[at]], first);
    assert!(dir.path("frames/frame_0004.png").is_file());
    assert!(!dir.path("frames/frame_0005.png").is_file());

    // Outputs are checked before sampling, which would refuse these latents.
    std::fs::write(dir.path("short.f32"), [0; 12]).unwrap();
    let short = ["--latents", &p("short.f32")];
    let early = |more: &[&str], want: &str| {
        let e = format!("{:#}", run(&[&short, more].concat()).unwrap_err());
        assert!(e.contains(want), "{more:?}: {e}");
    };
    let good = p("b.avi");
    early(&["--output", &good], "start latents");
    assert!(!dir.path("b.avi").exists());
    early(&["--output", &p("no/b.avi")], "no/b.avi");
    early(&["--output", &p("a.avi/frames")], "a.avi/frames");
    early(
        &["--output", &good, "--save-latents", &p("no/b.f32")],
        "no/b.f32",
    );
    let long = "--width 832 --height 480 --frames 3601";
    let mut args = vec!["--output", &good];
    args.extend(long.split(' '));
    early(&args, "4 GB");
    // An earlier clip is not touched by the check, nor left as the end of this one.
    assert_eq!(std::fs::read(dir.path("a.avi")).unwrap(), avi);
    let frames = p("frames");
    early(&["--output", &frames, "--frames", "1"], "of a longer clip");
    // Latents that cannot be written do not cost the clip.
    #[cfg(target_os = "linux")]
    {
        let e = run(&["--output", &good, "--save-latents", "/dev/full"]).unwrap_err();
        assert!(format!("{e:#}").contains("/dev/full"), "{e:#}");
        assert_eq!(std::fs::read(dir.path("b.avi")).unwrap(), avi);
    }

    for (args, want) in [
        (&["--output", "x.mp4"][..], ".mp4"),
        (&["--guidance-low", "3"], "two transformers"),
        (&["--boundary", "0.5"], "two transformers"),
        (
            &["--negative-embeds", &p("short.f32")],
            "--negative-embeds needs --embeds",
        ),
        (&["--embeds", &p("short.f32")], "not used with --embeds"),
        (&["--output", "x.png"], "one PNG"),
        (&["--frames", "4"], "multiple of 4"),
        (&["--steps", "many"], "--steps"),
        (&["--bogus", "1"], "unknown flag"),
        (&["--image", &p("a.avi")], "a.avi"),
        (&["--scheduler", "ddim"], "ddim"),
        (&["--latents", &p("t/config.json")], "f32"),
    ] {
        let e = format!("{:#}", run(args).unwrap_err());
        assert!(e.contains(want), "{args:?}: {e}");
    }
}
