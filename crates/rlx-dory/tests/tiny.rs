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

//! Small random models against the reference code, and every way to run them against each other.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use common::*;
use rlx_dory::{Config, Dory, KvCache, Options, Request, Sequence};
use rlx_runtime::Device;
use serde_json::{Value, json};

fn open(path: &Path) -> Dory {
    Dory::open(path, Device::Cpu).unwrap()
}

fn options(loops: usize, kv_cache: KvCache, chunk: usize) -> Options {
    Options {
        loops: Some(loops),
        kv_cache: Some(kv_cache),
        chunk,
        room: 0,
    }
}

const MODELS: [(&str, &[u8]); 4] = [
    ("dory2", DORY2),
    ("dory2 plain", PLAIN),
    ("dory2 wide", WIDE),
    ("dory1", DORY1),
];

/// Every loop count and both cache modes against the reference; the prompt is filled up to 16
/// tokens, so this also is padded against not padded.
#[test]
fn logits_match_the_reference() {
    for (name, fixture) in MODELS {
        let dir = directory(fixture);
        let model = open(&dir.0);
        let reference = Reference::new(fixture);
        let ids = reference.ids();
        let chunk = metadata(fixture, "chunk").as_u64().unwrap() as usize;
        for loops in 1..=3 {
            let mut s = Sequence::new(&model, &options(loops, KvCache::PerLoop, 256)).unwrap();
            let got = s.push_all(&ids).unwrap();
            let want = reference.f32s(&format!("logits.{loops}"));
            assert_close(&format!("{name}, {loops} loops"), &got, &want);

            let mut s = Sequence::new(&model, &options(loops, KvCache::LastLoop, chunk)).unwrap();
            let got = s.push_all(&ids).unwrap();
            let want = reference.f32s(&format!("last_loop.{loops}"));
            assert_close(&format!("{name}, {loops} loops, last loop"), &got, &want);
        }
        assert_eq!(model.unused().unwrap(), Vec::<String>::new());
    }
}

/// A token at a time, and in chunks of other sizes, is the same as all at once. In the end the
/// caches have grown past their first size.
#[test]
fn cached_decoding_is_recomputation() {
    for (name, fixture) in MODELS {
        let dir = directory(fixture);
        let model = open(&dir.0);
        let vocab = model.config().vocab;
        let ids: Vec<u32> = (0..300u32).map(|i| (i * 37 + i / 7) % 96).collect();
        let mut s = Sequence::new(&model, &options(2, KvCache::PerLoop, 256)).unwrap();
        let whole = s.push_all(&ids).unwrap();
        let mut s = Sequence::new(&model, &options(2, KvCache::PerLoop, 20)).unwrap();
        let mut parts = s.push_all(&ids[..250]).unwrap();
        for id in &ids[250..] {
            parts.extend(s.push(&[*id]).unwrap());
        }
        assert_eq!(s.len(), 300);
        assert_eq!(whole.len(), 300 * vocab);
        // Both sides have rounding errors here.
        let e = rel_err(&parts, &whole);
        println!("{name}, steps: {e:.1e}");
        assert!(e <= 3e-5, "{name}: {e:e}");
    }
}

/// The text of speculative decoding is that of plain decoding, whether drafts are right or not.
#[test]
fn speculative_decoding_is_plain_decoding() {
    for (name, fixture) in MODELS {
        let dir = directory(fixture);
        let model = open(&dir.0);
        let (mut drafted, mut accepted) = (0, 0);
        for (loops, start) in [(2, 5), (3, 17), (3, 60), (2, 33)] {
            let mut r = Request {
                prompt: vec![start, 9, 41, start + 2, 7],
                max_tokens: 40,
                loops: Some(loops),
                stop: Some(Vec::new()),
                ..Request::default()
            };
            let plain = model.generate(&r, &mut |_| Ok(true)).unwrap();
            assert_eq!(plain.tokens.len(), 40);
            for draft in [1, 3, 4, 7] {
                r.draft = draft;
                let g = model.generate(&r, &mut |_| Ok(true)).unwrap();
                assert_eq!(
                    g.tokens, plain.tokens,
                    "{name}, {loops} loops, {draft} drafts"
                );
                drafted += g.drafted;
                accepted += g.accepted;
            }
            // Ending in the middle of a round.
            r.stop = Some(vec![plain.tokens[20]]);
            let at = plain
                .tokens
                .iter()
                .position(|t| *t == plain.tokens[20])
                .unwrap();
            let g = model.generate(&r, &mut |_| Ok(true)).unwrap();
            assert_eq!(g.tokens, plain.tokens[..at]);
            assert!(g.stopped);
        }
        println!("{name}: {accepted} of {drafted} drafts accepted");
        assert!(
            0 < accepted && accepted < drafted,
            "{accepted} of {drafted}"
        );
    }
}

#[test]
fn sampling_follows_the_seed() {
    let dir = directory(DORY2);
    let model = open(&dir.0);
    let run = |seed, top_p| {
        let r = Request {
            prompt: vec![1, 2, 3],
            max_tokens: 12,
            temperature: 1.0,
            top_p,
            seed,
            stop: Some(Vec::new()),
            ..Request::default()
        };
        model.generate(&r, &mut |_| Ok(true)).unwrap().tokens
    };
    assert_eq!(run(1, 0.9), run(1, 0.9));
    assert_ne!(run(1, 0.9), run(2, 0.9));
    let greedy = Request {
        prompt: vec![1, 2, 3],
        max_tokens: 12,
        stop: Some(Vec::new()),
        ..Request::default()
    };
    let greedy = model.generate(&greedy, &mut |_| Ok(true)).unwrap().tokens;
    // Only the most likely token is left.
    assert_eq!(run(3, 1e-6), greedy);
}

fn number(v: &Value, key: &str) -> Meta {
    Meta::U32(v[key].as_u64().unwrap() as u32)
}

/// The metadata, tensors and tensor names (by the original ones) of llama.cpp's converters.
fn gguf(fixture: &[u8]) -> (Vec<(String, Meta)>, Tensors, BTreeMap<String, String>) {
    let c = metadata(fixture, "config");
    let two = c["model_type"] == "dory2";
    let arch = if two { "dory2" } else { "dory" };
    let kinds = c["layer_types"].as_array().unwrap().iter();
    let pattern: String = kinds
        .map(|k| match k.as_str().unwrap() {
            "linear_attention" => 'M',
            "full_attention" => '*',
            "sliding_attention" => 'S',
            _ => '-',
        })
        .collect();
    let mut meta: Vec<(&str, Meta)> = vec![
        ("block_count", number(&c, "num_hidden_layers")),
        ("context_length", number(&c, "max_position_embeddings")),
        ("embedding_length", number(&c, "hidden_size")),
        ("feed_forward_length", number(&c, "intermediate_size")),
        ("attention.head_count", number(&c, "num_attention_heads")),
        ("attention.head_count_kv", number(&c, "num_key_value_heads")),
        ("attention.key_length", number(&c, "head_dim")),
        ("attention.value_length", number(&c, "head_dim")),
        ("input_layer_count", number(&c, "n_input_layers")),
        ("recurrent_layer_count", number(&c, "n_recurrent_layers")),
        ("output_layer_count", number(&c, "n_output_layers")),
        ("num_loops", number(&c, "n_recurrent_loops")),
        ("layer_pattern", Meta::Text(pattern.clone())),
        ("recurrent_kv_cache_mode", Meta::Text("per_loop".into())),
    ];
    if two {
        let heads = c["linear_num_value_heads"].as_u64().unwrap();
        let inner = heads * c["linear_value_head_dim"].as_u64().unwrap();
        let max_loops = number(&c, "loop_conditioning_max_loops");
        let hidden = number(&c, "loop_conditioning_hidden_size");
        let mixing = c["loop_input_mixing"].as_bool().unwrap();
        meta.extend([
            ("attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
            ("loop_conditioning.hidden_size", hidden),
            ("loop_conditioning.max_loops", max_loops),
            ("loop_adapter_rank", number(&c, "loop_adapter_rank")),
            ("loop_input_mixing", Meta::Bool(mixing)),
            ("ssm.conv_kernel", number(&c, "linear_conv_kernel_dim")),
            ("ssm.inner_size", Meta::U32(inner as u32)),
            ("ssm.state_size", number(&c, "linear_key_head_dim")),
            ("ssm.time_step_rank", Meta::U32(heads as u32)),
            ("ssm.group_count", number(&c, "linear_num_key_heads")),
            (
                "ssm.householder_count",
                number(&c, "linear_num_householder"),
            ),
        ]);
    } else {
        let profile = pattern.chars().map(|k| if k == 'S' { 2 } else { 1 });
        meta.extend([
            ("attention.sliding_window", number(&c, "sliding_window")),
            ("rope.dimension_count", number(&c, "head_dim")),
            ("rope.freq_base", Meta::F32(1e7)),
            ("rope.freq_base_2", Meta::F32(1e4)),
            ("rope.profile", Meta::U32s(profile.collect())),
            ("init_std", Meta::F32(0.5)),
            ("alpha_init", Meta::F32(0.0625)),
            ("gate_init", Meta::F32(8.0)),
        ]);
    }
    let meta = meta.into_iter().map(|(k, v)| (format!("{arch}.{k}"), v));
    let first = ("general.architecture".to_string(), Meta::Text(arch.into()));
    let meta = std::iter::once(first).chain(meta).collect();

    let table: &[(&str, &str)] = if two {
        &[
            ("model.embed_tokens", "token_embd"),
            ("lm_head", "output"),
            ("model.norm_f", "output_norm"),
            ("model.loop_conditioner.mlp.0", "loop_cond_up"),
            ("model.loop_conditioner.mlp.2", "loop_cond_down"),
            ("model.loop_seam.entry_norm", "loop_entry_norm"),
            ("model.loop_seam.entry_gamma", "loop_entry_gamma"),
            ("model.loop_seam.entry_beta", "loop_entry_beta"),
            ("model.loop_seam.exit_gate", "loop_exit_gate"),
            ("model.loop_seam.input_mix", "loop_input_mix"),
            ("model.state_update.proj", "state_update"),
            ("model.state_update.base_alpha_raw", "state_alpha.weight"),
            (".norm", ".attn_norm"),
            (".mixer.A_log", ".ssm_a"),
            (".mixer.a_proj", ".ssm_alpha"),
            (".mixer.b_proj", ".ssm_beta"),
            (".mixer.conv1d", ".ssm_conv1d"),
            (".mixer.dt_bias", ".ssm_dt.bias"),
            (".mixer.norm", ".ssm_norm"),
            (".mixer.out_proj", ".ssm_out"),
            (".mixer.q_proj", ".attn_q"),
            (".mixer.k_proj", ".attn_k"),
            (".mixer.v_proj", ".attn_v"),
            (".mixer.z_proj", ".attn_gate"),
            (".mixer.o_proj", ".attn_output"),
            (".mixer.up_proj", ".ffn_up"),
            (".mixer.down_proj", ".ffn_down"),
            (".loop_conditioning.gamma_head", ".loop_gamma"),
            (".loop_conditioning.beta_head", ".loop_beta"),
            (".loop_conditioning.gate_head", ".loop_gate"),
            (".loop_conditioning.adapter_gate", ".loop_adapter_gate"),
            (".loop_conditioning.up_proj", ".loop_adapter_up"),
            (".loop_conditioning.down_proj", ".loop_adapter_down"),
        ]
    } else {
        &[
            ("backbone.embeddings", "token_embd"),
            ("lm_head.logit_scale", "output_scale.weight"),
            ("lm_head", "output"),
            (".attn_alpha", ".residual_alpha.weight"),
            (".mlp_alpha", ".residual_alpha.weight"),
            (".mixer.q_proj", ".attn_q"),
            (".mixer.k_proj", ".attn_k"),
            (".mixer.v_proj", ".attn_v"),
            (".mixer.g_proj", ".attn_gate"),
            (".mixer.o_proj", ".attn_output"),
            (".mixer.sqk", ".attn_qk_scale.weight"),
            (".mixer.s_gate", ".attn_gate_scale.weight"),
            (".mixer.gate_proj", ".ffn_gate"),
            (".mixer.up_proj", ".ffn_up"),
            (".mixer.down_proj", ".ffn_down"),
            (".mixer.suv_gate", ".ffn_gate_scale.weight"),
            (".mixer.suv_up", ".ffn_up_scale.weight"),
        ]
    };
    let rename = |name: &str| -> String {
        let layers = ["model.layers.", "backbone.layers."];
        let (block, rest) = match layers.iter().find_map(|p| name.strip_prefix(p)) {
            Some(r) => {
                let at = r.find('.').unwrap();
                (format!("blk.{}", &r[..at]), &r[at..])
            }
            None => (String::new(), name),
        };
        let to = table.iter().find_map(|(from, to)| {
            let end = rest.strip_prefix(from)?;
            (end.is_empty() || end.starts_with('.')).then(|| format!("{block}{to}{end}"))
        });
        to.unwrap_or_else(|| panic!("no name for {name}"))
    };
    let names: BTreeMap<_, _> = weights(fixture)
        .into_keys()
        .map(|n| (n.clone(), rename(&n)))
        .collect();
    let tensors = weights(fixture).into_iter().map(|(name, (shape, mut v))| {
        if name.ends_with("A_log") {
            v.iter_mut().for_each(|v| *v = -v.exp());
        }
        let shape = shape.into_iter().filter(|d| *d != 1).collect();
        (names[&name].clone(), (shape, v))
    });
    let tensors = tensors.collect();
    (meta, tensors, names)
}

/// A quantized GGUF file gives what the dequantized matrices give.
#[test]
fn gguf_files() {
    for (name, fixture) in MODELS {
        let dir = TempDir::new();
        let (meta, tensors, names) = gguf(fixture);
        let file = TempDir::new();
        let packed = file.0.join("packed.gguf");
        let stored = write_gguf(&packed, &meta, &tensors);
        let mut dense = weights(fixture);
        for (name, (_, v)) in &mut dense {
            if !name.ends_with("A_log") {
                v.clone_from(&stored[&names[name]].1);
            }
        }
        write_model(&dir.0, &metadata(fixture, "config"), &dense);
        let (packed, dense) = (open(&packed), open(&dir.0));
        assert_eq!(packed.config().layers, dense.config().layers, "{name}");
        assert_eq!(packed.config().family, dense.config().family, "{name}");
        let ids = Reference::new(fixture).ids();
        let run = |m: &Dory| {
            let mut s = Sequence::new(m, &Options::default()).unwrap();
            s.push_all(&ids).unwrap()
        };
        assert_close(&format!("{name}, GGUF"), &run(&packed), &run(&dense));
        assert_eq!(packed.unused().unwrap(), Vec::<String>::new());
    }
}

/// A GGUF file states one end token; the others of the chat format are found by their text.
#[test]
fn gguf_stop_tokens() {
    let (mut meta, tensors, _) = gguf(DORY2);
    let mut tokens: Vec<String> = (0..96).map(|i| format!("t{i}")).collect();
    tokens[2] = "</s>".into();
    tokens[11] = "<|im_end|>".into();
    meta.push(("tokenizer.ggml.tokens".into(), Meta::Texts(tokens)));
    meta.push(("tokenizer.ggml.eos_token_id".into(), Meta::U32(11)));
    let dir = TempDir::new();
    let path = dir.0.join("model.gguf");
    write_gguf(&path, &meta, &tensors);
    assert_eq!(open(&path).config().eos, [2, 11]);
}

/// The caches are as large as the text, not as the most it may become.
#[test]
fn caches_grow_with_the_text() {
    for (name, fixture) in MODELS {
        let dir = directory(fixture);
        let model = open(&dir.0);
        let bytes = |max_tokens| {
            let r = Request {
                prompt: vec![1, 2, 3],
                max_tokens,
                stop: Some(Vec::new()),
                ..Request::default()
            };
            let mut n = 0;
            let mut each = |_| {
                n += 1;
                Ok(n < 4)
            };
            let g = model.generate(&r, &mut each).unwrap();
            assert_eq!(g.tokens.len(), 4);
            g.cache_bytes
        };
        let context = model.config().context;
        assert!(bytes(context - 3) <= 4 * bytes(4), "{name}");
    }
}

/// Graphs for the cache sizes a text has outgrown are given up.
#[test]
fn outgrown_graphs_are_dropped() {
    let dir = directory(DORY2);
    let model = open(&dir.0);
    model.unused().unwrap();
    let options = Options {
        room: 300,
        ..Options::default()
    };
    let mut s = Sequence::new(&model, &options).unwrap();
    s.push(&[1]).unwrap();
    // Three blocks and the head.
    assert_eq!(model.compiled_graphs(), 4);
    for i in 0..520 {
        s.push(&[i % 96]).unwrap();
    }
    assert_eq!(model.compiled_graphs(), 4);
}

/// A tensor this crate does not know is an error, not a different model.
#[test]
fn unknown_tensors() {
    let mut w = weights(DORY2);
    w.insert("model.extra.weight".into(), (vec![2], vec![0.0; 2]));
    let dir = TempDir::new();
    write_model(&dir.0, &metadata(DORY2, "config"), &w);
    let model = Dory::open(&dir.0, Device::Cpu).unwrap();
    let r = Request {
        prompt: vec![1, 2],
        max_tokens: 2,
        ..Request::default()
    };
    let e = model.generate(&r, &mut |_| Ok(true)).unwrap_err();
    assert!(format!("{e:#}").contains("extra.weight"), "{e:#}");
}

fn config_error(fixture: &[u8], key: &str, value: Value) -> String {
    let mut c = metadata(fixture, "config");
    c[key] = value;
    format!("{:#}", Config::from_json(c).unwrap_err())
}

#[test]
fn configurations_that_are_not_supported() {
    let all = [
        (DORY2, "model_type", json!("llama")),
        (DORY2, "hidden_act", json!("silu")),
        (DORY2, "per_tensor_quantization", json!({"version": 1})),
        (DORY2, "n_input_layers", json!(4)),
        (DORY2, "n_recurrent_loops", json!(0)),
        (DORY2, "layer_types", json!(["mlp", "mamba"])),
        (DORY2, "linear_num_householder", json!(-1)),
        (DORY2, "linear_conv_kernel_dim", json!(1)),
        (DORY2, "recurrent_kv_cache_mode", json!("first_loop")),
        (DORY2, "num_key_value_heads", json!(3)),
        (DORY1, "attention_bias", json!(true)),
        (DORY1, "initializer_range", json!(0.0)),
        (DORY1, "sliding_window", json!(0)),
        (DORY1, "hidden_size", Value::Null),
    ];
    for (fixture, key, value) in all {
        let e = config_error(fixture, key, value.clone());
        println!("{key} = {value}: {e}");
        assert!(!e.is_empty());
    }
    let e = config_error(DORY2, "per_tensor_quantization", json!({"version": 1}));
    assert!(e.contains("per_tensor_quantization"), "{e}");
}

/// Bad requests are errors, and the next good one works.
#[test]
fn bad_requests() {
    let dir = directory(DORY2);
    let model = open(&dir.0);
    let mut s = Sequence::new(&model, &Options::default()).unwrap();
    assert!(s.push(&[]).is_err());
    assert!(s.push(&[96]).is_err());
    assert!(s.push(&vec![1; 5000]).is_err());
    assert!(s.is_empty());
    let after = s.push(&[5, 6]).unwrap();
    let mut s = Sequence::new(&model, &Options::default()).unwrap();
    assert_eq!(after, s.push(&[5, 6]).unwrap());

    let good = Request {
        prompt: vec![1, 2],
        max_tokens: 4,
        ..Request::default()
    };
    let fails = |change: &dyn Fn(&mut Request), what: &str| {
        let mut r = good.clone();
        change(&mut r);
        let e = model.generate(&r, &mut |_| Ok(true)).unwrap_err();
        assert!(format!("{e:#}").contains(what), "{e:#}");
    };
    fails(&|r| r.prompt.clear(), "empty prompt");
    fails(&|r| r.loops = Some(0), "0 loops");
    fails(&|r| r.loops = Some(4), "4 loops");
    fails(&|r| r.chunk = 0, "chunk");
    fails(&|r| r.temperature = f32::NAN, "temperature");
    fails(&|r| r.top_p = 0.0, "top-p");
    fails(&|r| r.max_tokens = usize::MAX, "tokens");
    fails(&|r| r.draft = 8, "at most 7");
    fails(&|r| (r.draft, r.temperature) = (2, 1.0), "greedy");
    fails(&|r| (r.draft, r.loops) = (2, Some(1)), "at least two");
    fails(
        &|r| (r.draft, r.kv_cache) = (2, Some(KvCache::LastLoop)),
        "cache per loop",
    );
    assert!(model.generate(&good, &mut |_| Ok(true)).is_ok());
}

/// Files that are cut off, or lack or have a tensor they should not.
#[test]
fn broken_files() {
    let fails = |path: &Path, what: &str| {
        let e = match Dory::open(path, Device::Cpu) {
            Ok(m) => m.unused().unwrap_err(),
            Err(e) => e,
        };
        assert!(format!("{e:#}").contains(what), "expected {what:?}: {e:#}");
    };
    let config = metadata(DORY2, "config");
    let change = |change: &dyn Fn(&mut Tensors)| {
        let dir = TempDir::new();
        let mut t = weights(DORY2);
        change(&mut t);
        write_model(&dir.0, &config, &t);
        dir
    };
    let name = "model.layers.3.mixer.k_proj.weight";
    let dir = change(&|t| drop(t.remove(name)));
    fails(&dir.0, "layers.3.mixer.k_proj.weight");
    let dir = change(&|t| {
        let v = t.get_mut(name).unwrap();
        v.0.reverse();
    });
    fails(&dir.0, "shape");
    let dir = change(&|t| {
        t.insert("model.extra.weight".into(), (vec![1], vec![0.0]));
    });
    fails(&dir.0, "unexpected tensor extra.weight");
    fails(&dir.0.join("none.gguf"), "none.gguf");
    fails(&dir.0.join("model.safetensors"), "config.json");

    let (meta, tensors, _) = gguf(DORY2);
    let file = dir.0.join("model.gguf");
    write_gguf(&file, &meta, &tensors);
    let bytes = std::fs::read(&file).unwrap();
    for len in [0, 3, 20, 400, bytes.len() / 2, bytes.len() - 64] {
        std::fs::write(&file, &bytes[..len]).unwrap();
        fails(&file, "");
    }
}
