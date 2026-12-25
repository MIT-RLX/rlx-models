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

//! Tiny random models of every variant against `transformers` in float64
//! (`scripts/gpt2_dump_reference.py tiny`), through real checkpoint files.

mod common;

use std::collections::HashMap;
use std::path::PathBuf;

use common::{Reference, rel_err};
use rlx_gpt2::{Arch, GenerateOptions, Gpt2Builder, Gpt2Model, Gpt2Tokenizer, StopReason};
use rlx_runtime::Device;
use rlx_runtime::lm::LmRunner;
use safetensors::Dtype;
use safetensors::tensor::TensorView;

const VARIANTS: [&str; 7] = [
    "gpt2",
    "gpt2_bare",
    "gpt2_untied",
    "opt",
    "opt_post_norm",
    "opt_bare",
    "opt_no_final_norm",
];
const VOCAB: usize = 61;
/// Float32 rounding measured on these models is at most 1.0e-6. Of the defects seen, a
/// lost score scale gave 3.1e-1 and positions off by one 1.1.
const TOL: f32 = 5e-6;

type Tensors = HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

struct Tiny {
    reference: Reference,
    dir: tempfile::TempDir,
}

fn write(dir: &std::path::Path, tensors: &Tensors) {
    let views = tensors
        .iter()
        .map(|(k, (t, s, b))| (k, TensorView::new(*t, s.clone(), b).expect("view")));
    let bytes = safetensors::serialize(views, None).expect("serialize");
    std::fs::write(dir.join("model.safetensors"), bytes).expect("write");
}

impl Tiny {
    fn new(name: &str) -> Self {
        Self::edited(name, |_, _| {})
    }

    /// The variant as a checkpoint directory, after `edit` of its config text
    /// and tensors.
    fn edited(name: &str, edit: impl FnOnce(&mut String, &mut Tensors)) -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let reference = Reference::open(&path.join(format!("tests/fixtures/{name}.safetensors")));
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = reference.meta["config"].clone();
        let mut tensors = Tensors::new();
        for (k, t) in reference.tensors().tensors() {
            if let Some(k) = k.strip_prefix("w.") {
                let v = (t.dtype(), t.shape().to_vec(), t.data().to_vec());
                tensors.insert(k.to_string(), v);
            }
        }
        edit(&mut config, &mut tensors);
        std::fs::write(dir.path().join("config.json"), config).expect("write");
        write(dir.path(), &tensors);
        Self { reference, dir }
    }

    fn builder(&self) -> Gpt2Builder {
        Gpt2Model::builder().weights(self.dir.path())
    }

    fn model(&self) -> Gpt2Model {
        self.builder().chunk(8).build().expect("build")
    }

    fn error(&self) -> String {
        format!("{:#}", self.builder().build().err().expect("an error"))
    }
}

/// Every position, without the cache.
#[test]
fn full_logits() {
    for name in VARIANTS {
        let t = Tiny::new(name);
        let ids = t.reference.ids("ids");
        let want = t.reference.f32s("logits");
        let e = rel_err(&t.model().logits(&ids).expect("logits"), &want);
        eprintln!("{name}: full {e:.1e}");
        assert!(e < TOL, "{name}: {e}");
    }
}

/// Every position, through the cache: by single tokens, by chunks (the last one
/// padded), and with the cache passed in rather than resident.
#[test]
fn cached_logits() {
    for name in VARIANTS {
        let t = Tiny::new(name);
        let ids = t.reference.ids("ids");
        let want = t.reference.f32s("logits");
        let row = |i: usize| &want[i * VOCAB..(i + 1) * VOCAB];
        for resident in [true, false] {
            let build = || t.builder().chunk(8).resident_cache(resident).build();
            let mut m = build().expect("build");
            let mut worst = 0f32;
            for (i, &id) in ids.iter().enumerate() {
                worst = worst.max(rel_err(&m.feed(&[id]).expect("feed"), row(i)));
            }
            // prompts of every length, from an empty cache
            for n in 1..=ids.len() {
                m.truncate(0);
                worst = worst.max(rel_err(&m.feed(&ids[..n]).expect("feed"), row(n - 1)));
            }
            // chunks and single tokens in turn, each graph missing the other's rows
            m.truncate(0);
            for r in [0..5, 5..6, 6..7, 7..20, 20..21, 21..37] {
                let y = m.feed(&ids[r.clone()]).expect("feed");
                worst = worst.max(rel_err(&y, row(r.end - 1)));
            }
            eprintln!("{name}: cached (resident {resident}) {worst:.1e}");
            assert!(worst < TOL, "{name}: {worst}");
        }
    }
}

#[test]
fn greedy_tokens() {
    for name in VARIANTS {
        let t = Tiny::new(name);
        let (ids, want) = (t.reference.ids("ids"), t.reference.ids("greedy"));
        let mut m = t.model();
        assert_eq!(m.generate(&ids, 24, &mut |_| true).expect("run"), want);
        // again with a warm cache, and by the trait's uncached default
        assert_eq!(m.generate(&ids, 24, &mut |_| true).expect("run"), want);
        let mut context = ids.clone();
        for &w in &want {
            let y = m.logits(&context).expect("logits");
            let last = &y[y.len() - VOCAB..];
            assert_eq!(rlx_runtime::samplers::argmax_logits(last), w, "{name}");
            context.push(w);
        }
    }
}

/// Another prompt after a cached one gives what a fresh model gives.
#[test]
fn prefix_reuse() {
    let t = Tiny::new("opt");
    let ids = t.reference.ids("ids");
    let mut other = ids[..20].to_vec();
    other.extend([3, 1, 4, 1, 5]);
    let mut m = t.model();
    m.predict_logits(&ids).expect("run");
    let warm = m.predict_logits(&other).expect("run");
    assert_eq!(m.cached_tokens(), other);
    let fresh = t.model().predict_logits(&other).expect("run");
    assert!(rel_err(&warm, &fresh) < TOL);
    // a shorter prompt that is all in the cache
    let again = m.predict_logits(&other[..9]).expect("run");
    let fresh = t.model().predict_logits(&other[..9]).expect("run");
    assert!(rel_err(&again, &fresh) < TOL);
}

#[test]
fn generation_ends() {
    let t = Tiny::new("gpt2");
    let ids = t.reference.ids("ids");
    let mut m = t.model();
    let mut run = |o: GenerateOptions| m.generate_with(&ids, &o, &mut |_| true).expect("run");
    let free = run(GenerateOptions::greedy(1000).stop(&[]));
    // 64 positions: 37 of the prompt, 27 fed back, and the token after the last
    assert_eq!(free.reason, StopReason::ContextFull);
    assert_eq!(free.tokens.len(), 64 - 37 + 1);
    let stop = free.tokens[5];
    let first = free.tokens.iter().position(|&x| x == stop).expect("there");
    let cut = run(GenerateOptions::greedy(1000).stop(&[stop]));
    assert_eq!(cut.reason, StopReason::StopToken);
    assert_eq!(cut.tokens, free.tokens[..=first]);
    assert!(run(GenerateOptions::greedy(0)).tokens.is_empty());
    let sampled = |seed| GenerateOptions::sampled(20, 2.0, seed).stop(&[]);
    assert_eq!(run(sampled(1)), run(sampled(1)));
    assert_ne!(run(sampled(1)), run(sampled(2)));
    assert_eq!(run(sampled(1).top_k(1)).tokens, free.tokens[..20]);
    let once = m.generate_with(&ids, &GenerateOptions::greedy(9), &mut |_| false);
    let once = once.expect("run");
    assert_eq!((once.tokens.len(), once.reason), (1, StopReason::Callback));

    // the checkpoint's own end token; generation_config.json overrides config.json
    let text = format!("{{\"eos_token_id\": [7777, {stop}]}}");
    std::fs::write(t.dir.path().join("generation_config.json"), text).expect("write");
    let mut m = t.model();
    let got = m.generate(&ids, 1000, &mut |_| true).expect("run");
    assert_eq!(got, free.tokens[..=first]);
}

#[test]
fn limits() {
    let t = Tiny::new("opt");
    let mut m = t.builder().max_seq(10).build().expect("build");
    assert!(m.feed(&[1; 11]).is_err());
    assert!(m.feed(&[]).is_err());
    assert!(m.feed(&[VOCAB as u32]).is_err());
    assert!(m.logits(&[1; 11]).is_err());
    m.feed(&[1; 10]).expect("fits");
    assert!(m.feed(&[1]).is_err());
    assert!(t.builder().max_seq(65).build().is_err());
}

#[test]
fn checkpoints_are_checked() {
    let gpt2 = Tiny::new("gpt2").model();
    let mut unused: Vec<&str> = gpt2.unused_tensors().iter().map(|u| u.0.as_str()).collect();
    unused.sort_unstable();
    assert_eq!(unused.len(), 6);
    assert_eq!(unused[0], "transformer.h.0.attn.bias");

    let e = Tiny::edited("opt", |_, w| {
        w.remove("model.decoder.layers.1.fc1.bias").expect("there");
    });
    assert!(e.error().contains("missing tensor layers.1.fc1.bias"));
    let e = Tiny::edited("opt", |_, w| {
        let t = w
            .get_mut("model.decoder.layers.1.fc1.weight")
            .expect("there");
        t.1.reverse();
    });
    assert!(e.error().contains("expected [40, 16], got [16, 40]"));
    let e = Tiny::edited("gpt2", |_, w| {
        let t = w["transformer.ln_f.bias"].clone();
        w.insert("transformer.h.3.ln_1.bias".into(), t);
    });
    assert!(e.error().contains("do not belong"));

    // a stored copy of the tied head is fine, another matrix is not
    let copy = |scale: f32| {
        Tiny::edited("opt", |_, w| {
            let mut t = w["model.decoder.embed_tokens.weight"].clone();
            for b in t.2.as_chunks_mut::<4>().0 {
                *b = (f32::from_le_bytes(*b) * scale).to_le_bytes();
            }
            w.insert("lm_head.weight".into(), t);
        })
    };
    assert_eq!(copy(1.0).model().unused_tensors().len(), 1);
    assert!(copy(2.0).error().contains("differs"));

    for (from, to) in [
        ("\"relu\"", "\"mish\""),
        ("\"model_type\": \"opt\"", "\"model_type\": \"llama\""),
        ("\"num_attention_heads\": 4", "\"num_attention_heads\": 5"),
        (
            "\"model_type\"",
            "\"quantization_config\": {\"bits\": 4}, \"model_type\"",
        ),
    ] {
        let t = Tiny::edited("opt", |c, _| {
            assert!(c.contains(from), "{from} is not in the config");
            *c = c.replace(from, to);
        });
        assert!(t.error().contains("config"), "{to}");
    }
}

#[test]
fn registry() {
    use rlx_core::lm_registry::{LmBuildOptions, build_lm_runner};
    rlx_gpt2::register();
    for (name, family) in [("gpt2", "gpt2"), ("opt_post_norm", "opt")] {
        let t = Tiny::new(name);
        let opts = LmBuildOptions::new(Device::Cpu).max_seq(64);
        let mut r = build_lm_runner(rlx_gpt2::RUNNER, t.dir.path(), &opts).expect("build");
        assert_eq!((r.family(), r.vocab_size()), (family, VOCAB));
        let ids = t.reference.ids("ids");
        let want = t.reference.ids("greedy");
        assert_eq!(r.generate(&ids, 24, &mut |_| true).expect("run"), want);
        // the host-driven pair
        let mut y = r.prefill_logits(&ids).expect("run");
        for &w in &want {
            assert_eq!(rlx_runtime::samplers::argmax_logits(&y), w);
            y = r.decode_logits(w).expect("run");
        }
    }
}

/// `vocab.json` + `merges.txt`; real vocabularies are in tests/parity.rs.
#[test]
fn tokenizer_from_vocab() {
    let dir = tempfile::tempdir().expect("tempdir");
    let put = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).expect("write");
    let open = |arch| Gpt2Tokenizer::from_dir(dir.path(), arch);
    assert!(open(Arch::Opt).is_err());
    put(
        "vocab.json",
        r#"{"</s>": 0, "<pad>": 1, "h": 2, "e": 3, "l": 4, "o": 5, "Ġ": 6, "he": 7, "ll": 8}"#,
    );
    put("merges.txt", "#version: 0.2\nh e\nl l\n");
    put(
        "special_tokens_map.json",
        r#"{"bos_token": {"content": "</s>"}, "pad_token": "<pad>"}"#,
    );
    let t = open(Arch::Opt).expect("tokenizer");
    let ids = t.encode("hello</s> o").expect("encode");
    assert_eq!(ids, [0, 7, 8, 5, 0, 6, 5]);
    assert_eq!(t.decode(&ids).expect("decode"), "hello o");
    // GPT-2 has no start token unless the config asks for it
    let t = open(Arch::Gpt2).expect("tokenizer");
    assert_eq!(t.encode("he").expect("encode"), [7]);
    put("tokenizer_config.json", r#"{"add_bos_token": true}"#);
    let t = open(Arch::Gpt2).expect("tokenizer");
    assert_eq!(t.encode("he").expect("encode"), [0, 7]);
}
