// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Both GGUF layouts of Inkling 2 against the HF checkpoint they were made
//! from.
//!
//! The tiny quantized fixture is written out as a GGUF in each dialect the way
//! the published files are: names and metadata per dialect, NVFP4 banks in
//! ggml's 64-element blocks with the per-expert `.scale` = amax/denominator,
//! everything else F32. Each must reproduce
//! the HF run and the torch reference.

use rlx_gguf::{GgmlType, GgufWriter, MetaValue};
use rlx_inkling::inkling2::{
    GgufDialect, Inkling2Config, Inkling2Model, Inkling2Options, Inkling2Source, Mxfp8Banks,
};
use std::path::{Path, PathBuf};

/// `RLX_TEST_DEVICE` (default CPU).
fn dev() -> rlx_runtime::Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(rlx_runtime::Device::Cpu)
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn write_gguf(src: &Inkling2Source, dialect: GgufDialect, path: &Path) {
    write_gguf_with(src, dialect, path, &[]);
}

/// [`write_gguf`] with the canonical keys in `q8` stored as Q8_0 (banks from
/// their NVFP4 values, per-expert scale kept).
fn write_gguf_with(src: &Inkling2Source, dialect: GgufDialect, path: &Path, q8: &[String]) {
    let cfg: &Inkling2Config = src.config();
    let lp = cfg.looped.unwrap();
    let arch = match dialect {
        GgufDialect::Loop => "inkling2_loop",
        GgufDialect::Unrolled => "inkling2",
    };
    let mut w = GgufWriter::new();
    w.set_arch(arch);
    let k = |s: &str| format!("{arch}.{s}");
    let u = |v: usize| MetaValue::U32(v as u32);
    let f = MetaValue::F32;
    // The unrolled dialect describes every application, as PR #32695 does.
    let apps = cfg.applications();
    let per_app = dialect == GgufDialect::Unrolled;
    let per = |v: &[usize]| -> MetaValue {
        if per_app {
            MetaValue::Array(apps.iter().map(|a| u(v[a.layer])).collect())
        } else {
            MetaValue::Array(v.iter().map(|&x| u(x)).collect())
        }
    };
    let swa = if per_app {
        apps.iter()
            .map(|a| MetaValue::Bool(cfg.swa[a.layer]))
            .collect()
    } else {
        cfg.swa.iter().map(|&b| MetaValue::Bool(b)).collect()
    };
    let blocks = if per_app { apps.len() } else { cfg.layers };
    for (key, v) in [
        ("block_count", u(blocks)),
        ("embedding_length", u(cfg.hidden)),
        ("vocab_size", u(cfg.vocab)),
        ("vocab_size_unpadded", u(cfg.unpadded_vocab)),
        ("attention.head_count", per(&cfg.heads)),
        ("attention.head_count_kv", per(&cfg.kv_heads)),
        (
            "attention.key_length",
            u(cfg.head_dim[cfg.swa.iter().position(|s| !s).unwrap()]),
        ),
        ("attention.key_length_swa", u(cfg.head_dim[0])),
        ("attention.sliding_window", u(cfg.window)),
        ("attention.sliding_window_pattern", MetaValue::Array(swa)),
        ("attention.relative_length", u(cfg.d_rel)),
        ("attention.relative_extent", u(cfg.rel_extent)),
        ("attention.qk_clip", f(cfg.qk_clip)),
        ("attention.relative_clip", f(cfg.rel_clip)),
        ("attention.layer_norm_rms_epsilon", f(cfg.eps)),
        ("attention.log_scale_floor", u(cfg.log_floor)),
        ("attention.log_scale_alpha", f(cfg.log_alpha)),
        ("shortconv.l_cache", u(cfg.conv_k)),
        ("attn_res.block_size", u(cfg.block)),
        ("expert_count", u(cfg.experts)),
        ("expert_used_count", u(cfg.top_k)),
        ("expert_feed_forward_length", u(cfg.moe_inter)),
        ("expert_weights_scale", f(cfg.route_scale)),
        ("activation.situ_beta", f(cfg.gate_softcap)),
        ("activation.situ_linear_beta", f(cfg.up_softcap)),
        ("final_logit_softcapping", f(cfg.logit_softcap)),
    ] {
        w.set_meta(k(key), v);
    }
    if let Some(eos) = cfg.eos {
        w.set_meta("tokenizer.ggml.eos_token_id", MetaValue::U32(eos));
    }
    match dialect {
        GgufDialect::Loop => {
            for (key, v) in [
                ("loop.start", lp.start),
                ("loop.end", lp.end),
                ("loop.count", lp.passes),
                ("loop.gate_rank", lp.gate_rank),
            ] {
                w.set_meta(k(key), u(v));
            }
            w.set_meta(k("loop.varying"), MetaValue::Bool(lp.varying));
        }
        GgufDialect::Unrolled => {
            for (key, v) in [
                ("num_loops", lp.passes),
                ("loop.core_start", lp.start),
                ("loop.core_end", lp.end),
                ("loop.gate_rank", lp.gate_rank),
            ] {
                w.set_meta(k(key), u(v));
            }
        }
    }

    let put = |w: &mut GgufWriter, name: String, data: &[f32], shape: &[usize]| {
        let ggml: Vec<usize> = shape.iter().rev().copied().collect();
        if q8.contains(&name) {
            let b = rlx_gguf::quantize(data, GgmlType::Q8_0).unwrap();
            w.add_tensor_bytes(name, ggml, GgmlType::Q8_0, b).unwrap();
            return;
        }
        w.add_tensor_bytes(name, ggml, GgmlType::F32, f32_bytes(data))
            .unwrap();
    };
    let mut q_rows = vec![Vec::new(); 2 * lp.core()];
    let mut kv_rows = vec![Vec::new(); 2 * lp.core()];
    for key in Inkling2Source::canonical_keys(cfg) {
        if key == "token_embd.weight" {
            let ids: Vec<u32> = (0..cfg.vocab as u32).collect();
            let rows = src.embed_rows(&ids).unwrap();
            put(&mut w, key, &rows, &[cfg.vocab, cfg.hidden]);
            continue;
        }
        if key.ends_with("_exps.weight")
            && let Some(p) = src.packed_bank(&key).unwrap()
        {
            let b = p.bank;
            let ggml = vec![b.in_dim, b.out_dim, b.num_experts];
            // The packed bytes already are ggml `block_nvfp4`s.
            if q8.contains(&key) {
                let v =
                    rlx_gguf::dequant_typed(GgmlType::NVFP4, &b.w_q, ggml.iter().product(), &key)
                        .unwrap();
                let q = rlx_gguf::quantize(&v, GgmlType::Q8_0).unwrap();
                w.add_tensor_bytes(key.clone(), ggml, GgmlType::Q8_0, q)
                    .unwrap();
            } else {
                w.add_tensor_bytes(key.clone(), ggml, GgmlType::NVFP4, b.w_q)
                    .unwrap();
            }
            let s = p.scale.unwrap();
            put(&mut w, key.replace(".weight", ".scale"), &s, &[s.len()]);
            continue;
        }
        let (data, shape) = src.tensor(&key).unwrap();
        if dialect == GgufDialect::Unrolled {
            if let Some(l) = key
                .strip_prefix("blk.")
                .and_then(|r| r.strip_suffix(".loop_msg_query.weight"))
            {
                // Rows Q, K, V, FFN back into the two global tables.
                let i = l.parse::<usize>().unwrap() - lp.start;
                let row = |r: usize| data[r * cfg.hidden..(r + 1) * cfg.hidden].to_vec();
                q_rows[2 * i] = row(0);
                kv_rows[2 * i] = row(1);
                kv_rows[2 * i + 1] = row(2);
                q_rows[2 * i + 1] = row(3);
                continue;
            }
            let name = key
                .replace("loop_q_ctrl_", "loop_attn_")
                .replace("loop_k_ctrl_", "loop_k_")
                .replace("loop_v_ctrl_", "loop_v_")
                .replace("loop_ffn_ctrl_", "loop_mlp_");
            put(&mut w, name, &data, &shape);
            continue;
        }
        put(&mut w, key, &data, &shape);
    }
    if dialect == GgufDialect::Unrolled {
        let n = 2 * lp.core();
        put(
            &mut w,
            "loop_res_query.weight".into(),
            &q_rows.concat(),
            &[n, cfg.hidden],
        );
        put(
            &mut w,
            "loop_kv_res_query.weight".into(),
            &kv_rows.concat(),
            &[n, cfg.hidden],
        );
    }
    w.write_to_path(path).unwrap();
}

fn reference_ids_and_logits(dir: &Path) -> (Vec<u32>, Vec<Vec<f32>>) {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let ids = v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let logits = v["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    (ids, logits)
}

/// f32 reduction order alone moves logits by ~2e-5 relative (t = 14 vs t = 1
/// with nothing cached); the smallest defect measured — τ left off the
/// relative states — is 0.55.
const TOL: f32 = 1e-4;

fn rel_err(got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
    let (mut d, mut m) = (0f32, 0f32);
    for (g, w) in got.iter().zip(want) {
        for (a, b) in g.iter().zip(w) {
            d = d.max((a - b).abs());
            m = m.max(b.abs());
        }
    }
    d / m
}

fn opts() -> Inkling2Options {
    Inkling2Options {
        context: 32,
        prefill_chunk: 4,
        device: dev(),
        ..Default::default()
    }
}

#[test]
fn both_gguf_dialects_match_the_hf_checkpoint() {
    let dir = fixture("inkling2_tiny_quant");
    let (ids, want) = reference_ids_and_logits(&dir);
    let hf = Inkling2Source::open(&dir)
        .unwrap()
        .with_mxfp8(Mxfp8Banks::Dense);
    let tmp = std::env::temp_dir().join(format!("inkling2-gguf-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    for dialect in [GgufDialect::Loop, GgufDialect::Unrolled] {
        let path = tmp.join(format!("{dialect:?}.gguf"));
        write_gguf(&hf, dialect, &path);
        let src = Inkling2Source::open(&path).unwrap();
        assert_eq!(src.dialect(), Some(dialect));
        // GGUF text files carry no image-token key (the released id is the
        // default); the tiny vocabulary cannot hold it, so the fixture uses 88.
        let mut cfg = src.config().clone();
        cfg.image_token = hf.config().image_token;
        assert_eq!(&cfg, hf.config(), "{dialect:?} config");
        let got = Inkling2Model::from_source(src, opts())
            .unwrap()
            .forward_all(&ids)
            .unwrap();
        let e = rel_err(&got, &want);
        assert!(e < TOL, "{dialect:?}: relative error {e}");
    }
    std::fs::remove_dir_all(&tmp).ok();
}

/// The generic LM path reaches Inkling 2 from both an Unsloth-layout GGUF and
/// the HF directory: the sniff resolves the runner, the registry builds it,
/// and its logits and greedy continuation match the model stepped by hand.
#[test]
fn generic_runner_from_gguf_and_hf_dir() {
    use rlx_core::lm_registry::{LmBuildOptions, build_lm_runner};
    let dir = fixture("inkling2_tiny_quant");
    let (ids, want) = reference_ids_and_logits(&dir);
    let tmp = std::env::temp_dir().join(format!("inkling2-runner-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let gguf = tmp.join("unrolled.gguf");
    let hf = Inkling2Source::open(&dir)
        .unwrap()
        .with_mxfp8(Mxfp8Banks::Dense);
    write_gguf(&hf, GgufDialect::Unrolled, &gguf);
    rlx_inkling::inkling2::register();
    let opts = LmBuildOptions {
        max_seq: Some(32),
        device: Some(dev()),
        ..Default::default()
    };
    // The GGUF only: the HF dir's MXFP8 banks re-quantize to Q8_0 by default.
    let path = gguf.as_path();
    let sniff = rlx_cli::auto_dispatch::auto_sniff(path).unwrap();
    assert_eq!(sniff.runner_name, rlx_inkling::inkling2::RUNNER, "{path:?}");
    let mut r = build_lm_runner(sniff.runner_name, path, &opts).unwrap();
    assert_eq!(r.vocab_size(), 90);
    let got = r.predict_logits(&ids).unwrap();
    let e = rel_err(&[got], &want[want.len() - 1..]);
    assert!(e < TOL, "{path:?}: relative error {e}");

    let mut m = Inkling2Model::open(path, opts_ctx(32)).unwrap();
    let mut logits = m.feed(&ids[..3]).unwrap();
    let mut greedy = Vec::new();
    for _ in 0..5 {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        greedy.push(next);
        logits = m.feed(&[next]).unwrap();
    }
    let out = r.generate(&ids[..3], 5, &mut |_| true).unwrap();
    assert_eq!(out, greedy, "{path:?}");
    let sniff = rlx_cli::auto_dispatch::auto_sniff(&dir).unwrap();
    assert_eq!(sniff.runner_name, rlx_inkling::inkling2::RUNNER, "HF dir");
    std::fs::remove_dir_all(&tmp).ok();
}

fn opts_ctx(context: usize) -> Inkling2Options {
    Inkling2Options {
        context,
        device: dev(),
        ..Default::default()
    }
}

/// A variable-pass loop survives the `inkling2_loop` GGUF (`loop.varying`)
/// and runs there at another pass count.
#[test]
fn variable_loop_gguf_runs_one_pass() {
    let dir = fixture("inkling2_tiny");
    let hf = Inkling2Source::open(&dir).unwrap();
    assert!(hf.config().looped.unwrap().varying);
    let tmp = std::env::temp_dir().join(format!("inkling2-varloop-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("loop.gguf");
    write_gguf(&hf, GgufDialect::Loop, &path);
    let src = Inkling2Source::open(&path).unwrap();
    assert!(src.config().looped.unwrap().varying);
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference_passes1.json")).unwrap())
            .unwrap();
    let ids: Vec<u32> = v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let want: Vec<Vec<f32>> = v["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    let got = Inkling2Model::from_source(
        src,
        Inkling2Options {
            passes: Some(1),
            ..opts()
        },
    )
    .unwrap()
    .forward_all(&ids)
    .unwrap();
    let e = rel_err(&got, &want);
    assert!(e < TOL, "varloop GGUF at 1 pass: relative error {e}");
    std::fs::remove_dir_all(&tmp).ok();
}

/// A Q8_0 carrier serves every linear and bank as one swappable blob: the
/// logits equal those of a GGUF storing the same tensors as Q8_0 (bit for bit),
/// a swapped blob changes them, and writing the carrier's own bytes back
/// restores them exactly.
#[test]
fn carrier_blobs_swap_and_restore() {
    let dir = fixture("inkling2_tiny_quant");
    let (ids, _) = reference_ids_and_logits(&dir);
    let hf = Inkling2Source::open(&dir)
        .unwrap()
        .with_mxfp8(Mxfp8Banks::Dense);
    let tmp = std::env::temp_dir().join(format!("inkling2-carrier-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("loop.gguf");
    write_gguf(&hf, GgufDialect::Loop, &path);
    let src = Inkling2Source::open(&path)
        .unwrap()
        .with_carrier(Some(GgmlType::Q8_0));
    let mut m = Inkling2Model::from_source(src, opts()).unwrap();
    let base = m.forward_all(&ids).unwrap();

    let keys = m.packed_weights();
    assert!(keys.iter().any(|k| k.ends_with("_exps.weight")), "{keys:?}");
    assert!(
        keys.iter().any(|k| k.ends_with("attn_v.weight")),
        "{keys:?}"
    );
    // Projections that read one input are separate carried blobs, not a
    // host-concatenated f32 weight.
    assert!(
        keys.iter().any(|k| k.ends_with("attn_q.weight")),
        "{keys:?}"
    );
    assert!(keys.iter().all(|k| m.source().carried(k)));

    // The same weights stored as Q8_0, no carrier.
    let q8 = tmp.join("q8.gguf");
    write_gguf_with(&hf, GgufDialect::Loop, &q8, &keys);
    let stored = Inkling2Model::from_source(Inkling2Source::open(&q8).unwrap(), opts())
        .unwrap()
        .forward_all(&ids)
        .unwrap();
    assert_eq!(base, stored, "carrier vs stored Q8_0");

    for key in [
        &keys[0],
        keys.iter().find(|k| k.ends_with("_exps.weight")).unwrap(),
    ] {
        let (v, _, _) = m.source().stored_values(key).unwrap();
        let zeros = rlx_gguf::quantize(&vec![0.0; v.len()], GgmlType::Q8_0).unwrap();
        assert_eq!(m.set_packed_weight(key, &zeros).unwrap(), 1);
        let swapped = m.forward_all(&ids).unwrap();
        assert!(rel_err(&swapped, &base) > 1e-3, "{key}: swap had no effect");
        let orig = rlx_gguf::quantize(&v, GgmlType::Q8_0).unwrap();
        m.set_packed_weight(key, &orig).unwrap();
        assert_eq!(m.forward_all(&ids).unwrap(), base, "{key}: restore");
    }
    assert!(m.set_packed_weight(&keys[0], &[0u8; 3]).is_err());

    // Carrying one bank: the others stay NVFP4 blobs, the linears carried.
    let bank = keys
        .iter()
        .find(|k| k.ends_with("_exps.weight"))
        .unwrap()
        .clone();
    let src = Inkling2Source::open(&path)
        .unwrap()
        .with_carrier(Some(GgmlType::Q8_0))
        .with_carried_banks(Some([bank.clone()].into()));
    let mut one = Inkling2Model::from_source(src, opts()).unwrap();
    one.forward_all(&ids).unwrap();
    let carried: Vec<String> = one
        .packed_weights()
        .into_iter()
        .filter(|k| k.ends_with("_exps.weight") && one.source().carried(k))
        .collect();
    assert_eq!(carried, [bank]);
    assert!(one.source().carried("blk.0.attn_output.weight"));
    std::fs::remove_dir_all(&tmp).ok();
}
