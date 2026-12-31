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

//! Drafting returns plain greedy decoding's tokens. Needs `RLX_MUSE_REF_DIR`
//! (see `reference.rs`); the drafter is a random one written here.

use rlx_dflash::DflashTarget;
use rlx_gguf::{GgmlType, GgufWriter, MetaValue};
use rlx_muse::draft::{self, MuseTarget};
use rlx_muse::{MuseModel, MuseOptions, Prompt};
use rlx_runtime::{Device, samplers::argmax_logits};
use std::path::PathBuf;

fn setup() -> Option<(PathBuf, MuseOptions)> {
    let Some(root) = rlx_ir::env::var("RLX_MUSE_REF_DIR") else {
        eprintln!("skip: set RLX_MUSE_REF_DIR (scripts/muse_reference.py)");
        return None;
    };
    // As in `reference.rs`: TF32 rounds more than these checks allow.
    rlx_ir::env::set("RLX_CUDA_NO_TF32", "1");
    let d = rlx_ir::env::var("RLX_MUSE_DEVICE");
    let mut o = MuseOptions::new(d.map_or(Device::Cpu, |d| rlx_cli::parse_device(&d).unwrap()));
    o.context = 96;
    o.prefill_chunk = Some(7);
    Some((PathBuf::from(root).join("glimmer"), o))
}

const PROMPT: [u32; 11] = [2, 5, 9, 33, 21, 7, 7, 14, 30, 11, 6];

/// Tokens of plain greedy decoding, and its outputs of layers 1 and 3.
fn plain(dir: &PathBuf, mut o: MuseOptions, n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    o.taps = vec![1, 3];
    let mut m = MuseModel::open(dir, o).unwrap();
    let mut s = m.step(&Prompt::from(&PROMPT[..]), false).unwrap();
    let (mut ids, mut taps) = (Vec::new(), s.taps);
    for _ in 0..n {
        ids.push(argmax_logits(&s.logits));
        s = m.verify(&ids[ids.len() - 1..], 1).unwrap();
        for (a, b) in taps.iter_mut().zip(&s.taps) {
            a.extend(b);
        }
    }
    (ids, taps)
}

/// Fully, partly and not accepted blocks, driven through the trait.
#[test]
fn target_verifies_and_rolls_back() {
    let Some((dir, mut o)) = setup() else { return };
    let (want, taps) = plain(&dir, o.clone(), 24);
    o.taps = vec![1, 3];
    o.rollback = 4;
    let d = 64;
    let mut t = MuseTarget::new(MuseModel::open(&dir, o).unwrap(), 4);
    let row = |i: usize| [&taps[0][i * d..][..d], &taps[1][i * d..][..d]].concat();
    let same = |got: &[f32], first: usize| {
        for (i, g) in got.chunks(2 * d).enumerate() {
            let e = g
                .iter()
                .zip(row(first + i))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(e < 1e-3, "taps of token {}: {e}", first + i);
        }
    };
    let s = t.prefill(&PROMPT).unwrap();
    assert_eq!(s.dists[0].ids, [want[0]]);
    same(&s.taps, 0);
    let mut at = 0;
    for good in [3, 0, 1, 2, 3, 0, 2] {
        let draft: Vec<u32> = (0..3)
            .map(|i| {
                if i < good {
                    want[at + 1 + i]
                } else {
                    (want[at + 1 + i] + 1) % 30
                }
            })
            .collect();
        let s = t.step(want[at], &draft).unwrap();
        assert_eq!((s.dists.len(), s.taps.len()), (4, 4 * 2 * d));
        for i in 0..=good {
            assert_eq!(s.dists[i].ids, [want[at + 1 + i]], "token {}", at + 1 + i);
        }
        same(&s.taps[..(good + 1) * 2 * d], PROMPT.len() + at);
        t.rollback(good).unwrap();
        at += good + 1;
    }
}

fn drafter(path: &PathBuf) {
    let mut g = GgufWriter::new();
    g.set_arch("dflash");
    for (k, v) in [
        ("block_count", 2),
        ("context_length", 512),
        ("embedding_length", 64),
        ("feed_forward_length", 96),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 16),
        ("attention.sliding_window", 80),
        ("vocab_size", 128),
        ("block_size", 4),
    ] {
        g.set_meta(format!("dflash.{k}"), MetaValue::U32(v));
    }
    g.set_meta("tokenizer.ggml.mask_token_id", MetaValue::U32(120));
    let taps = [2, 4].map(MetaValue::U32).to_vec();
    g.set_meta("dflash.target_layers", MetaValue::Array(taps));
    let mut seed = 9u64;
    let mut put = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let one = shape.len() == 1;
        let bytes = (0..n)
            .flat_map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(12_345);
                let x = (seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5;
                (if one { 1.0 + x * 0.2 } else { x * 0.3 }).to_le_bytes()
            })
            .collect();
        // The writer takes ggml order, innermost axis first.
        g.add_tensor_bytes(
            name,
            shape.iter().rev().copied().collect(),
            GgmlType::F32,
            bytes,
        )
        .unwrap();
    };
    put("fc.weight".into(), &[64, 128]);
    put("enc.output_norm.weight".into(), &[64]);
    put("output_norm.weight".into(), &[64]);
    for l in 0..2 {
        for (n, sh) in [
            ("attn_norm", &[64][..]),
            ("ffn_norm", &[64]),
            ("attn_q_norm", &[16]),
            ("attn_k_norm", &[16]),
            ("attn_q", &[64, 64]),
            ("attn_k", &[32, 64]),
            ("attn_v", &[32, 64]),
            ("attn_output", &[64, 64]),
            ("ffn_gate", &[96, 64]),
            ("ffn_up", &[96, 64]),
            ("ffn_down", &[64, 96]),
        ] {
            put(format!("blk.{l}.{n}.weight"), sh);
        }
    }
    g.write_to_path(path).unwrap();
}

#[test]
fn drafted_tokens_equal_greedy() {
    let Some((dir, o)) = setup() else { return };
    let (want, _) = plain(&dir, o.clone(), 24);
    let path = std::env::temp_dir().join(format!("muse-draft-{}.gguf", std::process::id()));
    drafter(&path);
    let device = o.device;
    let mut spec = draft::open(&dir, &path, o, device).unwrap();
    let got = spec.generate(&PROMPT, 24, |_| false).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(got, want);
    eprintln!(
        "{:.2} tokens per target run",
        spec.stats.tokens_per_target_forward()
    );
}
