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

//! A published HF LFM3 text checkpoint against [`HfLfm3Config`] and the
//! llama.cpp → HF name map, no weights: `Akahsizrr/voltron-1.2-mini`'s
//! backbone (a fine-tune of `LiquidAI/LFM3-1.7B`). The fixtures are its
//! `config.json` and its tensor list, read from the safetensors header by
//! HTTP range. Every tensor the trunk reads exists with the expected shape,
//! and every tensor in the file is read.

use rlx_lfm3_audio::HfLfm3Config;
use rlx_lfm3_audio::hf::hf_name;
use rlx_lfm3_audio::trunk::Mixer;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn fixture(name: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/voltron_1_2_mini")
            .join(name),
    )
    .unwrap()
}

#[test]
fn the_config_describes_the_lfm3_1_7b_trunk() {
    let c = HfLfm3Config::from_json(&fixture("config.json")).unwrap();
    let s = &c.spec;
    assert_eq!(
        (s.hidden, s.heads, s.kv_heads, s.head_dim),
        (2048, 16, 4, 128)
    );
    assert_eq!(
        (s.layers.len(), s.conv_kernel, c.vocab_size),
        (24, 7, 128_000)
    );
    assert!(s.sandwich && s.gate && !c.tied);
    // conv / full / conv / sliding repeating after two convs.
    let attn: Vec<usize> = (0..24)
        .filter(|&i| !matches!(s.layers[i], Mixer::Conv))
        .collect();
    assert_eq!(attn, vec![2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]);
    assert!(matches!(
        s.layers[4],
        Mixer::Attn {
            rope: 1,
            window: Some(256)
        }
    ));
    assert!(matches!(
        s.layers[2],
        Mixer::Attn {
            rope: 0,
            window: None
        }
    ));
    assert_eq!((s.ropes[0].theta, s.ropes[0].partial), (1e6, 0.5));
    assert_eq!((s.ropes[1].theta, s.ropes[1].partial), (1e4, 1.0));
    assert_eq!(c.eos, vec![124_900]);
}

#[test]
fn every_tensor_is_read_both_ways() {
    let c = HfLfm3Config::from_json(&fixture("config.json")).unwrap();
    let file: BTreeMap<String, Vec<usize>> = fixture("tensors.tsv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split('\t');
            let n = f.next().unwrap().to_string();
            (
                n,
                f.next()
                    .unwrap()
                    .split('x')
                    .map(|d| d.parse().unwrap())
                    .collect(),
            )
        })
        .collect();
    let s = &c.spec;
    let (h, kv) = (s.hidden, s.kv_heads * s.head_dim);
    let mut want: Vec<(String, Vec<usize>)> = vec![
        ("token_embd.weight".into(), vec![c.vocab_size, h]),
        ("output.weight".into(), vec![c.vocab_size, h]),
        ("output_norm.weight".into(), vec![h]),
    ];
    for (i, m) in s.layers.iter().enumerate() {
        let b = |t: &str| format!("blk.{i}.{t}.weight");
        for n in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ] {
            want.push((b(n), vec![h]));
        }
        want.push((b("ffn_gate"), vec![7680, h]));
        want.push((b("ffn_up"), vec![7680, h]));
        want.push((b("ffn_down"), vec![h, 7680]));
        match m {
            Mixer::Conv => {
                want.push((b("shortconv.conv"), vec![h, 1, s.conv_kernel]));
                want.push((b("shortconv.in_proj"), vec![3 * h, h]));
                want.push((b("shortconv.out_proj"), vec![h, h]));
            }
            Mixer::Attn { .. } => {
                want.push((b("attn_q"), vec![s.heads * s.head_dim, h]));
                want.push((b("attn_k"), vec![kv, h]));
                want.push((b("attn_v"), vec![kv, h]));
                want.push((b("attn_output"), vec![h, s.heads * s.head_dim]));
                want.push((b("attn_q_norm"), vec![s.head_dim]));
                want.push((b("attn_k_norm"), vec![s.head_dim]));
                want.push((b("attn_gate"), vec![s.heads, h]));
            }
        }
    }
    let mut read = BTreeSet::new();
    for (key, shape) in want {
        let (hf, _) = hf_name(&key).unwrap_or_else(|| panic!("no HF name for {key}"));
        assert_eq!(file.get(&hf), Some(&shape), "{key} → {hf}");
        read.insert(hf);
    }
    let unread: Vec<&String> = file.keys().filter(|n| !read.contains(*n)).collect();
    assert!(unread.is_empty(), "never read: {unread:?}");
}
