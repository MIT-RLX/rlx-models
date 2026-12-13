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

//! HF safetensors Qwen4 checkpoints, read as their GGUF conversion.
//!
//! Two checks, neither needing the real weights:
//!
//! * **Values.** A synthetic GGUF-layout model is turned into an HF checkpoint
//!   by the converter's *inverse* — written out here from
//!   `scripts/qwen4exp_reference.py`, independently of `hf.rs` — and saved as
//!   safetensors. [`HfQwen4Loader`] must give back every tensor. A wrong
//!   transform on either side (head order, the `+1`, `A_log`, a split) fails.
//! * **Names.** `Cloudflare/clef-2` (a `qwen4_moe` fine-tune; the fixtures are
//!   its `config.json` and text-model tensor list, read from the safetensors
//!   headers by HTTP range): every GGUF key the emitters read maps to a tensor
//!   in the file, with the shape the transform expects, and every tensor in the
//!   file is read.

use rlx_core::weight_loader::WeightLoader;
use rlx_qwen4exp::config::{LayerKind, Qwen4ExpConfig};
use rlx_qwen4exp::hf::{HF_TEXT_PREFIX, HfPleRows, HfQwen4Loader, hf_name};
use rlx_qwen4exp::ple::{PLE_TABLE_TENSOR, PleRowSource};
use rlx_qwen4exp::synth::{synth_tensors, tiny_config};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

/// Tiled value-head order back to grouped (the reference's `tiled_to_grouped`):
/// tiled head `j` is grouped head `(j % nk) · (nv / nk) + j / nk`.
fn grouped(
    d: &[f32],
    v_from: usize,
    per_head: usize,
    cols: usize,
    nk: usize,
    nv: usize,
) -> Vec<f32> {
    let head = per_head * cols;
    let start = v_from * cols;
    let mut out = d.to_vec();
    for j in 0..nv {
        let g = (j % nk) * (nv / nk) + j / nk;
        out[start + g * head..start + (g + 1) * head]
            .copy_from_slice(&d[start + j * head..start + (j + 1) * head]);
    }
    out
}

fn transpose(d: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; d.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = d[r * cols + c];
        }
    }
    t
}

/// The HF state dict of a GGUF-layout model.
fn to_hf(cfg: &Qwen4ExpConfig, g: &Tensors) -> Tensors {
    let (nk, nv, dv, kd) = (
        cfg.n_k_heads(),
        cfg.n_v_heads(),
        cfg.ssm_state_size,
        cfg.gdn_key_dim(),
    );
    let get = |k: &str| {
        g.get(k)
            .unwrap_or_else(|| panic!("synth lacks {k}"))
            .clone()
    };
    let gain = |k: &str| {
        let (d, s) = get(k);
        (d.iter().map(|v| v - 1.0).collect::<Vec<f32>>(), s)
    };
    let p = HF_TEXT_PREFIX;
    let mut hf: Tensors = HashMap::new();
    hf.insert(format!("{p}embed_tokens.weight"), get("token_embd.weight"));
    hf.insert("lm_head.weight".into(), get("output.weight"));
    let mix = format!("{p}hyper_connection_mixer.");
    hf.insert(
        format!("{mix}hc_norm.weight"),
        gain("output_hc_norm.weight"),
    );
    hf.insert(
        format!("{mix}input_mix_weight_down.weight"),
        get("output_hc_down.weight"),
    );
    hf.insert(
        format!("{mix}input_mix_weight_up.weight"),
        get("output_hc_up.weight"),
    );

    for i in 0..cfg.num_hidden_layers {
        let b = |t: &str| format!("blk.{i}.{t}");
        let l = format!("{p}layers.{i}.");
        for (site, gg) in [("attn", "hc_attn"), ("mlp", "hc_ffn")] {
            let hc = format!("{l}{site}_hyper_connection.");
            hf.insert(
                format!("{hc}hc_norm.weight"),
                gain(&b(&format!("{gg}_norm.weight"))),
            );
            hf.insert(
                format!("{hc}input_mix_weight_down.weight"),
                get(&b(&format!("{gg}_down.weight"))),
            );
            hf.insert(
                format!("{hc}input_mix_weight_up.weight"),
                get(&b(&format!("{gg}_up.weight"))),
            );
            hf.insert(
                format!("{hc}block_inject_weight.weight"),
                get(&b(&format!("{gg}_inject.weight"))),
            );
        }
        if cfg.layer_kind(i) == LayerKind::Linear {
            let la = format!("{l}linear_attn.");
            let (qkv, s) = get(&b("attn_qkv.weight"));
            hf.insert(
                format!("{la}in_proj_qkv.weight"),
                (grouped(&qkv, 2 * kd, dv, s[1], nk, nv), s),
            );
            let (z, s) = get(&b("attn_gate.weight"));
            hf.insert(
                format!("{la}in_proj_z.weight"),
                (grouped(&z, 0, dv, s[1], nk, nv), s),
            );
            for (gk, hk) in [
                ("ssm_beta.weight", "in_proj_b.weight"),
                ("ssm_alpha.weight", "in_proj_a.weight"),
            ] {
                let (d, s) = get(&b(gk));
                hf.insert(format!("{la}{hk}"), (grouped(&d, 0, 1, s[1], nk, nv), s));
            }
            let (conv, s) = get(&b("ssm_conv1d.weight"));
            hf.insert(
                format!("{la}conv1d.weight"),
                (
                    grouped(&conv, 2 * kd, dv, s[1], nk, nv),
                    vec![s[0], 1, s[1]],
                ),
            );
            let (dt, s) = get(&b("ssm_dt.bias"));
            hf.insert(format!("{la}dt_bias"), (grouped(&dt, 0, 1, 1, nk, nv), s));
            let (a, s) = get(&b("ssm_a"));
            let a_log: Vec<f32> = a.iter().map(|x| (-x).ln()).collect();
            hf.insert(format!("{la}A_log"), (grouped(&a_log, 0, 1, 1, nk, nv), s));
            hf.insert(format!("{la}norm.weight"), get(&b("ssm_norm.weight")));
            let (out, s) = get(&b("ssm_out.weight"));
            let t = grouped(&transpose(&out, s[0], s[1]), 0, dv, s[0], nk, nv);
            hf.insert(
                format!("{la}out_proj.weight"),
                (transpose(&t, s[1], s[0]), s),
            );
        } else {
            let sa = format!("{l}self_attn.");
            for (gk, hk) in [
                ("attn_q.weight", "q_proj.weight"),
                ("attn_k.weight", "k_proj.weight"),
                ("attn_v.weight", "v_proj.weight"),
                ("attn_output.weight", "o_proj.weight"),
            ] {
                hf.insert(format!("{sa}{hk}"), get(&b(gk)));
            }
            hf.insert(format!("{sa}q_norm.weight"), gain(&b("attn_q_norm.weight")));
            hf.insert(format!("{sa}k_norm.weight"), gain(&b("attn_k_norm.weight")));
            let (q, qs) = get(&b("indexer.q_proj.weight"));
            let (k, ks) = get(&b("indexer.k_proj.weight"));
            hf.insert(
                format!("{sa}indexer.index_qk_proj.weight"),
                ([q, k].concat(), vec![qs[0] + ks[0], qs[1]]),
            );
            hf.insert(
                format!("{sa}indexer.q_layernorm.weight"),
                gain(&b("indexer.q_norm.weight")),
            );
            hf.insert(
                format!("{sa}indexer.k_layernorm.weight"),
                gain(&b("indexer.k_norm.weight")),
            );
        }
        if cfg.ple_layers.contains(&i) {
            let pl = format!("{l}ple.");
            hf.insert(format!("{pl}key_proj.weight"), get(&b("ple_key.weight")));
            hf.insert(
                format!("{pl}value_proj.weight"),
                get(&b("ple_value.weight")),
            );
            for n in ["norm_key", "norm_query", "norm_conv"] {
                hf.insert(
                    format!("{pl}{n}.weight"),
                    gain(&b(&format!("ple_{n}.weight"))),
                );
            }
            let (c, s) = get(&b("ple_conv1d.weight"));
            hf.insert(format!("{pl}conv1d.weight"), (c, vec![s[0], 1, s[1]]));
        }
        let m = format!("{l}mlp.");
        hf.insert(format!("{m}gate.weight"), get(&b("ffn_gate_inp.weight")));
        let (gate, s) = get(&b("ffn_gate_exps.weight"));
        let (up, _) = get(&b("ffn_up_exps.weight"));
        let slab = s[1] * s[2];
        let fused: Vec<f32> = gate
            .chunks_exact(slab)
            .zip(up.chunks_exact(slab))
            .flat_map(|(g, u)| g.iter().chain(u).copied())
            .collect();
        hf.insert(
            format!("{m}experts.gate_up_proj"),
            (fused, vec![s[0], 2 * s[1], s[2]]),
        );
        hf.insert(
            format!("{m}experts.down_proj"),
            get(&b("ffn_down_exps.weight")),
        );
        let (sg, s) = get(&b("ffn_gate_inp_shexp.weight"));
        hf.insert(format!("{m}shared_expert_gate.weight"), (sg, vec![1, s[0]]));
        for (gk, hk) in [
            ("ffn_gate_shexp.weight", "shared_expert.gate_proj.weight"),
            ("ffn_up_shexp.weight", "shared_expert.up_proj.weight"),
            ("ffn_down_shexp.weight", "shared_expert.down_proj.weight"),
        ] {
            hf.insert(format!("{m}{hk}"), get(&b(gk)));
        }
    }

    // The n-gram table, in three uneven shards.
    let (table, s) = get(PLE_TABLE_TENSOR);
    let hd = s[1];
    let cuts = [0, s[0] / 3, s[0] / 3 + 7, s[0]];
    let layer = cfg.ple_layers[0];
    for (i, w) in cuts.windows(2).enumerate() {
        hf.insert(
            format!("{p}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{i}.weight"),
            (table[w[0] * hd..w[1] * hd].to_vec(), vec![w[1] - w[0], hd]),
        );
    }
    hf
}

fn write_safetensors(dir: &Path, t: &Tensors) {
    let bytes: Vec<(String, Vec<u8>, Vec<usize>)> = t
        .iter()
        .map(|(k, (d, s))| {
            (
                k.clone(),
                d.iter().flat_map(|v| v.to_le_bytes()).collect(),
                s.clone(),
            )
        })
        .collect();
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = bytes
        .iter()
        .map(|(k, b, s)| {
            (
                k.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}

fn scratch_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rlx-qwen4exp-hf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn an_hf_checkpoint_reads_back_as_its_gguf_conversion() {
    let cfg = tiny_config(64);
    let gguf = synth_tensors(&cfg, 7);
    let dir = scratch_dir("values");
    write_safetensors(&dir, &to_hf(&cfg, &gguf));

    let mut loader = HfQwen4Loader::open(&dir, &cfg).unwrap();
    let keys = HfQwen4Loader::trunk_keys(&cfg);
    assert!(
        keys.len() > 40,
        "the tiny model has {} trunk tensors",
        keys.len()
    );
    for key in &keys {
        let (got, gs) = loader.take(key).unwrap_or_else(|e| panic!("{key}: {e:#}"));
        let (want, ws) = &gguf[key];
        assert_eq!(&gs, ws, "{key}: shape");
        // Gains (`(w − 1) + 1`) and `ssm_a` (`−exp(log(−a))`) round-trip to an
        // ulp or two; a misplaced head or a wrong split is off by O(1).
        for (n, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                "{key}[{n}]: {g} vs {w}"
            );
        }
    }
    assert!(loader.remaining_keys().is_empty());

    let (table, ts) = &gguf[PLE_TABLE_TENSOR];
    let mut rows = HfPleRows::open(&dir, cfg.ple_layers[0], cfg.ple_head_dim).unwrap();
    assert_eq!(rows.rows(), ts[0] as u64);
    for r in 0..ts[0] {
        let want = &table[r * ts[1]..(r + 1) * ts[1]];
        assert_eq!(rows.row(r as u32).unwrap(), want, "table row {r}");
    }
    assert!(
        rows.row(ts[0] as u32).is_err(),
        "a row past the end is refused"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A value-head reorder that is its own inverse would pass the round trip
/// above if both sides skipped it; with 2 key heads over 6 value heads it is
/// not, and skipping it on one side fails.
#[test]
fn the_tiny_model_exercises_the_head_reorder() {
    let cfg = tiny_config(64);
    assert_eq!((cfg.n_k_heads(), cfg.n_v_heads()), (2, 6));
    let d: Vec<f32> = (0..6).map(|i| i as f32).collect();
    assert_ne!(grouped(&d, 0, 1, 1, 2, 6), d);
}

fn clef2() -> (Qwen4ExpConfig, BTreeMap<String, Vec<usize>>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut cfg = Qwen4ExpConfig::from_hf_path(dir.join("clef2_config.json")).unwrap();
    cfg.rms_norm_offset = false;
    let text = std::fs::read_to_string(dir.join("clef2_tensors.tsv")).unwrap();
    let file = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split('\t');
            let n = f.next().unwrap().to_string();
            let s = f.next().unwrap();
            (n, s.split('x').map(|d| d.parse().unwrap()).collect())
        })
        .collect();
    (cfg, file)
}

#[test]
fn clef2_is_read_both_ways() {
    let (cfg, file) = clef2();
    let mut read = std::collections::BTreeSet::new();
    for key in HfQwen4Loader::trunk_keys(&cfg) {
        let hf = hf_name(&cfg, &key).unwrap_or_else(|e| panic!("{key}: {e:#}"));
        assert!(
            file.contains_key(&hf),
            "`{key}` reads `{hf}`, which clef-2 does not have"
        );
        read.insert(hf);
    }
    // Not graph weights: the n-gram table's shards (read by `HfPleRows`) and
    // its int64 hash constants (read into the config).
    let layer = cfg.ple_layers[0];
    let ple = format!("{HF_TEXT_PREFIX}layers.{layer}.ple.ple_embedding.");
    let unread: Vec<&String> = file
        .keys()
        .filter(|n| !read.contains(*n) && !n.starts_with(&ple))
        .collect();
    assert!(unread.is_empty(), "never read: {unread:?}");
    let shards = file
        .keys()
        .filter(|n| n.contains(".ngram_embedding.shard_"))
        .count();
    assert_eq!(shards, 128, "split_ngram_parts");
    for c in [
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    ] {
        assert!(file.contains_key(&format!("{ple}{c}")), "{c}");
    }
}

/// The shapes the transforms assume, on the real file.
#[test]
fn clef2_tensors_have_the_shapes_the_transforms_assume() {
    let (cfg, file) = clef2();
    let l = format!("{HF_TEXT_PREFIX}layers.");
    let (e, f, h) = (cfg.num_experts, cfg.expert_ffn_size, cfg.hidden_size);
    assert_eq!(
        file[&format!("{l}0.mlp.experts.gate_up_proj")],
        vec![e, 2 * f, h]
    );
    assert_eq!(file[&format!("{l}0.mlp.experts.down_proj")], vec![e, h, f]);
    assert_eq!(
        file[&format!("{l}0.mlp.shared_expert_gate.weight")],
        vec![1, h]
    );
    let nv = cfg.n_v_heads();
    assert_eq!(file[&format!("{l}0.linear_attn.A_log")], vec![nv]);
    assert_eq!(
        file[&format!("{l}0.linear_attn.conv1d.weight")],
        vec![cfg.gdn_conv_dim(), 1, cfg.ssm_conv_kernel]
    );
    assert_eq!(
        file[&format!("{l}0.linear_attn.out_proj.weight")],
        vec![h, cfg.gdn_value_dim()]
    );
    let idx = (0..cfg.num_hidden_layers)
        .find(|&i| cfg.layer_kind(i) == LayerKind::Indexed)
        .unwrap();
    // `indexer_n_heads` query heads and one shared key head, fused.
    assert_eq!(
        file[&format!("{l}{idx}.self_attn.indexer.index_qk_proj.weight")],
        vec![(cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, h]
    );
}

/// The n-gram hash constants clef-2 publishes — its three int64 tensors,
/// range-fetched into `clef2_ple_constants.safetensors` — are the ones the
/// config derives from `(seed, vocab_size)`, so `hf_config` accepts them; and
/// one changed multiplier is refused, not run.
#[test]
fn clef2_hash_constants_match_the_derived_ones() {
    let (mut cfg, _) = clef2();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/clef2_ple_constants.safetensors");
    let ckpt = rlx_core::SafetensorsCheckpoint::open_file(&fixture).unwrap();
    let c = rlx_qwen4exp::hf::read_ple_constants(&ckpt, &cfg)
        .unwrap()
        .expect("clef-2 has a PLE layer");
    assert_eq!(c.layer_multipliers.len(), cfg.ple_ngram_size);
    assert_eq!(c.head_offsets.len(), cfg.ple_n_heads());
    // 45-bit multipliers: read through f32 they would not survive.
    assert!(c.layer_multipliers.iter().any(|&m| m > 1 << 24));

    cfg.ple_constants = Some(c.clone());
    cfg.validate()
        .expect("the published constants are the derived ones");

    let mut bad = c;
    bad.layer_multipliers[1] ^= 2;
    cfg.ple_constants = Some(bad);
    assert!(
        cfg.validate().is_err(),
        "a wrong multiplier must be refused"
    );
}
