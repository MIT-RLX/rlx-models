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

//! Tiny random DeBERTa: the compiled graph against a direct host transcription
//! of `modeling_deberta_v2.py`, with no weights downloaded.
//!
//! The host side follows the reference literally — in particular p2c is the
//! gather of `k · Pqᵀ` by `clamp(−r_pos + span)` followed by a transpose,
//! not the single shared index the graph uses — so the two are independently
//! spelled. The tiny config's 12 tokens over `position_buckets = 8` reach the
//! log buckets and the clamp at the table edge.

use std::collections::HashMap;

use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_deberta::{
    Attention, DebertaConfig, DebertaKeys, MASKED, RelIndex, Skew, build_encoder_with, flow,
};
use rlx_runtime::Device;

fn tiny(share_att_key: bool, pos_att_type: &str) -> DebertaConfig {
    DebertaConfig::from_value(&serde_json::json!({
        "model_type": "deberta-v2",
        "vocab_size": 50,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "embedding_size": 8,
        "layer_norm_eps": 1e-7,
        "max_position_embeddings": 64,
        "max_relative_positions": 16,
        "position_buckets": 8,
        "relative_attention": true,
        "pos_att_type": pos_att_type,
        "share_att_key": share_att_key,
        "norm_rel_ebd": "layer_norm",
        "position_biased_input": false,
        "type_vocab_size": 0,
        "hidden_act": "gelu",
    }))
    .unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Every graph tensor of `cfg` (host tables excluded), random.
fn weights(cfg: &DebertaConfig, keys: &DebertaKeys) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
    let mut rng = Rng(7);
    keys.tensors(cfg)
        .into_iter()
        .filter(|(n, _)| !n.contains("embeddings.word_embeddings"))
        .map(|(n, shape)| {
            let len = shape.iter().product();
            let data = if n.ends_with("LayerNorm.weight") {
                (0..len).map(|_| 1.0 + 0.2 * rng.next()).collect()
            } else {
                (0..len).map(|_| 0.5 * rng.next()).collect()
            };
            (n, (data, shape))
        })
        .collect()
}

fn run_graph(
    cfg: &DebertaConfig,
    w: &HashMap<String, (Vec<f32>, Vec<usize>)>,
    embeds: &[f32],
    n: usize,
    seq: usize,
    (attention, skew): (Attention, Skew),
) -> Vec<f32> {
    let keys = DebertaKeys {
        prefix: String::new(),
    };
    let mut wm = WeightMap::from_tensors(w.clone());
    let source = &mut WeightMapSource(&mut wm);
    let built = build_encoder_with(cfg, &keys, source, 1, seq, attention, skew).unwrap();
    assert!(
        wm.is_empty(),
        "graph left tensors unread: {:?}",
        wm.keys().collect::<Vec<_>>()
    );
    let mut g = compile_built(built, Device::Cpu).unwrap();
    let mut x = embeds.to_vec();
    x.resize(seq * cfg.embedding_size, 0.0);
    let mut kb = vec![MASKED; seq];
    kb[..n].fill(0.0);
    let rel = RelIndex::new(cfg, seq);
    let mut out = g.run(&[
        (flow::INPUT_EMBEDS, &x),
        (flow::INPUT_KEY_BIAS, &kb),
        (flow::INPUT_C2P_ROWS, &rel.c2p_rows),
        (flow::INPUT_P2C_ROWS, &rel.p2c_rows),
    ]);
    let mut h = out.remove(0);
    h.truncate(n * cfg.hidden_size);
    h
}

// ── host reference ──────────────────────────────────────────────────────────

fn linear(x: &[f32], rows: usize, w: &(Vec<f32>, Vec<usize>), b: &[f32]) -> Vec<f32> {
    let (out, inp) = (w.1[0], w.1[1]);
    let mut y = vec![0f32; rows * out];
    for r in 0..rows {
        for o in 0..out {
            let mut acc = b.get(o).copied().unwrap_or(0.0);
            for i in 0..inp {
                acc += x[r * inp + i] * w.0[o * inp + i];
            }
            y[r * out + o] = acc;
        }
    }
    y
}

fn layer_norm(x: &mut [f32], width: usize, g: &[f32], b: &[f32], eps: f32) {
    for row in x.chunks_mut(width) {
        let m = row.iter().sum::<f32>() / width as f32;
        let v = row.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / width as f32;
        let inv = 1.0 / (v + eps).sqrt();
        for (i, x) in row.iter_mut().enumerate() {
            *x = (*x - m) * inv * g[i] + b[i];
        }
    }
}

fn erf(x: f64) -> f64 {
    // Abramowitz–Stegun 7.1.26 is too coarse here; integrate instead.
    let n = 2000;
    let h = x / n as f64;
    let f = |t: f64| (-t * t).exp();
    let mut s = f(0.0) + f(x);
    for k in 1..n {
        s += f(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0 * 2.0 / std::f64::consts::PI.sqrt()
}

fn reference(
    cfg: &DebertaConfig,
    w: &HashMap<String, (Vec<f32>, Vec<usize>)>,
    embeds: &[f32],
    n: usize,
) -> Vec<f32> {
    let (hd, nh, d) = (cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim);
    let t = |k: &str| &w[k];
    let v = |k: &str| w[k].0.as_slice();
    let eps = cfg.layer_norm_eps;
    let span = cfg.att_span() as i64;
    let rp = |r: i64| rlx_deberta::relative_position(cfg, r);
    let clamp = |x: i64| x.clamp(0, 2 * span - 1) as usize;

    let mut x = linear(embeds, n, t("embeddings.embed_proj.weight"), &[]);
    layer_norm(
        &mut x,
        hd,
        v("embeddings.LayerNorm.weight"),
        v("embeddings.LayerNorm.bias"),
        eps,
    );
    let mut rel = v("encoder.rel_embeddings.weight").to_vec();
    layer_norm(
        &mut rel,
        hd,
        v("encoder.LayerNorm.weight"),
        v("encoder.LayerNorm.bias"),
        eps,
    );
    let rows = 2 * span as usize;
    let scale = ((d * cfg.scale_factor) as f32).sqrt();

    for l in 0..cfg.num_hidden_layers {
        let p = |s: &str| format!("encoder.layer.{l}.{s}");
        let lin = |x: &[f32], r: usize, name: &str| {
            linear(
                x,
                r,
                t(&p(&format!("{name}.weight"))),
                v(&p(&format!("{name}.bias"))),
            )
        };
        let q = lin(&x, n, "attention.self.query_proj");
        let k = lin(&x, n, "attention.self.key_proj");
        let val = lin(&x, n, "attention.self.value_proj");
        let (pk_name, pq_name) = if cfg.share_att_key {
            ("attention.self.key_proj", "attention.self.query_proj")
        } else {
            (
                "attention.self.pos_key_proj",
                "attention.self.pos_query_proj",
            )
        };
        let pk = lin(&rel, rows, pk_name);
        let pq = lin(&rel, rows, pq_name);
        let dot = |a: &[f32], ai: usize, b: &[f32], bi: usize, h: usize| -> f32 {
            (0..d)
                .map(|e| a[ai * hd + h * d + e] * b[bi * hd + h * d + e])
                .sum()
        };
        let mut ctx = vec![0f32; n * hd];
        for h in 0..nh {
            for i in 0..n {
                let mut s = vec![0f32; n];
                for (j, sj) in s.iter_mut().enumerate() {
                    *sj = dot(&q, i, &k, j, h) / scale;
                    if cfg.c2p {
                        let c2p_pos = clamp(rp(i as i64 - j as i64) + span);
                        *sj += dot(&q, i, &pk, c2p_pos, h) / scale;
                    }
                    if cfg.p2c {
                        // p2c_att[r, c] = k_r · Pq[clamp(-r_pos[r, c] + span)],
                        // then transposed: score[i, j] += p2c_att[j, i].
                        let (r, c) = (j as i64, i as i64);
                        let p2c_pos = clamp(-rp(r - c) + span);
                        *sj += dot(&k, j, &pq, p2c_pos, h) / scale;
                    }
                }
                let m = s.iter().cloned().fold(f32::MIN, f32::max);
                let z: f32 = s.iter().map(|x| (x - m).exp()).sum();
                for (j, sj) in s.iter().enumerate() {
                    let pr = (sj - m).exp() / z;
                    for e in 0..d {
                        ctx[i * hd + h * d + e] += pr * val[j * hd + h * d + e];
                    }
                }
            }
        }
        let mut h1 = lin(&ctx, n, "attention.output.dense");
        h1.iter_mut().zip(&x).for_each(|(a, b)| *a += b);
        layer_norm(
            &mut h1,
            hd,
            v(&p("attention.output.LayerNorm.weight")),
            v(&p("attention.output.LayerNorm.bias")),
            eps,
        );
        let mut up = lin(&h1, n, "intermediate.dense");
        up.iter_mut()
            .for_each(|u| *u = (0.5 * *u as f64 * (1.0 + erf(*u as f64 / 2f64.sqrt()))) as f32);
        let mut h2 = lin(&up, n, "output.dense");
        h2.iter_mut().zip(&h1).for_each(|(a, b)| *a += b);
        layer_norm(
            &mut h2,
            hd,
            v(&p("output.LayerNorm.weight")),
            v(&p("output.LayerNorm.bias")),
            eps,
        );
        x = h2;
    }
    x
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// Every attention form with every skew form.
const FORMS: [(Attention, Skew); 4] = [
    (Attention::Fused, Skew::Reshape),
    (Attention::Explicit, Skew::Reshape),
    (Attention::Fused, Skew::Gather),
    (Attention::Explicit, Skew::Gather),
];

fn case(share_att_key: bool, pos_att_type: &str) {
    let cfg = tiny(share_att_key, pos_att_type);
    let keys = DebertaKeys {
        prefix: String::new(),
    };
    let w = weights(&cfg, &keys);
    let n = 12;
    let mut rng = Rng(11);
    let embeds: Vec<f32> = (0..n * cfg.embedding_size).map(|_| rng.next()).collect();

    let want = reference(&cfg, &w, &embeds, n);
    for form in FORMS {
        let exact = run_graph(&cfg, &w, &embeds, n, n, form);
        let padded = run_graph(&cfg, &w, &embeds, n, 20, form);
        let (d_ref, d_pad) = (max_abs(&exact, &want), max_abs(&padded, &exact));
        eprintln!(
            "share={share_att_key} {pos_att_type} {form:?}: vs host {d_ref:.2e}, padded vs exact {d_pad:.2e}"
        );
        // Measured ≤ 1.2e-6 vs host, ≤ 9.6e-7 padded (every form). Reading p2c through the
        // untransposed index gives 0.5–0.8 vs host; a one-row index shift or a
        // dropped position term is O(1) here.
        assert!(d_ref < 2e-5, "{form:?} graph vs host reference: {d_ref}");
        assert!(d_pad < 2e-5, "{form:?} padded vs exact: {d_pad}");
    }
}

#[test]
fn shared_keys_both_terms() {
    case(true, "p2c|c2p");
}

#[test]
fn separate_position_projections() {
    case(false, "c2p|p2c");
}

#[test]
fn content_to_position_only() {
    case(true, "c2p");
}

#[test]
fn position_to_content_only() {
    case(true, "p2c");
}

/// One `[3, 20]` graph over sequences of 12, 7 and 20 tokens: each row must
/// be the host reference of that sequence alone. A row mix-up, or one row's
/// padding reaching another's keys, is O(1) here.
#[test]
fn batched_rows_are_independent_sequences() {
    let cfg = tiny(true, "p2c|c2p");
    let keys = DebertaKeys {
        prefix: String::new(),
    };
    let w = weights(&cfg, &keys);
    let (seq, lens) = (20usize, [12usize, 7, 20]);
    let e = cfg.embedding_size;
    let mut rng = Rng(23);
    let seqs: Vec<Vec<f32>> = lens
        .iter()
        .map(|&n| (0..n * e).map(|_| rng.next()).collect())
        .collect();
    for (attention, skew) in FORMS {
        let mut wm = WeightMap::from_tensors(w.clone());
        let built = build_encoder_with(
            &cfg,
            &keys,
            &mut WeightMapSource(&mut wm),
            lens.len(),
            seq,
            attention,
            skew,
        )
        .unwrap();
        let mut g = compile_built(built, Device::Cpu).unwrap();
        let mut x = vec![0f32; lens.len() * seq * e];
        let mut kb = vec![MASKED; lens.len() * seq];
        for (r, s) in seqs.iter().enumerate() {
            x[r * seq * e..r * seq * e + s.len()].copy_from_slice(s);
            kb[r * seq..r * seq + lens[r]].fill(0.0);
        }
        let rel = RelIndex::new(&cfg, seq);
        let out = g.run(&[
            (flow::INPUT_EMBEDS, &x),
            (flow::INPUT_KEY_BIAS, &kb),
            (flow::INPUT_C2P_ROWS, &rel.c2p_rows),
            (flow::INPUT_P2C_ROWS, &rel.p2c_rows),
        ]);
        let h = cfg.hidden_size;
        for (r, s) in seqs.iter().enumerate() {
            let want = reference(&cfg, &w, s, lens[r]);
            let got = &out[0][r * seq * h..(r * seq + lens[r]) * h];
            let d = max_abs(got, &want);
            eprintln!(
                "{attention:?} {skew:?} row {r} ({} tokens): vs host {d:.2e}",
                lens[r]
            );
            assert!(d < 2e-5, "{attention:?} {skew:?} row {r}: {d}");
        }
    }
}
