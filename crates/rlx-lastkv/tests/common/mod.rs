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

//! An eager, plain-Rust transcription of the reference
//! `CustomRecurrentMarinAKV254ReuseKVModel.forward` (LastKV `llm/src/lastkv/
//! llm/modeling.py`), in f64.
//!
//! It deliberately shares nothing with the crate's graph path: its own RoPE
//! frequencies (including the Llama-3 scaling), its own cache as the
//! reference's growing `deep` tensor, the reference's `[B, H, L, D]` head
//! layout, and the whole prompt in one call — chunks of exactly
//! `chunk_size`, as the reference's `forward` splits it.

#![allow(dead_code)]

use std::collections::HashMap;

use rlx_lastkv::LastKvConfig;

pub type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

/// What to perturb, to prove a test can tell.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sabotage {
    /// Treat every `deep_v_scale` as 1.
    pub no_v_scale: bool,
    /// Use the layer's own previous-chunk K/V instead of the blend.
    pub no_blend: bool,
    /// Normalize q/k before RoPE instead of after.
    pub norm_before_rope: bool,
}

type Kv = (Vec<Vec<f64>>, Vec<Vec<f64>>); // per kv-head rows: [nkv][L*hd]

struct Cache {
    deep: Option<Kv>,
    previous: Vec<Option<Kv>>,
    current: Vec<Option<Kv>>,
    seen: usize,
}

fn w<'a>(t: &'a Tensors, k: &str) -> &'a [f32] {
    &t.get(k).unwrap_or_else(|| panic!("missing {k}")).0
}

/// `x [n, in] · W[out, in]ᵀ`.
fn linear(x: &[f64], n: usize, wt: &[f32], out: usize) -> Vec<f64> {
    let inn = x.len() / n;
    let mut y = vec![0f64; n * out];
    for r in 0..n {
        for o in 0..out {
            let mut s = 0f64;
            for i in 0..inn {
                s += x[r * inn + i] * wt[o * inn + i] as f64;
            }
            y[r * out + o] = s;
        }
    }
    y
}

fn rms(x: &mut [f64], width: usize, g: &[f32], eps: f64) {
    for row in x.chunks_mut(width) {
        let ms = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let r = 1.0 / (ms + eps).sqrt();
        for (v, gi) in row.iter_mut().zip(g) {
            *v *= r * *gi as f64;
        }
    }
}

fn inv_freq(cfg: &LastKvConfig) -> Vec<f64> {
    let hd = cfg.head_dim();
    let base: Vec<f64> = (0..hd / 2)
        .map(|i| 1.0 / cfg.base.rope_theta.powf((2 * i) as f64 / hd as f64))
        .collect();
    let Some(s) = cfg.base.rope_scaling.as_ref() else {
        return base;
    };
    let (factor, lo, hi, orig) = (
        s.factor as f64,
        s.low_freq_factor as f64,
        s.high_freq_factor as f64,
        s.original_max_position_embeddings as f64,
    );
    base.into_iter()
        .map(|f| {
            let wl = 2.0 * std::f64::consts::PI / f;
            if wl < orig / hi {
                f
            } else if wl > orig / lo {
                f / factor
            } else {
                let sm = (orig / wl - lo) / (hi - lo);
                (1.0 - sm) * f / factor + sm * f
            }
        })
        .collect()
}

/// `rotate_half` RoPE on one head row of `hd`.
fn rope(row: &mut [f64], pos: usize, freq: &[f64]) {
    let h = freq.len();
    for i in 0..h {
        let (s, c) = (pos as f64 * freq[i]).sin_cos();
        let (a, b) = (row[i], row[i + h]);
        row[i] = a * c - b * s;
        row[i + h] = b * c + a * s;
    }
}

fn cat(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().chain(y).copied().collect())
        .collect()
}

/// Logits after every token of `ids`, `[len][vocab]`.
pub fn reference_logits(
    cfg: &LastKvConfig,
    t: &Tensors,
    ids: &[u32],
    sab: Sabotage,
) -> Vec<Vec<f32>> {
    let (h, nh, nkv, hd) = (cfg.hidden(), cfg.heads(), cfg.kv_heads(), cfg.head_dim());
    let (c, eps, vocab) = (cfg.chunk_size, cfg.base.rms_norm_eps, cfg.vocab());
    let groups = nh / nkv;
    let freq = inv_freq(cfg);
    let emb = w(t, "model.embed_tokens.weight");
    let mut cache = Cache {
        deep: None,
        previous: vec![None; cfg.layers()],
        current: vec![None; cfg.layers()],
        seen: 0,
    };
    let mut logits = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let take = (ids.len() - start).min(c - cache.seen % c);
        let piece = &ids[start..start + take];
        let mut x: Vec<f64> = piece
            .iter()
            .flat_map(|&id| {
                emb[id as usize * h..(id as usize + 1) * h]
                    .iter()
                    .map(|&v| v as f64)
            })
            .collect();
        for l in 0..cfg.layers() {
            let p = format!("model.layers.{l}");
            let mut hn = x.clone();
            rms(
                &mut hn,
                h,
                w(t, &format!("{p}.input_layernorm.weight")),
                eps,
            );
            let a = attention(cfg, t, &mut cache, l, &p, &hn, take, &freq, sab, groups);
            for (xi, ai) in x.iter_mut().zip(&a) {
                *xi += ai;
            }
            let mut hn = x.clone();
            rms(
                &mut hn,
                h,
                w(t, &format!("{p}.post_attention_layernorm.weight")),
                eps,
            );
            let inter = cfg.base.intermediate_size;
            let g = linear(&hn, take, w(t, &format!("{p}.mlp.gate_proj.weight")), inter);
            let u = linear(&hn, take, w(t, &format!("{p}.mlp.up_proj.weight")), inter);
            let act: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let d = linear(&act, take, w(t, &format!("{p}.mlp.down_proj.weight")), h);
            for (xi, di) in x.iter_mut().zip(&d) {
                *xi += di;
            }
        }
        cache.seen += take;
        if cache.seen.is_multiple_of(c) {
            let last = cache.current.last().unwrap().clone().unwrap();
            cache.deep = Some(match cache.deep.take() {
                None => last,
                Some((dk, dv)) => (cat(&dk, &last.0), cat(&dv, &last.1)),
            });
            cache.previous = std::mem::replace(&mut cache.current, vec![None; cfg.layers()]);
        }
        rms(&mut x, h, w(t, "model.norm.weight"), eps);
        let y = linear(&x, take, w(t, cfg.lm_head_key()), vocab);
        logits.extend(
            y.chunks(vocab)
                .map(|r| r.iter().map(|&v| v as f32).collect()),
        );
        start += take;
    }
    let _ = hd;
    logits
}

#[allow(clippy::too_many_arguments)]
fn attention(
    cfg: &LastKvConfig,
    t: &Tensors,
    cache: &mut Cache,
    l: usize,
    p: &str,
    x: &[f64],
    n: usize,
    freq: &[f64],
    sab: Sabotage,
    groups: usize,
) -> Vec<f64> {
    let (nh, nkv, hd, eps) = (
        cfg.heads(),
        cfg.kv_heads(),
        cfg.head_dim(),
        cfg.base.rms_norm_eps,
    );
    let c = cfg.chunk_size;
    let q = linear(x, n, w(t, &format!("{p}.self_attn.q_proj.weight")), nh * hd);
    let k = linear(
        x,
        n,
        w(t, &format!("{p}.self_attn.k_proj.weight")),
        nkv * hd,
    );
    let v = linear(
        x,
        n,
        w(t, &format!("{p}.self_attn.v_proj.weight")),
        nkv * hd,
    );
    let qn = w(t, &format!("{p}.self_attn.q_norm.weight"));
    let kn = w(t, &format!("{p}.self_attn.k_norm.weight"));
    // To `[heads][n*hd]`, rotate, normalize.
    let split = |m: &[f64], heads: usize, g: &[f32], rot: bool| -> Vec<Vec<f64>> {
        (0..heads)
            .map(|hh| {
                let mut out = Vec::with_capacity(n * hd);
                for r in 0..n {
                    let mut row =
                        m[r * heads * hd + hh * hd..r * heads * hd + (hh + 1) * hd].to_vec();
                    if rot {
                        if sab.norm_before_rope {
                            rms(&mut row, hd, g, eps);
                            rope(&mut row, cache.seen + r, freq);
                        } else {
                            rope(&mut row, cache.seen + r, freq);
                            rms(&mut row, hd, g, eps);
                        }
                    }
                    out.extend(row);
                }
                out
            })
            .collect()
    };
    let qh = split(&q, nh, qn, true);
    let kh = split(&k, nkv, kn, true);
    let vh = split(&v, nkv, &[], false);
    let current = match cache.current[l].take() {
        None => (kh, vh),
        Some((ok, ov)) => (cat(&ok, &kh), cat(&ov, &vh)),
    };
    cache.current[l] = Some(current.clone());

    let scale_v: Vec<f64> = w(t, &format!("{p}.self_attn.deep_v_scale"))
        .iter()
        .map(|&s| if sab.no_v_scale { 1.0 } else { s as f64 })
        .collect();
    let alpha: Vec<f64> = w(t, &format!("{p}.self_attn.prev_chunk_alphas"))
        .iter()
        .map(|&a| 1.0 / (1.0 + (-(a as f64)).exp()))
        .collect();
    let mut keys: Vec<Vec<f64>> = vec![Vec::new(); nkv];
    let mut vals: Vec<Vec<f64>> = vec![Vec::new(); nkv];
    if let Some((dk, dv)) = &cache.deep {
        let old = dk[0].len() / hd - c;
        let (pk, pv) = cache.previous[l].as_ref().unwrap();
        for g in 0..nkv {
            keys[g].extend_from_slice(&dk[g][..old * hd]);
            vals[g].extend(dv[g][..old * hd].iter().map(|v| v * scale_v[g]));
            let a = if sab.no_blend { 0.0 } else { alpha[g] };
            for i in 0..c * hd {
                keys[g].push(a * dk[g][old * hd + i] + (1.0 - a) * pk[g][i]);
                vals[g].push(a * dv[g][old * hd + i] * scale_v[g] + (1.0 - a) * pv[g][i]);
            }
        }
    }
    for g in 0..nkv {
        keys[g].extend_from_slice(&current.0[g]);
        vals[g].extend_from_slice(&current.1[g]);
    }
    let klen = keys[0].len() / hd;
    let mut y = vec![0f64; n * nh * hd];
    for hh in 0..nh {
        let g = hh / groups;
        for r in 0..n {
            let qpos = klen - n + r; // bottom-right causal alignment
            let qr = &qh[hh][r * hd..(r + 1) * hd];
            let scores: Vec<f64> = (0..=qpos)
                .map(|j| {
                    (0..hd).map(|d| qr[d] * keys[g][j * hd + d]).sum::<f64>() / (hd as f64).sqrt()
                })
                .collect();
            let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for (j, ej) in e.iter().enumerate() {
                for d in 0..hd {
                    y[r * nh * hd + hh * hd + d] += ej / z * vals[g][j * hd + d];
                }
            }
        }
    }
    let h = cfg.hidden();
    linear(&y, n, w(t, &format!("{p}.self_attn.o_proj.weight")), h)
}

/// Largest `|a − b|` over all rows, and the largest `|b|`.
pub fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "row count");
    let mut d = 0f32;
    let mut m = 0f32;
    for (ra, rb) in a.iter().zip(b) {
        assert_eq!(ra.len(), rb.len(), "row width");
        for (x, y) in ra.iter().zip(rb) {
            d = d.max((x - y).abs());
            m = m.max(y.abs());
        }
    }
    (d, m)
}
