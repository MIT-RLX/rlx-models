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

//! [ZAYA](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) (Zyphra,
//! `model_type: zaya`): ZAYA1-8B and ZAYA1.5-8B-Diffusion, decoded
//! autoregressively. The release states its self-speculative diffusion modes
//! sample the same distribution as autoregressive decoding; the draft heads
//! (`diffusion_*`) only speed it up and are not read.
//!
//! Per layer (transformers `modeling_zaya.py`):
//!
//! ```text
//! x̂ = rms(x)
//! q, k = W_q x̂, W_k x̂;  qk = [q ‖ k]
//! CCA: c = grouped_conv₂(depthwise_conv₂(pad₂(qk)))   causal, kernels 2 and 2
//!      q_res = (q + repeat_kv k)/2,  k_res = mean over each KV group of q_res
//!      query = c_q + q_res,  key = c_k + k_res
//!      value = [W_vc x̂_t ‖ W_vd x̂_{t−1}]          (delayed half: previous token)
//! query, key ← √d · ℓ₂-normalized per head;  key ·= temp[kv head]
//! partial RoPE (first half of each head, NeoX) → causal GQA attention → W_o
//! x = (o + b_h)·s_h + (x + b_r)·s_r                   (residual scaling)
//! router: r = W_down rms(x) + r_prev·s (layer > 0) → rms → gelu fc1 → gelu fc2 → 17 classes
//!         top-1 of softmax + balancing bias; class 16 = skip (weight 0)
//! x = (p · expert(rms x) + b_h)·s_h + (x + b_r)·s_r
//! ```
//!
//! One graph per `(rows, past capacity)`: the cached past K/V are fixed-size
//! inputs behind an additive key mask; each step returns its K/V rows, the
//! last two raw `qk` rows (the convolution state) and the last delayed value.

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, NodeId, Op, Shape};
use rlx_lfm3_audio::graph::{self, Gb, WeightStorage};
use rlx_runtime::{CompiledGraph, Device};
use std::path::{Path, PathBuf};

const MASKED: f32 = -1e30;
/// Causal convolution taps kept between steps (`cca_time0 − 1 + cca_time1 − 1`).
const CONV_STATE: usize = 2;

/// The fields of a ZAYA `config.json` the graph reads.
#[derive(Clone, Debug)]
pub struct ZayaConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub moe_inter: usize,
    pub router_hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f64,
    /// Rotated dims per head (`head_dim · partial_rotary_factor`).
    pub rot: usize,
    pub eos: Vec<u32>,
}

impl ZayaConfig {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        if v["model_type"].as_str() != Some("zaya") {
            bail!("zaya: model_type {}", v["model_type"]);
        }
        let n = |k: &str| {
            v[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("zaya: config has no {k}"))
        };
        for (k, want) in [
            ("cca_time0", 2),
            ("cca_time1", 2),
            ("num_experts_per_tok", 1),
        ] {
            if n(k)? != want {
                bail!("zaya: {k} = {}; only {want} is wired", n(k)?);
            }
        }
        if v["attention_bias"].as_bool() == Some(true) || v["lm_head_bias"].as_bool() == Some(true)
        {
            bail!("zaya: attention/lm_head biases are not wired");
        }
        if v["tie_word_embeddings"].as_bool() == Some(false) {
            bail!("zaya: untied heads are not wired");
        }
        let layer_types: Vec<&str> = v["layer_types"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        if layer_types.iter().any(|&t| t != "hybrid") {
            bail!("zaya: only full-attention (\"hybrid\") layers are wired");
        }
        let rope = &v["rope_parameters"]["hybrid"];
        let rope = if rope.is_object() {
            rope
        } else {
            &v["rope_parameters"]
        };
        let partial = rope["partial_rotary_factor"]
            .as_f64()
            .or(v["partial_rotary_factor"].as_f64())
            .unwrap_or(1.0);
        let head_dim = n("head_dim")?;
        let eos = match &v["eos_token_id"] {
            serde_json::Value::Array(a) => a
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as u32)
                .collect(),
            x => x.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        };
        Ok(Self {
            hidden: n("hidden_size")?,
            layers: n("num_hidden_layers")?,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            head_dim,
            experts: n("num_experts")?,
            moe_inter: n("moe_intermediate_size")?,
            router_hidden: n("router_hidden_size")?,
            vocab: n("vocab_size")?,
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: rope["rope_theta"]
                .as_f64()
                .or(v["rope_theta"].as_f64())
                .unwrap_or(10000.0),
            rot: (head_dim as f64 * partial) as usize,
            eos,
        })
    }

    fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    fn qk_dim(&self) -> usize {
        self.q_dim() + self.kv_dim()
    }
}

/// Per-layer state carried between steps.
#[derive(Clone)]
struct State {
    /// Per layer: K rows, V rows (`len × kv_dim` each).
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Per layer: the last two raw `qk` rows (`2 × qk_dim`).
    conv: Vec<Vec<f32>>,
    /// Per layer: the last delayed value row (`kv_dim / 2`).
    vd: Vec<Vec<f32>>,
    len: usize,
}

/// A ZAYA checkpoint with its decoding state.
pub struct Zaya {
    cfg: ZayaConfig,
    dir: PathBuf,
    device: Device,
    storage: WeightStorage,
    /// Input embedding table (`vocab × hidden`).
    table: Vec<f32>,
    /// `(rows, capacity, all_logits, graph)`.
    graphs: Vec<(usize, usize, bool, CompiledGraph)>,
    state: State,
}

impl Zaya {
    /// Open a checkpoint directory (`config.json` + safetensors).
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("reading {}", dir.join("config.json").display()))?;
        let mut cfg = ZayaConfig::from_json(&serde_json::from_str(&raw)?)?;
        if let Ok(g) = std::fs::read_to_string(dir.join("generation_config.json")) {
            let g: serde_json::Value = serde_json::from_str(&g)?;
            let ids = match &g["eos_token_id"] {
                serde_json::Value::Array(a) => a.clone(),
                x => vec![x.clone()],
            };
            for id in ids.iter().filter_map(|x| x.as_u64()).map(|x| x as u32) {
                if !cfg.eos.contains(&id) {
                    cfg.eos.push(id);
                }
            }
        }
        let (table, shape) = loader(dir)?.take("model.embed_tokens.weight")?;
        if shape != [cfg.vocab, cfg.hidden] {
            bail!("zaya: embed_tokens is {shape:?}");
        }
        let state = empty_state(&cfg);
        Ok(Self {
            cfg,
            dir: dir.to_path_buf(),
            device,
            storage: WeightStorage::from_env().unwrap_or(WeightStorage::F32),
            table,
            graphs: Vec::new(),
            state,
        })
    }

    pub fn config(&self) -> &ZayaConfig {
        &self.cfg
    }

    /// Forget the context.
    pub fn reset(&mut self) {
        self.state = empty_state(&self.cfg);
    }

    /// Logits at every position of `ids` from an empty context (checks).
    pub fn logits_all(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.reset();
        let out = self.step(ids, true)?;
        Ok(out)
    }

    /// Append `ids` to the context; returns the last position's logits.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.step(ids, false)
    }

    /// Greedy continuation of the context after `prompt`, stopping at an end
    /// token (not returned) or after `max_new` tokens.
    pub fn generate_greedy(&mut self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        self.reset();
        let mut logits = self.feed(prompt)?;
        let mut out = Vec::new();
        for _ in 0..max_new {
            let t = argmax(&logits) as u32;
            if self.cfg.eos.contains(&t) {
                break;
            }
            out.push(t);
            logits = self.feed(&[t])?;
        }
        Ok(out)
    }

    fn step(&mut self, ids: &[u32], all_logits: bool) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let rows = ids.len();
        if rows == 0 {
            bail!("zaya: nothing to feed");
        }
        let cap = capacity(self.state.len);
        let gi = self.ensure(rows, cap, all_logits)?;
        let h = c.hidden;
        let mut x = Vec::with_capacity(rows * h);
        for &id in ids {
            let i = id as usize;
            x.extend_from_slice(
                self.table
                    .get(i * h..(i + 1) * h)
                    .ok_or_else(|| anyhow!("zaya: token {id} outside the vocabulary"))?,
            );
        }
        let pos: Vec<usize> = (self.state.len..self.state.len + rows).collect();
        let (cos, sin) = rope_rows(&pos, c.rot, c.rope_theta);
        let mut bias = vec![MASKED; rows * (cap + rows)];
        for (r, row) in bias.chunks_mut(cap + rows).enumerate() {
            row[..self.state.len].fill(0.0);
            row[cap..=cap + r].fill(0.0);
        }
        let padded = |v: &Vec<f32>, n: usize| {
            let mut p = v.clone();
            p.resize(n, 0.0);
            p
        };
        let kv = c.kv_dim();
        let pk: Vec<Vec<f32>> = self.state.k.iter().map(|v| padded(v, cap * kv)).collect();
        let pv: Vec<Vec<f32>> = self.state.v.iter().map(|v| padded(v, cap * kv)).collect();
        let mut feeds: Vec<(String, &[f32])> = vec![
            ("x".into(), &x),
            ("cos".into(), &cos),
            ("sin".into(), &sin),
            ("key_bias".into(), &bias),
        ];
        for i in 0..c.layers {
            feeds.push((format!("conv{i}"), &self.state.conv[i]));
            feeds.push((format!("vd{i}"), &self.state.vd[i]));
            if cap > 0 {
                feeds.push((format!("past_k{i}"), &pk[i]));
                feeds.push((format!("past_v{i}"), &pv[i]));
            }
        }
        let feeds: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let mut outs = self.graphs[gi].3.run(&feeds).into_iter();
        let mut next = |w: &str| outs.next().ok_or_else(|| anyhow!("zaya: no {w} output"));
        let logits = next("logits")?;
        for i in 0..c.layers {
            let k = next("k")?;
            let v = next("v")?;
            self.state.k[i].extend_from_slice(&k);
            self.state.v[i].extend_from_slice(&v);
            self.state.conv[i] = next("conv")?;
            self.state.vd[i] = next("vd")?;
        }
        self.state.len += rows;
        Ok(logits)
    }

    fn ensure(&mut self, rows: usize, cap: usize, all: bool) -> Result<usize> {
        if let Some(i) = self
            .graphs
            .iter()
            .position(|g| g.0 == rows && g.1 == cap && g.2 == all)
        {
            return Ok(i);
        }
        let mut w = loader(&self.dir)?;
        let mut gb =
            Gb::new("zaya", &mut w, self.storage).dense_only(graph::dense_only(self.device));
        build(&mut gb, &self.cfg, rows, cap, all)?;
        let compiled = graph::compile(gb, self.device, &self.dir)?;
        self.graphs.push((rows, cap, all, compiled));
        Ok(self.graphs.len() - 1)
    }
}

/// Every tensor the autoregressive model reads, with the shape `cfg` implies
/// (the release also ships `diffusion_*` draft heads, which are not read).
pub fn expected_tensors(c: &ZayaConfig) -> Vec<(String, Vec<usize>)> {
    let (h, hd, e, i, rh) = (
        c.hidden,
        c.head_dim,
        c.experts,
        c.moe_inter,
        c.router_hidden,
    );
    let (qd, kvd, qk) = (c.q_dim(), c.kv_dim(), c.qk_dim());
    let mut out = vec![
        ("model.embed_tokens.weight".to_string(), vec![c.vocab, h]),
        ("model.input_hidden_states_bias".into(), vec![h]),
        ("model.input_hidden_states_scale".into(), vec![h]),
        ("model.norm.weight".into(), vec![h]),
    ];
    for l in 0..c.layers {
        let p = format!("model.layers.{l}.");
        let a = format!("{p}self_attn.qkv_proj.");
        let g = format!("{p}mlp.gate.");
        out.extend([
            (format!("{p}input_layernorm.weight"), vec![h]),
            (format!("{p}post_attention_layernorm.weight"), vec![h]),
            (format!("{a}q_proj.weight"), vec![qd, h]),
            (format!("{a}k_proj.weight"), vec![kvd, h]),
            (format!("{a}v_proj_current.weight"), vec![kvd / 2, h]),
            (format!("{a}v_proj_delayed.weight"), vec![kvd / 2, h]),
            (format!("{a}conv_qk_depthwise.weight"), vec![qk, 1, 2]),
            (format!("{a}conv_qk_depthwise.bias"), vec![qk]),
            (format!("{a}conv_qk_grouped.weight"), vec![qk, hd, 2]),
            (format!("{a}conv_qk_grouped.bias"), vec![qk]),
            (format!("{p}self_attn.qk_norm.temp"), vec![c.kv_heads]),
            (format!("{p}self_attn.o_proj.weight"), vec![h, qd]),
            (format!("{p}mlp.experts.gate_up_proj"), vec![e, 2 * i, h]),
            (format!("{p}mlp.experts.down_proj"), vec![e, h, i]),
            (format!("{g}balancing_biases"), vec![e + 1]),
            (format!("{g}down_proj.weight"), vec![rh, h]),
            (format!("{g}down_proj.bias"), vec![rh]),
            (format!("{g}router_mlp.norm.weight"), vec![rh]),
            (format!("{g}router_mlp.fc1.weight"), vec![rh, rh]),
            (format!("{g}router_mlp.fc1.bias"), vec![rh]),
            (format!("{g}router_mlp.fc2.weight"), vec![rh, rh]),
            (format!("{g}router_mlp.fc2.bias"), vec![rh]),
            (format!("{g}router_mlp.out_proj.weight"), vec![e + 1, rh]),
        ]);
        if l > 0 {
            out.push((format!("{g}router_states_scale"), vec![rh]));
        }
        for r in ["post_attention_residual_scale", "post_mlp_residual_scale"] {
            for t in [
                "hidden_states_bias",
                "hidden_states_scale",
                "residual_bias",
                "residual_scale",
            ] {
                out.push((format!("{p}{r}.{t}"), vec![h]));
            }
        }
    }
    out
}

fn empty_state(c: &ZayaConfig) -> State {
    State {
        k: vec![Vec::new(); c.layers],
        v: vec![Vec::new(); c.layers],
        conv: vec![vec![0.0; CONV_STATE * c.qk_dim()]; c.layers],
        vd: vec![vec![0.0; c.kv_dim() / 2]; c.layers],
        len: 0,
    }
}

fn capacity(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.next_power_of_two().max(64)
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best
}

/// NeoX cos/sin `[rows, rot/2]`: `ω_i = θ^(−2i/rot)` (f32, as transformers).
fn rope_rows(pos: &[usize], rot: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = rot / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / rot as f32))
        .collect();
    let (mut c, mut s) = (Vec::new(), Vec::new());
    for &p in pos {
        for &f in &inv {
            let a = p as f32 * f;
            c.push(a.cos());
            s.push(a.sin());
        }
    }
    (c, s)
}

fn loader(dir: &Path) -> Result<Box<dyn rlx_core::weight_loader::WeightLoader>> {
    rlx_core::weight_loader::load_from_path(
        dir.to_str()
            .ok_or_else(|| anyhow!("zaya: non-UTF-8 path"))?,
    )
}

/// `(x + bias) · scale` for the parameter pair `{p}_bias` / `{p}_scale`.
fn affine(gb: &mut Gb, x: NodeId, p: &str) -> Result<NodeId> {
    let (b, _) = gb.take(&format!("{p}_bias"))?;
    let n = b.len();
    let b = gb.constant(&format!("{p}_bias"), b, &[1, n]);
    let (s, _) = gb.take(&format!("{p}_scale"))?;
    let s = gb.constant(&format!("{p}_scale"), s, &[1, n]);
    let y = gb.g.add(x, b);
    Ok(gb.g.mul(y, s))
}

/// ZAYA's residual scaling: `(h + b_h)·s_h + (x + b_r)·s_r`.
fn residual(gb: &mut Gb, h: NodeId, x: NodeId, p: &str) -> Result<NodeId> {
    let a = affine(gb, h, &format!("{p}.hidden_states"))?;
    let b = affine(gb, x, &format!("{p}.residual"))?;
    Ok(gb.g.add(a, b))
}

/// The graph over `rows` new positions after a past of capacity `cap`.
fn build(gb: &mut Gb, c: &ZayaConfig, rows: usize, cap: usize, all: bool) -> Result<()> {
    let (h, nh, nkv, hd) = (c.hidden, c.heads, c.kv_heads, c.head_dim);
    let (qd, kvd, qkd) = (c.q_dim(), c.kv_dim(), c.qk_dim());
    let grp = nh / nkv;
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let x = gb.input("x", &[rows, h]);
    let cos = gb.input("cos", &[rows, c.rot / 2]);
    let sin = gb.input("sin", &[rows, c.rot / 2]);
    let bias = gb.input("key_bias", &[rows, cap + rows]);
    let mut x = affine(gb, x, "model.input_hidden_states")?;
    let mut prev_router: Option<NodeId> = None;
    let mut state_out = Vec::new();
    // Class ids per row, full size: Metal's Compare broadcasts scalars only.
    let iota = gb.constant(
        "zaya.iota",
        (0..rows)
            .flat_map(|_| (0..=c.experts).map(|i| i as f32))
            .collect(),
        &[rows, c.experts + 1],
    );
    let skip_id = gb.constant("zaya.skip_id", vec![c.experts as f32], &[1, 1]);

    for i in 0..c.layers {
        let p = format!("model.layers.{i}.");
        let a = format!("{p}self_attn.qkv_proj.");
        let xn = gb.rms(x, &format!("{p}input_layernorm.weight"), c.eps)?;
        let q = gb.linear(xn, &format!("{a}q_proj.weight"), rows)?;
        let k = gb.linear(xn, &format!("{a}k_proj.weight"), rows)?;
        let qk = gb.g.concat_(vec![q, k], 1);

        // Residual paths.
        let mut kr = Vec::with_capacity(nh);
        for head in 0..nh {
            kr.push(gb.g.narrow_(k, 1, (head / grp) * hd, hd));
        }
        let krep = gb.g.concat_(kr, 1);
        let qs = gb.g.add(q, krep);
        let half = gb.shared("zaya.half", &[1], || vec![0.5]);
        let q_res = gb.g.mul(qs, half);
        let g4 =
            gb.g.reshape_(q_res, vec![rows as i64, nkv as i64, grp as i64, hd as i64]);
        let k_res = gb.g.mean(g4, vec![2], false);
        let k_res = gb.g.reshape_(k_res, vec![rows as i64, kvd as i64]);

        // Causal convolutions over [state ‖ qk].
        let cs = gb.input(&format!("conv{i}"), &[CONV_STATE, qkd]);
        let raw = gb.g.concat_(vec![cs, qk], 0);
        state_out.push(("conv", gb.g.narrow_(raw, 0, rows, CONV_STATE)));
        let (dw, _) = gb.take(&format!("{a}conv_qk_depthwise.weight"))?;
        let (w0, w1): (Vec<f32>, Vec<f32>) = dw.chunks(2).map(|t| (t[0], t[1])).unzip();
        let w0 = gb.constant(&format!("{a}dw0"), w0, &[1, qkd]);
        let w1 = gb.constant(&format!("{a}dw1"), w1, &[1, qkd]);
        let (db, _) = gb.take(&format!("{a}conv_qk_depthwise.bias"))?;
        let db = gb.constant(&format!("{a}conv_qk_depthwise.bias"), db, &[1, qkd]);
        let r0 = gb.g.narrow_(raw, 0, 0, rows + 1);
        let r1 = gb.g.narrow_(raw, 0, 1, rows + 1);
        let t0 = gb.g.mul(r0, w0);
        let t1 = gb.g.mul(r1, w1);
        let d = gb.g.add(t0, t1);
        let d = gb.g.add(d, db);
        let (gw, gshape) = gb.take(&format!("{a}conv_qk_grouped.weight"))?;
        let gs = gshape[1];
        let mut m0 = vec![0f32; qkd * qkd];
        let mut m1 = vec![0f32; qkd * qkd];
        for co in 0..qkd {
            let base = (co / gs) * gs;
            for ci in 0..gs {
                let src = (co * gs + ci) * 2;
                m0[(base + ci) * qkd + co] = gw[src];
                m1[(base + ci) * qkd + co] = gw[src + 1];
            }
        }
        let m0 = gb.constant(&format!("{a}grouped0"), m0, &[qkd, qkd]);
        let m1 = gb.constant(&format!("{a}grouped1"), m1, &[qkd, qkd]);
        let (gbias, _) = gb.take(&format!("{a}conv_qk_grouped.bias"))?;
        let gbias = gb.constant(&format!("{a}conv_qk_grouped.bias"), gbias, &[1, qkd]);
        let d0 = gb.g.narrow_(d, 0, 0, rows);
        let d1 = gb.g.narrow_(d, 0, 1, rows);
        let c0 = gb.g.mm(d0, m0);
        let c1 = gb.g.mm(d1, m1);
        let conv = gb.g.add(c0, c1);
        let conv = gb.g.add(conv, gbias);
        let cq = gb.g.narrow_(conv, 1, 0, qd);
        let ck = gb.g.narrow_(conv, 1, qd, kvd);
        let query = gb.g.add(cq, q_res);
        let key = gb.g.add(ck, k_res);

        // Values: current half, delayed half from the previous position.
        let vc = gb.linear(xn, &format!("{a}v_proj_current.weight"), rows)?;
        let vdel = gb.linear(xn, &format!("{a}v_proj_delayed.weight"), rows)?;
        let vstate = gb.input(&format!("vd{i}"), &[1, kvd / 2]);
        let vprev = if rows > 1 {
            let head = gb.g.narrow_(vdel, 0, 0, rows - 1);
            gb.g.concat_(vec![vstate, head], 0)
        } else {
            vstate
        };
        state_out.push(("vd", gb.g.narrow_(vdel, 0, rows - 1, 1)));
        let value = gb.g.concat_(vec![vc, vprev], 1);

        // QK norm: ℓ₂ to √d per head, key temperature per KV head.
        let qn = gb.g.reshape_(query, vec![(rows * nh) as i64, hd as i64]);
        let qn = gb.rms_unit(qn, hd, 1e-12);
        let query = gb.g.reshape_(qn, vec![rows as i64, qd as i64]);
        let kn = gb.g.reshape_(key, vec![(rows * nkv) as i64, hd as i64]);
        let kn = gb.rms_unit(kn, hd, 1e-12);
        let key = gb.g.reshape_(kn, vec![rows as i64, kvd as i64]);
        let (temp, _) = gb.take(&format!("{p}self_attn.qk_norm.temp"))?;
        let temp: Vec<f32> = temp
            .iter()
            .flat_map(|&t| std::iter::repeat_n(t, hd))
            .collect();
        let temp = gb.constant(&format!("{p}self_attn.qk_norm.temp"), temp, &[1, kvd]);
        let key = gb.g.mul(key, temp);
        let query = gb.g.rope_n(query, cos, sin, hd, c.rot);
        let key = gb.g.rope_n(key, cos, sin, hd, c.rot);
        state_out.push(("k", key));
        state_out.push(("v", value));

        let (ka, va) = if cap > 0 {
            let pk = gb.input(&format!("past_k{i}"), &[cap, kvd]);
            let pv = gb.input(&format!("past_v{i}"), &[cap, kvd]);
            (
                gb.g.concat_(vec![pk, key], 0),
                gb.g.concat_(vec![pv, value], 0),
            )
        } else {
            (key, value)
        };
        let attn = attention(gb, query, ka, va, bias, rows, cap + rows, nh, nkv, hd);
        let o = gb.linear(attn, &format!("{p}self_attn.o_proj.weight"), rows)?;
        x = residual(gb, o, x, &format!("{p}post_attention_residual_scale"))?;

        // Router (top-1 of 16 experts + skip).
        let hn = gb.rms(x, &format!("{p}post_attention_layernorm.weight"), c.eps)?;
        let g = format!("{p}mlp.gate.");
        let mut rh = gb.linear_bias(
            hn,
            &format!("{g}down_proj.weight"),
            &format!("{g}down_proj.bias"),
            rows,
        )?;
        if let Some(prev) = prev_router {
            let (s, _) = gb.take(&format!("{g}router_states_scale"))?;
            let n = s.len();
            let s = gb.constant(&format!("{g}router_states_scale"), s, &[1, n]);
            let ps = gb.g.mul(prev, s);
            rh = gb.g.add(rh, ps);
        }
        prev_router = Some(rh);
        let m = format!("{g}router_mlp.");
        let r = gb.rms(rh, &format!("{m}norm.weight"), c.eps)?;
        let r = gb.linear_bias(r, &format!("{m}fc1.weight"), &format!("{m}fc1.bias"), rows)?;
        let r = gb.g.gelu(r);
        let r = gb.linear_bias(r, &format!("{m}fc2.weight"), &format!("{m}fc2.bias"), rows)?;
        let r = gb.g.gelu(r);
        let logits = gb.linear(r, &format!("{m}out_proj.weight"), rows)?;
        let probs = gb.g.sm(logits, -1);
        let (bb, _) = gb.take(&format!("{g}balancing_biases"))?;
        let bb = gb.constant(&format!("{g}balancing_biases"), bb, &[1, c.experts + 1]);
        let biased = gb.g.add(probs, bb);
        let idx = gb.g.argmax(biased, 1, true, f(&[rows, 1]));
        let idx_wide = gb.g.tile_(idx, vec![1, c.experts + 1]);
        // Compare yields Bool; the CPU backend reads a Bool operand of an f32
        // Mul as f32 bits, so cast before arithmetic.
        let onehot = GraphExt::eq(&mut gb.g, idx_wide, iota);
        let onehot = gb.g.cast(onehot, DType::F32);
        let picked = gb.g.mul(probs, onehot);
        let weight = gb.g.sum(picked, vec![1], true);
        let skip = GraphExt::eq(&mut gb.g, idx, skip_id);
        let skip = gb.g.cast(skip, DType::F32);
        let one = gb.shared("zaya.one", &[1], || vec![1.0]);
        let keep = gb.g.sub(one, skip);
        let weight = gb.g.mul(weight, keep);
        let idx = gb.g.mul(idx, keep);
        let idx = gb.g.reshape_(idx, vec![rows as i64]);

        let e = format!("{p}mlp.experts.");
        let gu = bank(gb, &format!("{e}gate_up_proj"))?;
        let dn = bank(gb, &format!("{e}down_proj"))?;
        let inter = c.moe_inter;
        let y =
            gb.g.add_node(Op::GroupedMatMul, vec![hn, gu, idx], f(&[rows, 2 * inter]));
        let ga = gb.g.narrow_(y, 1, 0, inter);
        let up = gb.g.narrow_(y, 1, inter, inter);
        let ga = gb.g.silu(ga);
        let act = gb.g.mul(ga, up);
        let out =
            gb.g.add_node(Op::GroupedMatMul, vec![act, dn, idx], f(&[rows, h]));
        let out = gb.g.mul(out, weight);
        x = residual(gb, out, x, &format!("{p}post_mlp_residual_scale"))?;
    }
    let mut xf = gb.rms(x, "model.norm.weight", c.eps)?;
    let out_rows = if all { rows } else { 1 };
    if !all {
        xf = gb.g.narrow_(xf, 0, rows - 1, 1);
    }
    let logits = gb.linear(xf, "model.embed_tokens.weight", out_rows)?;
    let mut outs = vec![logits];
    // Per layer: K, V, conv state, delayed value — in the order `step` reads.
    for layer in state_out.chunks(4) {
        let get = |tag: &str| layer.iter().find(|(t, _)| *t == tag).expect("state").1;
        outs.extend([get("k"), get("v"), get("conv"), get("vd")]);
    }
    gb.g.set_outputs(outs);
    Ok(())
}

/// An expert bank `[E, out, in]` as a `[E, in, out]` parameter for
/// [`Op::GroupedMatMul`] (`row @ bank[e]`).
fn bank(gb: &mut Gb, key: &str) -> Result<NodeId> {
    let (w, s) = gb.take(key)?;
    let (e, out, inn) = (s[0], s[1], s[2]);
    let mut t = vec![0f32; w.len()];
    for x in 0..e {
        for o in 0..out {
            for i in 0..inn {
                t[(x * inn + i) * out + o] = w[(x * out + o) * inn + i];
            }
        }
    }
    Ok(gb.constant(key, t, &[e, inn, out]))
}

/// Grouped-query attention of `rows` queries over `kv` keys plus an additive
/// key bias `[rows, kv]`.
#[allow(clippy::too_many_arguments)]
fn attention(
    gb: &mut Gb,
    q: NodeId,
    k: NodeId,
    v: NodeId,
    bias: NodeId,
    rows: usize,
    kv: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> NodeId {
    let grp = (nh / nkv) as i64;
    let (r, kv, nh, nkv, hd) = (rows as i64, kv as i64, nh as i64, nkv as i64, hd as i64);
    let q = gb.g.reshape_(q, vec![r, nh, hd]);
    let q = gb.g.transpose_(q, vec![1, 0, 2]);
    let q = gb.g.reshape_(q, vec![nkv, grp * r, hd]);
    let k = gb.g.reshape_(k, vec![kv, nkv, hd]);
    let k = gb.g.transpose_(k, vec![1, 2, 0]);
    let s = gb.g.mm(q, k);
    let scale = gb.shared(&format!("zaya.scale.{hd}"), &[1], || {
        vec![(hd as f32).powf(-0.5)]
    });
    let s = gb.g.mul(s, scale);
    let s = gb.g.reshape_(s, vec![nh, r, kv]);
    let s = gb.g.add(s, bias);
    let p = gb.g.sm(s, -1);
    let p = gb.g.reshape_(p, vec![nkv, grp * r, kv]);
    let v = gb.g.reshape_(v, vec![kv, nkv, hd]);
    let v = gb.g.transpose_(v, vec![1, 0, 2]);
    let o = gb.g.mm(p, v);
    let o = gb.g.reshape_(o, vec![nh, r, hd]);
    let o = gb.g.transpose_(o, vec![1, 0, 2]);
    gb.g.reshape_(o, vec![r, nh * hd])
}
