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

//! MusicCoCa, Magenta RT3's style model: text or audio → a 768-d embedding →
//! 12 RVQ tokens. Weights are read from the release's TFLite files
//! (`resources/musiccoca/*.tflite`); the networks run as RLX graphs.
//!
//! ```text
//! text:   "<sos> ids" (≤ 128) → table + positions → 12 × block → LN
//!         → attention pool (learned query, 12 × 256) → W_o → LN      → [768]
//! audio:  16 kHz, 10 s clips → pre-emphasis 0.97 → 400-sample periodic-Hann
//!         frames, hop 160 → |FFT 2048|² → 128 mel + 0.001 → log → 992 frames
//!         → 16 × 16 patches (62 × 8) → 12 × block → LN → attention pool → [768]
//! block:  x += W_o attn(LN x); x += W₂ gelu(W₁ LN x + b₁) + b₂
//!         attn: 12 heads × 64, q / 8, logits 50 · tanh(· / 50)
//! mapper: (text embedding e, Gaussian noise n) → 12 × 256 tokens of W_in n
//!         → 8 × block conditioned on [c ‖ c ‖ e] (c fixed, 128) by
//!         x̂ · (1 + s) + t, RMSNorm, RoPE, a sink key/value per head,
//!         logits 30 · tanh(· / 30) → W_out                               → [768]
//! tokens: L2-normalize → 12-level RVQ (1024 codes each)
//! ```
//!
//! The embedding of a prompt is the L2-normalized pool of its clips (audio)
//! or the text encoder output; `map_text` turns a text embedding into the
//! audio region of the space the generator was trained on (numpy's
//! `RandomState(seed).randn(768)` supplies the noise, so seeds match the
//! reference implementation).

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::sentencepiece::SentencePiece;
use rlx_core::weight_loader::WeightLoader;
use rlx_gemini_nano::{TensorInfo, TfliteModel};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_lfm3_audio::graph::{self, Gb, WeightStorage};
use rlx_runtime::{CompiledGraph, Device};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Embedding width.
pub const DIM: usize = 768;
/// RVQ levels of a style.
pub const LEVELS: usize = 12;
/// Audio sample rate.
pub const SAMPLE_RATE: usize = 16000;
/// Samples per audio clip (10 s).
pub const CLIP: usize = 160_000;
const TEXT_LEN: usize = 128;
const MEL_FRAMES: usize = 992;
const MELS: usize = 128;
const PATCHES: usize = 496;
const HEADS: usize = 12;
const HD: usize = 64;
const MASKED: f32 = -1e9;

/// Weights by name, served to [`Gb`].
struct MapLoader(HashMap<String, (Vec<f32>, Vec<usize>)>);

impl MapLoader {
    fn put(&mut self, key: &str, v: (Vec<f32>, Vec<usize>)) {
        self.0.insert(key.to_string(), v);
    }
}

impl WeightLoader for MapLoader {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.0
            .remove(key)
            .ok_or_else(|| anyhow!("musiccoca: no weight {key}"))
    }
    fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        bail!("musiccoca: {key}: transposed reads are not used")
    }
    fn remaining_keys(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }
}

/// One TFLite file.
struct Tfl(TfliteModel);

impl Tfl {
    fn open(path: &Path) -> Result<Self> {
        Ok(Self(
            TfliteModel::open(path).with_context(|| format!("opening {}", path.display()))?,
        ))
    }

    fn tensor(&self, sg: usize, i: i32) -> &TensorInfo {
        &self.0.subgraphs[sg].tensors[i as usize]
    }

    fn is_const(&self, sg: usize, i: i32) -> bool {
        i >= 0
            && self
                .0
                .buffer_bytes(self.tensor(sg, i).buffer)
                .is_ok_and(|b| !b.is_empty())
    }

    /// A constant f32 tensor and its shape.
    fn f32s(&self, sg: usize, i: i32) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = self.tensor(sg, i);
        let b = self.0.tensor_bytes(t)?;
        ensure!(b.len() == t.numel() * 4, "musiccoca: {} is not f32", t.name);
        let v = b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok((v, t.shape.iter().map(|&d| d as usize).collect()))
    }

    /// `(op name, inputs, outputs)` of a subgraph, in execution order.
    fn ops(&self, sg: usize) -> Vec<(String, Vec<i32>, Vec<i32>)> {
        self.0.subgraphs[sg]
            .operators
            .iter()
            .map(|o| {
                (
                    self.0.operator_codes[o.opcode_index as usize].name(),
                    o.inputs.clone(),
                    o.outputs.clone(),
                )
            })
            .collect()
    }

    /// Constant inputs of `op`-named ops whose shape is `shape`, in order.
    fn consts_of(&self, sg: usize, op: &str, shape: &[usize]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for (name, ins, _) in self.ops(sg) {
            if name != op {
                continue;
            }
            for &i in &ins {
                if self.is_const(sg, i) {
                    let (v, s) = self.f32s(sg, i)?;
                    if s == shape {
                        out.push(v);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Stacked per-layer variables of a loop body (`jax2tf_arg_N`), by N.
    fn stacked(&self, sg: usize) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
        let mut found: Vec<(u32, i32)> = Vec::new();
        for (i, t) in self.0.subgraphs[sg].tensors.iter().enumerate() {
            if let Some(rest) = t.name.strip_prefix("jax2tf_arg_") {
                let n: u32 = rest
                    .split('/')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| anyhow!("musiccoca: tensor name {}", t.name))?;
                if self.is_const(sg, i as i32) {
                    found.push((n, i as i32));
                }
            }
        }
        found.sort();
        found.iter().map(|&(_, i)| self.f32s(sg, i)).collect()
    }
}

/// `[out, in]` (TFLite FULLY_CONNECTED) → `[in, out]`.
fn transpose2(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = w[r * cols + c];
        }
    }
    t
}

/// Row `l` of a stacked `[L, …]` variable.
fn layer(v: &(Vec<f32>, Vec<usize>), l: usize) -> (Vec<f32>, Vec<usize>) {
    let n: usize = v.1[1..].iter().product();
    (v.0[l * n..(l + 1) * n].to_vec(), v.1[1..].to_vec())
}

fn param(gb: &mut Gb, key: &str, shape: &[usize]) -> Result<NodeId> {
    let (v, _) = gb.take(key)?;
    ensure!(
        v.len() == shape.iter().product::<usize>(),
        "musiccoca: {key} has {} values, want {shape:?}",
        v.len()
    );
    Ok(gb.constant(key, v, shape))
}

fn scalar(gb: &mut Gb, v: f32) -> NodeId {
    gb.shared(&format!("mc.s{}", v.to_bits()), &[1], || vec![v])
}

/// `x @ W + b` with `W` stored `[in, out]`.
fn dense(gb: &mut Gb, x: NodeId, key: &str, din: usize, dout: usize, bias: bool) -> Result<NodeId> {
    let w = param(gb, &format!("{key}.w"), &[din, dout])?;
    let y = gb.g.mm(x, w);
    if !bias {
        return Ok(y);
    }
    let b = param(gb, &format!("{key}.b"), &[1, dout])?;
    Ok(gb.g.add(y, b))
}

fn layer_norm(gb: &mut Gb, x: NodeId, key: &str) -> Result<NodeId> {
    let s = param(gb, &format!("{key}.s"), &[DIM])?;
    let b = param(gb, &format!("{key}.b"), &[DIM])?;
    let shape = gb.g.shape(x).clone();
    Ok(gb.g.layer_norm(x, s, b, -1, 1e-6, shape))
}

/// `[n, H·h]` → `[H, n, h]`.
fn heads(gb: &mut Gb, x: NodeId, n: usize, h: usize, hd: usize) -> NodeId {
    let x = gb.g.reshape_(x, vec![n as i64, h as i64, hd as i64]);
    gb.g.transpose_(x, vec![1, 0, 2])
}

/// `[H, n, h]` → `[n, H·h]`.
fn merge(gb: &mut Gb, x: NodeId, n: usize, h: usize, hd: usize) -> NodeId {
    let x = gb.g.transpose_(x, vec![1, 0, 2]);
    gb.g.reshape_(x, vec![n as i64, (h * hd) as i64])
}

fn cap(gb: &mut Gb, x: NodeId, c: f32) -> NodeId {
    let inv = scalar(gb, 1.0 / c);
    let c = scalar(gb, c);
    let x = gb.g.mul(x, inv);
    let x = gb.g.tanh(x);
    gb.g.mul(x, c)
}

/// The encoders' block (pre-LN, 12 × 64 heads, capped logits, GELU FFN).
fn encoder_block(
    gb: &mut Gb,
    x: NodeId,
    p: &str,
    n: usize,
    mask: Option<NodeId>,
) -> Result<NodeId> {
    let h = layer_norm(gb, x, &format!("{p}.ln1"))?;
    let q = dense(gb, h, &format!("{p}.q"), DIM, DIM, true)?;
    let k = dense(gb, h, &format!("{p}.k"), DIM, DIM, true)?;
    let v = dense(gb, h, &format!("{p}.v"), DIM, DIM, true)?;
    let q = heads(gb, q, n, HEADS, HD);
    let k = heads(gb, k, n, HEADS, HD);
    let k = gb.g.transpose_(k, vec![0, 2, 1]);
    let v = heads(gb, v, n, HEADS, HD);
    let s = gb.g.mm(q, k);
    let s = cap(gb, s, 50.0);
    let s = match mask {
        Some(m) => gb.g.add(s, m),
        None => s,
    };
    let p_ = gb.g.sm(s, -1);
    let o = gb.g.mm(p_, v);
    let o = merge(gb, o, n, HEADS, HD);
    let o = dense(gb, o, &format!("{p}.o"), DIM, DIM, true)?;
    let x = gb.g.add(x, o);
    let h = layer_norm(gb, x, &format!("{p}.ln2"))?;
    let h = dense(gb, h, &format!("{p}.f1"), DIM, 4 * DIM, true)?;
    let h = gb.g.gelu(h);
    let h = dense(gb, h, &format!("{p}.f2"), 4 * DIM, DIM, true)?;
    Ok(gb.g.add(x, h))
}

/// Exit LN + attention pooling (a learned query per head, 12 × 256) + LN.
fn pool(gb: &mut Gb, x: NodeId, n: usize, mask: Option<NodeId>) -> Result<NodeId> {
    let (ph, phd) = (12, 256);
    let x = layer_norm(gb, x, "exit_ln")?;
    let k = dense(gb, x, "pool.k", DIM, ph * phd, true)?;
    let v = dense(gb, x, "pool.v", DIM, ph * phd, true)?;
    let q = param(gb, "pool.query", &[ph, 1, phd])?;
    let k = heads(gb, k, n, ph, phd);
    let k = gb.g.transpose_(k, vec![0, 2, 1]);
    let s = gb.g.mm(q, k);
    let s = match mask {
        Some(m) => gb.g.add(s, m),
        None => s,
    };
    let p = gb.g.sm(s, -1);
    let v = heads(gb, v, n, ph, phd);
    let o = gb.g.mm(p, v);
    let o = merge(gb, o, 1, ph, phd);
    let o = dense(gb, o, "pool.o", ph * phd, DIM, true)?;
    layer_norm(gb, o, "pool_ln")
}

/// Exit LN, pooling and its LN, shared by the two encoder files.
fn pool_weights(t: &Tfl, w: &mut MapLoader, lns: &[Vec<f32>], adds: &[Vec<f32>]) -> Result<()> {
    let n = lns.len();
    ensure!(
        n >= 2 && adds.len() == n,
        "musiccoca: layer norms {n}/{}",
        adds.len()
    );
    w.put("exit_ln.s", (lns[n - 2].clone(), vec![DIM]));
    w.put("exit_ln.b", (adds[n - 2].clone(), vec![DIM]));
    w.put("pool_ln.s", (lns[n - 1].clone(), vec![DIM]));
    w.put("pool_ln.b", (adds[n - 1].clone(), vec![DIM]));
    let q = t.consts_of(0, "BATCH_MATMUL", &[1, 12, 1, 256])?;
    let q = q.into_iter().next().context("musiccoca: pooling query")?;
    w.put("pool.query", (q, vec![12, 1, 256]));
    Ok(())
}

/// The `FULLY_CONNECTED` weights of subgraph 0, as `(output name, W [in, out], b)`.
fn fcs(t: &Tfl) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>> {
    let mut out = Vec::new();
    for (name, ins, outs) in t.ops(0) {
        if name != "FULLY_CONNECTED" || !t.is_const(0, ins[1]) {
            continue;
        }
        let (w, s) = t.f32s(0, ins[1])?;
        let b = if ins.len() > 2 && t.is_const(0, ins[2]) {
            t.f32s(0, ins[2])?.0
        } else {
            Vec::new()
        };
        out.push((
            t.tensor(0, outs[0]).name.clone(),
            transpose2(&w, s[0], s[1]),
            b,
        ));
    }
    Ok(out)
}

fn text_weights(t: &Tfl) -> Result<(MapLoader, Vec<f32>, Vec<f32>)> {
    let mut w = MapLoader(HashMap::new());
    let mut table = None;
    let mut pos = None;
    for (name, ins, _) in t.ops(0) {
        if name == "EMBEDDING_LOOKUP" {
            table = Some(t.f32s(0, ins[1])?.0);
        }
        if name == "ADD" && pos.is_none() && t.is_const(0, ins[1]) {
            let (v, s) = t.f32s(0, ins[1])?;
            if s == [1, TEXT_LEN, DIM] {
                pos = Some(v);
            }
        }
    }
    let table = table.context("musiccoca: text token table")?;
    let pos = pos.context("musiccoca: text positions")?;
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (full, wt, b) in fcs(t)? {
        // Fused names list every folded op; the last one is the output's.
        let name = full.rsplit(';').next().unwrap_or(&full);
        let role = if name.contains("pooler") {
            if name.contains("/key/") {
                "pool.k"
            } else if name.contains("/value/") {
                "pool.v"
            } else {
                "pool.o"
            }
        } else if name.contains("ffn_layer1") {
            "f1"
        } else if name.contains("ffn_layer2") {
            "f2"
        } else if name.contains("/key/") {
            "k"
        } else if name.contains("/value/") {
            "v"
        } else if name.contains("query") {
            "q"
        } else if name.contains("/post/") {
            "o"
        } else {
            bail!("musiccoca: unrecognized text projection {name}")
        };
        let (din, dout) = (wt.len() / b.len(), b.len());
        let key = if role.starts_with("pool") {
            role.to_string()
        } else {
            let c = counts.entry(role).or_default();
            *c += 1;
            format!("l{}.{role}", *c - 1)
        };
        w.put(&format!("{key}.w"), (wt, vec![din, dout]));
        w.put(&format!("{key}.b"), (b, vec![dout]));
    }
    ensure!(
        counts.values().all(|&c| c == 12),
        "musiccoca: text layers {counts:?}"
    );
    let lns = t.consts_of(0, "MUL", &[1, 1, DIM])?;
    let adds = t.consts_of(0, "ADD", &[1, 1, DIM])?;
    ensure!(lns.len() == 26, "musiccoca: text layer norms {}", lns.len());
    for l in 0..12 {
        for (j, which) in ["ln1", "ln2"].iter().enumerate() {
            w.put(
                &format!("l{l}.{which}.s"),
                (lns[2 * l + j].clone(), vec![DIM]),
            );
            w.put(
                &format!("l{l}.{which}.b"),
                (adds[2 * l + j].clone(), vec![DIM]),
            );
        }
    }
    pool_weights(t, &mut w, &lns, &adds)?;
    Ok((w, table, pos))
}

fn music_weights(t: &Tfl) -> Result<(MapLoader, Vec<f32>)> {
    let mut w = MapLoader(HashMap::new());
    let mut posb = None;
    for (name, ins, _) in t.ops(0) {
        if name == "ADD" && t.is_const(0, ins[1]) {
            let (v, s) = t.f32s(0, ins[1])?;
            if s == [1, PATCHES, DIM] {
                posb = Some(v);
            }
        }
    }
    let posb = posb.context("musiccoca: patch positions")?;
    let fc = fcs(t)?;
    ensure!(fc.len() == 4, "musiccoca: music projections {}", fc.len());
    w.put("patch.w", (fc[0].1.clone(), vec![256, DIM]));
    for (key, (_, wt, b)) in ["pool.k", "pool.v", "pool.o"].iter().zip(&fc[1..]) {
        let (din, dout) = (wt.len() / b.len(), b.len());
        w.put(&format!("{key}.w"), (wt.clone(), vec![din, dout]));
        w.put(&format!("{key}.b"), (b.clone(), vec![dout]));
    }
    // Loop body: Praxis variables in name order.
    let body =
        t.0.subgraphs
            .iter()
            .position(|s| s.name.ends_with("while_body"))
            .context("musiccoca: music encoder loop body")?;
    let v = t.stacked(body)?;
    ensure!(
        v.len() == 16,
        "musiccoca: music layer variables {}",
        v.len()
    );
    let one = |x: (Vec<f32>, Vec<usize>)| (x.0.iter().map(|a| a + 1.0).collect(), x.1);
    for l in 0..12 {
        let p = format!("l{l}");
        w.put(&format!("{p}.f1.b"), layer(&v[0], l));
        w.put(&format!("{p}.f1.w"), layer(&v[1], l));
        w.put(&format!("{p}.f2.b"), layer(&v[2], l));
        w.put(&format!("{p}.f2.w"), layer(&v[3], l));
        w.put(&format!("{p}.ln2.b"), layer(&v[4], l));
        w.put(&format!("{p}.ln2.s"), one(layer(&v[5], l)));
        w.put(&format!("{p}.ln1.b"), layer(&v[6], l));
        w.put(&format!("{p}.ln1.s"), one(layer(&v[7], l)));
        w.put(&format!("{p}.k.b"), layer(&v[8], l));
        w.put(&format!("{p}.k.w"), layer(&v[9], l));
        w.put(&format!("{p}.o.b"), layer(&v[10], l));
        // post: `[d, N, h]`, applied as `· Wᵀ`.
        let (o, _) = layer(&v[11], l);
        w.put(
            &format!("{p}.o.w"),
            (transpose2(&o, DIM, DIM), vec![DIM, DIM]),
        );
        // q / 8 folded into the projection, as the release's text encoder does.
        let (qb, s) = layer(&v[12], l);
        w.put(
            &format!("{p}.q.b"),
            (qb.iter().map(|x| x / 8.0).collect(), s),
        );
        let (qw, s) = layer(&v[13], l);
        w.put(
            &format!("{p}.q.w"),
            (qw.iter().map(|x| x / 8.0).collect(), s),
        );
        w.put(&format!("{p}.v.b"), layer(&v[14], l));
        w.put(&format!("{p}.v.w"), layer(&v[15], l));
    }
    let lns = t.consts_of(0, "MUL", &[1, 1, DIM])?;
    let adds = t.consts_of(0, "ADD", &[1, 1, DIM])?;
    pool_weights(t, &mut w, &lns, &adds)?;
    Ok((w, posb))
}

fn mapper_weights(t: &Tfl) -> Result<(MapLoader, Vec<f32>, Vec<f32>)> {
    let mut w = MapLoader(HashMap::new());
    let fc = fcs(t)?;
    ensure!(fc.len() == 2, "musiccoca: mapper projections {}", fc.len());
    w.put("in.w", (fc[0].1.clone(), vec![DIM, 3072]));
    w.put("in.b", (fc[0].2.clone(), vec![3072]));
    w.put("out.w", (fc[1].1.clone(), vec![3072, DIM]));
    w.put("out.b", (fc[1].2.clone(), vec![DIM]));
    let c = t
        .consts_of(0, "CONCATENATION", &[1, 1, 128])?
        .into_iter()
        .next()
        .context("musiccoca: mapper condition prefix")?;
    let body =
        t.0.subgraphs
            .iter()
            .position(|s| s.name.ends_with("while_body"))
            .context("musiccoca: mapper loop body")?;
    let v = t.stacked(body)?;
    ensure!(
        v.len() == 14,
        "musiccoca: mapper layer variables {}",
        v.len()
    );
    let freqs = t
        .consts_of(body, "MUL", &[1, 1, 1, 32])?
        .into_iter()
        .next()
        .context("musiccoca: mapper RoPE frequencies")?;
    for l in 0..8 {
        let p = format!("l{l}");
        w.put(&format!("{p}.ca.b"), layer(&v[0], l));
        w.put(&format!("{p}.ca.w"), layer(&v[1], l));
        w.put(&format!("{p}.rms1"), layer(&v[2], l));
        w.put(&format!("{p}.qkv.w"), layer(&v[3], l));
        w.put(&format!("{p}.sink_k"), layer(&v[4], l));
        w.put(&format!("{p}.sink_v"), layer(&v[5], l));
        let (o, _) = layer(&v[6], l);
        w.put(
            &format!("{p}.o.w"),
            (transpose2(&o, 256, 512), vec![512, 256]),
        );
        w.put(&format!("{p}.cf.b"), layer(&v[7], l));
        w.put(&format!("{p}.cf.w"), layer(&v[8], l));
        w.put(&format!("{p}.f1.b"), layer(&v[9], l));
        w.put(&format!("{p}.f1.w"), layer(&v[10], l));
        w.put(&format!("{p}.f2.b"), layer(&v[11], l));
        w.put(&format!("{p}.f2.w"), layer(&v[12], l));
        w.put(&format!("{p}.rms2"), layer(&v[13], l));
    }
    let mut cond = c.clone();
    cond.extend_from_slice(&c);
    Ok((w, cond, freqs))
}

fn build_text(gb: &mut Gb) -> Result<()> {
    let mut x = gb.input("x", &[TEXT_LEN, DIM]);
    let mask = gb.input("mask", &[1, 1, TEXT_LEN]);
    for l in 0..12 {
        x = encoder_block(gb, x, &format!("l{l}"), TEXT_LEN, Some(mask))?;
    }
    let y = pool(gb, x, TEXT_LEN, Some(mask))?;
    gb.g.set_outputs(vec![y]);
    Ok(())
}

fn build_music(gb: &mut Gb, posb: Vec<f32>) -> Result<()> {
    let x = gb.input("patches", &[PATCHES, 256]);
    let mut x = dense(gb, x, "patch", 256, DIM, false)?;
    let p = gb.constant("patch.pos", posb, &[PATCHES, DIM]);
    x = gb.g.add(x, p);
    for l in 0..12 {
        x = encoder_block(gb, x, &format!("l{l}"), PATCHES, None)?;
    }
    let y = pool(gb, x, PATCHES, None)?;
    gb.g.set_outputs(vec![y]);
    Ok(())
}

/// Modulation `x̂ · (1 + s) + t` with `[s ‖ t] = cond W + b`.
fn modulate(gb: &mut Gb, x: NodeId, cond: NodeId, key: &str) -> Result<NodeId> {
    let w = param(gb, &format!("{key}.w"), &[1024, 512])?;
    let b = param(gb, &format!("{key}.b"), &[1, 512])?;
    let m = gb.g.mm(cond, w);
    let m = gb.g.add(m, b);
    let s = gb.g.narrow_(m, 1, 0, 256);
    let t = gb.g.narrow_(m, 1, 256, 256);
    let one = scalar(gb, 1.0);
    let s = gb.g.add(s, one);
    let x = gb.g.mul(x, s);
    Ok(gb.g.add(x, t))
}

fn build_mapper(gb: &mut Gb) -> Result<()> {
    const N: usize = 12;
    const W: usize = 256;
    const H: usize = 8;
    let noise = gb.input("noise", &[1, DIM]);
    let cond = gb.input("cond", &[1, 1024]);
    let cos = gb.input("cos", &[N, 32]);
    let sin = gb.input("sin", &[N, 32]);
    let x = dense(gb, noise, "in", DIM, N * W, true)?;
    let mut x = gb.g.reshape_(x, vec![N as i64, W as i64]);
    for l in 0..8 {
        let p = format!("l{l}");
        let h = gb.rms(x, &format!("{p}.rms1"), 1e-6)?;
        let h = modulate(gb, h, cond, &format!("{p}.ca"))?;
        let qkv = param(gb, &format!("{p}.qkv.w"), &[W, 3 * H * HD])?;
        let qkv = gb.g.mm(h, qkv);
        let q = gb.g.narrow_(qkv, 1, 0, H * HD);
        let k = gb.g.narrow_(qkv, 1, H * HD, H * HD);
        let v = gb.g.narrow_(qkv, 1, 2 * H * HD, H * HD);
        let q = gb.g.rope(q, cos, sin, HD);
        let k = gb.g.rope(k, cos, sin, HD);
        let q = heads(gb, q, N, H, HD); // [H, N, h]
        let k = heads(gb, k, N, H, HD);
        let v = heads(gb, v, N, H, HD);
        // The sink logit uses the unscaled query.
        let sk = param(gb, &format!("{p}.sink_k"), &[H, HD, 1])?;
        let sl = gb.g.mm(q, sk); // [H, N, 1]
        let sl = cap(gb, sl, 30.0);
        let eighth = scalar(gb, 0.125);
        let qs = gb.g.mul(q, eighth);
        let kt = gb.g.transpose_(k, vec![0, 2, 1]);
        let s = gb.g.mm(qs, kt);
        let s = cap(gb, s, 30.0);
        let s = gb.g.concat_(vec![sl, s], 2);
        let pr = gb.g.sm(s, -1);
        let sv = param(gb, &format!("{p}.sink_v"), &[H, 1, HD])?;
        let vv = gb.g.concat_(vec![sv, v], 1);
        let o = gb.g.mm(pr, vv);
        let o = merge(gb, o, N, H, HD);
        let o = dense(gb, o, &format!("{p}.o"), H * HD, W, false)?;
        x = gb.g.add(x, o);
        let h = gb.rms(x, &format!("{p}.rms2"), 1e-6)?;
        let h = modulate(gb, h, cond, &format!("{p}.cf"))?;
        let h = dense(gb, h, &format!("{p}.f1"), W, 4 * W, true)?;
        let h = gb.g.gelu_approx(h);
        let h = dense(gb, h, &format!("{p}.f2"), 4 * W, W, true)?;
        x = gb.g.add(x, h);
    }
    let x = gb.g.reshape_(x, vec![1, (N * W) as i64]);
    let y = dense(gb, x, "out", N * W, DIM, true)?;
    gb.g.set_outputs(vec![y]);
    Ok(())
}

/// The audio front end's constants.
struct Frontend {
    window: Vec<f32>,
    /// `[1025, 128]`, zero DC row first.
    mel: Vec<f32>,
    floor: Vec<f32>,
    preemph: f32,
}

impl Frontend {
    fn read(t: &Tfl) -> Result<Self> {
        let window = t
            .consts_of(0, "MUL", &[400])?
            .into_iter()
            .next()
            .context("musiccoca: window")?;
        let mel = t
            .consts_of(0, "PAD", &[1024, 128])?
            .into_iter()
            .next()
            .context("musiccoca: mel matrix")?;
        let mut m = vec![0f32; 128];
        m.extend_from_slice(&mel);
        let floor = t
            .consts_of(0, "FULLY_CONNECTED", &[128])?
            .into_iter()
            .next()
            .context("musiccoca: mel floor")?;
        let preemph = t
            .consts_of(0, "MUL", &[])?
            .into_iter()
            .next()
            .and_then(|v| v.first().copied())
            .context("musiccoca: pre-emphasis")?;
        Ok(Self {
            window,
            mel: m,
            floor,
            preemph,
        })
    }

    /// Log-mel `[992, 128]` of one 10 s, 16 kHz clip.
    fn log_mel(&self, clip: &[f32]) -> Vec<f32> {
        const FFT: usize = 2048;
        const BINS: usize = FFT / 2 + 1;
        let mut y = vec![0f32; CLIP];
        for i in 0..CLIP {
            let prev = if i == 0 { 0.0 } else { clip[i - 1] };
            y[i] = clip[i] - self.preemph * prev;
        }
        let (cos, sin): (Vec<f64>, Vec<f64>) = (0..FFT)
            .map(|j| {
                let a = 2.0 * std::f64::consts::PI * j as f64 / FFT as f64;
                (a.cos(), a.sin())
            })
            .unzip();
        let mut out = vec![0f32; MEL_FRAMES * MELS];
        let mut frame = [0f64; 400];
        let mut power = vec![0f32; BINS];
        for t in 0..MEL_FRAMES {
            for (j, f) in frame.iter_mut().enumerate() {
                *f = (y[t * 160 + j] * self.window[j]) as f64;
            }
            for (k, p) in power.iter_mut().enumerate() {
                let (mut re, mut im) = (0f64, 0f64);
                for (j, &f) in frame.iter().enumerate() {
                    let i = (k * j) % FFT;
                    re += f * cos[i];
                    im -= f * sin[i];
                }
                let a = (re * re + im * im).sqrt() as f32;
                *p = a * a;
            }
            for m in 0..MELS {
                let mut acc = 0f32;
                for (k, &p) in power.iter().enumerate() {
                    acc += p * self.mel[k * MELS + m];
                }
                out[t * MELS + m] = (acc + self.floor[m]).ln();
            }
        }
        out
    }
}

/// The 12-level quantizer: `argmin ‖r‖² + W r + b` per level.
struct Rvq {
    /// Per level: `W [1024, 768]` (−2 · codebook), `b [1024]` (‖c‖²).
    levels: Vec<(Vec<f32>, Vec<f32>)>,
    codebooks: Vec<Vec<f32>>,
}

impl Rvq {
    fn read(t: &Tfl) -> Result<Self> {
        let mut levels = Vec::new();
        let mut codebooks = Vec::new();
        for (name, ins, _) in t.ops(0) {
            match name.as_str() {
                "FULLY_CONNECTED" => {
                    levels.push((t.f32s(0, ins[1])?.0, t.f32s(0, ins[2])?.0));
                }
                "GATHER" => codebooks.push(t.f32s(0, ins[0])?.0),
                _ => {}
            }
        }
        ensure!(
            levels.len() == LEVELS && codebooks.len() == LEVELS - 1,
            "musiccoca: quantizer has {} / {} levels",
            levels.len(),
            codebooks.len()
        );
        Ok(Self { levels, codebooks })
    }

    fn tokens(&self, x: &[f32]) -> [u32; LEVELS] {
        let mut r = x.to_vec();
        let mut out = [0u32; LEVELS];
        for (l, (w, b)) in self.levels.iter().enumerate() {
            let n2: f32 = r.iter().map(|v| v * v).sum();
            let mut best = (f32::INFINITY, 0usize);
            for (c, row) in w.chunks(DIM).enumerate() {
                let d = row.iter().zip(&r).map(|(a, v)| a * v).sum::<f32>() + b[c] + n2;
                if d < best.0 {
                    best = (d, c);
                }
            }
            out[l] = best.1 as u32;
            if let Some(cb) = self.codebooks.get(l) {
                for (v, c) in r.iter_mut().zip(&cb[best.1 * DIM..(best.1 + 1) * DIM]) {
                    *v -= c;
                }
            }
        }
        out
    }
}

/// numpy's legacy `RandomState(seed).randn(n)` (MT19937 + polar Box–Muller).
pub fn numpy_randn(seed: u32, n: usize) -> Vec<f32> {
    let mut mt = [0u32; 624];
    mt[0] = seed;
    for i in 1..624 {
        mt[i] = 1812433253u32
            .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
            .wrapping_add(i as u32);
    }
    let mut idx = 624usize;
    let mut next = move || -> u32 {
        if idx >= 624 {
            for i in 0..624 {
                let y = (mt[i] & 0x8000_0000) | (mt[(i + 1) % 624] & 0x7fff_ffff);
                mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            idx = 0;
        }
        let mut y = mt[idx];
        idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    };
    let mut double = move || -> f64 {
        let a = (next() >> 5) as f64;
        let b = (next() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    };
    let mut out = Vec::with_capacity(n);
    let mut cached: Option<f64> = None;
    while out.len() < n {
        if let Some(g) = cached.take() {
            out.push(g as f32);
            continue;
        }
        let (x1, x2, r2) = loop {
            let x1 = 2.0 * double() - 1.0;
            let x2 = 2.0 * double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                break (x1, x2, r2);
            }
        };
        let f = (-2.0 * r2.ln() / r2).sqrt();
        cached = Some(f * x1);
        out.push((f * x2) as f32);
    }
    out
}

fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// MusicCoCa: style embeddings and tokens.
pub struct MusicCoCa {
    dir: PathBuf,
    device: Device,
    sp: SentencePiece,
    frontend: Frontend,
    rvq: Rvq,
    text: Option<(CompiledGraph, Vec<f32>, Vec<f32>)>,
    music: Option<CompiledGraph>,
    mapper: Option<(CompiledGraph, Vec<f32>, Vec<f32>)>,
}

impl MusicCoCa {
    /// `dir` is `resources/musiccoca`. Networks compile on first use.
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        Ok(Self {
            dir: dir.to_path_buf(),
            device,
            sp: SentencePiece::open(dir.join("spm.model"))?,
            frontend: Frontend::read(&Tfl::open(&dir.join("audio_preprocessor.tflite"))?)?,
            rvq: Rvq::read(&Tfl::open(&dir.join("pretrained_vector_quantizer.tflite"))?)?,
            text: None,
            music: None,
            mapper: None,
        })
    }

    /// Token ids and paddings (`<sos>` = 1, lower-cased text, ≤ 128).
    pub fn text_ids(&self, text: &str) -> (Vec<i32>, usize) {
        let mut ids = vec![1i32];
        ids.extend(
            self.sp
                .encode(&text.to_lowercase())
                .into_iter()
                .take(TEXT_LEN - 1)
                .map(|i| i as i32),
        );
        let n = ids.len();
        ids.resize(TEXT_LEN, 0);
        (ids, n)
    }

    fn compile(
        &self,
        w: &mut MapLoader,
        name: &str,
        build: impl FnOnce(&mut Gb) -> Result<()>,
    ) -> Result<CompiledGraph> {
        let mut gb =
            Gb::new(name, w, WeightStorage::F32).dense_only(graph::dense_only(self.device));
        build(&mut gb)?;
        graph::compile(gb, self.device, &self.dir.join(format!("{name}.tflite")))
    }

    /// Text encoder output (not normalized).
    pub fn text_raw(&mut self, text: &str) -> Result<Vec<f32>> {
        if self.text.is_none() {
            let (mut w, table, pos) =
                text_weights(&Tfl::open(&self.dir.join("text_encoder.tflite"))?)?;
            let g = self.compile(&mut w, "text_encoder", build_text)?;
            self.text = Some((g, table, pos));
        }
        let (ids, n) = self.text_ids(text);
        let (g, table, pos) = self.text.as_mut().expect("compiled above");
        let mut x = pos.clone();
        for (t, &id) in ids.iter().enumerate() {
            let row = &table[id as usize * DIM..(id as usize + 1) * DIM];
            x[t * DIM..(t + 1) * DIM]
                .iter_mut()
                .zip(row)
                .for_each(|(a, b)| *a += b);
        }
        let mask: Vec<f32> = (0..TEXT_LEN)
            .map(|t| if t < n { 0.0 } else { MASKED })
            .collect();
        first(g.run(&[("x", &x), ("mask", &mask)]))
    }

    /// Log-mel features `[992, 128]` of a 10 s, 16 kHz mono clip.
    pub fn log_mel(&self, clip: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            clip.len() == CLIP,
            "musiccoca: clips are {CLIP} samples, got {}",
            clip.len()
        );
        Ok(self.frontend.log_mel(clip))
    }

    /// Music encoder output (not normalized) of log-mel features.
    pub fn music_raw(&mut self, mel: &[f32]) -> Result<Vec<f32>> {
        if self.music.is_none() {
            let (mut w, posb) = music_weights(&Tfl::open(&self.dir.join("music_encoder.tflite"))?)?;
            let g = self.compile(&mut w, "music_encoder", |gb| build_music(gb, posb))?;
            self.music = Some(g);
        }
        // [992, 128] → 62 × 8 patches of 16 frames × 16 mels.
        let mut p = vec![0f32; PATCHES * 256];
        for a in 0..62 {
            for b in 0..8 {
                for i in 0..16 {
                    for j in 0..16 {
                        p[(a * 8 + b) * 256 + i * 16 + j] = mel[(a * 16 + i) * MELS + b * 16 + j];
                    }
                }
            }
        }
        let g = self.music.as_mut().expect("compiled above");
        first(g.run(&[("patches", &p)]))
    }

    /// Mapper output (not normalized) for a text embedding and noise.
    pub fn mapper_raw(&mut self, text_raw: &[f32], noise: &[f32]) -> Result<Vec<f32>> {
        if self.mapper.is_none() {
            let (mut w, cond, freqs) =
                mapper_weights(&Tfl::open(&self.dir.join("mapper.tflite"))?)?;
            let g = self.compile(&mut w, "mapper", build_mapper)?;
            let (mut cos, mut sin) = (Vec::new(), Vec::new());
            for pos in 0..12 {
                for &f in &freqs {
                    let a = pos as f32 * f;
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
            let mut tables = cos;
            tables.extend(sin);
            self.mapper = Some((g, cond, tables));
        }
        let (g, cond, tables) = self.mapper.as_mut().expect("compiled above");
        let mut c = cond.clone();
        c.extend_from_slice(text_raw);
        let (cos, sin) = tables.split_at(12 * 32);
        first(g.run(&[("noise", noise), ("cond", &c), ("cos", cos), ("sin", sin)]))
    }

    /// L2-normalized style embedding of a text prompt; `mapper_seed` maps it
    /// into the audio region (as `use_mapper=True, seed=…` upstream).
    pub fn embed_text(&mut self, text: &str, mapper_seed: Option<u32>) -> Result<Vec<f32>> {
        let mut e = self.text_raw(text)?;
        if let Some(seed) = mapper_seed {
            let noise = numpy_randn(seed, DIM);
            e = self.mapper_raw(&e, &noise)?;
        }
        l2_normalize(&mut e);
        Ok(e)
    }

    /// L2-normalized style embedding of 16 kHz mono audio: the mean over its
    /// 10 s clips (the last one zero-padded).
    pub fn embed_audio(&mut self, wave: &[f32]) -> Result<Vec<f32>> {
        ensure!(!wave.is_empty(), "musiccoca: empty audio");
        let mut acc = vec![0f32; DIM];
        let mut n = 0usize;
        for chunk in wave.chunks(CLIP) {
            let mut clip = chunk.to_vec();
            clip.resize(CLIP, 0.0);
            let mel = self.log_mel(&clip)?;
            let e = self.music_raw(&mel)?;
            acc.iter_mut().zip(&e).for_each(|(a, b)| *a += b);
            n += 1;
        }
        acc.iter_mut().for_each(|a| *a /= n as f32);
        l2_normalize(&mut acc);
        Ok(acc)
    }

    /// The 12 RVQ tokens of an embedding (normalized first).
    pub fn tokenize(&self, embedding: &[f32]) -> Result<[u32; LEVELS]> {
        ensure!(embedding.len() == DIM, "musiccoca: embeddings are {DIM}-d");
        let mut e = embedding.to_vec();
        l2_normalize(&mut e);
        Ok(self.rvq.tokens(&e))
    }
}

fn first(v: Vec<Vec<f32>>) -> Result<Vec<f32>> {
    v.into_iter()
        .next()
        .ok_or_else(|| anyhow!("musiccoca: graph produced nothing"))
}
