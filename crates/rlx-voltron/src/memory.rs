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

//! The n-gram memory as an [`LmExtension`]: `VoltronNgramPLE.extra`, added
//! to the residual after its layer.
//!
//! Per module and position, with `h` the layer's output and `e` the gathered
//! n-gram embedding (host side):
//!
//! ```text
//! k = rms(e·Wkᵀ)·gk     v = e·Wvᵀ     q = rms(h)·gq
//! r = Σ(k·q) / √H       α = σ(sign(r)·√max(|r|, 1e-6)) · σ(rms(h)·gd · wd + bd)
//! g = α·v               (0 at pad tokens)
//! h ← h + silu(Σⱼ wⱼ ⊙ g[t − (K−1−j)·d])      (depthwise, causal, dilation d)
//! ```
//!
//! The convolution's last `(K−1)·d` inputs are carried between steps as graph
//! state; the token history the hash needs is carried on the host.

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_lfm3_audio::LmExtension;
use rlx_lfm3_audio::graph::Gb;
use rlx_lfm3_audio::trunk::StateOut;
use rlx_torch_ckpt::PtModel;
use std::path::Path;

use crate::{NgramHash, NgramSpec, read_manifest};

/// The small per-module weights (`dense_meta.pt`), host f32.
struct Dense {
    /// `[embed_dim, hidden]` (transposed for `e @ W`).
    key: Vec<f32>,
    value: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    /// `[kernel][hidden]`: tap `j` of every channel.
    conv: Vec<Vec<f32>>,
    domain_norm: Vec<f32>,
    /// `[hidden, 1]`.
    domain_w: Vec<f32>,
    domain_b: f32,
}

struct Module {
    spec: NgramSpec,
    hash: NgramHash,
    table: PtModel,
    dense: Dense,
    /// The last `ngram_size − 1` tokens fed.
    hist: Vec<u32>,
}

/// Voltron's conditional n-gram memory.
pub struct NgramMemory {
    modules: Vec<Module>,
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

impl NgramMemory {
    /// `ngram_mmap/` as `voltron_ngram.save_ngram_mmap_dir` writes it:
    /// `manifest.json`, `dense_meta.pt` and `layer_{m}_embed.pt`.
    pub fn open(dir: &Path) -> Result<Self> {
        let specs = read_manifest(dir)?;
        let dense = PtModel::open(&dir.join("dense_meta.pt"))?;
        let mut modules = Vec::new();
        for (m, spec) in specs.into_iter().enumerate() {
            let (h, e, k) = (spec.hidden_size, spec.embed_dim, spec.conv_kernel);
            let take = |name: &str, want: &[usize]| -> Result<Vec<f32>> {
                let key = format!("dense_state_dicts.{m}.{name}");
                let t = dense
                    .tensor(&key)
                    .with_context(|| format!("voltron: {key}"))?;
                if t.shape != want {
                    bail!("voltron: {key} is {:?}, expected {want:?}", t.shape);
                }
                Ok(t.data)
            };
            let conv = take("conv.weight", &[h, 1, k])?;
            let (domain_norm, domain_w, domain_b) = if spec.use_domain_gate {
                (
                    take("domain_norm.weight", &[h])?,
                    take("domain_gate.weight", &[1, h])?,
                    take("domain_gate.bias", &[1])?[0],
                )
            } else {
                (Vec::new(), Vec::new(), 0.0)
            };
            let d = Dense {
                key: transpose(&take("key_proj.weight", &[h, e])?, h, e),
                value: transpose(&take("value_proj.weight", &[h, e])?, h, e),
                norm_key: take("norm_key.weight", &[h])?,
                norm_query: take("norm_query.weight", &[h])?,
                conv: (0..k)
                    .map(|j| (0..h).map(|c| conv[c * k + j]).collect())
                    .collect(),
                domain_norm,
                domain_w,
                domain_b,
            };
            let table = PtModel::open(&dir.join(format!("layer_{m}_embed.pt")))?;
            let hash = NgramHash::derive(&spec);
            check_table(&table, &hash, &spec, m)?;
            modules.push(Module {
                spec,
                hash,
                table,
                dense: d,
                hist: Vec::new(),
            });
        }
        Ok(Self { modules })
    }

    pub fn specs(&self) -> impl Iterator<Item = &NgramSpec> {
        self.modules.iter().map(|m| &m.spec)
    }
}

/// The table has the derived number of rows, and the hash constants stored
/// beside it are the derived ones (read through f32, so the 45-bit
/// multipliers are compared rounded — enough to catch a wrong seed or index).
fn check_table(table: &PtModel, hash: &NgramHash, spec: &NgramSpec, m: usize) -> Result<()> {
    let shape = table
        .shape_of("table.weight")
        .ok_or_else(|| anyhow!("voltron: layer_{m}_embed.pt has no table.weight"))?;
    if shape != [hash.rows as usize, spec.head_dim()] {
        bail!(
            "voltron: module {m}'s table is {shape:?}, expected [{}, {}]",
            hash.rows,
            spec.head_dim()
        );
    }
    for (name, want) in [
        ("head_vocab_sizes", &hash.sizes),
        ("head_offsets", &hash.offsets),
        ("layer_multipliers", &hash.multipliers),
    ] {
        if table.shape_of(name).is_none() {
            continue;
        }
        let got = table.tensor(name)?.data;
        let want: Vec<f32> = want.iter().map(|&v| v as f32).collect();
        if got != want {
            bail!("voltron: module {m}'s stored {name} are not the derived ones");
        }
    }
    Ok(())
}

impl LmExtension for NgramMemory {
    fn after_layer(
        &self,
        gb: &mut Gb,
        layer: usize,
        mut x: NodeId,
        rows: usize,
        state: &mut StateOut,
    ) -> Result<NodeId> {
        for (m, md) in self.modules.iter().enumerate() {
            if md.spec.inject_layer != layer {
                continue;
            }
            let s = &md.spec;
            let d = &md.dense;
            let (h, e, eps) = (s.hidden_size, s.embed_dim, s.norm_eps);
            let p = format!("voltron.ngram{m}");
            let emb = gb.input(&format!("ngram{m}_emb"), &[rows, e]);
            let keep = gb.input(&format!("ngram{m}_keep"), &[rows, 1]);
            let wk = gb.constant(&format!("{p}.key"), d.key.clone(), &[e, h]);
            let wv = gb.constant(&format!("{p}.value"), d.value.clone(), &[e, h]);
            let gk = gb.constant(&format!("{p}.norm_key"), d.norm_key.clone(), &[1, h]);
            let gq = gb.constant(&format!("{p}.norm_query"), d.norm_query.clone(), &[1, h]);
            let inv_sqrt_h = gb.constant(
                &format!("{p}.inv_sqrt_h"),
                vec![(h as f32).powf(-0.5)],
                &[1, 1],
            );
            let big = gb.constant(&format!("{p}.big"), vec![1e30], &[1, 1]);

            let k = gb.g.mm(emb, wk);
            let k = gb.rms_unit(k, h, eps);
            let k = gb.g.mul(k, gk);
            let v = gb.g.mm(emb, wv);
            let q = gb.rms_unit(x, h, eps);
            let q = gb.g.mul(q, gq);
            let kq = gb.g.mul(k, q);
            let r = gb.g.sum(kq, vec![1], true);
            let r = gb.g.mul(r, inv_sqrt_h);
            // sign(r)·√max(|r|, 1e-6), with sign(0) = 0 as in torch.
            let rb = gb.g.mul(r, big);
            let sign = gb.g.clamp_(rb, -1.0, 1.0);
            let mag = gb.g.abs(r);
            let mag = gb.g.clamp_(mag, 1e-6, f32::MAX);
            let mag = gb.g.sqrt(mag);
            let r = gb.g.mul(sign, mag);
            let mut alpha = gb.g.sigmoid(r);
            if s.use_domain_gate {
                let gd = gb.constant(&format!("{p}.domain_norm"), d.domain_norm.clone(), &[1, h]);
                let wd = gb.constant(&format!("{p}.domain_w"), d.domain_w.clone(), &[h, 1]);
                let bd = gb.constant(&format!("{p}.domain_b"), vec![d.domain_b], &[1, 1]);
                let n = gb.rms_unit(x, h, eps);
                let n = gb.g.mul(n, gd);
                let logit = gb.g.mm(n, wd);
                let logit = gb.g.add(logit, bd);
                let dom = gb.g.sigmoid(logit);
                alpha = gb.g.mul(alpha, dom);
            }
            let alpha = gb.g.mul(alpha, keep);
            let gated = gb.g.mul(v, alpha);

            // Causal dilated depthwise convolution over [carried; this step].
            let reach = s.conv_reach();
            let name = format!("ngram{m}_conv");
            let carried = gb.input(&name, &[reach, h]);
            let window = gb.g.concat_(vec![carried, gated], 0);
            let mut acc: Option<NodeId> = None;
            for (j, tap) in d.conv.iter().enumerate() {
                let w = gb.constant(&format!("{p}.conv{j}"), tap.clone(), &[1, h]);
                let at = gb.g.narrow_(window, 0, j * s.conv_dilation, rows);
                let term = gb.g.mul(at, w);
                acc = Some(match acc {
                    Some(a) => gb.g.add(a, term),
                    None => term,
                });
            }
            let next = gb.g.narrow_(window, 0, rows, reach);
            state.push((name, reach * h, next));
            let out = gb.g.silu(acc.expect("conv_kernel > 0"));
            x = gb.g.add(x, out);
        }
        Ok(x)
    }

    fn step_inputs(&mut self, ids: &[u32]) -> Result<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::new();
        for (m, md) in self.modules.iter_mut().enumerate() {
            let rows = md.hash.rows_for(&md.hist, ids);
            let idx: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
            let emb = md
                .table
                .read_rows("table.weight", &idx)
                .with_context(|| format!("voltron: module {m} table rows"))?;
            let keep = ids
                .iter()
                .map(|&id| (md.spec.pad_token_id != Some(id)) as u8 as f32)
                .collect();
            out.push((format!("ngram{m}_emb"), emb));
            out.push((format!("ngram{m}_keep"), keep));
            let ctx = md.spec.context_len();
            md.hist.extend_from_slice(ids);
            let drop = md.hist.len().saturating_sub(ctx);
            md.hist.drain(..drop);
        }
        Ok(out)
    }

    fn reset(&mut self) {
        for m in &mut self.modules {
            m.hist.clear();
        }
    }
}
