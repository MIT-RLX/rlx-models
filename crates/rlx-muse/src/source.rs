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

//! Muse weights from any published layout, under one set of names.
//!
//! The canonical names are llama.cpp's GGUF names (`blk.N.attn_q.weight`,
//! `v.blk.N.ln1.weight`, `a.patch.N.weight`, …) with row-major shapes, and the
//! canonical values are the GGUF's: norm gains stored whole (the released
//! safetensors store them minus one), Q / K rows in interleaved-pair rotary
//! order, the router scaled by the output multiplier, the residual gates
//! resolved to their two factors. [`MuseSource`] serves them from
//!
//! * a text GGUF, split or not (every shard is mapped, none is read whole);
//! * an `mmproj` GGUF (the `v.*`, `a.*` and `mm.*` names);
//! * the released safetensors: BF16, Meta's INT4 and ModelOpt's NVFP4.
//!
//! Quantized safetensors are rewritten into the ggml block type that holds the
//! same values, so every backend kernel for GGUF weights runs them too:
//!
//! | stored | served as |
//! |---|---|
//! | INT4 language model (groups of 256, scale and fractional offset) | `Q4_K` |
//! | INT4 vision (groups of 32, scale and minimum) | `Q4_1` |
//! | INT8 vision (groups of 32, scale) | `Q8_0` |
//! | NVFP4 (E2M1, one E4M3 scale per 16, one or more outer scales) | `NVFP4` and a [`factor`](MuseSource::factor) |
//! | FP8 vision (E4M3, one power-of-two scale per 32) | f32 |
//!
//! Activation quantization (`input_scale`, the INT4 recipe's 8-bit
//! activations) is not applied: activations stay f32.

use crate::config::{Family, MuseConfig};
use anyhow::{Context, Result, anyhow, bail};
use half::{bf16, f16};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_gguf::{GgmlType, GgufFile, MetaValue};
use safetensors::Dtype;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const EMBED: &str = "token_embd.weight";

/// Stored type and row-major shape of a canonical tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    pub dtype: GgmlType,
    pub shape: Vec<usize>,
}

impl Info {
    /// Bytes of the tensor in `dtype`.
    pub fn bytes(&self) -> Result<usize> {
        rlx_gguf::bytes_for_public(self.dtype, self.shape.iter().product()).ok_or_else(|| {
            anyhow!(
                "muse: {:?} does not hold {:?} whole",
                self.dtype,
                self.shape
            )
        })
    }
}

struct GgufSet {
    paths: Vec<PathBuf>,
    files: Vec<GgufFile>,
    /// tensor name → file.
    index: HashMap<String, usize>,
}

impl GgufSet {
    /// `path` and, for one part of a split, all of its siblings. Returns the
    /// metadata carrier (the first part) beside the mapped files.
    fn open(path: &Path) -> Result<(GgufFile, Self)> {
        let paths = rlx_core::gguf_support::gguf_split_siblings(path)?
            .unwrap_or_else(|| vec![path.to_path_buf()]);
        let first = GgufFile::header_from_path(&paths[0])
            .with_context(|| format!("muse: reading {}", paths[0].display()))?;
        let mut set = Self {
            paths: Vec::new(),
            files: Vec::new(),
            index: HashMap::new(),
        };
        for p in paths {
            // The first part of a split may hold metadata only; its data offset
            // then lies past the end of the file.
            if GgufFile::header_from_path(&p)
                .with_context(|| format!("muse: reading {}", p.display()))?
                .tensors
                .is_empty()
            {
                continue;
            }
            let f = GgufFile::from_path_mmap(&p)
                .with_context(|| format!("muse: mapping {}", p.display()))?;
            for name in f.tensors.keys() {
                set.index.insert(name.clone(), set.files.len());
            }
            set.files.push(f);
            set.paths.push(p);
        }
        Ok((first, set))
    }

    fn get(&self, name: &str) -> Option<(&GgufFile, &rlx_gguf::GgufTensor)> {
        let f = &self.files[*self.index.get(name)?];
        f.get(name).map(|t| (f, t))
    }

    fn bytes(&self, name: &str) -> Result<&[u8]> {
        let (f, t) = self
            .get(name)
            .ok_or_else(|| anyhow!("muse GGUF: no tensor `{name}`"))?;
        f.tensor_bytes(t)
    }
}

enum Backing {
    Gguf(GgufSet),
    Hf(SafetensorsCheckpoint),
}

/// One checkpoint: a text GGUF, an mmproj GGUF or an HF directory.
pub struct MuseSource {
    path: PathBuf,
    /// The text configuration; `None` for an mmproj.
    cfg: Option<MuseConfig>,
    /// GGUF metadata, or the parsed `config.json`.
    meta: Meta,
    backing: Backing,
}

pub enum Meta {
    Gguf(HashMap<String, MetaValue>),
    Hf(serde_json::Value),
}

/// The text GGUF a directory holds: the first part when it is split.
fn find_gguf(dir: &Path) -> Result<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("muse: reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.ends_with(".gguf") && !n.starts_with("mmproj") && !n.starts_with("dflash")
        })
        .collect();
    found.sort();
    if let Some(p) = found
        .iter()
        .find(|p| p.to_string_lossy().contains("-00001-of-"))
    {
        return Ok(p.clone());
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => bail!("muse: no config.json and no .gguf in {}", dir.display()),
        n => bail!(
            "muse: {n} GGUF files in {}; pass one of them",
            dir.display()
        ),
    }
}

/// `path`; for a directory without `config.json`, the text GGUF it holds; for
/// a safetensors file, the checkpoint directory around it.
pub fn resolve(path: &Path) -> Result<PathBuf> {
    if path.extension().is_some_and(|e| e == "safetensors") {
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
        Ok(dir.unwrap_or(Path::new(".")).to_path_buf())
    } else if path.is_dir() && !path.join("config.json").is_file() {
        find_gguf(path)
    } else {
        Ok(path.to_path_buf())
    }
}

impl MuseSource {
    /// A `.gguf` (text or mmproj, any part of a split), a directory holding a
    /// text GGUF, or an HF checkpoint directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = resolve(path.as_ref())?;
        if path.is_dir() {
            let raw = std::fs::read_to_string(path.join("config.json"))?;
            let root: serde_json::Value = serde_json::from_str(&raw)?;
            return Ok(Self {
                path: path.clone(),
                cfg: Some(MuseConfig::from_json(&root)?),
                meta: Meta::Hf(root),
                backing: Backing::Hf(
                    SafetensorsCheckpoint::open(&path)
                        .with_context(|| format!("muse: opening {}", path.display()))?,
                ),
            });
        }
        let (first, set) = GgufSet::open(&path)?;
        let mmproj = first
            .metadata
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            == Some("clip");
        let cfg = (!mmproj)
            .then(|| MuseConfig::from_gguf(&first))
            .transpose()?;
        Ok(Self {
            path,
            cfg,
            meta: Meta::Gguf(first.metadata),
            backing: Backing::Gguf(set),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self.backing, Backing::Gguf(_))
    }

    /// The files holding tensors, when this is a GGUF.
    pub fn gguf_paths(&self) -> Option<&[PathBuf]> {
        match &self.backing {
            Backing::Gguf(s) => Some(&s.paths),
            Backing::Hf(_) => None,
        }
    }

    pub fn config(&self) -> Result<&MuseConfig> {
        self.cfg
            .as_ref()
            .ok_or_else(|| anyhow!("muse: {} holds no language model", self.path.display()))
    }

    pub fn has(&self, key: &str) -> bool {
        self.info(key).is_ok()
    }

    pub fn info(&self, key: &str) -> Result<Info> {
        match &self.backing {
            Backing::Gguf(s) => {
                let (_, t) = s
                    .get(key)
                    .ok_or_else(|| anyhow!("muse GGUF: no tensor `{key}`"))?;
                Ok(Info {
                    dtype: t.dtype,
                    shape: t.shape.iter().rev().copied().collect(),
                })
            }
            Backing::Hf(ck) => {
                let cfg = self.config()?;
                match hf_entry(cfg, &self.meta, key)? {
                    Entry::Fill(n, _) => Ok(Info {
                        dtype: GgmlType::F32,
                        shape: vec![n],
                    }),
                    Entry::Derived(name, _) => Ok(Info {
                        dtype: GgmlType::F32,
                        shape: ck
                            .shape_of(&name)
                            .ok_or_else(|| anyhow!("muse: no tensor `{name}` for `{key}`"))?,
                    }),
                    Entry::Rows(name, rows) => {
                        let m =
                            HfMatrix::probe(ck, &name).with_context(|| format!("muse: `{key}`"))?;
                        Ok(Info {
                            dtype: m.served,
                            shape: rows.shape(&m.shape),
                        })
                    }
                }
            }
        }
    }

    /// The tensor's bytes in [`Info::dtype`]: borrowed from a GGUF mapping,
    /// rewritten for a safetensors checkpoint.
    pub fn bytes(&self, key: &str) -> Result<Cow<'_, [u8]>> {
        let ck = match &self.backing {
            Backing::Gguf(s) => return Ok(Cow::Borrowed(s.bytes(key)?)),
            Backing::Hf(ck) => ck,
        };
        let f32s = |v: Vec<f32>| Cow::Owned(v.iter().flat_map(|x| x.to_le_bytes()).collect());
        match hf_entry(self.config()?, &self.meta, key)? {
            Entry::Fill(n, v) => Ok(f32s(vec![v; n])),
            Entry::Derived(name, d) => {
                let (mut v, _) = ck.load_tensor_f32(&name)?;
                d.apply(&mut v);
                Ok(f32s(v))
            }
            Entry::Rows(name, rows) => {
                let m = HfMatrix::probe(ck, &name)?;
                let n = rows.shape(&m.shape).iter().rev().skip(1).product();
                let order: Vec<usize> = (0..n).map(|i| rows.source(i)).collect();
                Ok(Cow::Owned(m.rows(ck, &order)?))
            }
        }
    }

    /// Expert `id` of the `[E, out, in]` bank `key`, in [`Info::dtype`].
    pub fn expert_bytes(&self, key: &str, id: usize) -> Result<Vec<u8>> {
        let info = self.info(key)?;
        let [e, out, _] = info.shape[..] else {
            bail!("muse: `{key}` is no expert bank");
        };
        if id >= e {
            bail!("muse: expert {id} of {e} in `{key}`");
        }
        match &self.backing {
            Backing::Gguf(s) => {
                let per = info.bytes()? / e;
                Ok(s.bytes(key)?[id * per..][..per].to_vec())
            }
            Backing::Hf(ck) => {
                let Entry::Rows(name, rows) = hf_entry(self.config()?, &self.meta, key)? else {
                    bail!("muse: `{key}` is no expert bank");
                };
                let order: Vec<usize> =
                    (id * out..(id + 1) * out).map(|i| rows.source(i)).collect();
                HfMatrix::probe(ck, &name)?.rows(ck, &order)
            }
        }
    }

    /// Factor the stored values still need: one for the tensor, or one per
    /// expert of a bank. Applied by [`Self::tensor`]; a graph that binds
    /// [`Self::bytes`] applies it itself.
    pub fn factor(&self, key: &str) -> Result<Option<Vec<f32>>> {
        let Backing::Hf(ck) = &self.backing else {
            return Ok(None);
        };
        let Entry::Rows(name, rows) = hf_entry(self.config()?, &self.meta, key)? else {
            return Ok(None);
        };
        let m = HfMatrix::probe(ck, &name)?;
        if m.served != GgmlType::NVFP4 {
            return Ok(None);
        }
        let (v, shape) = ck.load_tensor_f32(&format!("{}_scale_2", m.stem))?;
        Ok(Some(match (rows, shape.as_slice()) {
            (Rows::BankHalf { up, .. }, [_, 2]) => {
                v.chunks(2).map(|c| c[usize::from(up)]).collect()
            }
            _ => v,
        }))
    }

    /// A canonical tensor as f32, row-major.
    pub fn tensor(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let info = self.info(key)?;
        let n = info.shape.iter().product();
        let mut v = rlx_gguf::dequant_typed(info.dtype, &self.bytes(key)?, n, key)?;
        if let Some(f) = self.factor(key)? {
            let per = v.len() / f.len();
            for (c, s) in v.chunks_mut(per).zip(f) {
                c.iter_mut().for_each(|x| *x *= s);
            }
        }
        Ok((v, info.shape))
    }

    /// Embedding rows of `ids` as the language model reads them:
    /// RMS-normalized, `[ids.len() · hidden]`.
    pub fn embed_rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let cfg = self.config()?;
        let (d, eps) = (cfg.hidden, cfg.eps);
        if let Some(id) = ids.iter().find(|&&i| i as usize >= cfg.vocab) {
            bail!("muse: token id {id} past the vocabulary ({})", cfg.vocab);
        }
        let mut out = match &self.backing {
            Backing::Gguf(s) => {
                let info = self.info(EMBED)?;
                let row = rlx_gguf::bytes_for_public(info.dtype, d)
                    .ok_or_else(|| anyhow!("muse: embedding rows are not block-aligned"))?;
                let all = s.bytes(EMBED)?;
                let mut out = Vec::with_capacity(ids.len() * d);
                for &id in ids {
                    let b = &all[id as usize * row..][..row];
                    out.extend(rlx_gguf::dequant_typed(info.dtype, b, d, EMBED)?);
                }
                out
            }
            Backing::Hf(ck) => {
                let Entry::Rows(name, _) = hf_entry(cfg, &self.meta, EMBED)? else {
                    bail!("muse: embedding is not a matrix");
                };
                let m = HfMatrix::probe(ck, &name)?;
                let order: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
                let bytes = m.rows(ck, &order)?;
                let mut v = rlx_gguf::dequant_typed(m.served, &bytes, ids.len() * d, EMBED)?;
                if let Some(f) = self.factor(EMBED)? {
                    v.iter_mut().for_each(|x| *x *= f[0]);
                }
                v
            }
        };
        for r in out.chunks_mut(d) {
            rms_normalize(r, eps);
        }
        Ok(out)
    }
}

/// `x / sqrt(mean(x²) + eps)`.
pub fn rms_normalize(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let s = (1.0 / (ms + eps as f64).sqrt()) as f32;
    x.iter_mut().for_each(|v| *v *= s);
}

// ---- HF names -------------------------------------------------------------

/// How the rows of a canonical matrix map onto the stored ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rows {
    Same,
    /// `rotate_half` row order (per head: all first members, then all second)
    /// to interleaved pairs; `head_dim` rows per head.
    Interleave {
        head_dim: usize,
    },
    /// Half of each expert's fused `[gate; up]` rows; `half` rows each.
    BankHalf {
        half: usize,
        up: bool,
    },
}

impl Rows {
    fn source(self, i: usize) -> usize {
        match self {
            Rows::Same => i,
            Rows::Interleave { head_dim } => {
                let (h, r) = (i / head_dim, i % head_dim);
                h * head_dim + (r % 2) * (head_dim / 2) + r / 2
            }
            Rows::BankHalf { half, up } => {
                (i / half) * 2 * half + usize::from(up) * half + i % half
            }
        }
    }

    fn shape(self, stored: &[usize]) -> Vec<usize> {
        let mut s = stored.to_vec();
        if let Rows::BankHalf { half, .. } = self {
            s[1] = half;
        }
        s
    }
}

/// Values computed from a stored tensor.
#[derive(Debug, Clone, Copy)]
enum Derive {
    /// `1 + w`: the gain of a norm stored as a delta.
    Gain,
    Scale(f32),
    /// Residual gate at a temperature: the factor on the branch, or the
    /// norm-preserving factor on the stream.
    GateBeta(f32),
    GateAlpha(f32),
    /// Vector in `rotate_half` order → interleaved pairs.
    Interleave(usize),
}

impl Derive {
    fn apply(self, v: &mut [f32]) {
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        match self {
            Derive::Gain => v.iter_mut().for_each(|x| *x += 1.0),
            Derive::Scale(s) => v.iter_mut().for_each(|x| *x *= s),
            Derive::GateBeta(t) => {
                v.iter_mut().for_each(|x| *x = sig((*x / t) as f64) as f32);
            }
            Derive::GateAlpha(t) => v.iter_mut().for_each(|x| {
                let w = (*x / t) as f64;
                // `1 − β²`, floored so the stream never vanishes.
                *x = (sig(-w) * (1.0 + sig(w))).max(1e-3).sqrt() as f32;
            }),
            Derive::Interleave(head_dim) => {
                let src = v.to_vec();
                let rows = Rows::Interleave { head_dim };
                for (i, x) in v.iter_mut().enumerate() {
                    *x = src[rows.source(i)];
                }
            }
        }
    }
}

enum Entry {
    /// A constant vector the released files do not store.
    Fill(usize, f32),
    Derived(String, Derive),
    /// A matrix (or bank) read row by row, in whatever format it is stored.
    Rows(String, Rows),
}

fn hf_entry(cfg: &MuseConfig, meta: &Meta, key: &str) -> Result<Entry> {
    let lm = |s: &str| format!("model.language_model.{s}");
    let same = |n: String| Ok(Entry::Rows(n, Rows::Same));
    let none = || anyhow!("muse: `{key}` is no tensor of a Muse checkpoint");
    match key {
        EMBED => return same(lm("embed_tokens.weight")),
        "output_norm.weight" => return same(lm("norm.weight")),
        "output.weight" => return same("lm_head.weight".into()),
        "mm.0.weight" => return same("model.vision_adapter.fc1.weight".into()),
        "mm.1.weight" => return same("model.vision_adapter.fc2.weight".into()),
        "mm.2.weight" => return same("model.vision_projection.weight".into()),
        "a.pre_ln.weight" => return same("model.audio_tower.norm.weight".into()),
        "a.post_ln.weight" => return same("model.audio_tower.post_proj_norm.weight".into()),
        "mm.a.fc.weight" => return same("model.audio_tower.proj.weight".into()),
        "mm.a.fc.bias" => return same("model.audio_tower.proj.bias".into()),
        // Linear over (frame, channel, row, column) here, one conv per frame
        // in an mmproj: `vision::patch_weight` reads either.
        "v.patch_embd.weight" => {
            return same("model.vision_tower.patch_embedder.patch_embedding.weight".into());
        }
        "v.position_embd.weight" => {
            return same(
                "model.vision_tower.patch_embedder.position_embedding_table.weight".into(),
            );
        }
        _ => {}
    }
    for n in ["pre", "post"] {
        if let Some(s) = key.strip_prefix(&format!("v.{n}_ln.")) {
            return same(format!("model.vision_tower.ln_{n}.{s}"));
        }
    }
    if let Some(rest) = key.strip_prefix("v.blk.") {
        let (l, s) = rest.split_once('.').ok_or_else(none)?;
        let (part, suffix) = s.rsplit_once('.').ok_or_else(none)?;
        let t = match part {
            "ln1" => "norm1",
            "ln2" => "norm2",
            "attn_q" => "attn.q_proj",
            "attn_k" => "attn.k_proj",
            "attn_v" => "attn.v_proj",
            "attn_out" => "attn.proj",
            "ffn_up" => "mlp.fc1",
            "ffn_down" => "mlp.fc2",
            _ => return Err(none()),
        };
        let name = format!("model.vision_tower.layers.{l}.{t}.{suffix}");
        if matches!(part, "attn_q" | "attn_k") {
            let Meta::Hf(root) = meta else {
                return Err(none());
            };
            let u = |k: &str| {
                root.pointer(&format!("/vision_config/{k}"))
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| anyhow!("muse: config has no vision_config.{k}"))
            };
            let head_dim = (u("hidden_size")? / u("num_attention_heads")?) as usize;
            return Ok(if suffix == "bias" {
                Entry::Derived(name, Derive::Interleave(head_dim))
            } else {
                Entry::Rows(name, Rows::Interleave { head_dim })
            });
        }
        return same(name);
    }
    if key.starts_with("a.") {
        return audio_entry(meta, key).ok_or_else(none).and_then(same);
    }
    let rest = key.strip_prefix("blk.").ok_or_else(none)?;
    let (l, s) = rest.split_once('.').ok_or_else(none)?;
    let b = |s: &str| lm(&format!("layers.{l}.{s}"));
    let hd = cfg.head_dim;
    let gain = |s: &str| Ok(Entry::Derived(b(s), Derive::Gain));
    let spark = cfg.family == Family::Spark;
    let t = cfg.gate_temperature;
    match s {
        "attn_norm.weight" => gain("input_layernorm.weight"),
        "ffn_norm.weight" => gain("pre_feedforward_layernorm.weight"),
        "post_ffw_norm.weight" => gain("post_feedforward_layernorm.weight"),
        "post_attention_norm.weight" if !spark => gain("post_attention_layernorm.weight"),
        "attn_q.weight" => Ok(Entry::Rows(
            b("self_attn.q_proj.weight"),
            Rows::Interleave { head_dim: hd },
        )),
        "attn_k.weight" => Ok(Entry::Rows(
            b("self_attn.k_proj.weight"),
            Rows::Interleave { head_dim: hd },
        )),
        "attn_v.weight" => same(b("self_attn.v_proj.weight")),
        "attn_gate.weight" => same(b("self_attn.gate_proj.weight")),
        "attn_output.weight" => same(b("self_attn.o_proj.weight")),
        "attn_q_norm.weight" => Ok(Entry::Fill(hd, cfg.qk_scale)),
        "attn_k_norm.weight" => Ok(Entry::Fill(hd, 1.0)),
        "ffn_gate.weight" if !spark => same(b("mlp.gate_proj.weight")),
        "ffn_up.weight" if !spark => same(b("mlp.up_proj.weight")),
        "ffn_down.weight" if !spark => same(b("mlp.down_proj.weight")),
        _ if !spark => Err(none()),
        "attn_resid_alpha.weight" => Ok(Entry::Derived(
            b("post_attention_residual_gate.gate"),
            Derive::GateAlpha(t),
        )),
        "attn_resid_beta.weight" => Ok(Entry::Derived(
            b("post_attention_residual_gate.gate"),
            Derive::GateBeta(t),
        )),
        "ffn_resid_alpha.weight" => Ok(Entry::Derived(
            b("post_feedforward_residual_gate.gate"),
            Derive::GateAlpha(t),
        )),
        "ffn_resid_beta.weight" => Ok(Entry::Derived(
            b("post_feedforward_residual_gate.gate"),
            Derive::GateBeta(t),
        )),
        "ffn_gate_inp.weight" => Ok(Entry::Derived(
            b("mlp.gate.weight"),
            Derive::Scale(cfg.logit_scale),
        )),
        "exp_probs_b.bias" => same(b("mlp.gate.e_score_correction_bias")),
        "ffn_latent_down.weight" => same(b("mlp.pre_expert_proj.weight")),
        "ffn_latent_up.weight" => same(b("mlp.post_expert_proj.weight")),
        "ffn_pre_exp_norm.weight" => gain("mlp.pre_expert_norm.weight"),
        "ffn_post_exp_norm.weight" => gain("mlp.experts.post_expert_norm.weight"),
        "ffn_down_exps.weight" => same(b("mlp.experts.down_proj")),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => Ok(Entry::Rows(
            b("mlp.experts.gate_up_proj"),
            Rows::BankHalf {
                half: cfg.moe.as_ref().map_or(0, |m| m.inter),
                up: s == "ffn_up_exps.weight",
            },
        )),
        _ => Err(none()),
    }
}

/// Audio blocks are numbered across stages in a GGUF, per stage in HF.
fn audio_entry(meta: &Meta, key: &str) -> Option<String> {
    let Meta::Hf(root) = meta else {
        return None;
    };
    let rest = key.strip_prefix("a.")?;
    if let Some(p) = rest.strip_prefix("patch.") {
        let (stage, s) = p.split_once('.')?;
        let s = match s {
            "norm.weight" => "norm.weight".to_string(),
            _ => format!("proj.{s}"),
        };
        return Some(format!(
            "model.audio_tower.layers.{stage}.patch_embedder.{s}"
        ));
    }
    let (n, s) = if let Some(r) = rest.strip_prefix("conv1d.") {
        let (n, s) = r.split_once('.')?;
        let s = match s {
            "norm.weight" => "norm.weight".to_string(),
            _ => format!("conv.{s}"),
        };
        (n, s)
    } else {
        let (n, s) = rest.strip_prefix("blk.")?.split_once('.')?;
        let s = match s.split_once('.')? {
            ("ffn_up", x) => format!("mlp.fc1.{x}"),
            ("ffn_down", x) => format!("mlp.fc2.{x}"),
            _ => return None,
        };
        (n, s)
    };
    let mut n: usize = n.parse().ok()?;
    for (stage, d) in root
        .pointer("/audio_config/depths")?
        .as_array()?
        .iter()
        .enumerate()
    {
        let d = d.as_u64()? as usize;
        if n < d {
            return Some(format!(
                "model.audio_tower.layers.{stage}.conv_blocks.{n}.{s}"
            ));
        }
        n -= d;
    }
    None
}

// ---- HF storage formats ---------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Float(Dtype),
    /// uint4, `(q + offset) · scale` per group.
    Frac {
        group: usize,
    },
    /// uint4, `q · scale + min` per group.
    Affine {
        group: usize,
    },
    /// int8, `q · scale` per group.
    Int8 {
        group: usize,
    },
    /// E2M1 nibbles, one E4M3 scale per 16 values.
    Nvfp4,
    /// E4M3 values, one E8M0 scale per group.
    Fp8 {
        group: usize,
    },
}

/// A stored matrix or bank of any [`Format`], read by rows.
struct HfMatrix {
    /// Name the auxiliary tensors extend (`{stem}_scale`, …).
    stem: String,
    format: Format,
    /// Logical shape, last axis = values per row.
    shape: Vec<usize>,
    served: GgmlType,
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

impl HfMatrix {
    fn probe(ck: &SafetensorsCheckpoint, name: &str) -> Result<Self> {
        let sub = |s: &str| format!("{name}{s}");
        // `X.weight` is stored under its own name; a fused expert bank `X`
        // hangs its scales on `X_weight_scale`.
        let stem = if name.ends_with(".weight") {
            name.to_string()
        } else {
            sub("_weight")
        };
        let cols_of = |k: &str| -> Result<usize> {
            ck.shape_of(k)
                .and_then(|s| s.last().copied())
                .ok_or_else(|| anyhow!("no tensor `{k}`"))
        };
        let group = |cols: usize, k: String| -> Result<usize> {
            let g = cols_of(&k)?;
            if g == 0 || !cols.is_multiple_of(g) {
                bail!("`{k}`: {g} groups over {cols} values");
            }
            Ok(cols / g)
        };
        let scale = format!("{stem}_scale");
        if let Some(mut shape) = ck.shape_of(&sub("_packed")) {
            let last = shape
                .last_mut()
                .ok_or_else(|| anyhow!("`{name}` is a scalar"))?;
            *last *= 2;
            let cols = *last;
            let g = group(cols, scale)?;
            let (format, served) = if ck.contains(&sub("_offset")) {
                let exact = g == 256;
                (
                    Format::Frac { group: g },
                    if exact { GgmlType::Q4K } else { GgmlType::F32 },
                )
            } else if ck.contains(&sub("_min")) {
                let exact = g == 32;
                (
                    Format::Affine { group: g },
                    if exact { GgmlType::Q4_1 } else { GgmlType::F32 },
                )
            } else {
                bail!("`{name}_packed` has neither `_offset` nor `_min`");
            };
            return Ok(Self {
                stem,
                format,
                shape,
                served,
            });
        }
        let mut shape = ck
            .shape_of(name)
            .ok_or_else(|| anyhow!("no tensor `{name}`"))?;
        let dtype = ck
            .stored_dtype(name)
            .ok_or_else(|| anyhow!("no tensor `{name}`"))?;
        let cols = *shape
            .last()
            .ok_or_else(|| anyhow!("`{name}` is a scalar"))?;
        let (format, served) = match dtype {
            Dtype::BF16 => (Format::Float(dtype), GgmlType::BF16),
            Dtype::F16 => (Format::Float(dtype), GgmlType::F16),
            Dtype::F32 => (Format::Float(dtype), GgmlType::F32),
            Dtype::I8 => {
                let g = group(cols, scale)?;
                (
                    Format::Int8 { group: g },
                    if g == 32 {
                        GgmlType::Q8_0
                    } else {
                        GgmlType::F32
                    },
                )
            }
            Dtype::U8 if ck.contains(&scale) => {
                *shape.last_mut().unwrap() = cols * 2;
                if group(cols * 2, scale)? != 16 {
                    bail!("`{name}`: NVFP4 needs one scale per 16 values");
                }
                let whole = (cols * 2).is_multiple_of(64);
                (
                    Format::Nvfp4,
                    if whole {
                        GgmlType::NVFP4
                    } else {
                        GgmlType::F32
                    },
                )
            }
            Dtype::F8_E4M3 => {
                let g = group(cols, format!("{stem}_scale_inv"))?;
                (Format::Fp8 { group: g }, GgmlType::F32)
            }
            other => bail!("`{name}` is stored as {other:?}"),
        };
        Ok(Self {
            stem,
            format,
            shape,
            served,
        })
    }

    /// Stored rows `order`, in order, encoded in `self.served`.
    fn rows(&self, ck: &SafetensorsCheckpoint, order: &[usize]) -> Result<Vec<u8>> {
        let cols = *self.shape.last().unwrap();
        let total: usize = self.shape.iter().rev().skip(1).product();
        if let Some(r) = order.iter().find(|&&r| r >= total) {
            bail!("muse: row {r} of `{}` ({total} rows)", self.stem);
        }
        let base = self.stem.as_str();
        // Rows of `name`, `per` bytes each.
        let pick = |name: &str, per: usize| -> Result<Vec<u8>> {
            ck.with_raw(name, |b, _, _| {
                if b.len() != total * per {
                    bail!("`{name}` holds {} bytes, expected {}", b.len(), total * per);
                }
                let mut out = Vec::with_capacity(order.len() * per);
                for &r in order {
                    out.extend_from_slice(&b[r * per..(r + 1) * per]);
                }
                Ok(out)
            })?
        };
        let data = base.strip_suffix("_weight").unwrap_or(base);
        let half = |b: &[u8], i: usize| f16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
        let nib = |b: &[u8], i: usize| {
            let x = b[i / 2];
            if i.is_multiple_of(2) { x & 15 } else { x >> 4 }
        };
        let n = order.len() * cols;
        let put = |v: Vec<f32>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        match self.format {
            Format::Float(d) => pick(data, cols * if d == Dtype::F32 { 4 } else { 2 }),
            Format::Frac { group } | Format::Affine { group } => {
                let frac = matches!(self.format, Format::Frac { .. });
                let q = pick(&format!("{base}_packed"), cols / 2)?;
                let s = pick(&format!("{base}_scale"), cols / group * 2)?;
                let o = pick(
                    &format!("{base}_{}", if frac { "offset" } else { "min" }),
                    cols / group * 2,
                )?;
                Ok(match (self.served, frac) {
                    (GgmlType::Q4K, _) => {
                        let mut out = vec![0u8; n / 256 * 144];
                        for (g, blk) in out.as_chunks_mut::<144>().0.iter_mut().enumerate() {
                            q4k_block(&q[g * 128..][..128], half(&s, g), half(&o, g), blk);
                        }
                        out
                    }
                    (GgmlType::Q4_1, _) => {
                        let mut out = Vec::with_capacity(n / 32 * 20);
                        for g in 0..n / 32 {
                            out.extend(half(&s, g).to_le_bytes());
                            out.extend(half(&o, g).to_le_bytes());
                            let b = &q[g * 16..][..16];
                            out.extend((0..16).map(|j| nib(b, j) | nib(b, j + 16) << 4));
                        }
                        out
                    }
                    _ => put((0..n)
                        .map(|i| {
                            let (s, o) =
                                (half(&s, i / group).to_f32(), half(&o, i / group).to_f32());
                            let q = nib(&q, i) as f32;
                            if frac { (q + o) * s } else { q * s + o }
                        })
                        .collect()),
                })
            }
            Format::Int8 { group } => {
                let q = pick(data, cols)?;
                let s = pick(&format!("{base}_scale"), cols / group * 2)?;
                if self.served == GgmlType::Q8_0 {
                    let mut out = Vec::with_capacity(n / 32 * 34);
                    for g in 0..n / 32 {
                        out.extend_from_slice(&s[2 * g..2 * g + 2]);
                        out.extend_from_slice(&q[g * 32..(g + 1) * 32]);
                    }
                    return Ok(out);
                }
                Ok(put((0..n)
                    .map(|i| q[i] as i8 as f32 * half(&s, i / group).to_f32())
                    .collect()))
            }
            Format::Nvfp4 => {
                let q = pick(data, cols / 2)?;
                let s = pick(&format!("{base}_scale"), cols / 16)?;
                if self.served == GgmlType::NVFP4 {
                    let mut out = vec![0u8; n / 64 * 36];
                    for (b, o) in out.as_chunks_mut::<36>().0.iter_mut().enumerate() {
                        o[..4].copy_from_slice(&s[b * 4..b * 4 + 4]);
                        for g in 0..4 {
                            for j in 0..8 {
                                let v = b * 64 + g * 16 + j;
                                o[4 + g * 8 + j] = nib(&q, v) | nib(&q, v + 8) << 4;
                            }
                        }
                    }
                    return Ok(out);
                }
                // Rows shorter than a ggml block: the outer scale goes in here.
                let (outer, _) = ck.load_tensor_f32(&format!("{base}_scale_2"))?;
                let per = total / outer.len().max(1);
                if per == 0 || !total.is_multiple_of(outer.len()) {
                    bail!("`{base}_scale_2`: {} values over {total} rows", outer.len());
                }
                Ok(put((0..n)
                    .map(|i| {
                        E2M1[nib(&q, i) as usize]
                            * rlx_gguf::mx_dequant::e4m3_scale_to_f32(s[i / 16])
                            * outer[order[i / cols] / per]
                    })
                    .collect()))
            }
            Format::Fp8 { group } => {
                let q = pick(data, cols)?;
                let s = pick(&format!("{base}_scale_inv"), cols / group)?;
                Ok(put((0..n)
                    .map(|i| {
                        rlx_gguf::mx_dequant::e4m3_scale_to_f32(q[i])
                            * rlx_gguf::mx_dequant::e8m0_scale_to_f32(s[i / group])
                    })
                    .collect()))
            }
        }
    }
}

/// 256 packed uint4 codes with one scale and fractional offset as a `Q4_K`
/// block: `scale · q − (−offset · scale)`. The scale is stored as is (block
/// scale 1); the minimum takes the 6-bit multiplier whose f16 quotient comes
/// closest, so it is off by less than one part in 2¹⁶ and every value still
/// rounds to the same bf16 the reference decodes to.
fn q4k_block(codes: &[u8], scale: f16, offset: f16, out: &mut [u8; 144]) {
    let min = -(offset.to_f64() * scale.to_f64());
    let (mut best, mut lm, mut dmin) = (f64::INFINITY, 1u8, f16::ZERO);
    for m in 1..64u8 {
        let d = f16::from_f64(min / m as f64);
        let e = (d.to_f64() * m as f64 - min).abs();
        if e < best {
            (best, lm, dmin) = (e, m, d);
        }
    }
    out[..2].copy_from_slice(&scale.to_le_bytes());
    out[2..4].copy_from_slice(&dmin.to_le_bytes());
    // Eight (scale, min) pairs of 6 bits: low six bits of the first four, whose
    // top two hold the high bits of the last four; then the last four's nibbles.
    let ls = 1u8;
    for j in 0..4 {
        out[4 + j] = ls | (ls >> 4) << 6;
        out[8 + j] = lm | (lm >> 4) << 6;
        out[12 + j] = (ls & 15) | (lm & 15) << 4;
    }
    let nib = |i: usize| (codes[i / 2] >> (4 * (i % 2))) & 15;
    for c in 0..4 {
        for l in 0..32 {
            out[16 + c * 32 + l] = nib(c * 64 + l) | nib(c * 64 + 32 + l) << 4;
        }
    }
}

/// bf16 round trip, the precision Meta's INT4 files are specified to decode to.
pub fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int4_block_decodes_to_the_reference_bf16() {
        let codes: Vec<u8> = (0..128u32).map(|i| (i * 73 + 19) as u8).collect();
        for (s, o) in [
            (0.0123f32, -7.3f32),
            (3.1e-3, -7.98),
            (0.2, -0.4),
            (1e-3, 2.5),
        ] {
            let (s, o) = (f16::from_f32(s), f16::from_f32(o));
            let mut blk = [0u8; 144];
            q4k_block(&codes, s, o, &mut blk);
            let got = rlx_gguf::dequant_q4_k(&blk, 256).unwrap();
            for (i, g) in got.iter().enumerate() {
                let q = (codes[i / 2] >> (4 * (i % 2))) & 15;
                let want = (q as f32 + o.to_f32()) * s.to_f32();
                // Cancellation near zero leaves the minimum's own rounding.
                let tol = (o.to_f32() * s.to_f32()).abs() * 2f32.powi(-15) + 1e-9;
                assert!((g - want).abs() <= tol, "{i}: {g} vs {want}");
            }
        }
    }

    #[test]
    fn rotary_rows_interleave() {
        let r = Rows::Interleave { head_dim: 6 };
        let got: Vec<usize> = (0..12).map(|i| r.source(i)).collect();
        assert_eq!(got, [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }

    #[test]
    fn fused_bank_rows() {
        let up = Rows::BankHalf { half: 2, up: true };
        assert_eq!(
            (0..4).map(|i| up.source(i)).collect::<Vec<_>>(),
            [2, 3, 6, 7]
        );
        assert_eq!(up.shape(&[2, 4, 5]), [2, 2, 5]);
    }
}
