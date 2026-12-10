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

//! Inkling 2 weights from any of the three published layouts, under one set
//! of names.
//!
//! The canonical names are llama.cpp master's GGUF names
//! (`blk.N.attn_q.weight`, `blk.N.loop_msg_query.weight`, …), with shapes in
//! row-major (torch) order. [`Inkling2Source`] serves them from
//!
//! * a GGUF in the [`GgufDialect::Loop`] layout — the names as stored;
//! * a GGUF in the [`GgufDialect::Unrolled`] layout — loop controllers renamed
//!   (`loop_attn_*` → `loop_q_ctrl_*`, `loop_mlp_*` → `loop_ffn_ctrl_*`) and
//!   each core layer's four message queries gathered from the two global
//!   tables, exactly as the master converter stacks them;
//! * the released safetensors (`model.llm.*`), renamed and reshaped the way the
//!   master converter does (conv taps flipped, `w13` rows de-interleaved).
//!
//! Expert banks stay packed. GGUF NVFP4 banks pass through as stored (rlx's
//! `GgufNVFP4` is ggml's `block_nvfp4`); ModelOpt's NVFP4 (nibbles
//! interleaved, one E4M3 scale per 16) is rewritten losslessly into those
//! blocks. The per-expert factors (`*_exps.scale`, or ModelOpt's
//! `amax / outer_scale_denominator`) are served as `blk.N.ffn_*_exps.scale`
//! for the graph to apply after each expert matmul, as llama.cpp does.

use crate::inkling2::config::{GgufDialect, Inkling2Config};
use anyhow::{Context, Result, anyhow, bail};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_core::weight_loader::ggml_type_to_quant_scheme;
use rlx_flow::{GgufPackedBank, GgufPackedLinear, WeightSource};
use rlx_gguf::{GgmlType, GgufFile};
use rlx_ir::quant::QuantScheme;
use safetensors::Dtype;
use std::path::{Path, PathBuf};

pub const EMBED_KEY: &str = "token_embd.weight";

/// Controller kinds in message order: Q, K, V, FFN.
pub const CTRL: [&str; 4] = ["q", "k", "v", "ffn"];

enum Backing {
    Gguf {
        file: GgufFile,
        dialect: GgufDialect,
    },
    Hf {
        ck: SafetensorsCheckpoint,
    },
}

/// How to treat MXFP8 expert banks of the HF checkpoint (layers 20–23 of Mini).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mxfp8Banks {
    /// Keep the FP8 codes packed, with decoded group scales (exact).
    #[default]
    Packed,
    /// Dequantize to f32 — exact, 4 bytes per weight.
    Dense,
}

pub struct Inkling2Source {
    cfg: Inkling2Config,
    backing: Backing,
    path: PathBuf,
    mxfp8: Mxfp8Banks,
    dense_banks: bool,
    bf16_banks: bool,
    bf16_linears: bool,
    /// Serve float linears and expert banks re-encoded in this type
    /// ([`Self::with_carrier`]).
    carrier: Option<GgmlType>,
    /// With a carrier: the expert banks it serves (`None` = all).
    carried_banks: Option<std::collections::HashSet<String>>,
}

/// Row-major shape of a GGUF tensor (GGUF stores innermost first).
fn gguf_shape(t: &rlx_gguf::GgufTensor) -> Vec<usize> {
    t.shape.iter().rev().copied().collect()
}

fn find_gguf(dir: &Path) -> Result<Option<PathBuf>> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "gguf")
                && !p
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("mmproj"))
        })
        .collect();
    found.sort();
    match found.len() {
        0 => Ok(None),
        1 => Ok(found.pop()),
        n => bail!(
            "inkling2: {n} GGUF files in {}; pass one of them",
            dir.display()
        ),
    }
}

impl Inkling2Source {
    /// A `.gguf` file, a directory holding one, or an HF checkpoint directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let gguf = if path.is_file() {
            Some(path.to_path_buf())
        } else if path.join("config.json").is_file() {
            None
        } else {
            find_gguf(path)?
        };
        if let Some(g) = gguf {
            let file = GgufFile::from_path_mmap(&g)
                .with_context(|| format!("inkling2: opening {}", g.display()))?;
            let (cfg, dialect) = Inkling2Config::from_gguf(&file)?;
            return Ok(Self {
                cfg,
                backing: Backing::Gguf { file, dialect },
                path: g,
                mxfp8: Mxfp8Banks::default(),
                dense_banks: false,
                bf16_banks: false,
                bf16_linears: false,
                carrier: None,
                carried_banks: None,
            });
        }
        let cfg = Inkling2Config::from_json_path(path.join("config.json"))?;
        let ck = SafetensorsCheckpoint::open(path)
            .with_context(|| format!("inkling2: opening {}", path.display()))?;
        Ok(Self {
            cfg,
            backing: Backing::Hf { ck },
            path: path.to_path_buf(),
            mxfp8: Mxfp8Banks::default(),
            dense_banks: false,
            bf16_banks: false,
            bf16_linears: false,
            carrier: None,
            carried_banks: None,
        })
    }

    pub fn with_mxfp8(mut self, mode: Mxfp8Banks) -> Self {
        self.mxfp8 = mode;
        self
    }

    /// Serve every expert bank as f32 (a reference for the packed kernels).
    pub fn with_dense_banks(mut self, on: bool) -> Self {
        self.dense_banks = on;
        self
    }

    /// Keep GGUF BF16 expert banks packed (`QuantScheme::GgufBF16`, 2 bytes a
    /// weight) instead of widening them to f32. Only for devices whose
    /// `DequantGroupedMatMul` reads that scheme: [`Inkling2Model::open`] turns
    /// it on for the CPU and Metal. The `Q8_K_XL` GGUF holds 8.2 GB of them.
    ///
    /// [`Inkling2Model::open`]: super::Inkling2Model::open
    pub fn with_bf16_banks(mut self, on: bool) -> Self {
        self.bf16_banks = on;
        self
    }

    /// Keep GGUF BF16 linears (attention, loop control, LM head) packed for a
    /// `DequantMatMul` (`QuantScheme::GgufBF16`) instead of widening them to
    /// f32 matmul weights. Only where that op is fast: [`Inkling2Model::open`]
    /// turns it on for Metal (a GEMV at decode); CPU reads packed BF16 slower
    /// than f32 and MLX does not lower it. The `Q8_K_XL` GGUF holds 3.2 GB.
    ///
    /// [`Inkling2Model::open`]: super::Inkling2Model::open
    pub fn with_bf16_linears(mut self, on: bool) -> Self {
        self.bf16_linears = on;
        self
    }

    /// Serve every float (BF16 / F16 / F32) linear and every expert bank of a GGUF
    /// re-encoded in `carrier` (say `Q8_0`), so each one is a packed blob of
    /// one fixed scheme whose bytes can be replaced after compile (the
    /// quantization compiler swaps one weight at a time). Blobs are encoded
    /// at upload ([`Self::packed_bytes_cow`]), one at a time.
    pub fn with_carrier(mut self, carrier: Option<GgmlType>) -> Self {
        self.carrier = carrier;
        self
    }

    /// Carry only these expert banks (canonical keys); the rest are served
    /// as stored. Linears are carried either way. Holding every bank of
    /// Inkling-2-Mini in Q8_0 is ~22 GB against ~11 GB as NVFP4, so the
    /// quantization compiler measures banks a few at a time.
    pub fn with_carried_banks(mut self, banks: Option<std::collections::HashSet<String>>) -> Self {
        self.carried_banks = banks;
        self
    }

    pub fn carrier(&self) -> Option<GgmlType> {
        self.carrier
    }

    /// Whether `key` is served re-encoded in the carrier.
    pub fn carried(&self, key: &str) -> bool {
        self.carried_tensor(key).is_some()
    }

    /// The stored tensor behind `key` when it is served in the carrier.
    fn carried_tensor(&self, key: &str) -> Option<(GgmlType, &rlx_gguf::GgufTensor)> {
        let carrier = self.carrier?;
        let Backing::Gguf { file, dialect } = &self.backing else {
            return None;
        };
        if key == EMBED_KEY {
            return None;
        }
        let t = file.get(&gguf_stored_name(*dialect, key))?;
        let shape = gguf_shape(t);
        let cols = *shape.last()?;
        let bank = key.ends_with("_exps.weight") && shape.len() == 3;
        if bank
            && self
                .carried_banks
                .as_ref()
                .is_some_and(|b| !b.contains(key))
        {
            return None;
        }
        let float = matches!(t.dtype, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32);
        let fits = rlx_gguf::bytes_for_public(carrier, cols).is_some();
        ((bank || (float && shape.len() == 2)) && fits).then_some((carrier, t))
    }

    /// The values of `key` as stored (expert banks without their per-expert
    /// factor), its row-major shape and stored type: what the carrier and
    /// the quantization compiler start from.
    pub fn stored_values(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>, GgmlType)> {
        let Backing::Gguf { file, dialect } = &self.backing else {
            bail!("inkling2: stored values need a GGUF source");
        };
        let name = gguf_stored_name(*dialect, key);
        let t = file
            .get(&name)
            .ok_or_else(|| anyhow!("inkling2 GGUF: no tensor `{name}`"))?;
        let data = rlx_gguf::dequant_typed(t.dtype, file.tensor_bytes(t)?, t.n_elements(), &name)?;
        Ok((data, gguf_shape(t), t.dtype))
    }

    /// The packed scheme a 2-D linear of `dtype` is served in.
    fn linear_scheme(&self, dtype: GgmlType) -> Option<QuantScheme> {
        ggml_type_to_quant_scheme(dtype).or_else(|| {
            (self.bf16_linears && dtype == GgmlType::BF16).then_some(QuantScheme::GgufBF16)
        })
    }

    /// The packed scheme an expert bank of `dtype` is served in.
    fn bank_scheme(&self, dtype: GgmlType) -> Option<QuantScheme> {
        ggml_type_to_quant_scheme(dtype).or_else(|| {
            (self.bf16_banks && dtype == GgmlType::BF16).then_some(QuantScheme::GgufBF16)
        })
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.cfg
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn dialect(&self) -> Option<GgufDialect> {
        match &self.backing {
            Backing::Gguf { dialect, .. } => Some(*dialect),
            Backing::Hf { .. } => None,
        }
    }

    pub fn gguf(&self) -> Option<&GgufFile> {
        match &self.backing {
            Backing::Gguf { file, .. } => Some(file),
            Backing::Hf { .. } => None,
        }
    }

    /// Raw (un-normalized) embedding rows for `ids`, `[ids.len() · hidden]`.
    pub fn embed_rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.cfg.hidden;
        let mut out = Vec::with_capacity(ids.len() * d);
        let mut seen: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::with_capacity(ids.len().min(64));
        match &self.backing {
            Backing::Gguf { file, .. } => {
                let t = file
                    .get(EMBED_KEY)
                    .ok_or_else(|| anyhow!("inkling2: no `{EMBED_KEY}`"))?;
                let row = rlx_gguf::bytes_for_public(t.dtype, d)
                    .ok_or_else(|| anyhow!("inkling2: embedding rows not block-aligned"))?;
                let all = file.tensor_bytes(t)?;
                for &id in ids {
                    let id = id as usize;
                    if id >= self.cfg.vocab {
                        bail!(
                            "inkling2: token id {id} past the vocabulary ({})",
                            self.cfg.vocab
                        );
                    }
                    if let Some(&off) = seen.get(&id) {
                        out.extend_from_within(off..off + d);
                    } else {
                        let off = out.len();
                        let bytes = &all[id * row..(id + 1) * row];
                        out.extend(rlx_gguf::dequant_typed(t.dtype, bytes, d, EMBED_KEY)?);
                        seen.insert(id, off);
                    }
                }
            }
            Backing::Hf { ck } => {
                for &id in ids {
                    let id = id as usize;
                    if id >= self.cfg.vocab {
                        bail!(
                            "inkling2: token id {id} past the vocabulary ({})",
                            self.cfg.vocab
                        );
                    }
                    if let Some(&off) = seen.get(&id) {
                        out.extend_from_within(off..off + d);
                    } else {
                        let off = out.len();
                        let rows =
                            ck.load_tensor_rows_f32("model.llm.embed.weight", &[id as u32], d)?;
                        out.extend(rows.into_iter().flatten());
                        seen.insert(id, off);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Every canonical name the text model reads, in a fixed order.
    pub fn canonical_keys(cfg: &Inkling2Config) -> Vec<String> {
        let mut k: Vec<String> = [
            EMBED_KEY,
            "token_embd_norm.weight",
            "output.weight",
            "output_norm.weight",
            "output_res_query.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        for l in 0..cfg.layers {
            let b = |s: &str| format!("blk.{l}.{s}");
            for s in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_gate.weight",
                "attn_rel.weight",
                "attn_sink_proj.weight",
                "attn_q_clip.weight",
                "attn_rel_clip.weight",
                "attn_rel_bias.weight",
                "attn_k_conv.weight",
                "attn_v_conv.weight",
                "attn_post_conv.weight",
                "ffn_post_conv.weight",
                "ffn_res_query.weight",
                "ffn_norm.weight",
                "ffn_gate_inp.weight",
                "exp_probs_b.bias",
                "ffn_gate_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                k.push(b(s));
            }
            if cfg.swa[l] {
                k.push(b("attn_norm.weight"));
            } else {
                for s in [
                    "attn_q_inp_norm.weight",
                    "attn_k_inp_norm.weight",
                    "attn_v_inp_norm.weight",
                    "attn_k_conv_proj.weight",
                    "attn_v_conv_proj.weight",
                ] {
                    k.push(b(s));
                }
            }
            if l > 0 {
                k.push(b("attn_res_query.weight"));
            }
            if cfg.looped.is_some_and(|lp| (lp.start..lp.end).contains(&l)) {
                k.push(b("loop_msg_query.weight"));
                for c in CTRL {
                    for p in ["down", "gain", "forget"] {
                        k.push(b(&format!("loop_{c}_ctrl_{p}.weight")));
                    }
                }
            }
        }
        k
    }

    // ---- GGUF --------------------------------------------------------------

    fn gguf_f32(file: &GgufFile, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = file
            .get(name)
            .ok_or_else(|| anyhow!("inkling2 GGUF: no tensor `{name}`"))?;
        if t.dtype == GgmlType::NVFP4 {
            bail!("inkling2 GGUF: `{name}` is NVFP4 outside an expert bank");
        }
        let bytes = file.tensor_bytes(t)?;
        let data = rlx_gguf::dequant_typed(t.dtype, bytes, t.n_elements(), name)?;
        Ok((data, gguf_shape(t)))
    }

    /// Message queries of core layer `layer` as `[4, D]` (Q, K, V, FFN).
    fn msg_query(&self, layer: usize) -> Result<(Vec<f32>, Vec<usize>)> {
        let lp = self
            .cfg
            .looped
            .ok_or_else(|| anyhow!("inkling2: message queries without a loop"))?;
        let i = layer - lp.start;
        let (q, kv) = match &self.backing {
            Backing::Gguf { file, dialect } => {
                if *dialect == GgufDialect::Loop {
                    return Self::gguf_f32(file, &format!("blk.{layer}.loop_msg_query.weight"));
                }
                (
                    Self::gguf_f32(file, "loop_res_query.weight")?.0,
                    Self::gguf_f32(file, "loop_kv_res_query.weight")?.0,
                )
            }
            Backing::Hf { ck } => (
                ck.load_tensor_f32("model.llm.middle_cycle_cross_pass_queries")?
                    .0,
                ck.load_tensor_f32("model.llm.middle_cycle_cross_pass_kv_queries")?
                    .0,
            ),
        };
        let d = self.cfg.hidden;
        if q.len() != 2 * lp.core() * d || kv.len() != q.len() {
            bail!("inkling2: cross-pass query tables do not match the loop core");
        }
        let row = |t: &[f32], r: usize| t[r * d..(r + 1) * d].to_vec();
        let mut out = row(&q, 2 * i);
        out.extend(row(&kv, 2 * i));
        out.extend(row(&kv, 2 * i + 1));
        out.extend(row(&q, 2 * i + 1));
        Ok((out, vec![4, d]))
    }

    // ---- HF ----------------------------------------------------------------

    fn hf_f32(&self, ck: &SafetensorsCheckpoint, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (name, tf) =
            hf_name(&self.cfg, key).ok_or_else(|| anyhow!("inkling2: no HF tensor for `{key}`"))?;
        if tf == HfTf::Deinterleave || key.ends_with("_exps.weight") {
            return self.hf_bank_f32(ck, &name, tf);
        }
        let (data, shape) = ck
            .load_tensor_f32(&name)
            .with_context(|| format!("inkling2: reading `{name}` for `{key}`"))?;
        Ok(match tf {
            HfTf::Id => (data, shape),
            HfTf::Transpose => {
                let (r, c) = (shape[0], shape[1]);
                (transpose(&data, r, c), vec![c, r])
            }
            HfTf::Squeeze => {
                let (c, k) = (shape[0], *shape.last().unwrap());
                (data, vec![c, k])
            }
            HfTf::FlipT => {
                // static [K, C], row = backward lag → [C, K], column K-1 = lag 0.
                let (k, c) = (shape[0], shape[1]);
                let mut out = vec![0f32; k * c];
                for lag in 0..k {
                    for ch in 0..c {
                        out[ch * k + (k - 1 - lag)] = data[lag * c + ch];
                    }
                }
                (out, vec![c, k])
            }
            HfTf::Deinterleave => unreachable!(),
        })
    }

    /// A whole bank dequantized to f32 `[E, out, in]` (float, NVFP4 or MXFP8).
    fn hf_bank_f32(
        &self,
        ck: &SafetensorsCheckpoint,
        name: &str,
        tf: HfTf,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let bank = HfBank::read(ck, name)?;
        let (e, rows, cols) = (bank.experts, bank.rows, bank.cols);
        let mut out = vec![0f32; e * rows * cols];
        for x in 0..e {
            for r in 0..rows {
                let dst = if tf == HfTf::Deinterleave {
                    deinterleaved_row(r, rows)
                } else {
                    r
                };
                bank.dequant_row(x, r, &mut out[(x * rows + dst) * cols..][..cols])?;
            }
        }
        Ok((out, vec![e, rows, cols]))
    }

    fn hf_bank_packed(&self, ck: &SafetensorsCheckpoint, key: &str) -> Result<Option<PackedBank>> {
        let Some((name, tf)) = hf_name(&self.cfg, key) else {
            return Ok(None);
        };
        let bank = HfBank::read(ck, &name)?;
        let (e, rows, cols) = (bank.experts, bank.rows, bank.cols);
        let (scheme, row_bytes) = match bank.kind {
            HfBankKind::Float => return Ok(None),
            HfBankKind::Nvfp4 { .. } if cols.is_multiple_of(64) => {
                (QuantScheme::GgufNVFP4, cols / 64 * 36)
            }
            HfBankKind::Nvfp4 { .. } => return Ok(None),
            HfBankKind::Mxfp8 if self.mxfp8 == Mxfp8Banks::Dense => return Ok(None),
            HfBankKind::Mxfp8 => (QuantScheme::MlxMxfp8 { group_size: 32 }, cols),
        };
        let mxfp8 = matches!(bank.kind, HfBankKind::Mxfp8);
        let groups = cols / 32;
        let mut w_q = vec![0u8; e * rows * row_bytes];
        let mut group_scales = vec![0f32; if mxfp8 { e * rows * groups } else { 0 }];
        for x in 0..e {
            for r in 0..rows {
                let dst = if tf == HfTf::Deinterleave {
                    deinterleaved_row(r, rows)
                } else {
                    r
                };
                let out = &mut w_q[(x * rows + dst) * row_bytes..][..row_bytes];
                if mxfp8 {
                    let row = x * rows + r;
                    out.copy_from_slice(&bank.data[row * cols..(row + 1) * cols]);
                    for (g, d) in group_scales[(x * rows + dst) * groups..][..groups]
                        .iter_mut()
                        .enumerate()
                    {
                        let s = bank.scale[row * groups + g];
                        if s == 0xFF {
                            bail!("{name}: UE8M0 scale byte 0xff is NaN");
                        }
                        *d = 2f32.powi(s as i32 - 127);
                    }
                } else {
                    bank.nvfp4_row_to_ggml(x, r, out);
                }
            }
        }
        let scale = match bank.kind {
            HfBankKind::Nvfp4 { ref global } => Some(global.clone()),
            _ => None,
        };
        Ok(Some(PackedBank {
            bank: GgufPackedBank {
                w_q,
                scheme,
                num_experts: e,
                out_dim: rows,
                in_dim: cols,
            },
            scale,
            mlx_scales: mxfp8.then_some(group_scales),
        }))
    }

    // ---- shared -------------------------------------------------------------

    /// A canonical tensor as f32, row-major.
    pub fn tensor(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some(l) = key
            .strip_prefix("blk.")
            .and_then(|r| r.strip_suffix(".loop_msg_query.weight"))
        {
            return self.msg_query(l.parse()?);
        }
        if let Some(bank) = scale_bank(key) {
            return self.expert_scale(&bank)?.map_or_else(
                || bail!("inkling2: `{bank}` has no per-expert scale"),
                |s| {
                    let n = s.len();
                    Ok((s, vec![n]))
                },
            );
        }
        match &self.backing {
            Backing::Gguf { file, dialect } => {
                let name = gguf_stored_name(*dialect, key);
                if !key.ends_with("_exps.weight") {
                    return Self::gguf_f32(file, &name);
                }
                // Dense banks carry their per-expert factor; only packed ones
                // leave it to the graph.
                let t = file
                    .get(&name)
                    .ok_or_else(|| anyhow!("inkling2 GGUF: no tensor `{name}`"))?;
                let shape = gguf_shape(t);
                let mut data =
                    rlx_gguf::dequant_typed(t.dtype, file.tensor_bytes(t)?, t.n_elements(), &name)?;
                if let Some(s) = self.expert_scale(key)? {
                    let per = data.len() / s.len();
                    for (i, v) in data.iter_mut().enumerate() {
                        *v *= s[i / per];
                    }
                }
                Ok((data, shape))
            }
            Backing::Hf { ck } => self.hf_f32(ck, key),
        }
    }

    /// Per-expert factor applied after each expert matmul of bank `key`.
    pub fn expert_scale(&self, key: &str) -> Result<Option<Vec<f32>>> {
        match &self.backing {
            Backing::Gguf { file, dialect } => {
                let scale = format!(
                    "{}.scale",
                    gguf_stored_name(*dialect, key).trim_end_matches(".weight")
                );
                if file.get(&scale).is_none() {
                    return Ok(None);
                }
                Ok(Some(Self::gguf_f32(file, &scale)?.0))
            }
            Backing::Hf { ck } => {
                let Some((name, _)) = hf_name(&self.cfg, key) else {
                    return Ok(None);
                };
                if !ck.contains(&format!("{name}_amax")) {
                    return Ok(None);
                }
                Ok(Some(HfBank::nvfp4_global(ck, &name)?))
            }
        }
    }

    /// Whether the source serves canonical `key` (incl. synthesized ones).
    pub fn contains(&self, key: &str) -> bool {
        if key.ends_with(".loop_msg_query.weight") {
            return self.cfg.looped.is_some();
        }
        if let Some(bank) = scale_bank(key) {
            return self.expert_scale(&bank).ok().flatten().is_some();
        }
        match &self.backing {
            Backing::Gguf { file, dialect } => file.get(&gguf_stored_name(*dialect, key)).is_some(),
            Backing::Hf { ck } => hf_name(&self.cfg, key).is_some_and(|(n, _)| ck.contains(&n)),
        }
    }

    /// A 2-D projection as its stored quant blob, when it is packed.
    /// Whether [`Self::packed_linear`] would return a packed weight for
    /// `key`, without reading it.
    pub fn is_packed_linear(&self, key: &str) -> bool {
        let Backing::Gguf { file, dialect } = &self.backing else {
            return false;
        };
        self.carried(key)
            || file
                .get(&gguf_stored_name(*dialect, key))
                .is_some_and(|t| gguf_shape(t).len() == 2 && self.linear_scheme(t.dtype).is_some())
    }

    /// [`Self::packed_linear`] without reading the bytes: the blob reference,
    /// scheme and output width.
    pub fn packed_linear_ref(
        &self,
        key: &str,
    ) -> Result<Option<(PackedBytes, QuantScheme, usize)>> {
        let Backing::Gguf { file, dialect } = &self.backing else {
            return Ok(None);
        };
        if let Some((c, t)) = self.carried_tensor(key) {
            let scheme = ggml_type_to_quant_scheme(c)
                .ok_or_else(|| anyhow!("inkling2: carrier {c} has no packed scheme"))?;
            let len = rlx_gguf::bytes_for_public(c, t.n_elements()).unwrap_or(0);
            let bytes = PackedBytes::Carrier {
                key: key.to_string(),
                len,
            };
            return Ok(Some((bytes, scheme, gguf_shape(t)[0])));
        }
        let name = gguf_stored_name(*dialect, key);
        let Some(t) = file.get(&name) else {
            return Ok(None);
        };
        let shape = gguf_shape(t);
        let Some(scheme) = self.linear_scheme(t.dtype).filter(|_| shape.len() == 2) else {
            return Ok(None);
        };
        let len = file.tensor_bytes(t)?.len();
        Ok(Some((PackedBytes::Gguf { name, len }, scheme, shape[0])))
    }

    /// [`Self::packed_bank`] with the bytes as a [`PackedBytes`] reference
    /// (the returned bank's `w_q` is empty).
    pub fn packed_bank_ref(&self, key: &str) -> Result<Option<(PackedBank, PackedBytes)>> {
        if self.dense_banks {
            return Ok(None);
        }
        match &self.backing {
            Backing::Gguf { file, dialect } => {
                let name = gguf_stored_name(*dialect, key);
                let Some(t) = file.get(&name) else {
                    return Ok(None);
                };
                let shape = gguf_shape(t);
                if shape.len() != 3 {
                    bail!("inkling2: bank `{name}` is {shape:?}, expected [experts, out, in]");
                }
                if let Some((c, _)) = self.carried_tensor(key) {
                    let scheme = self
                        .bank_scheme(c)
                        .ok_or_else(|| anyhow!("inkling2: carrier {c} has no bank scheme"))?;
                    let len = rlx_gguf::bytes_for_public(c, t.n_elements()).unwrap_or(0);
                    let bank = PackedBank {
                        bank: GgufPackedBank {
                            w_q: Vec::new(),
                            scheme,
                            num_experts: shape[0],
                            out_dim: shape[1],
                            in_dim: shape[2],
                        },
                        scale: self.expert_scale(key)?,
                        mlx_scales: None,
                    };
                    let bytes = PackedBytes::Carrier {
                        key: key.to_string(),
                        len,
                    };
                    return Ok(Some((bank, bytes)));
                }
                let Some(scheme) = self.bank_scheme(t.dtype) else {
                    return Ok(None);
                };
                let len = file.tensor_bytes(t)?.len();
                check_bank_bytes(&name, t.dtype, len, t.n_elements())?;
                let bank = PackedBank {
                    bank: GgufPackedBank {
                        w_q: Vec::new(),
                        scheme,
                        num_experts: shape[0],
                        out_dim: shape[1],
                        in_dim: shape[2],
                    },
                    scale: self.expert_scale(key)?,
                    mlx_scales: None,
                };
                Ok(Some((bank, PackedBytes::Gguf { name, len })))
            }
            Backing::Hf { ck } => Ok(self.hf_bank_packed(ck, key)?.map(|mut b| {
                let bytes = PackedBytes::Owned(std::mem::take(&mut b.bank.w_q));
                (b, bytes)
            })),
        }
    }

    /// The bytes a [`PackedBytes`] names: borrowed from the GGUF mmap, or the
    /// owned buffer.
    pub fn packed_bytes<'a>(&'a self, b: &'a PackedBytes) -> Result<&'a [u8]> {
        match b {
            PackedBytes::Owned(v) => Ok(v),
            PackedBytes::Carrier { key, .. } => {
                bail!("inkling2: carrier blob `{key}` is encoded at upload (packed_bytes_cow)")
            }
            PackedBytes::Gguf { name, .. } => {
                let Backing::Gguf { file, .. } = &self.backing else {
                    bail!("inkling2: GGUF blob `{name}` from a non-GGUF source");
                };
                let t = file
                    .get(name)
                    .ok_or_else(|| anyhow!("inkling2: no GGUF tensor `{name}`"))?;
                Ok(file.tensor_bytes(t)?)
            }
        }
    }

    /// [`Self::packed_bytes`], encoding a carrier blob from the stored values.
    pub fn packed_bytes_cow<'a>(
        &'a self,
        b: &'a PackedBytes,
    ) -> Result<std::borrow::Cow<'a, [u8]>> {
        match b {
            PackedBytes::Carrier { key, .. } => {
                let c = self
                    .carrier
                    .ok_or_else(|| anyhow!("inkling2: carrier blob `{key}` without a carrier"))?;
                let (v, _, _) = self.stored_values(key)?;
                Ok(std::borrow::Cow::Owned(rlx_gguf::quantize(&v, c)?))
            }
            _ => self.packed_bytes(b).map(std::borrow::Cow::Borrowed),
        }
    }

    pub fn packed_linear(&self, key: &str) -> Result<Option<GgufPackedLinear>> {
        // F16 / F32 projections load as f32 matmul weights, BF16 ones too
        // unless `with_bf16_linears`: a packed BF16 `DequantMatMul` is slower
        // on CPU and MLX does not lower it.
        let Backing::Gguf { file, dialect } = &self.backing else {
            return Ok(None);
        };
        let Some(t) = file.get(&gguf_stored_name(*dialect, key)) else {
            return Ok(None);
        };
        let shape = gguf_shape(t);
        let Some(scheme) = self.linear_scheme(t.dtype).filter(|_| shape.len() == 2) else {
            return Ok(None);
        };
        Ok(Some(GgufPackedLinear {
            w_q: file.tensor_bytes(t)?.to_vec(),
            scheme,
            in_dim: shape[1],
            out_dim: shape[0],
            bias: Vec::new(),
        }))
    }

    /// An expert bank packed in a scheme `DequantGroupedMatMul` reads, plus
    /// its per-expert factor; `None` when it is only available as f32.
    pub fn packed_bank(&self, key: &str) -> Result<Option<PackedBank>> {
        if self.dense_banks {
            return Ok(None);
        }
        match &self.backing {
            Backing::Gguf { file, dialect } => {
                let name = gguf_stored_name(*dialect, key);
                let Some(t) = file.get(&name) else {
                    return Ok(None);
                };
                let shape = gguf_shape(t);
                if shape.len() != 3 {
                    bail!("inkling2: bank `{name}` is {shape:?}, expected [experts, out, in]");
                }
                let bytes = file.tensor_bytes(t)?;
                let Some(scheme) = self.bank_scheme(t.dtype) else {
                    return Ok(None);
                };
                check_bank_bytes(&name, t.dtype, bytes.len(), t.n_elements())?;
                let w_q = bytes.to_vec();
                Ok(Some(PackedBank {
                    bank: GgufPackedBank {
                        w_q,
                        scheme,
                        num_experts: shape[0],
                        out_dim: shape[1],
                        in_dim: shape[2],
                    },
                    scale: self.expert_scale(key)?,
                    mlx_scales: None,
                }))
            }
            Backing::Hf { ck } => self.hf_bank_packed(ck, key),
        }
    }
}

/// The stored GGUF name of a canonical key (unrolled dialect renames the
/// loop controllers).
pub fn gguf_stored_name(dialect: GgufDialect, key: &str) -> String {
    if dialect == GgufDialect::Loop {
        return key.to_string();
    }
    for (canon, old) in [
        ("loop_q_ctrl_", "loop_attn_"),
        ("loop_k_ctrl_", "loop_k_"),
        ("loop_v_ctrl_", "loop_v_"),
        ("loop_ffn_ctrl_", "loop_mlp_"),
    ] {
        if let Some(i) = key.find(canon) {
            return format!("{}{old}{}", &key[..i], &key[i + canon.len()..]);
        }
    }
    key.to_string()
}

/// Raw HF name and the reshaping that turns it into the canonical tensor.
fn hf_name(cfg: &Inkling2Config, key: &str) -> Option<(String, HfTf)> {
    let m = |s: &str| format!("model.llm.{s}");
    let top = match key {
        EMBED_KEY => Some(("embed.weight".to_string(), HfTf::Id)),
        "token_embd_norm.weight" => Some(("embed_norm.weight".to_string(), HfTf::Id)),
        "output.weight" => Some(("unembed.weight".to_string(), HfTf::Id)),
        "output_norm.weight" => Some(("norm.weight".to_string(), HfTf::Id)),
        "output_res_query.weight" => Some(("attn_res.output_query".to_string(), HfTf::Id)),
        _ => None,
    };
    if let Some((n, tf)) = top {
        return Some((m(&n), tf));
    }
    let rest = key.strip_prefix("blk.")?;
    let (l, s) = rest.split_once('.')?;
    let l: usize = l.parse().ok()?;
    let lay = |s: &str| m(&format!("layers.{l}.{s}"));
    let at = |s: &str| m(&format!("layers.{l}.attn.{s}"));
    let full = !cfg.swa.get(l).copied().unwrap_or(true);
    let (name, tf) = match s {
        "attn_q.weight" => (at("wq_du.weight"), HfTf::Id),
        "attn_k.weight" => (at("wk_dv.weight"), HfTf::Id),
        "attn_v.weight" => (at("wv_dv.weight"), HfTf::Id),
        "attn_output.weight" => (at("wo_ud.weight"), HfTf::Id),
        "attn_gate.weight" => (at("gate_attn.weight"), HfTf::Id),
        "attn_rel.weight" => (at("wr_du.weight"), HfTf::Id),
        "attn_sink_proj.weight" => (at("attn_sink_proj.weight"), HfTf::Id),
        "attn_q_clip.weight" => (at("q_l2_clip.scale"), HfTf::Id),
        "attn_rel_clip.weight" => (at("rel_l2_clip.scale"), HfTf::Id),
        "attn_rel_bias.weight" => (at("rel_logits_proj.proj"), HfTf::Transpose),
        "attn_k_conv.weight" if full => (at("k_sconv.static_w"), HfTf::FlipT),
        "attn_v_conv.weight" if full => (at("v_sconv.static_w"), HfTf::FlipT),
        "attn_k_conv.weight" => (at("k_sconv.weight"), HfTf::Squeeze),
        "attn_v_conv.weight" => (at("v_sconv.weight"), HfTf::Squeeze),
        "attn_k_conv_proj.weight" => (at("k_sconv.weight_proj"), HfTf::Id),
        "attn_v_conv_proj.weight" => (at("v_sconv.weight_proj"), HfTf::Id),
        "attn_post_conv.weight" => (lay("attn_sconv.weight"), HfTf::Squeeze),
        "ffn_post_conv.weight" => (lay("mlp_sconv.weight"), HfTf::Squeeze),
        "attn_norm.weight" => (lay("attn_norm.weight"), HfTf::Id),
        "attn_q_inp_norm.weight" => (lay("q_input_norm.weight"), HfTf::Id),
        "attn_k_inp_norm.weight" => (lay("k_input_norm.weight"), HfTf::Id),
        "attn_v_inp_norm.weight" => (lay("v_input_norm.weight"), HfTf::Id),
        "attn_res_query.weight" if l > 0 => {
            (m(&format!("attn_res.attn_queries.{}", l - 1)), HfTf::Id)
        }
        "ffn_res_query.weight" => (m(&format!("attn_res.mlp_queries.{l}")), HfTf::Id),
        "ffn_norm.weight" => (lay("mlp_norm.weight"), HfTf::Id),
        "ffn_gate_inp.weight" => (lay("mlp.gate.weight"), HfTf::Id),
        "exp_probs_b.bias" => (lay("mlp.gate.bias"), HfTf::Id),
        "ffn_gate_up_exps.weight" => (lay("mlp.experts.w13_weight"), HfTf::Deinterleave),
        "ffn_down_exps.weight" => (lay("mlp.experts.w2_weight"), HfTf::Id),
        _ => {
            let rest = s.strip_prefix("loop_")?.strip_suffix(".weight")?;
            let (c, part) = rest.split_once("_ctrl_")?;
            let kind = match c {
                "q" => "attn",
                "k" => "k",
                "v" => "v",
                "ffn" => "mlp",
                _ => return None,
            };
            (lay(&format!("controllers.{kind}.{part}_weight")), HfTf::Id)
        }
    };
    Some((name, tf))
}

/// The raw HF (`model.llm.*`) tensor a canonical key is read from.
pub fn hf_stored_name(cfg: &Inkling2Config, key: &str) -> Option<String> {
    hf_name(cfg, key).map(|(n, _)| n)
}

/// Row-major shape of every canonical tensor, as llama.cpp's
/// `load_arch_tensors` declares them (relative-bias extent: the window on
/// sliding layers, `rel_extent` on full ones).
pub fn expected_shapes(cfg: &Inkling2Config) -> Vec<(String, Vec<usize>)> {
    let (d, v, e, k) = (cfg.hidden, cfg.vocab, cfg.experts, cfg.conv_k);
    Inkling2Source::canonical_keys(cfg)
        .into_iter()
        .map(|key| {
            let shape = match key.as_str() {
                "token_embd.weight" | "output.weight" => vec![v, d],
                "token_embd_norm.weight" | "output_norm.weight" | "output_res_query.weight" => {
                    vec![d]
                }
                _ => {
                    let rest = key.strip_prefix("blk.").unwrap();
                    let (l, s) = rest.split_once('.').unwrap();
                    let l: usize = l.parse().unwrap();
                    let (h, kv, hd) = (cfg.heads[l], cfg.kv_heads[l], cfg.head_dim[l]);
                    let ext = if cfg.swa[l] {
                        cfg.window
                    } else {
                        cfg.rel_extent
                    };
                    let r = cfg.looped.map_or(0, |lp| lp.gate_rank);
                    match s {
                        "attn_q.weight" | "attn_gate.weight" => vec![h * hd, d],
                        "attn_k.weight" | "attn_v.weight" => vec![kv * hd, d],
                        "attn_output.weight" => vec![d, h * hd],
                        "attn_rel.weight" => vec![h * cfg.d_rel, d],
                        "attn_sink_proj.weight" => vec![h, d],
                        "attn_q_clip.weight" => vec![h, hd],
                        "attn_rel_clip.weight" => vec![h, cfg.d_rel],
                        "attn_rel_bias.weight" => vec![ext, cfg.d_rel],
                        "attn_k_conv.weight" | "attn_v_conv.weight" => vec![kv * hd, k],
                        "attn_post_conv.weight" | "ffn_post_conv.weight" => vec![d, k],
                        "attn_k_conv_proj.weight" | "attn_v_conv_proj.weight" => vec![kv * k, d],
                        "attn_res_query.weight" if !cfg.swa[l] => vec![3, d],
                        "ffn_gate_inp.weight" => vec![e, d],
                        "exp_probs_b.bias" => vec![e],
                        "ffn_gate_up_exps.weight" => vec![e, 2 * cfg.moe_inter, d],
                        "ffn_down_exps.weight" => vec![e, d, cfg.moe_inter],
                        "loop_msg_query.weight" => vec![4, d],
                        s if s.ends_with("_ctrl_down.weight") => vec![r, 2 * d],
                        s if s.contains("_ctrl_") => vec![d, r],
                        _ => vec![d],
                    }
                }
            };
            (key, shape)
        })
        .collect()
}

/// `blk.N.ffn_*_exps.scale` → its bank `blk.N.ffn_*_exps.weight`.
fn scale_bank(key: &str) -> Option<String> {
    key.strip_suffix(".scale")
        .filter(|b| b.ends_with("_exps"))
        .map(|b| format!("{b}.weight"))
}

/// Canonical row of raw `w13` row `r`: even rows are the gate, odd the up.
fn deinterleaved_row(r: usize, rows: usize) -> usize {
    if r.is_multiple_of(2) {
        r / 2
    } else {
        rows / 2 + r / 2
    }
}

fn check_bank_bytes(name: &str, dtype: GgmlType, have: usize, n: usize) -> Result<()> {
    match rlx_gguf::bytes_for_public(dtype, n) {
        Some(want) if want == have => Ok(()),
        want => bail!(
            "inkling2: `{name}` is {dtype:?} with {have} bytes, rlx expects {want:?}: a block \
             layout this rlx-gguf does not know"
        ),
    }
}

fn transpose(d: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut o = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            o[j * r + i] = d[i * c + j];
        }
    }
    o
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HfTf {
    Id,
    Transpose,
    /// `[C, 1, K]` → `[C, K]`.
    Squeeze,
    /// `[K, C]` lag-major → `[C, K]` with column `K-1` the current token.
    FlipT,
    /// `w13`: rows interleaved gate/up → gate rows then up rows.
    Deinterleave,
}

/// Where a packed blob's bytes come from at upload: built in memory (HF
/// rewrites), or a GGUF tensor read in place from the mmap — so a graph build
/// copies nothing and an upload skipped for a shared weight reads nothing.
#[derive(Debug, Clone)]
pub enum PackedBytes {
    Owned(Vec<u8>),
    Gguf {
        name: String,
        len: usize,
    },
    /// Canonical `key` re-encoded in the source's carrier at upload.
    Carrier {
        key: String,
        len: usize,
    },
}

impl PackedBytes {
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Gguf { len, .. } | Self::Carrier { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct PackedBank {
    /// Packed bytes; for an `Mlx*` scheme the raw codes (one slab per expert).
    pub bank: GgufPackedBank,
    pub scale: Option<Vec<f32>>,
    /// Decoded group scales `[E, out, in / 32]` of an `Mlx*` bank.
    pub mlx_scales: Option<Vec<f32>>,
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// ModelOpt NVFP4 (byte `i` holds values `2i` low and `2i + 1` high; one
/// scale byte per 16 values) → ggml `block_nvfp4` (per 64 values: the four
/// scale bytes, then per 16-value group `s` byte `8s + j` holding values
/// `16s + j` low and `16s + j + 8` high). `packed.len()` must be a multiple
/// of 32 (64 values).
pub fn nvfp4_modelopt_to_ggml(packed: &[u8], scales: &[u8], out: &mut [u8]) {
    let nib = |v: usize| {
        let b = packed[v / 2];
        if v.is_multiple_of(2) {
            b & 0x0F
        } else {
            b >> 4
        }
    };
    for (blk, o) in out.as_chunks_mut::<36>().0.iter_mut().enumerate() {
        o[..4].copy_from_slice(&scales[blk * 4..blk * 4 + 4]);
        for s in 0..4 {
            for j in 0..8 {
                let v = blk * 64 + s * 16 + j;
                o[4 + s * 8 + j] = nib(v) | (nib(v + 8) << 4);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum HfBankKind {
    Float,
    /// Per-expert `amax / outer_scale_denominator`.
    Nvfp4 {
        global: Vec<f32>,
    },
    Mxfp8,
}

/// One raw HF expert bank: `[E, rows, cols]` logical.
struct HfBank {
    kind: HfBankKind,
    data: Vec<u8>,
    dtype: Dtype,
    scale: Vec<u8>,
    experts: usize,
    rows: usize,
    cols: usize,
}

impl HfBank {
    fn nvfp4_global(ck: &SafetensorsCheckpoint, name: &str) -> Result<Vec<f32>> {
        let (amax, _) = ck.load_tensor_f32(&format!("{name}_amax"))?;
        let (den, _) = ck.load_tensor_f32(&format!("{name}_outer_scale_denominator"))?;
        let d = *den
            .first()
            .ok_or_else(|| anyhow!("{name}: empty outer_scale_denominator"))?;
        if !(d.is_finite() && d > 0.0) {
            bail!("{name}: outer_scale_denominator {d} is not finite and positive");
        }
        Ok(amax.iter().map(|a| a / d).collect())
    }

    fn read(ck: &SafetensorsCheckpoint, name: &str) -> Result<Self> {
        let (data, dtype, shape) = ck.tensor_raw(name)?;
        if shape.len() != 3 {
            bail!("{name}: expected [experts, rows, cols], got {shape:?}");
        }
        let (experts, rows) = (shape[0], shape[1]);
        let scale_key = format!("{name}_scale");
        if !ck.contains(&scale_key) {
            if !matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                bail!("{name}: {dtype:?} bank without a `_scale`");
            }
            return Ok(Self {
                kind: HfBankKind::Float,
                data,
                dtype,
                scale: Vec::new(),
                experts,
                rows,
                cols: shape[2],
            });
        }
        let (scale, _, sshape) = ck.tensor_raw(&scale_key)?;
        let nvfp4 = ck.contains(&format!("{name}_amax"));
        let (cols, block) = if nvfp4 {
            (shape[2] * 2, 16)
        } else {
            (shape[2], 32)
        };
        if sshape != [experts, rows, cols / block] {
            bail!("{name}_scale: {sshape:?} does not give 1×{block} blocks of {shape:?}");
        }
        let kind = if nvfp4 {
            HfBankKind::Nvfp4 {
                global: Self::nvfp4_global(ck, name)?,
            }
        } else {
            HfBankKind::Mxfp8
        };
        Ok(Self {
            kind,
            data,
            dtype,
            scale,
            experts,
            rows,
            cols,
        })
    }

    /// One ModelOpt NVFP4 row (`cols / 2` interleaved nibble bytes, one E4M3
    /// scale per 16) as ggml `block_nvfp4`s (`cols / 64` × 36 bytes). The
    /// scale bytes carry over: ModelOpt's are E4M3 with the sign clear, which
    /// decodes as UE4M3 (0x7F, NaN in E4M3, is 0 in both decoders).
    fn nvfp4_row_to_ggml(&self, e: usize, r: usize, out: &mut [u8]) {
        let row = e * self.rows + r;
        let packed = &self.data[row * self.cols / 2..][..self.cols / 2];
        let scales = &self.scale[row * self.cols / 16..][..self.cols / 16];
        nvfp4_modelopt_to_ggml(packed, scales, out);
    }

    fn dequant_row(&self, e: usize, r: usize, out: &mut [f32]) -> Result<()> {
        let row = e * self.rows + r;
        let c = self.cols;
        match &self.kind {
            HfBankKind::Float => {
                let w = match self.dtype {
                    Dtype::F32 => 4,
                    _ => 2,
                };
                let b = &self.data[row * c * w..][..c * w];
                let v = rlx_core::safetensors_checkpoint::raw_to_f32("bank", self.dtype, b)?;
                out.copy_from_slice(&v);
            }
            HfBankKind::Nvfp4 { global } => {
                // Decoded straight from ModelOpt's layout: rows need not be
                // whole 64-value ggml blocks here.
                let packed = &self.data[row * c / 2..][..c / 2];
                let scales = &self.scale[row * c / 16..][..c / 16];
                let v: Vec<f32> = packed
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &b)| {
                        let s = rlx_gguf::mx_dequant::e4m3_scale_to_f32(scales[i / 8]);
                        [s * E2M1[(b & 0x0F) as usize], s * E2M1[(b >> 4) as usize]]
                    })
                    .collect();
                for (o, x) in out.iter_mut().zip(v) {
                    *o = x * global[e];
                }
            }
            HfBankKind::Mxfp8 => {
                let vals = &self.data[row * c..][..c];
                let scales = &self.scale[row * c / 32..][..c / 32];
                for (i, (o, &b)) in out.iter_mut().zip(vals).enumerate() {
                    let s = scales[i / 32];
                    if s == 0xFF {
                        bail!("MXFP8: UE8M0 scale byte 0xff is NaN");
                    }
                    *o = rlx_gguf::mx_dequant::e4m3_scale_to_f32(b) * 2f32.powi(s as i32 - 127);
                }
            }
        }
        Ok(())
    }
}

impl WeightSource for Inkling2Source {
    fn take(&mut self, key: &str, transpose_2d: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self.tensor(key)?;
        if transpose_2d && shape.len() == 2 {
            let (r, c) = (shape[0], shape[1]);
            return Ok((transpose(&data, r, c), vec![c, r]));
        }
        Ok((data, shape))
    }

    fn has(&self, key: &str) -> bool {
        self.contains(key)
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        self.packed_linear(key)
    }

    fn has_packed(&self, key: &str) -> bool {
        self.packed_linear(key).ok().flatten().is_some()
    }

    fn take_packed_bank(&mut self, key: &str) -> Result<Option<GgufPackedBank>> {
        // Only GGUF-scheme banks fit `DequantGroupedMatMul`.
        Ok(self
            .packed_bank(key)?
            .filter(|p| p.mlx_scales.is_none())
            .map(|p| p.bank))
    }

    fn keys(&self) -> Vec<String> {
        Self::canonical_keys(&self.cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modelopt_nvfp4_rewrite_keeps_every_value() {
        // Two 64-value blocks: every nibble at every position, scales across the
        // normal and subnormal range with the sign bit clear.
        let packed: Vec<u8> = (0..64u32).map(|i| ((i * 37 + 5) % 256) as u8).collect();
        let scales: Vec<u8> = (0..8u8)
            .map(|i| [0x38, 0x07, 0x41, 0x2a][i as usize % 4] + i)
            .collect();
        let want: Vec<f32> = packed
            .iter()
            .enumerate()
            .flat_map(|(i, &b)| {
                let s = rlx_gguf::mx_dequant::e4m3_scale_to_f32(scales[i / 8]);
                [s * E2M1[(b & 0x0F) as usize], s * E2M1[(b >> 4) as usize]]
            })
            .collect();
        let mut ggml = vec![0u8; 72];
        nvfp4_modelopt_to_ggml(&packed, &scales, &mut ggml);
        let got = rlx_gguf::mx_dequant::dequant_nvfp4(&ggml, 128).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn w13_rows_deinterleave() {
        let rows = 6;
        let got: Vec<usize> = (0..rows).map(|r| deinterleaved_row(r, rows)).collect();
        assert_eq!(got, vec![0, 3, 1, 4, 2, 5]);
    }
}
