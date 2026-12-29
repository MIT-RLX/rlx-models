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

//! LastKV novel-view synthesis (`ZefanCai/LastKV-NVS-DL3DV`, `-Objaverse`).
//!
//! A 24-layer, 768-wide decoder-only view transformer (LVSM-style). Every view
//! is one non-causal chunk of `(size/8)²` tokens built from its camera rays —
//! origin, direction, `o × d` — plus its RGB (zeros for a target view):
//!
//! ```text
//!   tokens  = LayerNorm(Linear(patchify([o, d, o×d, 2·rgb−1])))     [N, 768]
//!   block   = x + Attn(RMSNorm(x) | history);  x + SwiGLU(RMSNorm(x))
//!   rgb     = sigmoid(unpatchify(Linear(LayerNorm(x))))
//! ```
//!
//! **The history is the LastKV part.** After a *context* view passes through
//! the stack, its **last block's** attention input (`memory_in`) is
//! RMS-normalized and projected by that last block's `to_kv` into one K/V
//! pair, which every layer of every later view attends to alongside its own
//! transient K/V (`to_kv_mode = "shared_last"`, the release). The alternative
//! `"per_layer"` keeps the normalized features instead and projects them with
//! each layer's own `to_kv` on read. Target views read the history and never
//! extend it, so targets are independent of each other.
//!
//! | module | what |
//! |---|---|
//! | this | [`NvsConfig`], rays/patches on the host, the per-view graph |
//! | [`render`] | [`NvsRenderer`](render::NvsRenderer): `model.pt` in, images out |
//! | [`manifest`] | the reference's `scene.json` loader (resize-to-cover + crop) |

pub mod manifest;
pub mod render;

use anyhow::{Result, bail};
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{Activation, Op};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

/// How history keys/values are formed (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// One K/V pair from the last block's `to_kv` (the release).
    SharedLast,
    /// Normalized last-block features, projected per layer on read.
    PerLayer,
}

/// The released NVS architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvsConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub layers: usize,
    pub head_dim: usize,
    pub inter_multi: usize,
    /// RMS-normalize `memory_in` before it enters the history.
    pub vi_rms_norm: bool,
    pub kv_mode: KvMode,
}

impl Default for NvsConfig {
    fn default() -> Self {
        Self {
            image_size: 512,
            patch_size: 8,
            dim: 768,
            layers: 24,
            head_dim: 64,
            inter_multi: 3,
            vi_rms_norm: true,
            kv_mode: KvMode::SharedLast,
        }
    }
}

impl NvsConfig {
    /// `objaverse` (1024²) or `dl3dv` (512²).
    pub fn for_domain(domain: &str) -> Result<Self> {
        let image_size = match domain.to_ascii_lowercase().as_str() {
            "objaverse" => 1024,
            "dl3dv" => 512,
            _ => bail!("nvs: domain must be 'objaverse' or 'dl3dv', got {domain:?}"),
        };
        Ok(Self {
            image_size,
            ..Self::default()
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.layers < 1
            || !self.dim.is_multiple_of(self.head_dim)
            || !self.image_size.is_multiple_of(self.patch_size)
        {
            bail!("nvs: invalid layer count, attention width, or image/patch size");
        }
        Ok(())
    }
    pub fn heads(&self) -> usize {
        self.dim / self.head_dim
    }
    pub fn grid(&self) -> usize {
        self.image_size / self.patch_size
    }
    /// Tokens per view.
    pub fn tokens(&self) -> usize {
        self.grid() * self.grid()
    }
    /// Width of one input patch: 12 channels × `p²`.
    pub fn patch_in(&self) -> usize {
        12 * self.patch_size * self.patch_size
    }
    /// Width of one output patch: RGB × `p²`.
    pub fn patch_out(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// Every tensor of the released `model` state dict.
    pub fn tensor_names(&self) -> Vec<String> {
        let mut v = vec![
            "image_tokenizer.1.weight".to_string(),
            "transformer_input_layernorm.weight".to_string(),
            "image_token_decoder.0.weight".to_string(),
            "image_token_decoder.1.weight".to_string(),
        ];
        for i in 0..self.layers {
            let p = format!("transformer_blocks.blocks.{i}");
            for s in [
                "ln_attn.weight",
                "self_attention.to_q.weight",
                "self_attention.to_kv.weight",
                "self_attention.to_out.weight",
                "ln_mlp.weight",
                "mlp.gate.weight",
                "mlp.up.weight",
                "mlp.down.weight",
            ] {
                v.push(format!("{p}.{s}"));
            }
        }
        v
    }
}

/// A pinhole camera: pixel-unit `[fx, fy, cx, cy]` and an OpenCV
/// camera-to-world matrix (row-major 4×4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub intrinsics: [f32; 4],
    pub c2w: [[f32; 4]; 4],
}

/// The 12-channel posed patches of one view, `[tokens, 12·p²]` with the
/// reference's `(py, px, channel)` patch order. `rgb` is `[3, size, size]` in
/// `[0, 1]`, or `None` for a target view.
pub fn view_patches(cfg: &NvsConfig, cam: &Camera, rgb: Option<&[f32]>) -> Result<Vec<f32>> {
    let (s, p, g) = (cfg.image_size, cfg.patch_size, cfg.grid());
    if let Some(img) = rgb
        && img.len() != 3 * s * s
    {
        bail!("nvs: image must be [3, {s}, {s}], got {} values", img.len());
    }
    let [fx, fy, cx, cy] = cam.intrinsics;
    if fx <= 0.0 || fy <= 0.0 {
        bail!("nvs: focal lengths must be positive");
    }
    let m = &cam.c2w;
    let o = [m[0][3], m[1][3], m[2][3]];
    let mut out = vec![0f32; cfg.tokens() * cfg.patch_in()];
    for y in 0..s {
        for x in 0..s {
            let u = (x as f32 + 0.5 - cx) / fx;
            let v = (y as f32 + 0.5 - cy) / fy;
            let mut d = [0f32; 3];
            for (r, dr) in d.iter_mut().enumerate() {
                *dr = m[r][0] * u + m[r][1] * v + m[r][2];
            }
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for dr in &mut d {
                *dr /= n;
            }
            let c = [
                o[1] * d[2] - o[2] * d[1],
                o[2] * d[0] - o[0] * d[2],
                o[0] * d[1] - o[1] * d[0],
            ];
            let mut ch = [0f32; 12];
            ch[..3].copy_from_slice(&o);
            ch[3..6].copy_from_slice(&d);
            ch[6..9].copy_from_slice(&c);
            if let Some(img) = rgb {
                for k in 0..3 {
                    ch[9 + k] = img[k * s * s + y * s + x] * 2.0 - 1.0;
                }
            }
            let tok = (y / p) * g + x / p;
            let base = tok * cfg.patch_in() + ((y % p) * p + x % p) * 12;
            out[base..base + 12].copy_from_slice(&ch);
        }
    }
    Ok(out)
}

/// Inverse of the decoder's patching: `[tokens, 3·p²]` → `[3, size, size]`.
pub fn unpatchify(cfg: &NvsConfig, patches: &[f32]) -> Vec<f32> {
    let (s, p, g) = (cfg.image_size, cfg.patch_size, cfg.grid());
    let mut img = vec![0f32; 3 * s * s];
    for gy in 0..g {
        for gx in 0..g {
            let tok = &patches[(gy * g + gx) * cfg.patch_out()..][..cfg.patch_out()];
            for py in 0..p {
                for px in 0..p {
                    for c in 0..3 {
                        img[c * s * s + (gy * p + py) * s + gx * p + px] =
                            tok[(py * p + px) * 3 + c];
                    }
                }
            }
        }
    }
    img
}

/// `[1, tokens, 12·p²]` posed patches of the view.
pub const PATCHES: &str = "patches";
/// `[1, cap_tokens + tokens]` — `1` for a live history row; this view's own
/// tokens are always live.
pub const KEY_MASK: &str = "key_mask";
/// History inputs: `hist.k` / `hist.v` (`SharedLast`) or `hist.f` (`PerLayer`),
/// each `[1, cap_tokens, dim]`.
pub fn hist_input(which: &str) -> String {
    format!("hist.{which}")
}

/// Offsets into the packed `[1, total]` view output: the view's RGB patches,
/// then its history rows (`k`, `v` for `SharedLast`; the features for
/// `PerLayer`), which the host appends only for a context view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewLayout {
    pub rgb: usize,
    pub hist_width: usize,
    pub total: usize,
}

/// Build the per-view graph for a history of up to `cap_views` views.
pub fn build_nvs_view_flow(
    cfg: &NvsConfig,
    weights: &mut dyn WeightSource,
    cap_views: usize,
) -> Result<(BuiltModel, ViewLayout)> {
    cfg.validate()?;
    let (n, d) = (cfg.tokens(), cfg.dim);
    let cap = cap_views * n;
    let f = DType::F32;
    let hist_rows = match cfg.kv_mode {
        KvMode::SharedLast => 2,
        KvMode::PerLayer => 1,
    };
    let layout = ViewLayout {
        rgb: n * cfg.patch_out(),
        hist_width: hist_rows * n * d,
        total: n * cfg.patch_out() + hist_rows * n * d,
    };
    let mut flow = ModelFlow::new("lastkv_nvs_view")
        .with_profile(CompileProfile::llama32_prefill())
        .input(PATCHES, Shape::new(&[1, n, cfg.patch_in()], f))
        .input(KEY_MASK, Shape::new(&[1, cap + n], f));
    if cap > 0 {
        let names: &[&str] = match cfg.kv_mode {
            KvMode::SharedLast => &["k", "v"],
            KvMode::PerLayer => &["f"],
        };
        for w in names {
            flow = flow.input(hist_input(w), Shape::new(&[1, cap, d], f));
        }
    }
    let c = *cfg;
    let total = layout.total;
    flow = flow.plugin_named("nvs_view", move |emit, _prev| {
        let out = emit_view(emit, &c, cap)?;
        Ok(Some(emit.wrap(out, Shape::new(&[1, total], DType::F32))))
    });
    let built = flow.output("packed").build_with(weights, None)?;
    Ok((built, layout))
}

fn linear(emit: &mut Emit<'_>, key: &str, x: HirNodeId) -> Result<HirNodeId> {
    let w = emit.load_matrix(key, true)?;
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.mm(x, w))
}

fn emit_view(emit: &mut Emit<'_>, cfg: &NvsConfig, cap: usize) -> Result<HirNodeId> {
    let (n, d, ni) = (cfg.tokens() as i64, cfg.dim, cfg.dim as i64);
    let eps = 1e-5;
    let input = |emit: &Emit<'_>, name: &str| emit.flow_input(name).map(|v| v.hir_id());
    let zeros = emit.synth_zeros("nvs.zb", d);
    let ones = emit.synth_param("nvs.ones", vec![1.0; d], Shape::new(&[d], DType::F32));
    let mask = input(emit, KEY_MASK)?;
    let hist = if cap > 0 {
        Some(match cfg.kv_mode {
            KvMode::SharedLast => (
                input(emit, &hist_input("k"))?,
                Some(input(emit, &hist_input("v"))?),
            ),
            KvMode::PerLayer => (input(emit, &hist_input("f"))?, None),
        })
    } else {
        None
    };

    // Tokenizer: Linear (no bias) then LayerNorm (no bias).
    let patches = input(emit, PATCHES)?;
    let p2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(patches, vec![n, cfg.patch_in() as i64])
    };
    let t = linear(emit, "image_tokenizer.1.weight", p2d)?;
    let g = emit.load_param("transformer_input_layernorm.weight", false)?;
    let mut x = {
        let mut gb = HirMut::new(emit.hir());
        let t = gb.reshape_(t, vec![1, n, ni]);
        gb.ln(t, g, zeros, eps)
    };

    let mut memory_in = x;
    for i in 0..cfg.layers {
        let p = format!("transformer_blocks.blocks.{i}");
        let g = emit.load_param(&format!("{p}.ln_attn.weight"), false)?;
        let h = {
            let mut gb = HirMut::new(emit.hir());
            gb.rms_norm(x, g, zeros, eps)
        };
        memory_in = h;
        let h2d = {
            let mut gb = HirMut::new(emit.hir());
            gb.reshape_(h, vec![n, ni])
        };
        let q = linear(emit, &format!("{p}.self_attention.to_q.weight"), h2d)?;
        let kv_key = format!("{p}.self_attention.to_kv.weight");
        let kv = linear(emit, &kv_key, h2d)?;
        // History keys/values this layer reads.
        let hist_kv = match hist {
            None => None,
            Some((k, Some(v))) => Some((k, v)),
            Some((feat, None)) => {
                let f2d = {
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(feat, vec![cap as i64, ni])
                };
                let hkv = linear(emit, &kv_key, f2d)?;
                let mut gb = HirMut::new(emit.hir());
                let k = gb.narrow_(hkv, 1, 0, d);
                let v = gb.narrow_(hkv, 1, d, d);
                Some((
                    gb.reshape_(k, vec![1, cap as i64, ni]),
                    gb.reshape_(v, vec![1, cap as i64, ni]),
                ))
            }
        };
        let y = {
            let mut gb = HirMut::new(emit.hir());
            let q = gb.reshape_(q, vec![1, n, ni]);
            let k = gb.narrow_(kv, 1, 0, d);
            let v = gb.narrow_(kv, 1, d, d);
            let mut k = gb.reshape_(k, vec![1, n, ni]);
            let mut v = gb.reshape_(v, vec![1, n, ni]);
            if let Some((hk, hv)) = hist_kv {
                k = gb.concat_(vec![hk, k], 1);
                v = gb.concat_(vec![hv, v], 1);
            }
            let shape = Shape::new(&[1, n as usize, d], DType::F32);
            let a = gb.attention(q, k, v, mask, cfg.heads(), cfg.head_dim, shape);
            gb.reshape_(a, vec![n, ni])
        };
        let o = linear(emit, &format!("{p}.self_attention.to_out.weight"), y)?;
        let g = emit.load_param(&format!("{p}.ln_mlp.weight"), false)?;
        let h = {
            let mut gb = HirMut::new(emit.hir());
            let o = gb.reshape_(o, vec![1, n, ni]);
            x = gb.add(x, o);
            let h = gb.rms_norm(x, g, zeros, eps);
            gb.reshape_(h, vec![n, ni])
        };
        let gate = linear(emit, &format!("{p}.mlp.gate.weight"), h)?;
        let up = linear(emit, &format!("{p}.mlp.up.weight"), h)?;
        let a = {
            let mut gb = HirMut::new(emit.hir());
            let s = gb.silu(gate);
            gb.mul(s, up)
        };
        let m = linear(emit, &format!("{p}.mlp.down.weight"), a)?;
        let mut gb = HirMut::new(emit.hir());
        let m = gb.reshape_(m, vec![1, n, ni]);
        x = gb.add(x, m);
    }

    // RGB head.
    let g = emit.load_param("image_token_decoder.0.weight", false)?;
    let h = {
        let mut gb = HirMut::new(emit.hir());
        let h = gb.ln(x, g, zeros, eps);
        gb.reshape_(h, vec![n, ni])
    };
    let rgb = linear(emit, "image_token_decoder.1.weight", h)?;

    // This view's history rows, from the LAST block's attention input.
    let feat = {
        let mut gb = HirMut::new(emit.hir());
        let f = if cfg.vi_rms_norm {
            gb.rms_norm(memory_in, ones, zeros, eps)
        } else {
            memory_in
        };
        gb.reshape_(f, vec![n, ni])
    };
    let rows = match cfg.kv_mode {
        KvMode::SharedLast => {
            let last = format!(
                "transformer_blocks.blocks.{}.self_attention.to_kv.weight",
                cfg.layers - 1
            );
            vec![linear(emit, &last, feat)?]
        }
        KvMode::PerLayer => vec![feat],
    };
    let mut gb = HirMut::new(emit.hir());
    let s = gb.shape(rgb).clone();
    let rgb = gb.add_node(Op::Activation(Activation::Sigmoid), vec![rgb], s);
    let mut all = vec![gb.reshape_(rgb, vec![1, n * cfg.patch_out() as i64])];
    for r in rows {
        // `SharedLast` rows are `[n, 2d]` = per token `[k | v]`; split so the
        // host gets all keys, then all values.
        if cfg.kv_mode == KvMode::SharedLast {
            let k = gb.narrow_(r, 1, 0, d);
            let v = gb.narrow_(r, 1, d, d);
            all.push(gb.reshape_(k, vec![1, n * ni]));
            all.push(gb.reshape_(v, vec![1, n * ni]));
        } else {
            all.push(gb.reshape_(r, vec![1, n * ni]));
        }
    }
    let out = gb.concat_(all, 1);
    Ok(out)
}
