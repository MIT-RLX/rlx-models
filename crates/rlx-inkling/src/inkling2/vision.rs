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

//! Inkling 2 vision tower: image → one language-model embedding per 40×40
//! pixel tile (transformers `Inkling2VisionModel`, llama.cpp `inkling2v`).
//!
//! ```text
//! pad to 40-px tiles (−1 on the 0–255 scale), normalize to [−1, 1]
//! 20×20 patches, 2×2 per tile, in tile order → linear patch embed
//!   + learned 32×32 position table resampled bilinearly to the patch grid
//! [class token; patches] → LayerNorm → 23 × pre-LN ViT layer
//!   (axial 2D RoPE on (row+1, col+1) — width angles first, interleaved
//!    pairs; class token at (0, 0) — layer-scaled residuals, exact GELU MLP)
//! drop class token, concat each tile's 4 patches → proj_in → GELU → proj_out
//! ```
//!
//! Weights come from the released safetensors (`model.visual.*`) or an mmproj
//! GGUF (`v.*`, `mm.1` / `mm.2`); canonical names here are the mmproj's.

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_gguf::{GgufFile, MetaValue};
use rlx_runtime::{CompiledGraph, Device};
use rlx_tensor::{DType, GraphScope, Shape, Tensor, cat, rlx_expr};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Placeholder token of one image tile (`<|unused_200054|>`).
pub const IMAGE_TOKEN: u32 = 200054;

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub inter: usize,
    pub patch: usize,
    pub merge: usize,
    /// Side of the learned position table.
    pub grid: usize,
    pub eps: f32,
    pub theta: f32,
}

impl VisionConfig {
    /// Pixels per language-model token, per side.
    pub fn tile(&self) -> usize {
        self.patch * self.merge
    }

    pub fn from_hf_value(v: &Value) -> Result<Self> {
        let c = v
            .get("vision_config")
            .ok_or_else(|| anyhow!("inkling2: config has no vision_config"))?;
        let u = |k: &str| c.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let hidden = u("hidden_size").ok_or_else(|| anyhow!("vision hidden_size"))?;
        let ratio = c.get("mlp_ratio").and_then(Value::as_f64).unwrap_or(4.0);
        Ok(Self {
            hidden,
            layers: u("num_hidden_layers").ok_or_else(|| anyhow!("vision num_hidden_layers"))?,
            heads: u("num_attention_heads").ok_or_else(|| anyhow!("vision heads"))?,
            inter: u("intermediate_size").unwrap_or((hidden as f64 * ratio) as usize),
            patch: u("native_patch_size")
                .or_else(|| u("patch_size"))
                .ok_or_else(|| anyhow!("vision patch size"))?,
            merge: u("adapter_merge_size")
                .or_else(|| u("spatial_merge_size"))
                .ok_or_else(|| anyhow!("vision merge size"))?,
            grid: u("posemb_grid_size").ok_or_else(|| anyhow!("vision posemb_grid_size"))?,
            eps: c
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-5) as f32,
            theta: 10000.0,
        })
    }

    pub fn from_mmproj(file: &GgufFile) -> Result<Self> {
        let m = |k: &str| file.metadata.get(&format!("clip.vision.{k}"));
        let u = |k: &str| -> Result<usize> {
            match m(k) {
                Some(MetaValue::U32(x)) => Ok(*x as usize),
                Some(MetaValue::I32(x)) if *x >= 0 => Ok(*x as usize),
                Some(MetaValue::U64(x)) => Ok(*x as usize),
                _ => bail!("inkling2 mmproj: missing clip.vision.{k}"),
            }
        };
        match file.metadata.get("clip.vision.projector_type") {
            Some(MetaValue::String(s)) if s == "inkling2v" => {}
            other => bail!("inkling2 mmproj: projector_type {other:?}, expected inkling2v"),
        }
        let patch = u("patch_size")?;
        Ok(Self {
            hidden: u("embedding_length")?,
            layers: u("block_count")?,
            heads: u("attention.head_count")?,
            inter: u("feed_forward_length")?,
            patch,
            merge: u("spatial_merge_size")?,
            grid: u("image_size")? / patch,
            eps: match m("attention.layer_norm_epsilon") {
                Some(MetaValue::F32(x)) => *x,
                _ => 1e-5,
            },
            theta: 10000.0,
        })
    }
}

/// Expand the `i`-th `token` of `ids` to `tiles[i]` copies (the processor's
/// `replace_image_token`).
pub fn expand_image_tokens(ids: &[u32], token: u32, tiles: &[usize]) -> Result<Vec<u32>> {
    let found = ids.iter().filter(|&&t| t == token).count();
    if found != tiles.len() {
        bail!(
            "inkling2: prompt has {found} image placeholders (id {token}) for {} images",
            tiles.len()
        );
    }
    let mut next = tiles.iter();
    let mut out = Vec::with_capacity(ids.len() + tiles.iter().sum::<usize>());
    for &t in ids {
        if t == token {
            let n = *next.next().unwrap();
            out.extend(std::iter::repeat_n(token, n));
        } else {
            out.push(t);
        }
    }
    Ok(out)
}

/// An RGB image, `[height, width, 3]` bytes.
#[derive(Debug, Clone)]
pub struct Image {
    pub height: usize,
    pub width: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    /// Decode a PNG / JPEG; transparency is composited onto the processor's
    /// 8-pixel checkerboard (204 / 153), as `Inkling2ImageProcessor` does.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let img = image::open(path).with_context(|| format!("reading {}", path.display()))?;
        let rgba = img.to_rgba8();
        let (width, height) = (rgba.width() as usize, rgba.height() as usize);
        let mut rgb = Vec::with_capacity(width * height * 3);
        for (i, px) in rgba.pixels().enumerate() {
            let (y, x) = (i / width, i % width);
            let bg = if (y / 8 + x / 8) % 2 == 0 { 204 } else { 153 };
            let a = px[3] as i32;
            for c in 0..3 {
                rgb.push(((px[c] as i32 * a + bg * (255 - a) + 127) / 255) as u8);
            }
        }
        Ok(Self { height, width, rgb })
    }
}

/// Host-side inputs of one image: patches in tile order and the tables the
/// graph reads.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub rows: usize,
    pub cols: usize,
    /// `[patches, patch·patch·3]`, (row, col, channel) within a patch.
    pub patches: Vec<f32>,
    /// `[patches · 4]` indices into the position table (bilinear taps).
    pub pos_idx: Vec<f32>,
    /// `[patches, 4]` bilinear weights.
    pub pos_w: Vec<f32>,
    /// `[1 + patches, head_dim]` RoPE cos / sin (class token first).
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl Prepared {
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
}

/// `F.interpolate(bilinear, align_corners=False)` taps along one axis.
fn axis_taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = (index as f64 + 0.5) * side as f64 / size as f64 - 0.5;
    let fl = src.floor();
    let mut out = [(0usize, 0f32); 2];
    for (o, slot) in out.iter_mut().enumerate() {
        let raw = fl as i64 + o as i64;
        let tap = raw.clamp(0, side as i64 - 1) as usize;
        let w = (1.0 - (src - fl - o as f64).abs()).max(0.0);
        *slot = (tap, w as f32);
    }
    out
}

pub fn prepare(cfg: &VisionConfig, img: &Image) -> Prepared {
    let (p, m, tile) = (cfg.patch, cfg.merge, cfg.tile());
    let rows = img.height.div_ceil(tile);
    let cols = img.width.div_ceil(tile);
    let pixel = |y: usize, x: usize, c: usize| -> f32 {
        let v = if y < img.height && x < img.width {
            img.rgb[(y * img.width + x) * 3 + c] as f32
        } else {
            -1.0
        };
        (v / 255.0 - 0.5) / 0.5
    };
    let (gh, gw) = (rows * m, cols * m);
    let n = gh * gw;
    let mut patches = Vec::with_capacity(n * p * p * 3);
    let mut rc = Vec::with_capacity(n);
    for tr in 0..rows {
        for tc in 0..cols {
            for mr in 0..m {
                for mc in 0..m {
                    let (r, c) = (tr * m + mr, tc * m + mc);
                    rc.push((r, c));
                    for py in 0..p {
                        for px in 0..p {
                            for ch in 0..3 {
                                patches.push(pixel(r * p + py, c * p + px, ch));
                            }
                        }
                    }
                }
            }
        }
    }
    let (mut pos_idx, mut pos_w) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
    for &(r, c) in &rc {
        for (ht, hw) in axis_taps(r, gh, cfg.grid) {
            for (wt, ww) in axis_taps(c, gw, cfg.grid) {
                pos_idx.push((ht * cfg.grid + wt) as f32);
                pos_w.push(hw * ww);
            }
        }
    }
    let hd = cfg.hidden / cfg.heads;
    let inv: Vec<f64> = (0..hd / 4)
        .map(|i| 1.0 / (cfg.theta as f64).powf((2 * i) as f64 / (hd / 2) as f64))
        .collect();
    let (mut cos, mut sin) = (
        Vec::with_capacity((n + 1) * hd),
        Vec::with_capacity((n + 1) * hd),
    );
    let positions =
        std::iter::once((0usize, 0usize)).chain(rc.iter().map(|&(r, c)| (r + 1, c + 1)));
    for (pr, pc) in positions {
        // width angles, then height angles, each repeated for one channel pair
        for &pos in &[pc, pr] {
            for f in &inv {
                let a = pos as f64 * f;
                cos.extend([a.cos() as f32; 2]);
                sin.extend([a.sin() as f32; 2]);
            }
        }
    }
    Prepared {
        rows,
        cols,
        patches,
        pos_idx,
        pos_w,
        cos,
        sin,
    }
}

enum Backing {
    Mmproj(GgufFile),
    Hf(SafetensorsCheckpoint),
}

/// Vision weights under the mmproj names.
pub struct VisionSource {
    pub cfg: VisionConfig,
    backing: Backing,
    path: PathBuf,
}

/// The HF (`model.visual.*`) name of a canonical mmproj key.
fn hf_vision_name(key: &str) -> Option<String> {
    let vb = "model.visual.backbone.";
    let top = match key {
        "v.patch_embd.weight" => Some("embeddings.patch_embedding.weight"),
        "v.position_embd.weight" => Some("embeddings.position_embedding"),
        "v.class_embd" => Some("embeddings.class_embedding"),
        "v.class_position_embd.weight" => Some("embeddings.cls_position_embedding"),
        "v.pre_ln.weight" => Some("ln_pre.weight"),
        "v.pre_ln.bias" => Some("ln_pre.bias"),
        _ => None,
    };
    if let Some(t) = top {
        return Some(format!("{vb}{t}"));
    }
    match key {
        "mm.1.weight" => return Some("model.visual.proj_in.weight".into()),
        "mm.2.weight" => return Some("model.visual.proj_out.weight".into()),
        _ => {}
    }
    let rest = key.strip_prefix("v.blk.")?;
    let (l, s) = rest.split_once('.')?;
    let t = match s {
        "ln1.weight" => "ln_1.weight",
        "ln1.bias" => "ln_1.bias",
        "ln2.weight" => "ln_2.weight",
        "ln2.bias" => "ln_2.bias",
        "ls1.weight" => "ls_1.gamma",
        "ls2.weight" => "ls_2.gamma",
        "ffn_up.weight" => "mlp.c_fc.weight",
        "ffn_up.bias" => "mlp.c_fc.bias",
        "ffn_down.weight" => "mlp.c_proj.weight",
        "ffn_down.bias" => "mlp.c_proj.bias",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_out.weight" => "self_attn.out_proj.weight",
        "attn_out.bias" => "self_attn.out_proj.bias",
        _ => return None,
    };
    Some(format!("{vb}layers.{l}.{t}"))
}

impl VisionSource {
    /// An mmproj `.gguf`, or an HF checkpoint directory (its safetensors hold
    /// the tower).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_file() {
            let file = GgufFile::from_path_mmap(path)
                .with_context(|| format!("inkling2: opening {}", path.display()))?;
            let cfg = VisionConfig::from_mmproj(&file)?;
            return Ok(Self {
                cfg,
                backing: Backing::Mmproj(file),
                path: path.to_path_buf(),
            });
        }
        let raw: Value = serde_json::from_str(
            &std::fs::read_to_string(path.join("config.json"))
                .with_context(|| format!("reading {}/config.json", path.display()))?,
        )?;
        Ok(Self {
            cfg: VisionConfig::from_hf_value(&raw)?,
            backing: Backing::Hf(SafetensorsCheckpoint::open(path)?),
            path: path.to_path_buf(),
        })
    }

    /// The mmproj beside a text GGUF (`mmproj-*.gguf`, F32 preferred), if any.
    pub fn find_beside(weights: &Path) -> Option<PathBuf> {
        let dir = if weights.is_file() {
            weights.parent()?
        } else {
            weights
        };
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name().is_some_and(|n| {
                    n.to_string_lossy().starts_with("mmproj")
                        && n.to_string_lossy().ends_with(".gguf")
                })
            })
            .collect();
        found.sort_by_key(|p| !p.to_string_lossy().contains("F32"));
        found.into_iter().next()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Canonical tensor, row-major. The patch embedding is `[hidden, p·p·3]`
    /// with (row, col, channel) inside a patch.
    pub fn tensor(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match &self.backing {
            Backing::Hf(ck) => {
                let name = hf_vision_name(key)
                    .ok_or_else(|| anyhow!("inkling2 vision: no HF tensor for `{key}`"))?;
                ck.load_tensor_f32(&name)
                    .with_context(|| format!("inkling2 vision: reading `{name}`"))
            }
            Backing::Mmproj(file) => {
                let t = file
                    .get(key)
                    .ok_or_else(|| anyhow!("inkling2 mmproj: no tensor `{key}`"))?;
                let data =
                    rlx_gguf::dequant_typed(t.dtype, file.tensor_bytes(t)?, t.n_elements(), key)?;
                let shape: Vec<usize> = t.shape.iter().rev().copied().collect();
                if key != "v.patch_embd.weight" {
                    return Ok((data, shape));
                }
                // conv2d layout [out, 3, p, p] → linear over (row, col, channel)
                let (o, c, p) = (shape[0], shape[1], shape[2]);
                let mut lin = vec![0f32; data.len()];
                for oo in 0..o {
                    for cc in 0..c {
                        for y in 0..p {
                            for x in 0..p {
                                lin[oo * p * p * c + (y * p + x) * c + cc] =
                                    data[((oo * c + cc) * p + y) * p + x];
                            }
                        }
                    }
                }
                Ok((lin, vec![o, p * p * c]))
            }
        }
    }
}

/// The compiled encoder for one image size.
pub struct VisionTower {
    pub cfg: VisionConfig,
    src: VisionSource,
    device: Device,
    graphs: HashMap<(usize, usize), CompiledGraph>,
}

struct Builder<'a> {
    s: GraphScope,
    src: &'a VisionSource,
    params: HashMap<String, Vec<f32>>,
    loaded: HashMap<String, Tensor>,
}

impl Builder<'_> {
    fn w(&mut self, key: &str, transpose: bool) -> Result<Tensor> {
        let name = if transpose {
            format!("{key}\0t")
        } else {
            key.to_string()
        };
        if let Some(t) = self.loaded.get(&name) {
            return Ok(t.clone());
        }
        let (mut data, mut shape) = self.src.tensor(key)?;
        if transpose {
            let (r, c) = (shape[0], shape[1]);
            let mut o = vec![0f32; r * c];
            for i in 0..r {
                for j in 0..c {
                    o[j * r + i] = data[i * c + j];
                }
            }
            data = o;
            shape = vec![c, r];
        }
        let t = self.s.param(&name, Shape::new(&shape, DType::F32));
        self.params.insert(name.clone(), data);
        self.loaded.insert(name, t.clone());
        Ok(t)
    }

    fn lin(&mut self, key: &str, x: &Tensor, bias: bool) -> Result<Tensor> {
        let w = self.w(&format!("{key}.weight"), true)?;
        if !bias {
            return Ok(rlx_expr!(x @ w));
        }
        let b = self.w(&format!("{key}.bias"), false)?;
        Ok(rlx_expr!(x @ w + b))
    }

    fn ln(&mut self, key: &str, x: &Tensor, eps: f32) -> Result<Tensor> {
        let g = self.w(&format!("{key}.weight"), false)?;
        let b = self.w(&format!("{key}.bias"), false)?;
        Ok(rlx_expr!(x.layer_norm(g, b, ~eps)))
    }
}

pub const IN_PATCHES: &str = "patches";
pub const IN_POS_IDX: &str = "pos_idx";
pub const IN_POS_W: &str = "pos_w";
pub const IN_COS: &str = "cos";
pub const IN_SIN: &str = "sin";

/// Build the encoder graph for an image of `rows × cols` tiles.
pub fn build_vision_graph(
    src: &VisionSource,
    rows: usize,
    cols: usize,
) -> Result<(rlx_tensor::Graph, HashMap<String, Vec<f32>>)> {
    let cfg = src.cfg.clone();
    let (d, m, p) = (cfg.hidden, cfg.merge, cfg.patch);
    let n = rows * cols * m * m;
    let s_len = n + 1;
    let (h, hd) = (cfg.heads, cfg.hidden / cfg.heads);
    let mut b = Builder {
        s: GraphScope::new("inkling2_vision"),
        src,
        params: HashMap::new(),
        loaded: HashMap::new(),
    };
    let f = |dims: &[usize]| Shape::new(dims, DType::F32);
    let patches = b.s.input(IN_PATCHES, f(&[n, p * p * 3]));
    let pos_idx = b.s.input(IN_POS_IDX, f(&[n * 4]));
    let pos_w = b.s.input(IN_POS_W, f(&[n, 4, 1]));
    let cos = b.s.input(IN_COS, f(&[s_len, 1, hd]));
    let sin = b.s.input(IN_SIN, f(&[s_len, 1, hd]));

    let wp = b.w("v.patch_embd.weight", true)?;
    let table = b.w("v.position_embd.weight", false)?;
    let (taps, ax1) = ([n as i64, 4, d as i64], [1usize]);
    let x = rlx_expr!(patches @ wp + (table.gather(pos_idx, 0).reshape(~taps) * pos_w).sum(~ax1, false));
    let cls = b.w("v.class_embd", false)?;
    let cls_pos = b.w("v.class_position_embd.weight", false)?;
    let row = [1i64, d as i64];
    let first = rlx_expr!((cls + cls_pos).reshape(~row));
    let mut x = cat(&[&first, &x], 0);
    x = b.ln("v.pre_ln", &x, cfg.eps)?;

    let scale = b.s.scalar(1.0 / (hd as f64).sqrt());
    let (heads3, pairs, flat) = (
        [s_len as i64, h as i64, hd as i64],
        [s_len as i64, h as i64, (hd / 2) as i64, 2],
        [s_len as i64, d as i64],
    );
    let (p_hsd, p_hds) = ([1usize, 0, 2], [1usize, 2, 0]);
    for l in 0..cfg.layers {
        let k_ = |s: &str| format!("v.blk.{l}.{s}");
        let hn = b.ln(&k_("ln1"), &x, cfg.eps)?;
        let q = b.lin(&k_("attn_q"), &hn, true)?.reshape(heads3);
        let k = b.lin(&k_("attn_k"), &hn, true)?.reshape(heads3);
        let v = b.lin(&k_("attn_v"), &hn, true)?.reshape(heads3);
        // RoPE on interleaved pairs: (x1, x2) → (x1·c − x2·s, x2·c + x1·s).
        let rope = |t: &Tensor| -> Tensor {
            let t2 = t.reshape(pairs);
            let (a, bb) = (t2.narrow(3, 0, 1), t2.narrow(3, 1, 1));
            let rot = cat(&[&(-&bb), &a], 3).reshape(heads3);
            rlx_expr!(t * cos + rot * sin)
        };
        let (q, k) = (rope(&q), rope(&k));
        let att = rlx_expr!(((q.transpose(~p_hsd) @ k.transpose(~p_hds)) * scale).softmax(-1));
        let o = rlx_expr!((att @ v.transpose(~p_hsd)).transpose(~p_hsd).reshape(~flat));
        let o = b.lin(&k_("attn_out"), &o, true)?;
        let ls1 = b.w(&k_("ls1.weight"), false)?;
        x = rlx_expr!(x + ls1 * o);
        let hn = b.ln(&k_("ln2"), &x, cfg.eps)?;
        let up = b.lin(&k_("ffn_up"), &hn, true)?;
        let up = rlx_expr!(gelu(up));
        let dn = b.lin(&k_("ffn_down"), &up, true)?;
        let ls2 = b.w(&k_("ls2.weight"), false)?;
        x = rlx_expr!(x + ls2 * dn);
    }
    let merged = [(rows * cols) as i64, (m * m * d) as i64];
    let ps = x.narrow(0, 1, n).reshape(merged);
    let hmid = b.lin("mm.1", &ps, false)?;
    let hmid = rlx_expr!(gelu(hmid));
    let out = b.lin("mm.2", &hmid, false)?;
    let Builder { mut s, params, .. } = b;
    s.set_outputs([out.id()]);
    Ok((s.finish(), params))
}

impl VisionTower {
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let src = VisionSource::open(path)?;
        Ok(Self {
            cfg: src.cfg.clone(),
            src,
            device,
            graphs: HashMap::new(),
        })
    }

    /// One language-model embedding per tile, `[rows·cols, text_hidden]`.
    pub fn encode(&mut self, img: &Image) -> Result<(Prepared, Vec<f32>)> {
        let prep = prepare(&self.cfg, img);
        let key = (prep.rows, prep.cols);
        if !self.graphs.contains_key(&key) {
            let (g, params) = build_vision_graph(&self.src, prep.rows, prep.cols)?;
            let label = format!("inkling2-vision:{}", self.src.path().display());
            let dev = self.device;
            let c = rlx_runtime::with_param_sharing_scope(&label, || {
                rlx_core::flow_util::compile_graph_encoder_with_params(dev, g, params)
            })?;
            self.graphs.insert(key, c);
        }
        let g = self.graphs.get_mut(&key).unwrap();
        let out = g
            .run(&[
                (IN_PATCHES, &prep.patches),
                (IN_POS_IDX, &prep.pos_idx),
                (IN_POS_W, &prep.pos_w),
                (IN_COS, &prep.cos),
                (IN_SIN, &prep.sin),
            ])
            .remove(0);
        Ok((prep, out))
    }
}
