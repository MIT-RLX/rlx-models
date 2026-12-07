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

//! LoopMap's modules as graph fragments, under the checkpoint's own names:
//!
//! - [`Model::encode`] — `image_encoder` (DINOv3) plus the camera and
//!   register tokens: `x₀` `[F, T, C]`;
//! - [`Model::aggregate`] — one pass: `A = x₀ + g·(token_fusion([x₀ ‖ z]) −
//!   x₀)` per view (`g = 0` is the released first pass, `A = x₀`; `g = 1`
//!   every later one), then the frame / inter-frame block pairs; returns the
//!   new latent state and the cached layers `[F, T, 2C]`;
//! - [`Model::change`] — the stopping rule's latent change `δ`;
//! - [`Model::camera_head`] / [`Model::dense_head`] — pose encodings
//!   `[F, 9]` and depth `[F, H, W]`.
//!
//! The per-view gate lets one graph serve the first pass, every later pass,
//! and mixed states (views appended to a running reconstruction take their
//! first pass while the others refine).

use anyhow::{Result, ensure};
use rlx_depth_pro2::Weights;
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirNodeId;

use crate::config::{CAMERA_HEAD_HEADS, EncoderDims, LoopMapConfig, POSE_DIM, camera_trunk_depth};
use crate::nn::{BlockSpec, Net};

/// Tensors the released code stores but whose value cannot change the
/// output (multiplied by zero, or training-only), consumed explicitly.
const INERT: &[&str] = &["image_encoder.patch_embed.mask_token"];

/// A checkpoint's architecture.
#[derive(Debug, Clone)]
pub struct Model {
    /// `config.json`.
    pub config: LoopMapConfig,
    /// Image encoder facts.
    pub encoder: EncoderDims,
    /// Camera-head trunk blocks.
    pub camera_blocks: usize,
}

/// Image-set geometry of one compiled graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Geometry {
    /// Views.
    pub frames: usize,
    /// Image height (a multiple of the patch size).
    pub height: usize,
    /// Image width.
    pub width: usize,
}

impl Geometry {
    /// Patch grid `(rows, columns)`.
    pub fn grid(&self, patch: usize) -> (usize, usize) {
        (self.height / patch, self.width / patch)
    }
}

/// One aggregator pass's outputs.
pub struct PassNodes {
    /// New latent state `[F, T, C]` (the final inter-frame tokens).
    pub z: HirNodeId,
    /// Cached layers `[F, T, 2C]`, shallowest first.
    pub cached: Vec<HirNodeId>,
}

impl Model {
    /// Read the architecture of `w` under `config`.
    pub fn new(config: LoopMapConfig, w: &Weights) -> Result<Self> {
        config.validate()?;
        let encoder = EncoderDims::from_weights(w)?;
        let c = config.embed_dim;
        let enc_c = w.shape("image_encoder.patch_embed.cls_token")?[2];
        ensure!(
            enc_c == c,
            "encoder width {enc_c} differs from embed_dim {c}"
        );
        let fused = w.shape("token_fusion.weight")?;
        ensure!(
            fused == [c, 2 * c],
            "token_fusion.weight is {fused:?}, expected [{c}, {}]",
            2 * c
        );
        Ok(Self {
            config,
            encoder,
            camera_blocks: camera_trunk_depth(w),
        })
    }

    /// Tokens per view `T = 1 + R + patches`.
    pub fn tokens(&self, g: Geometry) -> usize {
        let (gh, gw) = g.grid(self.config.patch_size);
        self.config.patch_token_start() + gh * gw
    }

    /// Check `g` is decodable.
    pub fn check(&self, g: Geometry) -> Result<()> {
        let p = self.config.patch_size;
        ensure!(g.frames >= 1, "need at least one view");
        ensure!(
            g.height >= p
                && g.width >= p
                && g.height.is_multiple_of(p)
                && g.width.is_multiple_of(p),
            "image size {}×{} must be a positive multiple of the patch size {p}",
            g.height,
            g.width
        );
        Ok(())
    }

    /// `x₀` `[F, T, C]` of ImageNet-normalized frames `images` `[F, 3, H, W]`.
    /// The first view takes the first variant of the camera and register
    /// tokens when `reference` (a new reconstruction); otherwise every view
    /// takes the second (views appended to one).
    pub fn encode(
        &self,
        n: &mut Net<'_>,
        images: HirNodeId,
        g: Geometry,
        reference: bool,
    ) -> Result<HirNodeId> {
        let c = self.config.embed_dim;
        let p = "image_encoder.patch_embed";
        let (gh, gw) = g.grid(self.config.patch_size);
        let (f, np) = (g.frames, gh * gw);
        let patches = n.b.conv(
            images,
            &format!("{p}.patch_embed.proj"),
            self.config.patch_size,
            0,
            true,
        )?;
        let cls = n.b.weight(&format!("{p}.cls_token"), &[1, 1, c])?;
        let s = self.encoder.storage_tokens;
        let mut prefix = vec![cls];
        if s > 0 {
            prefix.push(n.b.weight(&format!("{p}.storage_tokens"), &[1, s, c])?);
        }
        for name in INERT {
            n.mark_used(name);
        }
        let ep = self.encoder.prefix();
        let mut x = {
            let mut gr = n.b.g();
            let patches = gr.reshape_(patches, vec![f as i64, c as i64, np as i64]);
            let patches = gr.transpose_(patches, vec![0, 2, 1]);
            let prefix = gr.concat_(prefix, 1);
            let prefix = gr.expand_(prefix, vec![f as i64, ep as i64, c as i64]);
            gr.concat_(vec![prefix, patches], 1)
        };
        let rope = n.dinov3_rope(&format!("{p}.rope_embed.periods"), ep, gh, gw)?;
        let spec = BlockSpec {
            heads: self.encoder.heads,
            qk_norm: false,
        };
        for i in 0..self.encoder.depth {
            x = n.block(x, &format!("{p}.blocks.{i}"), spec, Some(rope))?;
        }
        let x = n.ln(x, &format!("{p}.norm"))?;
        let patches = n.b.g().narrow_(x, 1, ep, np);
        let special = self.special_tokens(n, f, reference)?;
        Ok(n.b.g().concat_(vec![special, patches], 1))
    }

    /// The camera token then the register tokens of `f` views `[F, 1 + R, C]`.
    fn special_tokens(&self, n: &mut Net<'_>, f: usize, reference: bool) -> Result<HirNodeId> {
        let c = self.config.embed_dim;
        let r = self.config.num_register_tokens;
        let cam = n.b.weight("camera_token", &[1, 2, 1, c])?;
        let reg = n.b.weight("register_token", &[1, 2, r, c])?;
        let mut parts = Vec::new();
        for (tok, len) in [(cam, 1usize), (reg, r)] {
            let mut gr = n.b.g();
            let t = gr.reshape_(tok, vec![2, len as i64, c as i64]);
            let first = gr.narrow_(t, 0, 0, 1);
            let other = gr.narrow_(t, 0, 1, 1);
            let views = if reference {
                if f == 1 {
                    first
                } else {
                    let rest = gr.expand_(other, vec![(f - 1) as i64, len as i64, c as i64]);
                    gr.concat_(vec![first, rest], 0)
                }
            } else {
                gr.expand_(other, vec![f as i64, len as i64, c as i64])
            };
            parts.push(views);
        }
        Ok(n.b.g().concat_(parts, 1))
    }

    /// The aggregator input of one pass: `x₀ + g·(fusion([x₀ ‖ z]) − x₀)`,
    /// `gate` `[F]` per view.
    pub fn fuse(
        &self,
        n: &mut Net<'_>,
        x0: HirNodeId,
        z: HirNodeId,
        gate: HirNodeId,
        g: Geometry,
    ) -> Result<HirNodeId> {
        let (f, t, c) = (g.frames, self.tokens(g), self.config.embed_dim);
        let cat = n.b.g().concat_(vec![x0, z], 2);
        let fused = n.b.linear(cat, "token_fusion", true)?;
        let mut gr = n.b.g();
        let delta = gr.sub(fused, x0);
        let gate = gr.reshape_(gate, vec![f as i64, 1, 1]);
        let gate = gr.expand_(gate, vec![f as i64, t as i64, c as i64]);
        let delta = gr.mul(delta, gate);
        Ok(gr.add(x0, delta))
    }

    /// One aggregator pass over the aggregator input `a` `[F, T, C]`.
    pub fn aggregate(&self, n: &mut Net<'_>, a: HirNodeId, g: Geometry) -> Result<PassNodes> {
        let cfg = &self.config;
        let (f, t, c) = (g.frames, self.tokens(g), cfg.embed_dim);
        let pts = cfg.patch_token_start();
        let (gh, gw) = g.grid(cfg.patch_size);
        let rope = n.dinov3_rope("aggregator.rope_embed.periods", pts, gh, gw)?;
        let spec = BlockSpec {
            heads: cfg.num_heads,
            qk_norm: true,
        };
        let mut x = a;
        let mut cached = Vec::new();
        for idx in 0..cfg.depth {
            x = n.block(
                x,
                &format!("aggregator.frame_blocks.{idx}"),
                spec,
                Some(rope),
            )?;
            let frame_tokens = x;
            let key = format!("aggregator.inter_frame_blocks.{idx}");
            x = if cfg.is_register_block(idx) {
                let (special, patches) = {
                    let mut gr = n.b.g();
                    let s = gr.narrow_(x, 1, 0, pts);
                    let s = gr.reshape_(s, vec![1, (f * pts) as i64, c as i64]);
                    (s, gr.narrow_(x, 1, pts, t - pts))
                };
                let s = n.block(special, &key, spec, None)?;
                let mut gr = n.b.g();
                let s = gr.reshape_(s, vec![f as i64, pts as i64, c as i64]);
                gr.concat_(vec![s, patches], 1)
            } else {
                let joined = n.b.g().reshape_(x, vec![1, (f * t) as i64, c as i64]);
                let y = n.block(joined, &key, spec, None)?;
                n.b.g().reshape_(y, vec![f as i64, t as i64, c as i64])
            };
            if cfg.cached_layer_indices.contains(&idx) {
                cached.push(n.b.g().concat_(vec![frame_tokens, x], 2));
            }
        }
        Ok(PassNodes { z: x, cached })
    }

    /// The stopping rule's latent change from `z_prev` to `z` (`[1]`): the
    /// camera tokens' mean per-token RMS change plus the patch tokens'
    /// (register tokens excluded).
    pub fn change(
        &self,
        n: &mut Net<'_>,
        z_prev: HirNodeId,
        z: HirNodeId,
        g: Geometry,
    ) -> HirNodeId {
        let pts = self.config.patch_token_start();
        let t = self.tokens(g);
        let mut gr = n.b.g();
        let d = gr.sub(z, z_prev);
        let sq = gr.mul(d, d);
        let ms = gr.mean(sq, vec![2], false);
        let rms = gr.sqrt(ms);
        let cam = gr.narrow_(rms, 1, 0, 1);
        let cam = gr.mean(cam, vec![0, 1], true);
        let patch = gr.narrow_(rms, 1, pts, t - pts);
        let patch = gr.mean(patch, vec![0, 1], true);
        let s = gr.add(cam, patch);
        gr.reshape_(s, vec![1])
    }

    /// `CameraHead`: pose encodings `[F, 9]` from the final cached layer
    /// `[F, T, 2C]`.
    pub fn camera_head(&self, n: &mut Net<'_>, last: HirNodeId, g: Geometry) -> Result<HirNodeId> {
        let pts = self.config.patch_token_start();
        let (f, c2) = (g.frames, 2 * self.config.embed_dim);
        let t = n.b.g().narrow_(last, 1, 0, pts);
        let t = n.ln(t, "camera_head.token_norm")?;
        let mut x = n.b.g().reshape_(t, vec![1, (f * pts) as i64, c2 as i64]);
        let spec = BlockSpec {
            heads: CAMERA_HEAD_HEADS,
            qk_norm: false,
        };
        for i in 0..self.camera_blocks {
            x = n.block(x, &format!("camera_head.trunk.{i}"), spec, None)?;
        }
        let cam = {
            let mut gr = n.b.g();
            let x = gr.reshape_(x, vec![f as i64, pts as i64, c2 as i64]);
            let cam = gr.narrow_(x, 1, 0, 1);
            gr.reshape_(cam, vec![f as i64, c2 as i64])
        };
        let cam = n.ln(cam, "camera_head.trunk_norm")?;
        let h = n.b.linear(cam, "camera_head.camera_branch.0", true)?;
        let h = n.b.g().gelu(h);
        let raw = n.b.linear(h, "camera_head.camera_branch.2", true)?;
        let floor = n.constant("fov_floor", vec![0.01; 2], &[2]);
        let mut gr = n.b.g();
        let head = gr.narrow_(raw, 1, 0, 7);
        let fov = gr.narrow_(raw, 1, 7, POSE_DIM - 7);
        let fov = gr.relu(fov);
        let fov = gr.add(fov, floor);
        Ok(gr.concat_(vec![head, fov], 1))
    }

    /// `DenseHead`: depth `[F, H, W]` from the patch tokens of the four
    /// cached layers, each `[F, N, 2C]`.
    pub fn dense_head(
        &self,
        n: &mut Net<'_>,
        layers: &[HirNodeId],
        g: Geometry,
    ) -> Result<HirNodeId> {
        ensure!(layers.len() == 4, "the dense head reads four layers");
        let ps = self.config.patch_size;
        let (gh, gw) = g.grid(ps);
        let (f, c2) = (g.frames, 2 * self.config.embed_dim);
        let aspect = g.width as f64 / g.height as f64;
        let mut feats = Vec::with_capacity(4);
        for (i, &tokens) in layers.iter().enumerate() {
            let x = n.ln(tokens, "dense_head.norm")?;
            let x = {
                let mut gr = n.b.g();
                let x = gr.transpose_(x, vec![0, 2, 1]);
                gr.reshape_(x, vec![f as i64, c2 as i64, gh as i64, gw as i64])
            };
            let x =
                n.b.conv(x, &format!("dense_head.projects.{i}"), 1, 0, true)?;
            let x = pos_embed(n, x, aspect)?;
            let key = format!("dense_head.resize_layers.{i}");
            let x = match i {
                0 | 1 => n.b.conv_transpose(x, &key, true)?,
                2 => x,
                _ => n.b.conv(x, &key, 2, 1, true)?,
            };
            feats.push(x);
        }
        let rn: Vec<HirNodeId> = feats
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                n.b.conv(
                    x,
                    &format!("dense_head.scratch.layer{}_rn", i + 1),
                    1,
                    1,
                    false,
                )
            })
            .collect::<Result<_>>()?;
        let size = |n: &mut Net<'_>, x: HirNodeId| {
            let d = n.b.nchw(x);
            (d[2], d[3])
        };
        let s3 = size(n, rn[2]);
        let s2 = size(n, rn[1]);
        let s1 = size(n, rn[0]);
        let out = fusion_block(n, "dense_head.scratch.refinenet4", rn[3], None, s3)?;
        let out = fusion_block(n, "dense_head.scratch.refinenet3", out, Some(rn[2]), s2)?;
        let out = fusion_block(n, "dense_head.scratch.refinenet2", out, Some(rn[1]), s1)?;
        let out = fusion_block(n, "dense_head.scratch.refinenet1", out, Some(rn[0]), s1)?;
        let out = pos_embed(n, out, aspect)?;
        let logits = n.b.conv(out, "dense_head.proj", 1, 0, true)?;
        let r = ps / 4;
        let [_, _, oh, ow] = n.b.nchw(logits);
        let mut gr = n.b.g();
        // pixel_shuffle(r): [F, r², h, w] → [F, h·r, w·r].
        let x = gr.reshape_(
            logits,
            vec![f as i64, r as i64, r as i64, oh as i64, ow as i64],
        );
        let x = gr.transpose_(x, vec![0, 3, 1, 4, 2]);
        let x = gr.reshape_(x, vec![f as i64, (oh * r) as i64, (ow * r) as i64]);
        Ok(gr.exp(x))
    }
}

/// `FeatureFusionBlock`: `rcu2(x + rcu1(residual))`, bilinear
/// (`align_corners=True`) to `size`, then `out_conv`.
fn fusion_block(
    n: &mut Net<'_>,
    key: &str,
    x: HirNodeId,
    residual: Option<HirNodeId>,
    size: (usize, usize),
) -> Result<HirNodeId> {
    let mut out = x;
    if let Some(r) = residual {
        let r = residual_conv_unit(n, &format!("{key}.resConfUnit1"), r)?;
        out = n.b.g().add(out, r);
    }
    out = residual_conv_unit(n, &format!("{key}.resConfUnit2"), out)?;
    let [_, _, h, w] = n.b.nchw(out);
    if (h, w) != size {
        out = n.b.g().resize_bilinear2d(out, size.0, size.1, true);
    }
    n.b.conv(out, &format!("{key}.out_conv"), 1, 0, true)
}

/// `ResidualConvUnit`: `conv2(relu(conv1(relu(x)))) + x`.
fn residual_conv_unit(n: &mut Net<'_>, key: &str, x: HirNodeId) -> Result<HirNodeId> {
    let y = n.b.g().relu(x);
    let y = n.b.conv(y, &format!("{key}.conv1"), 1, 1, true)?;
    let y = n.b.g().relu(y);
    let y = n.b.conv(y, &format!("{key}.conv2"), 1, 1, true)?;
    Ok(n.b.g().add(y, x))
}

/// `DenseHead._apply_pos_embed`: `x + 0.1·sincos(uv grid)` with the image's
/// aspect ratio, over `x`'s own channels and grid.
fn pos_embed(n: &mut Net<'_>, x: HirNodeId, aspect: f64) -> Result<HirNodeId> {
    let [f, c, h, w] = n.b.nchw(x);
    ensure!(
        c % 4 == 0,
        "position code needs channels divisible by 4, got {c}"
    );
    let table = uv_sincos(c, h, w, aspect);
    let name = format!("dense_pos.{c}x{h}x{w}.{aspect:.6}");
    let pe = n.constant(&name, table, &[1, c, h, w]);
    let mut gr = n.b.g();
    let pe = gr.expand_(pe, vec![f as i64, c as i64, h as i64, w as i64]);
    Ok(gr.add(x, pe))
}

/// `create_uv_grid` + `position_grid_to_embed` (`omega_0 = 100`), times 0.1,
/// as `[C, h, w]`.
pub fn uv_sincos(c: usize, h: usize, w: usize, aspect: f64) -> Vec<f32> {
    let diag = (aspect * aspect + 1.0).sqrt();
    let (span_x, span_y) = (aspect / diag, 1.0 / diag);
    let lin = |span: f64, n: usize| -> Vec<f64> {
        // torch.linspace in float32.
        let (a, b) = (
            -span * (n as f64 - 1.0) / n as f64,
            span * (n as f64 - 1.0) / n as f64,
        );
        let (a, b) = (a as f32 as f64, b as f32 as f64);
        (0..n)
            .map(|i| {
                if n == 1 {
                    a as f32 as f64
                } else {
                    let step = (b - a) / (n as f64 - 1.0);
                    let v = if i < n / 2 {
                        a + step * i as f64
                    } else {
                        b - step * (n - 1 - i) as f64
                    };
                    v as f32 as f64
                }
            })
            .collect()
    };
    let xs = lin(span_x, w);
    let ys = lin(span_y, h);
    let half = c / 2;
    let quarter = half / 2;
    let omega: Vec<f64> = (0..quarter)
        .map(|i| 1.0 / 100f64.powf(i as f64 / quarter as f64))
        .collect();
    let mut out = vec![0f32; c * h * w];
    for y in 0..h {
        for x in 0..w {
            let pix = y * w + x;
            for (axis, pos) in [xs[x], ys[y]].into_iter().enumerate() {
                for (k, &om) in omega.iter().enumerate() {
                    let v = pos * om;
                    let base = axis * half;
                    out[(base + k) * h * w + pix] = (v.sin() as f32) * 0.1;
                    out[(base + quarter + k) * h * w + pix] = (v.cos() as f32) * 0.1;
                }
            }
        }
    }
    out
}
