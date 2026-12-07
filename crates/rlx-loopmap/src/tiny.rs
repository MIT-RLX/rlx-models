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

//! Random checkpoints under the released tensor names, at any width: tests
//! and training experiments without the gated weights. Every module the
//! release fixes (encoder depth, camera-head depth, dense-head widths) is a
//! setting here; the graphs read the sizes from the tensors.

use rlx_depth_pro2::Weights;
use std::collections::HashMap;

use crate::config::{LoopMapConfig, POSE_DIM};
use crate::synthetic::Rng;

/// Sizes of the modules the released code fixes.
#[derive(Debug, Clone, Copy)]
pub struct TinyDims {
    /// Encoder blocks (24 released).
    pub encoder_depth: usize,
    /// Encoder storage tokens (4 released).
    pub storage_tokens: usize,
    /// Camera-head trunk blocks (4 released).
    pub camera_blocks: usize,
    /// Dense-head fused width (256 released).
    pub features: usize,
    /// Dense-head per-scale widths (256, 512, 1024, 1024 released).
    pub out_channels: [usize; 4],
}

impl Default for TinyDims {
    fn default() -> Self {
        Self {
            encoder_depth: 2,
            storage_tokens: 4,
            camera_blocks: 1,
            features: 16,
            out_channels: [16, 16, 32, 32],
        }
    }
}

/// A small aggregator configuration (width 64, 4 layers, register block 1).
pub fn tiny_config() -> LoopMapConfig {
    LoopMapConfig {
        patch_size: 16,
        embed_dim: 64,
        depth: 4,
        num_heads: 4,
        mlp_ratio: 4.0,
        num_register_tokens: 3,
        register_attention_block_indices: vec![1],
        cached_layer_indices: vec![0, 1, 2, 3],
    }
}

struct Gen {
    rng: Rng,
    t: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl Gen {
    fn put(&mut self, name: &str, shape: &[usize], f: impl Fn(&mut Rng, usize) -> f32) {
        let n: usize = shape.iter().product();
        let data = (0..n).map(|i| f(&mut self.rng, i)).collect();
        self.t.insert(name.to_string(), (data, shape.to_vec()));
    }
    fn matrix(&mut self, name: &str, shape: &[usize]) {
        let fan_in: usize = shape[1..].iter().product::<usize>().max(1);
        let s = 1.0 / (fan_in as f32).sqrt();
        self.put(name, shape, |r, _| r.normal() * s);
    }
    fn vector(&mut self, name: &str, n: usize, scale: f32) {
        self.put(name, &[n], |r, _| r.normal() * scale);
    }
    fn norm(&mut self, name: &str, n: usize) {
        self.put(&format!("{name}.weight"), &[n], |r, _| {
            1.0 + 0.1 * r.normal()
        });
        self.vector(&format!("{name}.bias"), n, 0.05);
    }
    fn linear(&mut self, name: &str, out: usize, inp: usize) {
        self.matrix(&format!("{name}.weight"), &[out, inp]);
        self.vector(&format!("{name}.bias"), out, 0.05);
    }
    fn conv(&mut self, name: &str, out: usize, inp: usize, k: usize, bias: bool) {
        self.matrix(&format!("{name}.weight"), &[out, inp, k, k]);
        if bias {
            self.vector(&format!("{name}.bias"), out, 0.05);
        }
    }
    fn periods(&mut self, name: &str, head_dim: usize) {
        let q = head_dim / 4;
        self.put(name, &[q], |_, k| {
            100f32.powf(2.0 * k as f32 / (head_dim / 2) as f32)
        });
    }
    fn block(&mut self, key: &str, c: usize, mlp: usize, qk_norm: Option<usize>) {
        self.norm(&format!("{key}.norm1"), c);
        self.linear(&format!("{key}.attn.qkv"), 3 * c, c);
        // DINOv3's mask: q and v keep their bias, k drops it.
        self.put(&format!("{key}.attn.qkv.bias_mask"), &[3 * c], |_, i| {
            if (c..2 * c).contains(&i) { 0.0 } else { 1.0 }
        });
        if let Some(hd) = qk_norm {
            self.norm(&format!("{key}.attn.q_norm"), hd);
            self.norm(&format!("{key}.attn.k_norm"), hd);
        }
        self.linear(&format!("{key}.attn.proj"), c, c);
        self.vector(&format!("{key}.ls1.gamma"), c, 0.2);
        self.norm(&format!("{key}.norm2"), c);
        self.linear(&format!("{key}.mlp.fc1"), mlp, c);
        self.linear(&format!("{key}.mlp.fc2"), c, mlp);
        self.vector(&format!("{key}.ls2.gamma"), c, 0.2);
    }
}

/// A random checkpoint of `cfg` with `dims` (deterministic in `seed`).
pub fn random_checkpoint(cfg: &LoopMapConfig, dims: TinyDims, seed: u64) -> Weights {
    let mut g = Gen {
        rng: Rng::new(seed),
        t: HashMap::new(),
    };
    let c = cfg.embed_dim;
    let ps = cfg.patch_size;
    let mlp = (c as f32 * cfg.mlp_ratio) as usize;
    let e = "image_encoder.patch_embed";
    g.conv(&format!("{e}.patch_embed.proj"), c, 3, ps, true);
    g.put(&format!("{e}.cls_token"), &[1, 1, c], |r, _| {
        0.5 * r.normal()
    });
    if dims.storage_tokens > 0 {
        g.put(
            &format!("{e}.storage_tokens"),
            &[1, dims.storage_tokens, c],
            |r, _| 0.5 * r.normal(),
        );
    }
    g.put(&format!("{e}.mask_token"), &[1, c], |_, _| 0.0);
    g.periods(&format!("{e}.rope_embed.periods"), c / 16);
    for i in 0..dims.encoder_depth {
        g.block(&format!("{e}.blocks.{i}"), c, 4 * c, None);
    }
    g.norm(&format!("{e}.norm"), c);

    let hd = c / cfg.num_heads;
    g.periods("aggregator.rope_embed.periods", hd);
    for i in 0..cfg.depth {
        g.block(&format!("aggregator.frame_blocks.{i}"), c, mlp, Some(hd));
        g.block(
            &format!("aggregator.inter_frame_blocks.{i}"),
            c,
            mlp,
            Some(hd),
        );
    }

    let r = cfg.num_register_tokens;
    g.put("camera_token", &[1, 2, 1, c], |r, _| 0.5 * r.normal());
    g.put("register_token", &[1, 2, r, c], |r, _| 0.5 * r.normal());
    // token_fusion: identity on x₀ plus small terms, a real latent half.
    let s = 1.0 / (c as f32).sqrt();
    g.put("token_fusion.weight", &[c, 2 * c], |rng, i| {
        let (row, col) = (i / (2 * c), i % (2 * c));
        let eye = if col == row { 1.0 } else { 0.0 };
        if col < c {
            eye + 0.1 * s * rng.normal()
        } else {
            0.5 * s * rng.normal()
        }
    });
    g.vector("token_fusion.bias", c, 0.05);

    let c2 = 2 * c;
    g.norm("camera_head.token_norm", c2);
    for i in 0..dims.camera_blocks {
        g.block(&format!("camera_head.trunk.{i}"), c2, 4 * c2, None);
    }
    g.norm("camera_head.trunk_norm", c2);
    g.linear("camera_head.camera_branch.0", c, c2);
    g.linear("camera_head.camera_branch.2", POSE_DIM, c);
    // A pose head starting near a unit quaternion and a ~1 rad FoV.
    if let Some((b, _)) = g.t.get_mut("camera_head.camera_branch.2.bias") {
        b[6] += 1.0;
        b[7] += 1.0;
        b[8] += 1.0;
    }

    let oc = dims.out_channels;
    let fe = dims.features;
    g.norm("dense_head.norm", c2);
    for (i, &o) in oc.iter().enumerate() {
        g.conv(&format!("dense_head.projects.{i}"), o, c2, 1, true);
    }
    g.put(
        "dense_head.resize_layers.0.weight",
        &[oc[0], oc[0], 4, 4],
        |r, _| r.normal() / (oc[0] as f32 * 4.0).sqrt(),
    );
    g.vector("dense_head.resize_layers.0.bias", oc[0], 0.05);
    g.put(
        "dense_head.resize_layers.1.weight",
        &[oc[1], oc[1], 2, 2],
        |r, _| r.normal() / (oc[1] as f32 * 2.0).sqrt(),
    );
    g.vector("dense_head.resize_layers.1.bias", oc[1], 0.05);
    g.conv("dense_head.resize_layers.3", oc[3], oc[3], 3, true);
    for (i, &o) in oc.iter().enumerate() {
        g.conv(
            &format!("dense_head.scratch.layer{}_rn", i + 1),
            fe,
            o,
            3,
            false,
        );
    }
    for k in 1..=4 {
        let key = format!("dense_head.scratch.refinenet{k}");
        g.conv(&format!("{key}.out_conv"), fe, fe, 1, true);
        let units: &[usize] = if k == 4 { &[2] } else { &[1, 2] };
        for u in units {
            for cv in 1..=2 {
                g.conv(&format!("{key}.resConfUnit{u}.conv{cv}"), fe, fe, 3, true);
            }
        }
    }
    let r2 = (ps / 4) * (ps / 4);
    g.conv("dense_head.proj", r2, fe, 1, true);
    if let Some((w, _)) = g.t.get_mut("dense_head.proj.weight") {
        w.iter_mut().for_each(|v| *v *= 0.05);
    }
    if let Some((b, _)) = g.t.get_mut("dense_head.proj.bias") {
        // exp(1.5) ≈ 4.5: depths near the synthetic scenes'.
        b.iter_mut().for_each(|v| *v = 1.5);
    }
    Weights::from_tensors(g.t)
}
