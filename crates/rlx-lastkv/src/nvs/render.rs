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

//! Context views in, rendered target views out.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};
use rlx_torch_ckpt::PtModel;

use crate::source::PtSource;

use super::{
    Camera, KEY_MASK, KvMode, NvsConfig, PATCHES, ViewLayout, build_nvs_view_flow, hist_input,
    unpatchify, view_patches,
};

/// A compiled NVS model. One graph renders any view; the history is threaded
/// on the host.
pub struct NvsRenderer {
    cfg: NvsConfig,
    graph: CompiledGraph,
    layout: ViewLayout,
    cap_views: usize,
}

/// One context view: `[3, size, size]` RGB in `[0, 1]` and its camera, whose
/// intrinsics refer to the `size × size` image.
#[derive(Debug, Clone)]
pub struct ContextView {
    pub rgb: Vec<f32>,
    pub camera: Camera,
}

impl NvsRenderer {
    /// Open a released `model.pt` (strict: every state-dict tensor must be
    /// read, and only those). `cap_views` is the most context views a scene
    /// may have.
    pub fn open(
        path: impl AsRef<Path>,
        cfg: NvsConfig,
        device: Device,
        cap_views: usize,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = if path.is_dir() {
            path.join("model.pt")
        } else {
            path.to_path_buf()
        };
        let pt = PtModel::open(&file).with_context(|| format!("nvs: opening {file:?}"))?;
        let mut src = PtSource::detect(&pt, "image_tokenizer.1.weight");
        let model_names: HashSet<String> = pt
            .names()
            .into_iter()
            .filter_map(|n| n.strip_prefix(src.prefix()).map(str::to_string))
            .filter(|n| !n.starts_with("optimizer") && !n.starts_with("lr_scheduler"))
            .collect();
        let want: HashSet<String> = cfg.tensor_names().into_iter().collect();
        if model_names != want {
            let mut missing: Vec<_> = want.difference(&model_names).collect();
            let mut extra: Vec<_> = model_names.difference(&want).collect();
            missing.sort();
            extra.sort();
            bail!("nvs: not a strict match — missing {missing:?}, unexpected {extra:?}");
        }
        let (built, layout) = build_nvs_view_flow(&cfg, &mut src, cap_views)?;
        Ok(Self {
            graph: compile_built(built, device)?,
            cfg,
            layout,
            cap_views,
        })
    }

    /// Build from an in-memory state dict (tests).
    pub fn from_weights(
        cfg: NvsConfig,
        mut weights: WeightMap,
        device: Device,
        cap_views: usize,
    ) -> Result<Self> {
        let (built, layout) =
            build_nvs_view_flow(&cfg, &mut WeightMapSource(&mut weights), cap_views)?;
        if !weights.is_empty() {
            bail!(
                "nvs: unread tensors {:?}",
                weights.keys().collect::<Vec<_>>()
            );
        }
        Ok(Self {
            graph: compile_built(built, device)?,
            cfg,
            layout,
            cap_views,
        })
    }

    pub fn config(&self) -> &NvsConfig {
        &self.cfg
    }

    /// Render `targets` (each `[3, size, size]` in `[0, 1]`) from `context`.
    pub fn render(&mut self, context: &[ContextView], targets: &[Camera]) -> Result<Vec<Vec<f32>>> {
        if context.is_empty() || targets.is_empty() {
            bail!("nvs: at least one context view and one target camera are required");
        }
        if context.len() > self.cap_views {
            bail!(
                "nvs: {} context views, the graph holds {}",
                context.len(),
                self.cap_views
            );
        }
        let (n, d) = (self.cfg.tokens(), self.cfg.dim);
        let cap = self.cap_views * n;
        let rows = match self.cfg.kv_mode {
            KvMode::SharedLast => 2,
            KvMode::PerLayer => 1,
        };
        // History buffers: k then v (or the features), `[cap, d]` each.
        let mut hist: Vec<Vec<f32>> = vec![vec![0f32; cap * d]; rows];
        let mut mask = vec![0f32; cap + n];
        for m in &mut mask[cap..] {
            *m = 1.0;
        }
        let names: Vec<String> = match self.cfg.kv_mode {
            KvMode::SharedLast => vec![hist_input("k"), hist_input("v")],
            KvMode::PerLayer => vec![hist_input("f")],
        };
        let run = |graph: &mut CompiledGraph,
                   patches: &[f32],
                   hist: &[Vec<f32>],
                   mask: &[f32]|
         -> Result<Vec<f32>> {
            let mut inputs: Vec<(&str, &[f32])> = vec![(PATCHES, patches), (KEY_MASK, mask)];
            if cap > 0 {
                for (name, h) in names.iter().zip(hist) {
                    inputs.push((name.as_str(), h.as_slice()));
                }
            }
            graph
                .run(&inputs)
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("nvs: view graph produced no output"))
        };

        for (i, view) in context.iter().enumerate() {
            let patches = view_patches(&self.cfg, &view.camera, Some(&view.rgb))?;
            let out = run(&mut self.graph, &patches, &hist, &mask)?;
            let at = i * n * d;
            for (r, h) in hist.iter_mut().enumerate() {
                let o = self.layout.rgb + r * n * d;
                h[at..at + n * d].copy_from_slice(&out[o..o + n * d]);
            }
            for m in &mut mask[i * n..(i + 1) * n] {
                *m = 1.0;
            }
        }
        targets
            .iter()
            .map(|cam| {
                let patches = view_patches(&self.cfg, cam, None)?;
                let out = run(&mut self.graph, &patches, &hist, &mask)?;
                Ok(unpatchify(&self.cfg, &out[..self.layout.rgb]))
            })
            .collect()
    }
}
