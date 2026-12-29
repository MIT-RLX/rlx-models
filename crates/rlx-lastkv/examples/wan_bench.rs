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

//! Time one generator call on the real Wan 2.1 weights, cut to `LAYERS`.
//!
//! ```text
//! cargo run --release -p rlx-lastkv --features metal --example wan_bench -- \
//!     Wan2.1-T2V-1.3B metal LAYERS LATENT_FRAMES HEIGHT WIDTH [CALLS] [BLOCKS]
//! ```
//!
//! `LATENT_FRAMES` 3 builds the history-free first block; more frames build
//! the graph with history inputs. `BLOCKS` committed blocks are filled first
//! (default: as many as fit, as for the last block), which sets how much of
//! the key axis is live.

use std::time::Instant;

use anyhow::Result;
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_flow::WeightSource;
use rlx_lastkv::source::CheckpointSource;
use rlx_lastkv::video::WanConfig;
use rlx_lastkv::video::dit::History;
use rlx_lastkv::video::pipeline::compile_dit_for;
use rlx_runtime::Device;

struct WithAlphas<'a> {
    inner: CheckpointSource<'a>,
    layers: usize,
    heads: usize,
}

impl WeightSource for WithAlphas<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        if key == "prev_block_alphas" {
            let v = (0..self.layers * self.heads)
                .map(|i| ((i as f64 * 0.7).sin() * 1.5) as f32)
                .collect();
            return Ok((v, vec![self.layers, self.heads]));
        }
        self.inner.take(key, transpose)
    }
    fn has(&self, key: &str) -> bool {
        key == "prev_block_alphas" || self.inner.has(key)
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() >= 6, "usage: BASE DEVICE LAYERS FRAMES H W [CALLS]");
    let base = std::path::Path::new(&a[0]);
    let device = match a[1].as_str() {
        "cpu" => Device::Cpu,
        "metal" => Device::Metal,
        d => anyhow::bail!("unknown device {d}"),
    };
    let p = |i: usize| a[i].parse::<usize>();
    let (layers, frames, h, w) = (p(2)?, p(3)?, p(4)?, p(5)?);
    let calls = a.get(6).map(|s| s.parse()).transpose()?.unwrap_or(3);
    let blocks: Option<usize> = a.get(7).map(|s| s.parse()).transpose()?;
    let mut cfg = WanConfig::from_file(base.join("config.json"))?;
    cfg.num_layers = layers;
    let ckpt = SafetensorsCheckpoint::open_file(&base.join("diffusion_pytorch_model.safetensors"))?;
    let mut src = WithAlphas {
        inner: CheckpointSource::new(&ckpt),
        layers,
        heads: cfg.num_heads,
    };
    let t0 = Instant::now();
    // One history here, so one graph.
    let mut dit = compile_dit_for(&cfg, &mut src, frames, h, w, device, 1)?;
    let dims = dit.dims;
    println!(
        "compile {:.1}s: {layers} layers, {} query rows, {} key rows",
        t0.elapsed().as_secs_f64(),
        dims.n(),
        dims.key_len()
    );
    let mut hist = History::new(&cfg, dims);
    // Committed blocks; the key mask follows from how many.
    let kv = vec![0.01f32; 2 * layers * dims.n() * cfg.dim];
    while hist.rows + dims.n() <= dims.cap && blocks.is_none_or(|b| hist.rows < b * dims.n()) {
        hist.commit(&kv)?;
    }
    let lat = vec![0.1f32; cfg.in_dim * dims.block.frames * h * w];
    let ctx = vec![0.0f32; cfg.text_len * cfg.text_dim];
    for i in 0..calls {
        let t = Instant::now();
        let flow = dit.run_flow(&hist, &lat, 500.0, &ctx)?;
        println!(
            "call {i}: {:.2}s (flow[0] {:.4})",
            t.elapsed().as_secs_f64(),
            flow[0]
        );
    }
    Ok(())
}
