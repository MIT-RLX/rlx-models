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

//! `rlx-openclip`: images → image embeddings and hidden states.

use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use safetensors::tensor::{Dtype, TensorView};

use crate::runner::OpenClipVision;

const HELP: &str = "rlx-openclip --weights <dir> --image <path> [--image <path> ...] [--layers 8,24] [--out features.safetensors] [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Prints the cosine similarity of the images; --out saves image_embeds [n, 1024] and
hidden_<l> [n, 257, 1280] for each of --layers.";

pub fn run(args: &[String]) -> Result<()> {
    let (mut weights, mut out) = (None::<PathBuf>, None::<PathBuf>);
    let mut paths: Vec<PathBuf> = vec![];
    let mut layers: Vec<usize> = vec![];
    let mut device = "cpu".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "--model-dir" => weights = Some(req(args, &mut i)?.into()),
            "--image" => paths.push(req(args, &mut i)?.into()),
            "--out" => out = Some(req(args, &mut i)?.into()),
            "--device" => device = req(args, &mut i)?,
            "--layers" => {
                layers = req(args, &mut i)?
                    .split(',')
                    .map(|s| s.trim().parse().with_context(|| format!("--layers {s:?}")))
                    .collect::<Result<_>>()?;
            }
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    ensure!(!paths.is_empty(), "--image is required\n{HELP}");
    ensure!(
        layers.is_empty() || out.is_some(),
        "--layers needs --out to save them to"
    );
    let images = paths
        .iter()
        .map(|p| image::open(p).with_context(|| format!("opening {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let mut m = OpenClipVision::builder()
        .weights(weights.context("--weights is required")?)
        .device(parse_standard_device("openclip", &device)?)
        .hidden_layers(&layers)
        .build()?;
    let y = m.encode(&images)?;
    let e = m.config().projection_dim;
    let unit: Vec<Vec<f32>> = y
        .image_embeds
        .chunks_exact(e)
        .map(|r| {
            let n = r.iter().map(|v| v * v).sum::<f32>().sqrt();
            r.iter().map(|v| v / n).collect()
        })
        .collect();
    for (p, a) in paths.iter().zip(&unit) {
        let row: Vec<String> = unit
            .iter()
            .map(|b| format!("{:.4}", a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()))
            .collect();
        println!("{}  {}", row.join(" "), p.display());
    }
    if let Some(out) = out {
        let c = m.config();
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut t = vec![(
            "image_embeds".to_string(),
            vec![y.n, e],
            bytes(&y.image_embeds),
        )];
        for (l, h) in &y.hidden {
            let shape = vec![y.n, c.seq_len(), c.hidden_size];
            t.push((format!("hidden_{l}"), shape, bytes(h)));
        }
        let views = t
            .iter()
            .map(|(k, s, b)| Ok((k.as_str(), TensorView::new(Dtype::F32, s.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        std::fs::write(&out, safetensors::serialize(views, None)?)
            .with_context(|| format!("writing {}", out.display()))?;
        eprintln!("wrote {}", out.display());
    }
    Ok(())
}
