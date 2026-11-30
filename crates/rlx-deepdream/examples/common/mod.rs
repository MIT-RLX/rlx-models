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

//! The body of every `metal_*` example: one model, a few of its layers, on
//! the Mac's GPU through RLX's Metal backend.
//!
//! ```text
//! [--image photo.jpg]   dream on a photo (default: smooth noise — what each layer sees)
//! [--weights PATH]      default weights/vision/<model> (`just fetch-deepdream-models`)
//! [--layers a,b,…]      default: the model's preset
//! [--size N]            long side, default 448
//! [--steps N]           steps per octave, default 20 (noise: 30)
//! [--out PATH]          contact sheet, default /tmp/deepdream-<model>.png
//! [--device NAME]       default metal
//! [--no-open]           do not open the result in Preview
//! ```

use anyhow::{Context, Result, bail, ensure};
use rlx_deepdream::{DreamConfig, Dreamer, Objective, Planar};
use rlx_runtime::Device;
use std::time::Instant;

/// One model's demo.
pub struct Demo {
    /// Short name: output file, messages.
    pub name: &'static str,
    /// Default weights path (file or Hugging Face directory).
    pub weights: &'static str,
    /// The layers shown, shallow to deep.
    pub layers: &'static [&'static str],
    /// What each layer tends to bring out, for the printout.
    pub notes: &'static [&'static str],
}

pub fn run(demo: Demo) -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut image = None;
    let mut weights = demo.weights.to_string();
    let mut layers: Vec<String> = demo.layers.iter().map(|s| s.to_string()).collect();
    let mut size = 448usize;
    let mut steps = None;
    let mut out = format!("/tmp/deepdream-{}.png", demo.name);
    let mut device = Device::Metal;
    let mut open = true;
    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--image" => image = Some(value()?),
            "--weights" => weights = value()?,
            "--layers" => layers = value()?.split(',').map(|s| s.trim().to_string()).collect(),
            "--size" => size = value()?.parse()?,
            "--steps" => steps = Some(value()?.parse()?),
            "--out" => out = value()?,
            "--device" => device = value()?.parse().map_err(|e| anyhow::anyhow!("{e}"))?,
            "--no-open" => open = false,
            other => bail!("unknown flag {other}"),
        }
    }
    ensure!(
        device == Device::Cpu || rlx_runtime::is_available(device),
        "{device:?} is not available — build with `--features metal` on a Mac \
         (`just deepdream-metal-demo {}`), or pass --device cpu",
        demo.name
    );
    ensure!(
        std::path::Path::new(&weights).exists(),
        "no weights at {weights} — run `just fetch-deepdream-models` (or pass --weights)"
    );

    let t0 = Instant::now();
    let net = rlx_deepdream::load(&weights)?;
    println!(
        "{}: {} with {} layers, loaded in {:.1}s; dreaming on {device:?}",
        demo.name,
        net.family(),
        net.layers().len(),
        t0.elapsed().as_secs_f64()
    );

    let input = match &image {
        Some(path) => Planar::open(path)?.fit_within(size),
        None => Planar::smooth_noise(size * 3 / 4, size, 11),
    };
    let cfg = DreamConfig {
        steps: steps.unwrap_or(if image.is_some() { 20 } else { 30 }),
        step_size: 3.0 / 255.0,
        ..DreamConfig::default()
    };

    let mut panels = vec![input.clone()];
    let total = Instant::now();
    for (i, layer) in layers.iter().enumerate() {
        let mut dreamer = Dreamer::shared(net.clone(), Objective::parse_list(layer)?, device)?;
        let t = Instant::now();
        let mut objective = 0.0;
        let dream = dreamer.dream(&input, &cfg, |s| objective = s.objective)?;
        let note = demo.notes.get(i).copied().unwrap_or("");
        println!(
            "  {layer:<16} {:>5.1}s  objective {objective:>9.3}  {note}",
            t.elapsed().as_secs_f64()
        );
        let path = out.replace(
            ".png",
            &format!("-{}.png", layer.replace([':', '*', ','], "_")),
        );
        dream.save(&path)?;
        panels.push(dream);
    }
    let sheet = Planar::contact_sheet(&panels, 3, 8);
    sheet.save(&out)?;
    println!(
        "{} layers in {:.1}s → {out} (input first, then {})",
        layers.len(),
        total.elapsed().as_secs_f64(),
        layers.join(", ")
    );
    if open && cfg!(target_os = "macos") {
        let _ = std::process::Command::new("open").arg(&out).status();
    }
    Ok(())
}
