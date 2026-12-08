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

//! Stage-by-stage comparison against `scripts/unlimited_svg_reference.py`.
//!
//! ```bash
//! cargo run -p rlx-unlimited-svg --release --example reference_stages -- \
//!     --ref /tmp/usvg-ref [--weights DIR] [--device cpu] [--tokens 16] [--skip-lm] \
//!     [--lm-precision q8_0] [--source ORIGINAL.png] [--save-ids ids.json]
//!
//! `--source` checks rlx's own letterbox against PIL's and then runs the rest
//! from the original image, end to end.
//! ```
//!
//! Reads the reference's `prepared.png` (so both sides see the same pixels) and
//! reports max |diff| and cosine per stage: pixels, SAM, CLIP (fed the
//! reference SAM features, isolating CLIP), the projected vision pack, then
//! greedy tokens against the reference's.

use anyhow::{Context, Result, bail};
use rlx_unlimited_ocr::deep_encoder::DeepEncoder;
use rlx_unlimited_ocr::projector::Projector;
use rlx_unlimited_ocr::runner::RunnerOptions;
use rlx_unlimited_ocr::weights::UnlimitedOcrWeightStore;
use rlx_unlimited_svg::{UnlimitedSvgConfig, UnlimitedSvgRunner, default_sample_opts};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {path:?}"))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn report(stage: &str, got: &[f32], want: &[f32]) {
    if got.len() != want.len() {
        println!("{stage:<8} LENGTH {} != {}", got.len(), want.len());
        return;
    }
    let (mut dot, mut ng, mut nw, mut max) = (0f64, 0f64, 0f64, 0f32);
    for (&g, &w) in got.iter().zip(want) {
        dot += g as f64 * w as f64;
        ng += g as f64 * g as f64;
        nw += w as f64 * w as f64;
        max = max.max((g - w).abs());
    }
    let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-30);
    println!(
        "{stage:<8} max|diff| {max:.3e}  cos {cos:.7}  ({} values)",
        got.len()
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut reference = None;
    let mut weights = None;
    let mut device = "cpu".to_string();
    let mut tokens = 16usize;
    let mut skip_lm = false;
    let mut source: Option<PathBuf> = None;
    let mut save_ids: Option<PathBuf> = None;
    let mut precision = rlx_unlimited_svg::cli::DEFAULT_PRECISION;
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().context("missing value");
        match args[i].as_str() {
            "--ref" => reference = Some(PathBuf::from(value()?)),
            "--weights" => weights = Some(PathBuf::from(value()?)),
            "--device" => device = value()?,
            "--source" => source = Some(PathBuf::from(value()?)),
            "--save-ids" => save_ids = Some(PathBuf::from(value()?)),
            "--tokens" => tokens = value()?.parse()?,
            "--lm-precision" => precision = rlx_unlimited_svg::LmWeightPrecision::parse(&value()?)?,
            "--skip-lm" => {
                skip_lm = true;
                i += 1;
                continue;
            }
            other => bail!("unknown flag {other}"),
        }
        i += 2;
    }
    let reference = reference.context("--ref DIR is required")?;
    let model_dir = rlx_unlimited_svg::cli::resolve_model_dir(weights.as_deref())?;
    let config = UnlimitedSvgConfig::from_model_dir(&model_dir)?;

    let mut image = rlx_unlimited_svg::preprocess_path(&reference.join("prepared.png"))?;
    let want_pixels = read_f32(&reference.join("pixels.f32"))?;
    report("pixels", &image.global, &want_pixels);
    if let Some(src) = &source {
        // rlx's own letterbox (flatten alpha, resize, pad) vs PIL's.
        let own = rlx_unlimited_svg::preprocess_path(src)?;
        report("letterbox", &own.global, &want_pixels);
        let off = own
            .global
            .iter()
            .zip(&want_pixels)
            .filter(|(a, b)| (*a - *b).abs() > 1.5 / 127.5)
            .count();
        println!("         {off} values differ by more than 1 level");
        // Everything below runs from the original image, end to end.
        image = own;
    }

    let store = UnlimitedOcrWeightStore::open(&model_dir)?;
    let mut encoder = DeepEncoder::from_config(&config.lm);
    encoder.load(&store)?;
    let mut projector = Projector::from_config(&config.lm.projector);
    projector.load(&store)?;

    let t = Instant::now();
    let sam = encoder
        .sam
        .encode(&image.global, image.global_size as usize)?;
    println!("  sam {:.1}s", t.elapsed().as_secs_f64());
    let sam_ref = read_f32(&reference.join("sam.f32"))?;
    report("sam", &sam, &sam_ref);

    let t = Instant::now();
    let clip = encoder.clip.encode(&[], &sam_ref)?;
    println!("  clip {:.1}s", t.elapsed().as_secs_f64());
    report("clip", &clip, &read_f32(&reference.join("clip.f32"))?);

    let t = Instant::now();
    let pack = encoder.encode_and_project(std::slice::from_ref(&image), &projector)?;
    println!("  vision {:.1}s", t.elapsed().as_secs_f64());
    report("vision", &pack, &read_f32(&reference.join("vision.f32"))?);
    drop((encoder, store));

    if skip_lm {
        return Ok(());
    }
    let reference_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("ref.json"))?)?;
    let want_prompt: Vec<u32> = serde_json::from_value(reference_json["prompt_ids"].clone())?;
    let want: Vec<u32> = serde_json::from_value(reference_json["generated_ids"].clone())?;

    let device = rlx_unlimited_svg::resolve_device(Some(&device))?;
    let mut runner = UnlimitedSvgRunner::open_with(
        &model_dir,
        RunnerOptions::new(device).weight_precision(precision),
    )?;
    let prompt = runner.prompt_ids(&image)?;
    println!(
        "prompt   {} ids, {}",
        prompt.len(),
        if prompt == want_prompt {
            "identical"
        } else {
            "DIFFERENT"
        }
    );
    let mut opts = default_sample_opts();
    opts.max_new_tokens = tokens.min(want.len());
    let t = Instant::now();
    let out = runner.generate(&image, &opts)?;
    println!("  generate {:.1}s", t.elapsed().as_secs_f64());
    let got = &out.token_ids[out.prompt_len..];
    let agree = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    println!(
        "tokens   {agree}/{} agree with the reference ({} reference tokens)",
        got.len(),
        want.len()
    );
    if agree < got.len().max(want.len()) {
        let context = &got[agree.saturating_sub(12)..agree];
        println!(
            "first difference at token {agree}, after {:?}: rlx {:?} vs reference {:?}",
            runner.decode(context)?,
            got.get(agree).map(|&t| runner.decode(&[t])).transpose()?,
            want.get(agree).map(|&t| runner.decode(&[t])).transpose()?,
        );
    }
    if let Some(path) = &save_ids {
        std::fs::write(path, serde_json::to_string(got)?)?;
    }
    if got.len() <= 64 {
        println!("rlx:  {:?}", out.raw_text);
    }
    Ok(())
}
