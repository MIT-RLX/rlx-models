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

//! Dump every prompt position's pre-final-norm hidden state, to locate where a
//! backend's prefill leaves the CPU result.
//!
//! ```bash
//! cargo run -p rlx-unlimited-svg --release --features metal --example prefill_dump -- \
//!     --image /tmp/usvg-ref/prepared.png --device metal --out /tmp/h_metal.f32
//! ```
//!
//! `--prefix N1,N2,…` instead prefills only the first `N` rows of the same
//! embeddings, once per `N`, writing `OUT.N` — prefill length is the variable.
//!
//! Writes raw little-endian f32, `[rows, 1280]`.

use anyhow::{Context, Result, bail};
use rlx_unlimited_ocr::deep_encoder::DeepEncoder;
use rlx_unlimited_ocr::embed::fuse_inputs_embeds;
use rlx_unlimited_ocr::projector::Projector;
use rlx_unlimited_ocr::weights::UnlimitedOcrWeightStore;
use rlx_unlimited_svg::{
    LmWeightPrecision, RunnerOptions, UnlimitedSvgRunner, preprocess_path, resolve_device,
};
use std::io::Write;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut image, mut device, mut out, mut weights) = (None, "cpu".to_string(), None, None);
    let mut prefixes: Vec<usize> = Vec::new();
    let mut precision = LmWeightPrecision::Auto;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).cloned().context("missing value")?;
        match args[i].as_str() {
            "--image" => image = Some(PathBuf::from(value)),
            "--device" => device = value,
            "--out" => out = Some(PathBuf::from(value)),
            "--weights" => weights = Some(PathBuf::from(value)),
            "--lm-precision" => precision = LmWeightPrecision::parse(&value)?,
            "--prefix" => {
                prefixes = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            other => bail!("unknown flag {other}"),
        }
        i += 2;
    }
    let image = preprocess_path(&image.context("--image")?)?;
    let model_dir = rlx_unlimited_svg::cli::resolve_model_dir(weights.as_deref())?;
    let device = resolve_device(Some(&device))?;
    let mut runner = UnlimitedSvgRunner::open_with(
        &model_dir,
        RunnerOptions::new(device).weight_precision(precision),
    )?;
    let ids = runner.prompt_ids(&image)?;
    let out = out.context("--out")?;
    let write = |path: &std::path::Path, data: &[f32]| -> Result<()> {
        let mut file = std::fs::File::create(path)?;
        for v in data {
            file.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    };
    let inner = runner.inner_mut();
    if prefixes.is_empty() {
        let hidden = inner.prefill_hidden_states(&ids, std::slice::from_ref(&image))?;
        write(&out, &hidden)?;
        return Ok(());
    }
    // Same embeddings as a full prefill; vision once.
    let hidden_size = inner.config().hidden_size;
    let image_token_id = inner.config().image_token_id;
    let store = UnlimitedOcrWeightStore::open(&model_dir)?;
    let mut encoder = DeepEncoder::from_config(inner.config());
    encoder.load(&store)?;
    let mut projector = Projector::from_config(&inner.config().projector);
    projector.load(&store)?;
    let vision = encoder.encode_and_project(std::slice::from_ref(&image), &projector)?;
    drop((encoder, store));
    inner.load_weights()?;
    let lm = inner.lm_mut().context("lm")?;
    let mut embeds = lm.embed_tokens(&ids)?;
    fuse_inputs_embeds(&ids, &mut embeds, hidden_size, image_token_id, &vision)?;
    for n in prefixes {
        let t = std::time::Instant::now();
        let (_, _, hidden) = lm.prefill_with_all_hidden(&embeds[..n * hidden_size], n)?;
        eprintln!("prefix {n}: {:.2}s", t.elapsed().as_secs_f64());
        write(&out.with_extension(format!("{n}")), &hidden)?;
    }
    Ok(())
}
