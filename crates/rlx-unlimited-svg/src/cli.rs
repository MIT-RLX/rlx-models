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

//! `rlx-unlimited-svg` — redraw an image as SVG.

use crate::config::UnlimitedSvgConfig;
use crate::preprocess::preprocess_path;
use crate::runner::{UnlimitedSvgRunner, default_sample_opts};
use anyhow::{Context, Result, bail};
use rlx_cli::req;
use rlx_unlimited_ocr::device::resolve_device;
use rlx_unlimited_ocr::lm_precision::LmWeightPrecision;
use rlx_unlimited_ocr::runner::RunnerOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Checkpoint directory used when neither `--weights` nor
/// `RLX_UNLIMITED_SVG_DIR` is given (`just fetch-unlimited-svg`).
pub const DEFAULT_WEIGHTS: &str = "weights/ocr/unlimited-svg";

/// Decoder weight precision unless `--lm-precision` says otherwise.
///
/// Not the shared crate's `Auto` (f32, then f16 when RAM allows): both widen to
/// f32 parameters on the device, ~11 GB here, and decode several times slower
/// than packed Q8_0 — which matters at 10 000-30 000 tokens per document.
/// Q8_0 reproduces the reference's greedy tokens on the parity image.
pub const DEFAULT_PRECISION: LmWeightPrecision = LmWeightPrecision::Q8_0;

const HELP: &str = "\
rlx-unlimited-svg — baidu/Unlimited-SVG: redraw an image as an editable SVG

USAGE:
  rlx-unlimited-svg --image IMG [--out out.svg] [options]

OPTIONS:
  --weights DIR|REPO   checkpoint dir or Hub id (default: $RLX_UNLIMITED_SVG_DIR,
                       then weights/ocr/unlimited-svg)
  --image PATH         input image (alpha is composited onto white)
  --out PATH           SVG output (default: stdout)
  --raw-out PATH       also write the raw generated text
  --device NAME        auto|cpu|metal|mlx|cuda|… (default: auto)
  --lm-precision P     f32|f16|bf16|q8_0|q4_0|auto (default: q8_0 — f16/f32
                       widen to f32 on the device: ~3x the memory and, at
                       SVG lengths, several times slower)
  --max-tokens N       new-token budget (default: 30000)
  --temperature T      0 = greedy (default); the card suggests 0-0.3 for
                       diagrams/CAD, 0.5-0.8 for photos
  --stream             echo the SVG to stderr as it is generated
  --dry                parse config + open weights, then exit
";

struct CliArgs {
    weights: Option<PathBuf>,
    image: Option<PathBuf>,
    out: Option<PathBuf>,
    raw_out: Option<PathBuf>,
    device: Option<String>,
    lm_precision: LmWeightPrecision,
    max_tokens: Option<usize>,
    temperature: f32,
    stream: bool,
    dry: bool,
}

pub fn run(args: &[String]) -> Result<()> {
    let Some(cli) = parse_args(args)? else {
        return Ok(());
    };
    run_parsed(cli)
}

fn parse_args(args: &[String]) -> Result<Option<CliArgs>> {
    let mut cli = CliArgs {
        weights: None,
        image: None,
        out: None,
        raw_out: None,
        device: None,
        lm_precision: DEFAULT_PRECISION,
        max_tokens: None,
        temperature: 0.0,
        stream: false,
        dry: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "--model-dir" => cli.weights = Some(req(args, &mut i)?.into()),
            "--image" => cli.image = Some(req(args, &mut i)?.into()),
            "--out" | "-o" => cli.out = Some(req(args, &mut i)?.into()),
            "--raw-out" => cli.raw_out = Some(req(args, &mut i)?.into()),
            "--device" => cli.device = Some(req(args, &mut i)?),
            "--lm-precision" => {
                let s = req(args, &mut i)?;
                cli.lm_precision = LmWeightPrecision::parse(&s)
                    .with_context(|| format!("--lm-precision: unknown {s:?}"))?;
            }
            "--max-tokens" => {
                cli.max_tokens = Some(req(args, &mut i)?.parse().context("--max-tokens")?);
            }
            "--temperature" => {
                cli.temperature = req(args, &mut i)?.parse().context("--temperature")?;
            }
            "--stream" => {
                cli.stream = true;
                i += 1;
            }
            "--dry" => {
                cli.dry = true;
                i += 1;
            }
            "--help" | "-h" => {
                print!("{HELP}");
                return Ok(None);
            }
            other => bail!("unknown flag: {other} (see --help)"),
        }
    }
    Ok(Some(cli))
}

/// `--weights` → `RLX_UNLIMITED_SVG_DIR` → [`DEFAULT_WEIGHTS`]; a Hub id
/// resolves to its Hugging Face cache snapshot.
pub fn resolve_model_dir(arg: Option<&Path>) -> Result<PathBuf> {
    let path = match arg {
        Some(p) => p.to_path_buf(),
        None => rlx_ir::env::var_result("RLX_UNLIMITED_SVG_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(DEFAULT_WEIGHTS)),
    };
    if path.join("config.json").is_file() {
        return Ok(path);
    }
    let token = path.to_string_lossy();
    if rlx_unlimited_ocr::hub::is_hub_model_id(&token) {
        return rlx_unlimited_ocr::hub::hf_snapshot_dir(&token);
    }
    bail!(
        "no Unlimited-SVG checkpoint at {} — run `just fetch-unlimited-svg` or pass \
         --weights DIR (Hub id: {})",
        path.display(),
        UnlimitedSvgConfig::HF_MODEL_ID
    )
}

fn run_parsed(cli: CliArgs) -> Result<()> {
    let model_dir = resolve_model_dir(cli.weights.as_deref())?;
    let device = resolve_device(cli.device.as_deref())?;
    let mut runner = UnlimitedSvgRunner::open_with(
        &model_dir,
        RunnerOptions::new(device).weight_precision(cli.lm_precision),
    )?;
    if cli.dry {
        let lm = &runner.config().lm;
        eprintln!(
            "[rlx-unlimited-svg] dry ok — {} hidden={} layers={} experts={}x{} \
             sliding_window={} image_tokens={} device={device:?}",
            model_dir.display(),
            lm.hidden_size,
            lm.num_hidden_layers,
            lm.n_routed_experts,
            lm.num_experts_per_tok,
            lm.sliding_window,
            runner.config().image_tokens(),
        );
        return Ok(());
    }

    let image_path = cli.image.context("--image is required (see --help)")?;
    let image = preprocess_path(&image_path)?;
    let mut opts = default_sample_opts();
    opts.temperature = cli.temperature;
    if let Some(n) = cli.max_tokens {
        opts.max_new_tokens = n;
    }

    let t_load = Instant::now();
    runner.load_weights()?;
    eprintln!(
        "[rlx-unlimited-svg] weights {:.1}s, device {device:?}",
        t_load.elapsed().as_secs_f64()
    );

    let t0 = Instant::now();
    let mut first: Option<Instant> = None;
    let mut count = 0usize;
    let mut stderr = std::io::stderr().lock();
    let out = runner.generate_streaming(&image, &opts, |_, text| {
        let now = Instant::now();
        let started = *first.get_or_insert(now);
        count += 1;
        if cli.stream {
            let _ = write!(stderr, "{text}");
        } else if count.is_multiple_of(500) {
            let rate = (count - 1) as f64 / now.duration_since(started).as_secs_f64().max(1e-9);
            let _ = writeln!(
                stderr,
                "[rlx-unlimited-svg] {count} tokens, {rate:.1} tok/s"
            );
        }
        true
    })?;
    if cli.stream {
        let _ = writeln!(stderr);
    }
    drop(stderr);

    let total = t0.elapsed().as_secs_f64();
    let prefill = first.map_or(total, |f| f.duration_since(t0).as_secs_f64());
    let decode_rate = (out.new_tokens.saturating_sub(1)) as f64 / (total - prefill).max(1e-9);
    eprintln!(
        "[rlx-unlimited-svg] {} new tokens ({}) — encode+prefill {prefill:.1}s, decode \
         {decode_rate:.1} tok/s, total {total:.1}s",
        out.new_tokens,
        if out.reached_eos {
            "eos"
        } else {
            "token budget"
        },
    );

    if let Some(path) = &cli.raw_out {
        std::fs::write(path, &out.raw_text).with_context(|| format!("write {path:?}"))?;
    }
    let Some(svg) = out.svg else {
        bail!(
            "incomplete SVG after {} tokens{}",
            out.new_tokens,
            if cli.raw_out.is_some() {
                ""
            } else {
                " (pass --raw-out to keep the text)"
            }
        );
    };
    match &cli.out {
        Some(path) => {
            std::fs::write(path, &svg).with_context(|| format!("write {path:?}"))?;
            eprintln!(
                "[rlx-unlimited-svg] wrote {} ({} bytes)",
                path.display(),
                svg.len()
            );
        }
        None => println!("{svg}"),
    }
    Ok(())
}
