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

//! `rlx-wan` command line.

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use std::path::{Path, PathBuf};

use crate::output;
use crate::pipeline::{Embeds, Options, Picture, Request, WanPaths, WanPipeline};

const HELP: &str = "\
rlx-wan --prompt TEXT MODEL [--image FILE] [--output FILE.avi|FILE.png|DIR]

model:    --model-dir DIR              diffusers directory (transformer/ text_encoder/ vae/ ...)
          --transformer FILE           .safetensors or .gguf; the high-noise expert of an A14B pair
          --transformer-low FILE       the low-noise expert of an A14B pair
          --text-encoder FILE          UMT5-XXL encoder, .safetensors or .gguf
          --tokenizer FILE             spiece.model or tokenizer.json (else that of --model-dir,
                                       else the encoder file's own)
          --vae FILE                   Wan 2.1 or Wan 2.2 autoencoder
          Files given beside --model-dir replace its components.
request:  --negative TEXT
          --image FILE (first frame, PNG or JPEG; scaled to cover the size, the middle is used)
          --width PX --height PX --frames N (4n+1)  --seed N
sampling: --steps N --guidance G --shift S
          --guidance-low G --boundary B (A14B pairs)
          --scheduler unipc|euler  --fps N
inputs:   --latents FILE (start noise)
          --embeds FILE --negative-embeds FILE (text states instead of the texts; raw f32)
run:      --device cpu|metal|mlx|cuda|rocm|gpu|vulkan  --graph-mb N  --text-mb N
          --save-latents FILE (raw f32)";

fn floats(path: &str) -> Result<Vec<f32>> {
    let raw = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    let (values, rest) = raw.as_chunks::<4>();
    if !rest.is_empty() {
        bail!("{path} is not a file of f32 values");
    }
    Ok(values.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Find out before the long work whether `path` can be written.
fn check_writable(path: &Path) -> Result<()> {
    let new = path.symlink_metadata().is_err();
    std::fs::File::options()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|_| {
            if new {
                std::fs::remove_file(path)
            } else {
                Ok(())
            }
        })
        .with_context(|| format!("writing {}", path.display()))
}

pub fn run(args: &[String]) -> Result<()> {
    let mut r = Request::default();
    let mut opts = Options::default();
    let (mut dir, mut prompt, mut negative) = (None, None, None);
    let (mut high, mut low, mut text, mut tokenizer, mut vae) = (None, None, None, None, None);
    let (mut embeds, mut negative_embeds, mut save) = (None, None, None);
    let mut out = PathBuf::from("wan.avi");
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if matches!(flag, "--help" | "-h") {
            println!("{HELP}");
            return Ok(());
        }
        let known = [
            "--prompt",
            "-p",
            "--negative",
            "--image",
            "--output",
            "-o",
            "--model-dir",
            "--transformer",
            "--transformer-low",
            "--text-encoder",
            "--tokenizer",
            "--vae",
            "--width",
            "--height",
            "--frames",
            "--seed",
            "--steps",
            "--guidance",
            "--guidance-low",
            "--shift",
            "--boundary",
            "--scheduler",
            "--fps",
            "--latents",
            "--embeds",
            "--negative-embeds",
            "--device",
            "--graph-mb",
            "--text-mb",
            "--save-latents",
        ];
        if !known.contains(&flag) {
            bail!("unknown flag: {flag} (see --help)");
        }
        let v = req(args, &mut i)?;
        let int = || v.parse::<usize>().with_context(|| format!("{flag} {v}"));
        let float = || v.parse::<f32>().with_context(|| format!("{flag} {v}"));
        let megabytes = || {
            let n = int()?.checked_mul(1 << 20);
            n.with_context(|| format!("{flag} {v}"))
        };
        match flag {
            "--prompt" | "-p" => prompt = Some(v),
            "--negative" => negative = Some(v),
            "--image" => r.image = Some(Picture::open(v.as_ref())?),
            "--output" | "-o" => out = v.into(),
            "--model-dir" => dir = Some(PathBuf::from(v)),
            "--transformer" => high = Some(PathBuf::from(v)),
            "--transformer-low" => low = Some(PathBuf::from(v)),
            "--text-encoder" => text = Some(PathBuf::from(v)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(v)),
            "--vae" => vae = Some(PathBuf::from(v)),
            "--width" => r.width = int()?,
            "--height" => r.height = int()?,
            "--frames" => r.frames = int()?,
            "--seed" => r.seed = v.parse().with_context(|| format!("{flag} {v}"))?,
            "--steps" => r.steps = Some(int()?),
            "--guidance" => r.guidance = Some(float()?),
            "--guidance-low" => r.guidance_low = Some(float()?),
            "--shift" => r.shift = Some(float()?),
            "--boundary" => r.boundary = Some(float()?),
            "--scheduler" => r.solver = v.parse()?,
            "--fps" => r.fps = Some(v.parse().with_context(|| format!("{flag} {v}"))?),
            "--latents" => r.latents = Some(floats(&v)?),
            "--embeds" => embeds = Some(floats(&v)?),
            "--negative-embeds" => negative_embeds = Some(floats(&v)?),
            "--device" => opts.device = parse_standard_device("wan", &v)?,
            "--graph-mb" => opts.graph_bytes = megabytes()?,
            "--text-mb" => opts.text_bytes = megabytes()?,
            _ => save = Some(PathBuf::from(v)),
        }
    }
    ensure!(
        negative_embeds.is_none() || embeds.is_some(),
        "--negative-embeds needs --embeds"
    );
    ensure!(
        embeds.is_none() || (prompt.is_none() && negative.is_none()),
        "--prompt and --negative are not used with --embeds"
    );
    r.negative_prompt = negative.unwrap_or(r.negative_prompt);
    r.embeds = embeds.map(|prompt| Embeds {
        prompt,
        negative: negative_embeds,
    });
    r.prompt = match prompt {
        Some(p) => p,
        None if r.embeds.is_some() => String::new(),
        None => bail!("--prompt is required (see --help)"),
    };

    let ext = out.extension().and_then(|e| e.to_str()).unwrap_or("");
    let ext = ext.to_ascii_lowercase();
    match ext.as_str() {
        "avi" | "" => {}
        "png" if r.frames == 1 => {}
        "png" => bail!(
            "{} frames do not fit one PNG; give a directory or .avi",
            r.frames
        ),
        e => bail!("cannot write .{e}: give .avi, .png or a directory"),
    }

    let base = dir.as_deref().map(WanPaths::discover).transpose()?;
    let pick = |given: Option<PathBuf>, found: Option<&PathBuf>, flag: &str| {
        given
            .or_else(|| found.cloned())
            .with_context(|| format!("give --model-dir or {flag}"))
    };
    let b = base.as_ref();
    // A model directory without its tokenizer can be used with an encoder file
    // that brings one.
    let own_encoder = text.is_some();
    let found = b.and_then(|b| b.tokenizer.clone());
    let found = found.filter(|t| !own_encoder || t.is_dir());
    let paths = WanPaths {
        transformer_low: low.or_else(|| b.and_then(|b| b.transformer_low.clone())),
        transformer: pick(high, b.map(|b| &b.transformer), "--transformer")?,
        // Ready-made text states need no encoder.
        text_encoder: match r.embeds {
            Some(_) => PathBuf::new(),
            None => pick(text, b.map(|b| &b.text_encoder), "--text-encoder")?,
        },
        tokenizer: tokenizer.or(found),
        vae: pick(vae, b.map(|b| &b.vae), "--vae")?,
        shift: b.and_then(|b| b.shift),
        boundary: b.and_then(|b| b.boundary),
    };
    ensure!(
        paths.transformer_low.is_some() || (r.guidance_low.is_none() && r.boundary.is_none()),
        "--guidance-low and --boundary are for models with two transformers"
    );
    // The CPU backend keeps f32 copies of packed weights, which saves nothing
    // when one product covers hundreds of tokens and costs gigabytes.
    let cache = ["RLX_DEQUANT_CACHE", "RLX_DEQUANT_CACHE_MAX_BYTES"];
    if cache.iter().all(|v| rlx_ir::env::var(v).is_none()) {
        rlx_ir::env::set(cache[0], "0");
    }
    let pipe = WanPipeline::open(paths, opts)?;
    eprintln!(
        "[rlx-wan] {:?}: {} blocks of width {}, device {:?}",
        pipe.task(),
        pipe.config().layers,
        pipe.config().dim(),
        opts.device
    );
    let t0 = std::time::Instant::now();
    let mut log = |line: &str| eprintln!("[rlx-wan] {:7.1}s {line}", t0.elapsed().as_secs_f32());
    let fps = pipe.fps(&r)?;
    match ext.as_str() {
        "avi" => output::check_avi(r.width, r.height, r.frames)?,
        "png" => {}
        _ => output::frame_dir(&out, r.frames)?,
    }
    let first = match ext.as_str() {
        "" => out.join("frame_0000.png"),
        _ => out.clone(),
    };
    check_writable(&first)?;
    save.as_deref().map(check_writable).transpose()?;

    let latents = pipe.sample(&r, &mut log)?;
    // A full disk here must not cost the clip: reported at the end.
    let saved = save.map_or(Ok(()), |p| {
        let bytes: Vec<u8> = latents.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&p, bytes).with_context(|| format!("writing {}", p.display()))
    });
    log("decoding");
    let video = pipe.decode(&latents, fps)?;
    match ext.as_str() {
        "avi" => video.save_avi(&out)?,
        "png" => video.save_png(0, &out)?,
        _ => video.save_frames(&out)?,
    }
    log(&format!(
        "wrote {} ({} frames, {}x{})",
        out.display(),
        video.frames(),
        video.width,
        video.height
    ));
    saved
}
