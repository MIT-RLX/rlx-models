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

//! The `rlx-qwen-image` command line.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;

use crate::config::Schedule;
use crate::pipeline::{Files, Picture, QwenImage, Request};

const HELP: &str = "\
rlx-qwen-image --model-dir DIR --prompt TEXT --output OUT.png
rlx-qwen-image --transformer FILE --text-encoder FILE --vae FILE --prompt TEXT --output OUT.png

Model (Qwen-Image 2.1 or 2.1 Turbo)
  --model-dir DIR        repository in the diffusers layout
  --transformer PATH     directory, .safetensors or .gguf; also replaces the part of --model-dir
  --text-encoder PATH    the same for Qwen3-VL-8B-Instruct
  --vision PATH          its vision tower, for --image: the text encoder's directory, or the
                         mmproj .gguf
  --vae PATH             directory or .safetensors
  --tokenizer PATH       tokenizer.json or its directory; default: the vocabulary of a .gguf
                         text encoder
  --schedule NAME        base or turbo; default: that of --model-dir, or turbo if the name of
                         --transformer has it, else base
  --bf16                 hold f32 and f16 weights in bf16
  --device NAME          cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Picture
  --prompt TEXT          repeat for several
  --output FILE          .png; with several pictures -1, -2, ... is added to the name
  --width N --height N   multiples of 32 (default 1024, or the shape of the last --image)
  --steps N              default 40, Turbo 8
  --seed N               default 0; as a CPU generator of torch
  --count N              pictures per prompt, with seeds N, N+1, ... (default 1)
  --image FILE           a .png or .jpg the prompt is about; repeat for several
  --image-size N         the model sees each --image in N x N pixels, in its own shape
                         (default 1024, at least 256)
  --guidance X           guidance scale, default 1 (off); above 1 a step takes twice as long
  --negative-prompt TEXT

  --verbose              unused tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut paths: [Option<PathBuf>; 6] = Default::default();
    let mut schedule = None;
    let mut r = Request::default();
    let (mut width, mut height) = (None, None);
    let (mut seed, mut count) = (0u64, 1u64);
    let mut images: Vec<PathBuf> = Vec::new();
    let mut image_size = None;
    let mut output = None;
    let mut device = "cpu".to_string();
    let mut verbose = false;
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let a = a.as_str();
        match a {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--verbose" => {
                verbose = true;
                continue;
            }
            "--bf16" => {
                r.floats_as_bf16 = true;
                continue;
            }
            _ => {}
        }
        let part = [
            "--model-dir",
            "--transformer",
            "--text-encoder",
            "--vision",
            "--vae",
            "--tokenizer",
        ];
        let v = args.next().with_context(|| format!("{a} needs a value"));
        if let Some(i) = part.iter().position(|p| *p == a) {
            paths[i] = Some(v?.into());
            continue;
        }
        match a {
            "--schedule" => {
                schedule = Some(match v?.as_str() {
                    "base" => Schedule::base(),
                    "turbo" => Schedule::turbo(),
                    other => bail!("--schedule {other}, expected base or turbo"),
                })
            }
            "--prompt" => r.prompts.push(v?.clone()),
            "--negative-prompt" => r.negative_prompt = Some(v?.clone()),
            "--output" => output = Some(PathBuf::from(v?)),
            "--width" => width = Some(parse(a, v?)?),
            "--height" => height = Some(parse(a, v?)?),
            "--steps" => r.steps = Some(parse(a, v?)?),
            "--seed" => seed = parse(a, v?)?,
            "--count" => count = parse(a, v?)?,
            "--image" => images.push(v?.into()),
            "--image-size" => image_size = Some(parse(a, v?)?),
            "--guidance" => r.guidance = parse(a, v?)?,
            "--device" => device = v?.clone(),
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let output = output.context("--output is required")?;
    ensure!(
        output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png")),
        "--output must end in .png"
    );
    ensure!(!r.prompts.is_empty(), "--prompt is required");
    ensure!((1..=10_000).contains(&count), "--count {count}");
    r.seeds = (0..count).map(|i| seed.wrapping_add(i)).collect();
    ensure!(
        image_size.is_none() || !images.is_empty(),
        "--image-size needs --image"
    );
    r.image_size = image_size.unwrap_or(r.image_size);
    ensure!(
        (256..=4096).contains(&r.image_size),
        "--image-size {}, expected 256 to 4096",
        r.image_size
    );
    for path in &images {
        r.images.push(read_picture(path)?);
    }
    r.size = match (height, width) {
        (None, None) => None,
        (Some(h), Some(w)) => Some([h, w]),
        _ if images.is_empty() => Some([height.unwrap_or(1024), width.unwrap_or(1024)]),
        _ => bail!("with --image, give both --width and --height or neither"),
    };

    check_writable(&output)?;
    let device = rlx_cli::parse_standard_device("qwen-image", &device)?;
    let model = QwenImage::open(files(paths, schedule)?, device)?;
    let mut log = |line: &str| {
        if verbose || !line.starts_with("not used") {
            eprintln!("{line}");
        }
    };
    let total = r.prompts.len() * r.seeds.len();
    model.generate_each(&r, &mut log, &mut |i, p| {
        let path = if total == 1 {
            output.clone()
        } else {
            let stem = output.file_stem().unwrap_or_default().to_string_lossy();
            output.with_file_name(format!("{stem}-{}.png", i + 1))
        };
        let (w, h) = (p.width as u32, p.height as u32);
        image::save_buffer(&path, &p.rgba, w, h, image::ExtendedColorType::Rgba8)
            .with_context(|| format!("writing {}", path.display()))?;
        println!("{}", path.display());
        Ok(())
    })
}

/// Find out before the long work whether pictures can be written next to `output`.
fn check_writable(output: &Path) -> Result<()> {
    let dir = match output.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let probe = dir.join(format!(".rlx-qwen-image-{}", std::process::id()));
    File::create(&probe)
        .and_then(|_| std::fs::remove_file(&probe))
        .with_context(|| format!("writing to {}", dir.display()))
}

fn files(paths: [Option<PathBuf>; 6], schedule: Option<Schedule>) -> Result<Files> {
    let [dir, transformer, text_encoder, vision, vae, tokenizer] = paths;
    let base = dir.as_deref().map(Files::in_dir);
    let own_encoder = text_encoder.is_some();
    let schedule = match (schedule, &dir, &transformer) {
        (Some(s), ..) => s,
        // Another transformer than the repository's may be of the other kind.
        (_, _, Some(t)) => Files::schedule_for(t),
        (_, Some(dir), None) => Files::schedule_of(dir)?,
        _ => Schedule::base(),
    };
    let part = |given: Option<PathBuf>, of: fn(&Files) -> &PathBuf, flag: &str| {
        given
            .or_else(|| base.as_ref().map(|b| of(b).clone()))
            .with_context(|| format!("{flag} or --model-dir is required"))
    };
    // A GGUF text encoder given alone brings its own vocabulary.
    let gguf = |p: &PathBuf| p.extension().is_some_and(|e| e == "gguf");
    let own_words = text_encoder.as_ref().is_some_and(gguf);
    let tokenizer = tokenizer.or_else(|| {
        let t = base.as_ref()?.tokenizer.clone()?;
        (!own_words || t.is_dir()).then_some(t)
    });
    let vision = vision.or_else(|| match &text_encoder {
        Some(t) if t.is_dir() => Some(t.clone()),
        _ => base.as_ref()?.vision.clone(),
    });
    ensure!(
        !own_encoder || own_words || tokenizer.is_some(),
        "--tokenizer is required"
    );
    Ok(Files {
        transformer: part(transformer, |b| &b.transformer, "--transformer")?,
        text_encoder: part(text_encoder, |b| &b.text_encoder, "--text-encoder")?,
        vision,
        vae: part(vae, |b| &b.vae, "--vae")?,
        tokenizer,
        schedule,
    })
}

fn read_picture(path: &Path) -> Result<Picture> {
    let context = || format!("reading {}", path.display());
    let open = || {
        let file = image::ImageReader::open(path).and_then(|r| r.with_guessed_format());
        file.with_context(context)
    };
    // As the load_image of diffusers, which turns a picture as its EXIF data say. The decoder is
    // made twice because only `decode` limits the memory a picture may take.
    let orientation = open()?.into_decoder().and_then(|mut d| d.orientation());
    let mut picture = open()?.decode().with_context(context)?;
    picture.apply_orientation(orientation.with_context(context)?);
    let picture = picture.to_rgba8();
    Ok(Picture {
        width: picture.width() as usize,
        height: picture.height() as usize,
        rgba: picture.into_raw(),
    })
}
