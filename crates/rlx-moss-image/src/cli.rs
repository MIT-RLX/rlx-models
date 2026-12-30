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

//! `rlx-moss-image` command line.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;
use rlx_z_image::Picture;

use crate::pipeline::{Control, Files, MossImage, PIXELS, Request};

const HELP: &str = "\
rlx-moss-image --model-dir DIR --prompt TEXT --output OUT.png
rlx-moss-image --transformer FILE --text-encoder FILE --vae FILE --prompt TEXT --output OUT.png

Model
  --model-dir DIR        the original repository, MOSS-Image-Base or MOSS-Image-SFT
  --transformer PATH     directory, .safetensors or .gguf; also replaces the part of --model-dir
  --text-encoder PATH    the same for Qwen3.5-9B
  --vae PATH             FLUX.2 autoencoder, directory or .safetensors
  --tokenizer PATH       tokenizer.json or its directory; default: the vocabulary of a .gguf
                         text encoder
  --scheduler FILE       scheduler_config.json; default: the published one
  --lora FILE[:X]        adapter of the transformer and its strength (default 1); may repeat
  --bf16                 hold f32 and f16 weights in bf16
  --device NAME          cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Picture
  --prompt TEXT          repeat for several
  --negative-prompt TEXT default empty
  --output FILE          .png; with several pictures -1, -2, ... is added to the name
  --width N --height N   multiples of 16 (default 1024)
  --steps N              default 50
  --shift X              shift of the noise schedule (default 5)
  --seed N               default 0; as a CPU generator of torch
  --count N              pictures per prompt, with seeds N, N+1, ... (default 1)

Guidance
  --guidance X           default 3; 1 is off
  --negative-skip LIST   blocks left out for the negative prompt (default 22), or none
  --skip LIST            blocks left out of one more evaluation of the prompt
  --skip-scale X         guidance away from that evaluation (default 0, off)
  --skip-range A,B       leave out blocks only in this part of the steps (default 0,1)

Editing, with the edit LoRA
  --image FILE           picture to edit or to take from; may repeat
  --image-size N         resize each to about N x N pixels (default 1024)

Control, with the colour and depth LoRA; the maps have the size of the picture
  --color-map FILE       one flat colour per region
  --depth-map FILE       near is white
  --control-strength X   default 1
  --control-range A,B    part of the schedule in which the maps count (default 0,1)

  --verbose              timing and unused tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// Block numbers separated by commas, or `none`.
fn blocks(flag: &str, v: &str) -> Result<Vec<usize>> {
    if v == "none" {
        return Ok(Vec::new());
    }
    v.split(',').map(|b| parse(flag, b.trim())).collect()
}

fn range(flag: &str, v: &str) -> Result<[f64; 2]> {
    let (a, b) = v
        .split_once(',')
        .with_context(|| format!("{flag} {v}: expected two numbers with a comma"))?;
    Ok([parse(flag, a.trim())?, parse(flag, b.trim())?])
}

/// `FILE` or `FILE:STRENGTH`.
fn lora(v: &str) -> (PathBuf, f32) {
    if let Some((path, s)) = v.rsplit_once(':')
        && !Path::new(v).exists()
        && let Ok(s) = s.parse()
    {
        return (path.into(), s);
    }
    (v.into(), 1.0)
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut paths: [Option<PathBuf>; 6] = Default::default();
    let mut loras = Vec::new();
    let mut r = Request::default();
    let mut control = Control::default();
    let mut controlled = false;
    let (mut seed, mut count) = (0u64, 1u64);
    let mut images = Vec::new();
    let mut maps = [None, None];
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
            "--vae",
            "--tokenizer",
            "--scheduler",
        ];
        let v = args.next().with_context(|| format!("{a} needs a value"));
        if let Some(i) = part.iter().position(|p| *p == a) {
            paths[i] = Some(v?.into());
            continue;
        }
        controlled |= a.starts_with("--control-");
        match a {
            "--lora" => loras.push(lora(v?)),
            "--prompt" => r.prompts.push(v?.clone()),
            "--negative-prompt" => r.negative_prompt = v?.clone(),
            "--output" => output = Some(PathBuf::from(v?)),
            "--width" => r.width = parse(a, v?)?,
            "--height" => r.height = parse(a, v?)?,
            "--steps" => r.steps = parse(a, v?)?,
            "--shift" => r.shift = Some(parse(a, v?)?),
            "--seed" => seed = parse(a, v?)?,
            "--count" => count = parse(a, v?)?,
            "--guidance" => r.guidance.scale = parse(a, v?)?,
            "--negative-skip" => r.guidance.negative_skip = blocks(a, v?)?,
            "--skip" => r.guidance.skip = blocks(a, v?)?,
            "--skip-scale" => r.guidance.skip_scale = parse(a, v?)?,
            "--skip-range" => r.guidance.skip_range = range(a, v?)?,
            "--image" => images.push(PathBuf::from(v?)),
            "--image-size" => {
                let n: usize = parse(a, v?)?;
                ensure!((PIXELS..=8192).contains(&n), "--image-size {n}");
                r.reference_pixels = n * n;
            }
            "--color-map" => maps[0] = Some(PathBuf::from(v?)),
            "--depth-map" => maps[1] = Some(PathBuf::from(v?)),
            "--control-strength" => control.strength = parse(a, v?)?,
            "--control-range" => control.range = range(a, v?)?,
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
        r.guidance.skip.is_empty() == (r.guidance.skip_scale == 0.0),
        "--skip and --skip-scale need each other"
    );
    for path in &images {
        r.references.push(read_picture(path)?);
    }
    let [color, depth] = maps.map(|p| p.map(|p| read_picture(&p)).transpose());
    (control.color, control.depth) = (color?, depth?);
    if control.color.is_some() || control.depth.is_some() {
        r.control = Some(control);
    } else {
        ensure!(
            !controlled,
            "--control-... needs --color-map or --depth-map"
        );
    }

    check_writable(&output)?;
    let device = rlx_cli::parse_standard_device("moss-image", &device)?;
    let model = MossImage::open(files(paths, loras)?, device)?;
    let mut log = |line: &str| {
        if verbose || line.contains("cut off") {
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
        image::save_buffer(&path, &p.rgb, w, h, image::ExtendedColorType::Rgb8)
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
    let probe = dir.join(format!(".rlx-moss-image-{}", std::process::id()));
    File::create(&probe)
        .and_then(|_| std::fs::remove_file(&probe))
        .with_context(|| format!("writing to {}", dir.display()))
}

fn files(paths: [Option<PathBuf>; 6], loras: Vec<(PathBuf, f32)>) -> Result<Files> {
    let [dir, transformer, text_encoder, vae, tokenizer, scheduler] = paths;
    let base = dir.as_deref().map(Files::in_dir);
    let own_encoder = text_encoder.is_some();
    let part = |given: Option<PathBuf>, of: fn(&Files) -> &PathBuf, flag: &str| {
        given
            .or_else(|| base.as_ref().map(|b| of(b).clone()))
            .with_context(|| format!("{flag} or --model-dir is required"))
    };
    // A GGUF text encoder given alone brings its own vocabulary.
    let tokenizer = tokenizer.or_else(|| {
        let t = base.as_ref()?.tokenizer.clone()?;
        (!own_encoder || t.is_dir()).then_some(t)
    });
    Ok(Files {
        transformer: part(transformer, |b| &b.transformer, "--transformer")?,
        text_encoder: part(text_encoder, |b| &b.text_encoder, "--text-encoder")?,
        vae: part(vae, |b| &b.vae, "--vae")?,
        tokenizer,
        scheduler: scheduler.or_else(|| base.as_ref()?.scheduler.clone()),
        loras,
    })
}

/// Read a .png or .jpg and turn it as its EXIF data say.
fn read_picture(path: &Path) -> Result<Picture> {
    let context = || format!("reading {}", path.display());
    let open = || {
        let file = image::ImageReader::open(path).and_then(|r| r.with_guessed_format());
        file.with_context(context)
    };
    // The decoder is made twice because only `decode` limits the memory a picture may take.
    let orientation = open()?.into_decoder().and_then(|mut d| d.orientation());
    let mut picture = open()?.decode().with_context(context)?;
    picture.apply_orientation(orientation.with_context(context)?);
    let picture = picture.to_rgb8();
    Ok(Picture {
        width: picture.width() as usize,
        height: picture.height() as usize,
        rgb: picture.into_raw(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(blocks("--skip", "22, 24").unwrap(), [22, 24]);
        assert_eq!(blocks("--skip", "none").unwrap(), [0usize; 0]);
        assert!(blocks("--skip", "").is_err());
        assert_eq!(range("--skip-range", "0,0.6").unwrap(), [0.0, 0.6]);
        assert!(range("--skip-range", "0.6").is_err());
        assert_eq!(lora("a.safetensors"), ("a.safetensors".into(), 1.0));
        assert_eq!(lora("a.safetensors:0.5"), ("a.safetensors".into(), 0.5));
        assert_eq!(lora("c:/a.safetensors"), ("c:/a.safetensors".into(), 1.0));
    }
}
