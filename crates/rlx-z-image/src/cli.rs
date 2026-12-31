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

//! `rlx-z-image` command line.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;

use crate::pipeline::{Files, PIXELS, Picture, Request, ZImage};

const HELP: &str = "\
rlx-z-image --model-dir DIR --prompt TEXT --output OUT.png
rlx-z-image --transformer FILE --text-encoder FILE --vae FILE --prompt TEXT --output OUT.png

Model
  --model-dir DIR        repository in the diffusers layout
  --transformer PATH     directory, .safetensors or .gguf; also replaces the part of --model-dir
  --text-encoder PATH    the same for Qwen3-4B
  --vae PATH             directory or .safetensors
  --tokenizer PATH       tokenizer.json or its directory; default: the vocabulary of a .gguf
                         text encoder
  --scheduler FILE       scheduler_config.json; default: that of Z-Image-Turbo
  --bf16                 hold f32 and f16 weights in bf16
  --device NAME          cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Picture
  --prompt TEXT          repeat for several
  --output FILE          .png; with several pictures -1, -2, ... is added to the name
  --width N --height N   multiples of 16 (default 1024, or the size of --image)
  --steps N              default 8
  --seed N               default 0; as a CPU generator of torch
  --count N              pictures per prompt, with seeds N, N+1, ... (default 1)
  --image FILE           start from this .png or .jpg
  --strength X           how much of --image to redraw, 0 to 1 (default 0.6)

For Z-Image models made for guidance (Turbo is not)
  --guidance X           guidance scale, default 0 (off)
  --negative-prompt TEXT
  --cfg-normalization X  limit the norm of the guided prediction
  --cfg-truncation X     guide only up to this time, 0 to 1 (default 1)

  --verbose              timing and unused tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut paths: [Option<PathBuf>; 6] = Default::default();
    let mut r = Request::default();
    let (mut width, mut height) = (None, None);
    let (mut seed, mut count) = (0u64, 1u64);
    let (mut image, mut strength) = (None, None);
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
        match a {
            "--prompt" => r.prompts.push(v?.clone()),
            "--negative-prompt" => r.negative_prompt = Some(v?.clone()),
            "--output" => output = Some(PathBuf::from(v?)),
            "--width" => width = Some(parse(a, v?)?),
            "--height" => height = Some(parse(a, v?)?),
            "--steps" => r.steps = parse(a, v?)?,
            "--seed" => seed = parse(a, v?)?,
            "--count" => count = parse(a, v?)?,
            "--image" => image = Some(PathBuf::from(v?)),
            "--strength" => strength = Some(parse(a, v?)?),
            "--guidance" => r.guidance.scale = parse(a, v?)?,
            "--cfg-normalization" => r.guidance.normalization = Some(parse(a, v?)?),
            "--cfg-truncation" => r.guidance.truncation = parse(a, v?)?,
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
        strength.is_none() || image.is_some(),
        "--strength needs --image"
    );
    if let Some(path) = image {
        let picture = read_picture(&path)?;
        width = width.or(Some(picture.width / PIXELS * PIXELS));
        height = height.or(Some(picture.height / PIXELS * PIXELS));
        r.image = Some((picture, strength.unwrap_or(0.6)));
    }
    r.width = width.unwrap_or(r.width);
    r.height = height.unwrap_or(r.height);

    check_writable(&output)?;
    let device = rlx_cli::parse_standard_device("z-image", &device)?;
    let model = ZImage::open(files(paths)?, device)?;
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
    let probe = dir.join(format!(".rlx-z-image-{}", std::process::id()));
    File::create(&probe)
        .and_then(|_| std::fs::remove_file(&probe))
        .with_context(|| format!("writing to {}", dir.display()))
}

fn files(paths: [Option<PathBuf>; 6]) -> Result<Files> {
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
    use image::ImageEncoder;
    use image::codecs::{jpeg::JpegEncoder, png::PngEncoder};

    /// A picture stored on its side, as phones do, is turned as its EXIF data say.
    #[test]
    fn pictures_are_upright() {
        // Little-endian TIFF with one entry: orientation (0x112), a short, 6: turn right.
        let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        // Left half red, right half blue.
        let rgb = image::RgbImage::from_fn(32, 16, |x, _| {
            image::Rgb(if x < 16 { [255, 0, 0] } else { [0, 0, 255] })
        });
        let mut files = [Vec::new(), Vec::new()];
        let [jpg, png] = &mut files;
        let mut encoder = JpegEncoder::new(jpg);
        encoder.set_exif_metadata(exif.to_vec()).unwrap();
        encoder.encode_image(&rgb).unwrap();
        let mut encoder = PngEncoder::new(png);
        encoder.set_exif_metadata(exif.to_vec()).unwrap();
        let color = image::ExtendedColorType::Rgb8;
        encoder.write_image(&rgb, 32, 16, color).unwrap();
        for (i, bytes) in files.iter().enumerate() {
            let name = format!("rlx-z-image-exif-{}-{i}", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, bytes).unwrap();
            let p = read_picture(&path);
            std::fs::remove_file(&path).unwrap();
            let p = p.unwrap();
            assert_eq!((p.width, p.height), (16, 32), "file {i}");
            let (top, bottom) = (&p.rgb[..3], &p.rgb[p.rgb.len() - 3..]);
            assert!(top[0] > 200 && top[2] < 50, "file {i}: {top:?}");
            assert!(bottom[2] > 200 && bottom[0] < 50, "file {i}: {bottom:?}");
        }
    }
}
