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

//! `rlx-sdxl` command line.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;
use rlx_runtime::Device;
use rlx_z_image::Picture;

use crate::model::Files;
use crate::pipeline::{Request, Sdxl};
use crate::scheduler::{Prediction, Solver, Spacing};
use crate::vae::SCALE;
use crate::weights::Hold;

const HELP: &str = "\
rlx-sdxl --model DIR --prompt TEXT --output OUT.png
rlx-sdxl --model FILE.safetensors --tokenizer DIR --prompt TEXT --output OUT.png

Model
  --model PATH           repository in the diffusers layout, or a single file
  --unet PATH            directory or .safetensors; replaces the part of --model
  --vae PATH             the same for the autoencoder
  --text-encoder PATH    the same for CLIP ViT-L
  --text-encoder-2 PATH  the same for OpenCLIP bigG
  --tokenizer DIR        directory with CLIP's vocab.json and merges.txt; for single files
  --config DIR           take settings and tokenizers from here (diffusers layout), for single
                         files that are not as published
  --lora FILE[=SCALE]    merge a LoRA, repeat for several (default scale 1)
  --refiner PATH         the refiner, as --model; only its UNet is read
  --refiner-start X      where on the way it takes over, 0 to 1 (default 0.8)
  --f16                  hold weights stored in f32 in f16
  --f32                  hold weights stored in f16 in f32 (default on devices other than cpu)
  --device NAME          cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Picture
  --prompt TEXT          repeat for several
  --prompt-2 TEXT        another prompt for the second text encoder
  --negative-prompt TEXT, --negative-prompt-2 TEXT
  --output FILE          .png; with several pictures -1, -2, ... is added to the name
  --width N --height N   multiples of 8 (default 1024, or the size of --image)
  --steps N              default 50
  --guidance X           guidance scale, default 5; 1 and below is off
  --guidance-rescale X   take back contrast that guidance adds, 0 to 1 (default 0)
  --seed N               default 0; as a CPU generator of torch
  --count N              pictures per prompt, with seeds N, N+1, ... (default 1)
  --image FILE           start from this .png or .jpg
  --strength X           how much of --image to redraw, 0 to 1 (default 0.3)
  --clip-skip N          leave out N more layers of the text encoders (default 0)
  --original-size WxH, --crop LEFTxTOP, --target-size WxH
                         what the model is told about the picture (default: --width x --height)

Scheduler
  --scheduler-config F   scheduler_config.json; default: that of --model, or as published
  --scheduler NAME       euler, euler-a, dpm++2m, lcm
  --spacing NAME         leading, trailing, linspace
  --prediction NAME      epsilon, v, sample
  --karras               Karras' noise levels, for euler and dpm++2m
  --zero-snr             start from pure noise

  --verbose              timing of each step and unused tensors on stderr

Few-step models: SDXL-Lightning: --scheduler euler --spacing trailing --guidance 1 --steps 4
LCM-LoRA: --scheduler lcm --guidance 1 --steps 4
SDXL-Turbo: --scheduler euler-a --spacing trailing --guidance 1 --steps 1 --width 512 --height 512";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// One of some names.
fn choose<T: Copy>(flag: &str, v: &str, names: &[(&str, T)]) -> Result<T> {
    let found = names.iter().find(|(n, _)| *n == v);
    let all: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
    Ok(found
        .with_context(|| format!("{flag} {v}: expected one of {}", all.join(", ")))?
        .1)
}

/// Two numbers with an x between them.
fn pair(flag: &str, v: &str) -> Result<(usize, usize)> {
    let (a, b) = v
        .split_once('x')
        .with_context(|| format!("{flag} {v}: expected two numbers as in 1024x768"))?;
    let (a, b) = (parse(flag, a)?, parse(flag, b)?);
    ensure!(a <= 1 << 16 && b <= 1 << 16, "{flag} {v} is too large");
    Ok((a, b))
}

/// `FILE` or `FILE=SCALE`.
fn lora(v: &str) -> Result<(PathBuf, f32)> {
    match v.rsplit_once('=') {
        Some((file, scale)) if !Path::new(v).is_file() => {
            Ok((file.into(), parse("--lora", scale)?))
        }
        _ => Ok((v.into(), 1.0)),
    }
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut files = Files::default();
    let mut refiner = None;
    let mut r = Request::default();
    let (mut width, mut height) = (None, None);
    let (mut seed, mut count) = (0u64, 1u64);
    let (mut image, mut strength) = (None, None);
    let mut output = None;
    let mut device = "cpu".to_string();
    let (mut hold, mut verbose) = (None, false);
    let (mut solver, mut spacing, mut prediction) = (None, None, None);
    let (mut karras, mut zero_snr, mut late) = (false, false, None);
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
            "--f16" | "--f32" => {
                ensure!(hold.is_none(), "--f16 and --f32 exclude each other");
                hold = Some(if a == "--f16" { Hold::F16 } else { Hold::F32 });
                continue;
            }
            "--karras" => {
                karras = true;
                continue;
            }
            "--zero-snr" => {
                zero_snr = true;
                continue;
            }
            _ => {}
        }
        let v = args.next().with_context(|| format!("{a} needs a value"));
        match a {
            "--model" => files.model = Some(v?.into()),
            "--unet" => files.unet = Some(v?.into()),
            "--vae" => files.vae = Some(v?.into()),
            "--text-encoder" => files.text_encoder = Some(v?.into()),
            "--text-encoder-2" => files.text_encoder_2 = Some(v?.into()),
            "--tokenizer" => files.tokenizer = Some(v?.into()),
            "--config" => files.config = Some(v?.into()),
            "--lora" => files.loras.push(lora(v?)?),
            "--scheduler-config" => files.scheduler = Some(v?.into()),
            "--refiner" => refiner = Some(PathBuf::from(v?)),
            "--refiner-start" => late = Some(parse(a, v?)?),
            "--prompt" => r.prompts.push(v?.clone()),
            "--prompt-2" => r.prompt_2 = Some(v?.clone()),
            "--negative-prompt" => r.negative_prompt = Some(v?.clone()),
            "--negative-prompt-2" => r.negative_prompt_2 = Some(v?.clone()),
            "--output" => output = Some(PathBuf::from(v?)),
            "--width" => width = Some(parse(a, v?)?),
            "--height" => height = Some(parse(a, v?)?),
            "--steps" => r.steps = parse(a, v?)?,
            "--guidance" => r.guidance.scale = parse(a, v?)?,
            "--guidance-rescale" => r.guidance.rescale = parse(a, v?)?,
            "--seed" => seed = parse(a, v?)?,
            "--count" => count = parse(a, v?)?,
            "--image" => image = Some(PathBuf::from(v?)),
            "--strength" => strength = Some(parse(a, v?)?),
            "--clip-skip" => r.clip_skip = parse(a, v?)?,
            "--original-size" => r.sizes.original = Some(pair(a, v?)?),
            "--crop" => r.sizes.crop = pair(a, v?)?,
            "--target-size" => r.sizes.target = Some(pair(a, v?)?),
            "--scheduler" => {
                let names = [
                    ("euler", Solver::Euler),
                    ("euler-a", Solver::EulerAncestral),
                    ("dpm++2m", Solver::DpmPlusPlus),
                    ("lcm", Solver::Lcm),
                ];
                solver = Some(choose(a, v?, &names)?);
            }
            "--spacing" => {
                let names = [
                    ("leading", Spacing::Leading),
                    ("trailing", Spacing::Trailing),
                    ("linspace", Spacing::Linspace),
                ];
                spacing = Some(choose(a, v?, &names)?);
            }
            "--prediction" => {
                let names = [
                    ("epsilon", Prediction::Noise),
                    ("v", Prediction::Velocity),
                    ("sample", Prediction::Image),
                ];
                prediction = Some(choose(a, v?, &names)?);
            }
            "--device" => device = v?.clone(),
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let output = output.context("--output is required")?;
    let png = output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    ensure!(png, "--output {}: expected a .png", output.display());
    ensure!(!r.prompts.is_empty(), "--prompt is required");
    ensure!(
        (1..=1000).contains(&count),
        "--count {count}, expected 1 to 1000"
    );
    ensure!(
        strength.is_none() || image.is_some(),
        "--strength needs --image"
    );
    ensure!(
        late.is_none() || refiner.is_some(),
        "--refiner-start needs --refiner"
    );
    r.refiner_start = late.unwrap_or(r.refiner_start);
    r.seeds = (0..count).map(|i| seed.wrapping_add(i)).collect();
    if let Some(path) = image {
        let picture = read_picture(&path)?;
        width = width.or(Some(picture.width / SCALE * SCALE));
        height = height.or(Some(picture.height / SCALE * SCALE));
        r.image = Some((picture, strength.unwrap_or(0.3)));
    }
    r.width = width.unwrap_or(r.width);
    r.height = height.unwrap_or(r.height);

    check_writable(&output)?;
    let device = rlx_cli::parse_standard_device("sdxl", &device)?;
    let hold = hold.unwrap_or(match device {
        Device::Cpu => Hold::Stored,
        _ => Hold::F32,
    });
    let refiner = refiner.map(|path| Files {
        model: Some(path),
        ..Files::default()
    });
    let mut log = |line: &str| {
        if verbose || !(line.starts_with("not used") || line.starts_with("step")) {
            eprintln!("{line}");
        }
    };
    let mut model = Sdxl::open(&files, refiner.as_ref(), hold, device, &mut log)?;
    let s = model.scheduler();
    s.solver = solver.unwrap_or(s.solver);
    s.spacing = spacing.unwrap_or(s.spacing);
    s.prediction = prediction.unwrap_or(s.prediction);
    s.karras |= karras;
    s.zero_snr |= zero_snr;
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
    let probe = dir.join(format!(".rlx-sdxl-{}", std::process::id()));
    File::create(&probe)
        .and_then(|_| std::fs::remove_file(&probe))
        .with_context(|| format!("writing to {}", dir.display()))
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
            let name = format!("rlx-sdxl-exif-{}-{i}", std::process::id());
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
