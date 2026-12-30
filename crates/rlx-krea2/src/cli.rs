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

//! The `rlx-krea2` command line.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};

use crate::config::{Schedule, TAPS};
use crate::picture::Picture;
use crate::pipeline::{Files, Krea2, LoraFile, Request};

const HELP: &str = "\
rlx-krea2 --model-dir DIR --prompt TEXT --output OUT.png
rlx-krea2 --transformer FILE --text-encoder FILE --vae FILE --prompt TEXT --output OUT.png

Model (Krea 2 Turbo or Raw)
  --model-dir DIR        repository in the diffusers layout
  --transformer PATH     directory, .safetensors or .gguf; also replaces the part of --model-dir
  --text-encoder PATH    the same for Qwen3-VL-4B
  --vision PATH          its vision tower, for --reference: default the text encoder; for a
                         .gguf one, the mmproj .gguf
  --vae PATH             directory or .safetensors
  --tokenizer PATH       tokenizer.json or its directory; default: the vocabulary of a .gguf
                         text encoder
  --lora FILE            .safetensors; repeat for several
  --lora-strength X      of the --lora before it (default 1)
  --schedule NAME        raw or turbo; default: that of --model-dir, or turbo if the name of
                         --transformer has it, else raw
  --bf16                 hold f32 and f16 weights in bf16
  --device NAME          cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Picture
  --prompt TEXT          repeat for several
  --output FILE          .png; with several pictures -1, -2, ... is added to the name
  --width N --height N   multiples of 16 (default 1024)
  --steps N              default 8 for Turbo, 28 for Raw
  --seed N               default 0; as a CPU generator of torch
  --count N              pictures per prompt, with seeds N, N+1, ... (default 1)
  --guidance X           Krea's scale, 0 is off (default 0 for Turbo, 4.5 for Raw); a step with
                         guidance takes twice as long
  --negative-prompt TEXT needs guidance
  --reference FILE       a .png or .jpg to refer to, with a --lora made for that; repeat for
                         several

  --verbose              unused tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// The paths of the parts.
#[derive(Default)]
struct Paths {
    dir: Option<PathBuf>,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    vision: Option<PathBuf>,
    vae: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    loras: Vec<LoraFile>,
    schedule: Option<Schedule>,
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut paths = Paths::default();
    let mut r = Request::default();
    let (mut width, mut height) = (1024, 1024);
    let (mut seed, mut count) = (0u64, 1u64);
    let mut references: Vec<PathBuf> = Vec::new();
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
        let v = args.next().with_context(|| format!("{a} needs a value"));
        match a {
            "--model-dir" => paths.dir = Some(v?.into()),
            "--transformer" => paths.transformer = Some(v?.into()),
            "--text-encoder" => paths.text_encoder = Some(v?.into()),
            "--vision" => paths.vision = Some(v?.into()),
            "--vae" => paths.vae = Some(v?.into()),
            "--tokenizer" => paths.tokenizer = Some(v?.into()),
            "--lora" => paths.loras.push(LoraFile {
                path: v?.into(),
                strength: 1.0,
            }),
            "--lora-strength" => {
                let last = paths.loras.last_mut();
                last.context("--lora-strength needs a --lora before it")?
                    .strength = parse(a, v?)?;
            }
            "--schedule" => {
                paths.schedule = Some(match v?.as_str() {
                    "raw" => Schedule::raw(),
                    "turbo" => Schedule::turbo(),
                    other => bail!("--schedule {other}, expected raw or turbo"),
                })
            }
            "--prompt" => r.prompts.push(v?.clone()),
            "--negative-prompt" => r.negative_prompt = Some(v?.clone()),
            "--output" => output = Some(PathBuf::from(v?)),
            "--width" => width = parse(a, v?)?,
            "--height" => height = parse(a, v?)?,
            "--steps" => r.steps = Some(parse(a, v?)?),
            "--seed" => seed = parse(a, v?)?,
            "--count" => count = parse(a, v?)?,
            "--guidance" => r.guidance = Some(parse(a, v?)?),
            "--reference" => references.push(v?.into()),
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
    r.size = Some([height, width]);
    for path in &references {
        r.references.push(Picture::open(path)?);
    }

    check_writable(&output)?;
    let device = rlx_cli::parse_standard_device("krea2", &device)?;
    let model = Krea2::open(files(paths)?, device)?;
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
    let probe = dir.join(format!(".rlx-krea2-{}", std::process::id()));
    File::create(&probe)
        .and_then(|_| std::fs::remove_file(&probe))
        .with_context(|| format!("writing to {}", dir.display()))
}

fn files(paths: Paths) -> Result<Files> {
    let base = paths.dir.as_deref().map(Files::in_dir).transpose()?;
    let schedule = match (paths.schedule, &paths.transformer, &base) {
        (Some(s), ..) => s,
        // Another transformer than the repository's may be of the other kind.
        (_, Some(t), _) => Files::schedule_for(t),
        (_, None, Some(b)) => b.schedule.clone(),
        _ => Schedule::raw(),
    };
    let part = |given: Option<PathBuf>, of: fn(&Files) -> &PathBuf, flag: &str| {
        given
            .or_else(|| base.as_ref().map(|b| of(b).clone()))
            .with_context(|| format!("{flag} or --model-dir is required"))
    };
    let gguf = |p: &PathBuf| {
        p.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    };
    let of_dir = |f: fn(&Files) -> &Option<PathBuf>| base.as_ref().and_then(|b| f(b).clone());
    // A text encoder given alone brings its own vision tower, and as a GGUF its own vocabulary.
    let vision = paths.vision.or_else(|| match &paths.text_encoder {
        Some(t) if !gguf(t) => Some(t.clone()),
        _ => of_dir(|b| &b.vision),
    });
    let own_words = paths.text_encoder.as_ref().is_some_and(gguf);
    let tokenizer = paths.tokenizer.or_else(|| match own_words {
        true => None,
        false => of_dir(|b| &b.tokenizer),
    });
    ensure!(
        own_words || tokenizer.is_some(),
        "--tokenizer is required: only a .gguf text encoder holds its vocabulary"
    );
    Ok(Files {
        transformer: part(paths.transformer, |b| &b.transformer, "--transformer")?,
        text_encoder: part(paths.text_encoder, |b| &b.text_encoder, "--text-encoder")?,
        vision,
        vae: part(paths.vae, |b| &b.vae, "--vae")?,
        tokenizer,
        loras: paths.loras,
        schedule,
        taps: base.as_ref().map_or(TAPS.to_vec(), |b| b.taps.clone()),
    })
}
