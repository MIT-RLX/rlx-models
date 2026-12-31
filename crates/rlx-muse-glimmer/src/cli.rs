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

//! The `rlx-muse-glimmer` command line.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};

use crate::{Chat, Files, Json, Message, Options, Part, Picture};

const HELP: &str = "\
rlx-muse-glimmer --model FILE.gguf [--mmproj FILE.gguf] --prompt TEXT [--image FILE]...
rlx-muse-glimmer --model DIR --chat

Model (Muse Glimmer 1.0 or 1.5)
  --model PATH           a repository in the published layout, or the language model's .gguf
  --mmproj PATH          the encoder, for --image and --video: an mmproj .gguf or a repository;
                         default: that of --model if it is a repository
  --tokenizer PATH       tokenizer.json or its directory; default: that of --model
  --chat-template PATH   a .jinja file; default: that of --model
  --device NAME          cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Question
  --prompt TEXT          the question
  --chat                 read questions from standard input, one a line, until it ends; with
                         --prompt that is the first one
  --system TEXT          instructions
  --image FILE           a .png or .jpg the first question is about; repeat for several
  --video DIR            a directory of .png or .jpg frames in the order of their names
  --video-fps X          frames per second of --video (default 24)
  --max-image-tokens N   most tokens for a picture (default 4096); fewer are faster
  --max-frame-tokens N   most tokens for a pair of frames (default 256, for 1.0 144)
  --tools FILE           JSON list of functions the model may call

Answer
  --effort NAME          low, medium, high or xhigh: how long the model reasons
                         (default xhigh, for 1.0 high)
  --max-new-tokens N     default 2048
  --temperature X        default 1; 0 always takes the most likely token
  --top-k N              default 64; 0 for no limit
  --top-p X              default 0.95
  --seed N               default 0
  --hide-reasoning       print only the answer
  --verbose              counts, times and unused tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut files = Files::default();
    let mut options = Options::default();
    let mut device = "cpu".to_string();
    let (mut prompt, mut system) = (None, None);
    let mut images: Vec<PathBuf> = Vec::new();
    let mut videos: Vec<PathBuf> = Vec::new();
    let (mut fps, mut image_tokens, mut frame_tokens) = (None, None, None);
    let (mut many, mut hide, mut verbose) = (false, false, false);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let a = a.as_str();
        match a {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--chat" => many = true,
            "--hide-reasoning" => hide = true,
            "--verbose" => verbose = true,
            _ => {
                ensure!(
                    HELP.contains(&format!("\n  {a} ")),
                    "unknown argument {a}\n\n{HELP}"
                );
                let v = args.next().with_context(|| format!("{a} needs a value"))?;
                match a {
                    "--model" => files.model = v.into(),
                    "--mmproj" => files.vision = Some(v.into()),
                    "--tokenizer" => files.tokenizer = Some(v.into()),
                    "--chat-template" => files.template = Some(v.into()),
                    "--device" => device = v.clone(),
                    "--prompt" => prompt = Some(v.clone()),
                    "--system" => system = Some(v.clone()),
                    "--image" => images.push(v.into()),
                    "--video" => videos.push(v.into()),
                    "--video-fps" => fps = Some(parse::<f64>(a, v)?),
                    "--max-image-tokens" => image_tokens = Some(parse::<usize>(a, v)?),
                    "--max-frame-tokens" => frame_tokens = Some(parse::<usize>(a, v)?),
                    "--tools" => options.setting.tools = read_tools(Path::new(v))?,
                    "--effort" => options.setting.effort = Some(v.clone()),
                    "--max-new-tokens" => options.max_new_tokens = parse(a, v)?,
                    "--temperature" => options.sampling.temperature = parse(a, v)?,
                    "--top-k" => options.sampling.top_k = parse(a, v)?,
                    "--top-p" => options.sampling.top_p = parse(a, v)?,
                    "--seed" => options.sampling.seed = parse(a, v)?,
                    _ => bail!("unknown argument {a}\n\n{HELP}"),
                }
            }
        }
    }
    ensure!(!files.model.as_os_str().is_empty(), "--model is required");
    ensure!(many || prompt.is_some(), "--prompt or --chat is required");
    ensure!(
        prompt
            .as_ref()
            .is_none_or(|p: &String| !p.trim().is_empty()),
        "--prompt is empty"
    );
    ensure!(
        fps.is_none() || !videos.is_empty(),
        "--video-fps needs --video"
    );
    let mut parts = Vec::new();
    for path in &images {
        parts.push(Part::Picture(Picture::open(path)?));
    }
    let videos = videos
        .iter()
        .map(|p| frames(p))
        .collect::<Result<Vec<_>>>()?;

    let device = rlx_cli::parse_standard_device("muse-glimmer", &device)?;
    let mut chat = Chat::open(&files, device)?;
    if let Some(limits) = chat.limits_mut() {
        limits.image_tokens = image_tokens.unwrap_or(limits.image_tokens);
        limits.frame_tokens = frame_tokens.unwrap_or(limits.frame_tokens);
    } else {
        ensure!(
            parts.is_empty()
                && videos.is_empty()
                && image_tokens.is_none()
                && frame_tokens.is_none(),
            "pictures and videos need --mmproj"
        );
    }
    for paths in &videos {
        parts.push(Part::Video(chat.read_video(paths, fps)?));
    }
    let mut messages: Vec<Message> = system
        .map(|s| Message::new("system", s))
        .into_iter()
        .collect();
    let mut lines = std::io::stdin().lock().lines();
    let mut next = prompt;
    loop {
        let text = match next.take() {
            Some(text) => text,
            None if many => match lines.next() {
                Some(line) => line.context("reading a question")?,
                None => break,
            },
            None => break,
        };
        if text.trim().is_empty() {
            continue;
        }
        parts.push(Part::Text(text));
        messages.push(Message::user(std::mem::take(&mut parts)));
        let mut last = String::new();
        let mut broken = None;
        let answer = chat.answer(&messages, &options, &mut |to, text| {
            if hide && to != "user" && to != "commentary" {
                return true;
            }
            let mut out = std::io::stdout().lock();
            let mut write = || -> std::io::Result<()> {
                if to != last {
                    let start = if last.is_empty() { "" } else { "\n\n" };
                    let title = match to {
                        "self" => "[reasoning]\n",
                        "user" if last.is_empty() => "",
                        "user" | "commentary" => "[answer]\n",
                        _ => "[call]\n",
                    };
                    write!(out, "{start}{title}")?;
                }
                write!(out, "{text}")?;
                out.flush()
            };
            broken = write().err();
            last = to.to_string();
            broken.is_none()
        })?;
        if let Some(e) = broken {
            // The reader of a pipe has gone.
            ensure!(e.kind() == std::io::ErrorKind::BrokenPipe, "writing: {e}");
            return Ok(());
        }
        println!();
        if !answer.finished {
            eprintln!("(cut after {} tokens)", answer.ids.len());
        }
        if verbose {
            let u = chat.usage();
            eprintln!(
                "encoder {:.1} s; prompt {} tokens, {} of them known, {:.1} s; answer {} tokens, \
                 {:.1} s",
                u.vision_seconds, u.prompt, u.known, u.prompt_seconds, u.answer, u.answer_seconds
            );
            for line in chat.unused()? {
                eprintln!("not used: {line}");
            }
        }
        messages.push(answer.message());
    }
    Ok(())
}

fn read_tools(path: &Path) -> Result<Vec<Json>> {
    let context = || format!("reading {}", path.display());
    let text = std::fs::read_to_string(path).with_context(context)?;
    match Json::parse(&text).with_context(context)? {
        Json::Array(tools) => Ok(tools),
        _ => bail!("{} is not a JSON list", path.display()),
    }
}

/// The pictures of a directory, in the order of their names.
fn frames(dir: &Path) -> Result<Vec<PathBuf>> {
    let context = || format!("reading {}", dir.display());
    let mut paths = Vec::new();
    for item in std::fs::read_dir(dir).with_context(context)? {
        let path = item.with_context(context)?.path();
        let kind = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ["png", "jpg", "jpeg"].contains(&kind.to_ascii_lowercase().as_str()) {
            paths.push(path);
        }
    }
    paths.sort();
    ensure!(!paths.is_empty(), "{} has no .png or .jpg", dir.display());
    Ok(paths)
}
