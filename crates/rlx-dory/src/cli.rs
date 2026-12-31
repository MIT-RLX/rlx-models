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

//! Command line.

use std::io::Write;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use crate::generate::Request;
use crate::model::Dory;
use crate::text::Text;

const HELP: &str = "\
rlx-dory --model PATH --prompt TEXT

  --model PATH          directory with config.json, safetensors files and tokenizer.json, or a
                        .gguf file (Dory 2.0 or Dory 1.0)
  --device NAME         cpu (default), metal, mlx, cuda, rocm, gpu, vulkan

Prompt
  --prompt TEXT         the user's message
  --system TEXT         system message
  --messages FILE       the whole conversation instead: a JSON list of messages
  --tools FILE          JSON list of tools the model may call
  --no-think            ask for an answer without reasoning before it
  --raw                 use --prompt as it is, without the chat template

Generation
  --max-tokens N        default 512
  --loops N             passes through the recurrent block, 1 to 4; default: the checkpoint's
  --kv-cache MODE       per_loop (default) or last_loop, which needs less memory; its result
                        depends on --chunk
  --chunk N             prompt tokens that run at once (default 256)
  --draft N             draft N tokens with one loop, verify them with all: the text of greedy
                        decoding, up to 7
  --temperature X       default 0: always the most likely token
  --top-p X             default 1
  --seed N              default 0

  --verbose             time, memory and unused tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: Into<anyhow::Error>,
{
    v.parse()
        .map_err(Into::into)
        .with_context(|| format!("{flag} {v}"))
}

fn list(flag: &str, file: &str) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(file).with_context(|| format!("{flag} {file}"))?;
    serde_json::from_str(&text).with_context(|| format!("{flag} {file}: expected a JSON list"))
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut model: Option<PathBuf> = None;
    let mut device = "cpu".to_string();
    let (mut prompt, mut system) = (None, None);
    let (mut messages, mut tools) = (None, Vec::new());
    let (mut think, mut raw, mut verbose) = (true, false, false);
    let mut r = Request {
        max_tokens: 512,
        ..Request::default()
    };
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let a = a.as_str();
        match a {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--no-think" => {
                think = false;
                continue;
            }
            "--raw" => {
                raw = true;
                continue;
            }
            "--verbose" => {
                verbose = true;
                continue;
            }
            _ => {}
        }
        let v = args.next().with_context(|| format!("{a} needs a value"));
        match a {
            "--model" => model = Some(v?.into()),
            "--device" => device = v?.clone(),
            "--prompt" => prompt = Some(v?.clone()),
            "--system" => system = Some(v?.clone()),
            "--messages" => messages = Some(list(a, v?)?),
            "--tools" => tools = list(a, v?)?,
            "--max-tokens" => r.max_tokens = parse(a, v?)?,
            "--loops" => r.loops = Some(parse(a, v?)?),
            "--kv-cache" => r.kv_cache = Some(parse(a, v?)?),
            "--chunk" => r.chunk = parse(a, v?)?,
            "--draft" => r.draft = parse(a, v?)?,
            "--temperature" => r.temperature = parse(a, v?)?,
            "--top-p" => r.top_p = parse(a, v?)?,
            "--seed" => r.seed = parse(a, v?)?,
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let path = model.context("--model is required")?;
    ensure!(
        prompt.is_some() != messages.is_some(),
        "give either --prompt or --messages"
    );
    ensure!(
        !raw || (messages.is_none() && system.is_none() && tools.is_empty()),
        "--raw takes only --prompt"
    );
    ensure!(
        messages.is_none() || system.is_none(),
        "with --messages, the system message goes into the file"
    );
    let device = rlx_cli::parse_standard_device("dory", &device)?;

    let text = Text::open(&path)?;
    let prompt = match (prompt, messages) {
        (Some(p), _) if raw => p,
        (Some(p), _) => {
            let mut m = Vec::new();
            m.extend(system.map(|s| json!({"role": "system", "content": s})));
            m.push(json!({"role": "user", "content": p}));
            text.chat(&m, think, &tools)?
        }
        (None, m) => text.chat(&m.unwrap_or_default(), think, &tools)?,
    };
    r.prompt = text.encode(&prompt)?;

    let start = Instant::now();
    let model = Dory::open(&path, device)?;
    if verbose {
        for line in model.unused()? {
            eprintln!("not used: {line}");
        }
        eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f64());
    }
    let mut stream = text.stream();
    let mut out = std::io::stdout().lock();
    let g = model.generate(&r, &mut |token| {
        write!(out, "{}", stream.push(token)?)?;
        out.flush()?;
        Ok(true)
    })?;
    writeln!(out, "{}", stream.finish()?)?;
    if verbose {
        let (n, k) = (r.prompt.len(), g.tokens.len());
        eprintln!("prompt: {n} tokens in {:.2} s", g.prompt_seconds);
        eprintln!(
            "text: {k} tokens in {:.2} s, {:.2} per second",
            g.decode_seconds,
            k as f64 / g.decode_seconds.max(1e-9)
        );
        if g.drafted > 0 {
            eprintln!("drafts: {} of {} accepted", g.accepted, g.drafted);
        }
        eprintln!("caches: {:.1} MB", g.cache_bytes as f64 / 1e6);
    }
    Ok(())
}
