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

//! `rlx-bart` command line.

use crate::{
    BartClassifier, BartConfig, BartModel, BartTokenizer, DEFAULT_TEMPLATE, EarlyStopping,
    GenerateConfig, Task, TokenBatch,
};
use anyhow::{Context, Result, bail, ensure};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

const HELP: &str = "\
rlx-bart --model-dir DIR --text TEXT [options]

  --model-dir DIR           config.json, weights and tokenizer
  --text TEXT               input; repeat for a batch
  --file PATH               input from a text file
  --device NAME             cpu (default), metal, mlx, cuda, rocm, gpu, vulkan
  --verbose                 token ids, timing and unread tensors on stderr

Generation checkpoints print one output per input. The checkpoint's own
generation settings apply unless overridden:
  --task NAME               settings of one of the config's task_specific_params
  --max-new-tokens N
  --beams N                 beam search; 1 is greedy
  --length-penalty X
  --no-repeat-ngram N
  --min-length N            decoder tokens, the start token included
  --early-stopping true|false|never
  --src-lang CODE           mBART source language, e.g. en_XX (default)
  --tgt-lang CODE           mBART target language, e.g. ro_RO

Classification checkpoints (MNLI) print scores:
  --labels A,B,C            zero-shot: how well each label fits each input
  --template T              hypothesis for a label, default \"This example is {}.\"
  --multi-label             judge every label on its own
  --hypothesis TEXT         class probabilities of (input, TEXT) instead";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

#[derive(Default)]
struct Args {
    dir: PathBuf,
    texts: Vec<String>,
    device: Option<String>,
    verbose: bool,
    /// Flags that only make sense for one kind of checkpoint.
    generation: Vec<(String, String)>,
    classification: Vec<(String, String)>,
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut a = Args::default();
    let mut dir = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--verbose" => {
                a.verbose = true;
                continue;
            }
            "--multi-label" => {
                a.classification.push((flag.clone(), String::new()));
                continue;
            }
            _ => {}
        }
        let value = || args.clone().next().cloned();
        let v = value().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model-dir" => dir = Some(PathBuf::from(v?)),
            "--text" => a.texts.push(v?),
            "--file" => {
                let path = v?;
                let text = std::fs::read_to_string(&path).with_context(|| path)?;
                a.texts.push(text.trim_end().to_string());
            }
            "--device" => a.device = Some(v?),
            "--task" | "--max-new-tokens" | "--beams" | "--length-penalty"
            | "--no-repeat-ngram" | "--min-length" | "--early-stopping" | "--src-lang"
            | "--tgt-lang" => a.generation.push((flag.clone(), v?)),
            "--labels" | "--template" | "--hypothesis" => {
                a.classification.push((flag.clone(), v?));
            }
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
        args.next();
    }
    a.dir = dir.context("--model-dir is required")?;
    ensure!(!a.texts.is_empty(), "--text or --file is required");
    let cfg = BartConfig::from_file(&a.dir)?;
    let (kind, foreign) = match cfg.task {
        Task::Generation => ("generation", &a.classification),
        Task::Classification => ("classification", &a.generation),
    };
    if let Some((flag, _)) = foreign.first() {
        bail!("{flag} does not apply to a {kind} checkpoint");
    }
    match cfg.task {
        Task::Generation => generate(&a, &cfg),
        Task::Classification => classify(&a, &cfg),
    }
}

fn report_unused(a: &Args, unused: &[(String, &'static str)]) {
    if a.verbose {
        for (name, why) in unused {
            eprintln!("not read: {name} ({why})");
        }
    }
}

fn generate(a: &Args, cfg: &BartConfig) -> Result<()> {
    let device = rlx_cli::parse_standard_device("bart", a.device.as_deref().unwrap_or("cpu"))?;
    let mut tk = BartTokenizer::load(&a.dir, cfg)?;
    let mut opts = GenerateConfig::from_dir(&a.dir)?;
    let mut prefix = String::new();
    // The task first, whatever the order: single settings override it.
    if let Some((_, task)) = a.generation.iter().find(|(f, _)| f == "--task") {
        prefix = opts.apply_task(cfg, task)?;
    }
    for (flag, v) in &a.generation {
        match flag.as_str() {
            "--task" => {}
            "--max-new-tokens" => opts.max_new_tokens = parse(flag, v)?,
            "--beams" => opts.num_beams = parse(flag, v)?,
            "--length-penalty" => opts.length_penalty = parse(flag, v)?,
            "--no-repeat-ngram" => opts.no_repeat_ngram_size = parse(flag, v)?,
            "--min-length" => opts.min_length = parse(flag, v)?,
            "--src-lang" => tk.set_source_language(v)?,
            "--tgt-lang" => {
                let id = Some(tk.lang_id(v)?);
                if tk.target_is_forced_bos() {
                    opts.forced_bos_token_id = id;
                } else {
                    opts.decoder_start_token_id = id;
                }
            }
            _ => {
                opts.early_stopping = match v.as_str() {
                    "true" => EarlyStopping::Full,
                    "false" => EarlyStopping::Heuristic,
                    "never" => EarlyStopping::Never,
                    _ => bail!("{flag} {v}"),
                }
            }
        }
    }
    let max_len = cfg.max_position_embeddings;
    let mut rows = Vec::new();
    for (i, t) in a.texts.iter().enumerate() {
        let text = format!("{prefix}{t}");
        let all = tk.encode(&text)?;
        if all.len() > max_len {
            eprintln!(
                "input {}: {} tokens, cut to the {max_len} the model can read",
                i + 1,
                all.len()
            );
            rows.push(tk.encode_truncated(&text, max_len)?);
        } else {
            rows.push(all);
        }
    }
    if a.verbose {
        eprintln!("{opts:?}\nsource ids: {rows:?}");
    }
    let mut model = BartModel::load(&a.dir, device)?;
    report_unused(a, model.unused_tensors());
    let t = Instant::now();
    let out = model.generate(&TokenBatch::pad(&rows, cfg.pad_token_id)?, &opts)?;
    if a.verbose {
        let n: usize = out.iter().map(|s| s.len() - 1).sum();
        eprintln!("output ids: {out:?}");
        eprintln!("{n} tokens in {:.2?}, graph builds included", t.elapsed());
    }
    for seq in &out {
        println!("{}", tk.decode(seq)?);
    }
    Ok(())
}

fn classify(a: &Args, cfg: &BartConfig) -> Result<()> {
    let device = rlx_cli::parse_standard_device("bart", a.device.as_deref().unwrap_or("cpu"))?;
    let get = |flag: &str| {
        let found = a.classification.iter().rev().find(|(f, _)| f == flag);
        found.map(|(_, v)| v.as_str())
    };
    let tk = BartTokenizer::load(&a.dir, cfg)?;
    let labels: Vec<String> = get("--labels")
        .unwrap_or_default()
        .split(',')
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let hypothesis = get("--hypothesis");
    ensure!(
        labels.is_empty() == hypothesis.is_some(),
        "a classification checkpoint needs either --labels or --hypothesis"
    );
    let mut model = BartClassifier::load(&a.dir, device)?;
    report_unused(a, model.unused_tensors());
    let t = Instant::now();
    for text in &a.texts {
        if a.texts.len() > 1 {
            println!("{text}");
        }
        if let Some(h) = hypothesis {
            let ids = tk.encode_pair(text, h, cfg.max_position_embeddings.min(tk.max_len()))?;
            let logits = model.logits(&TokenBatch::pad(&[ids], cfg.pad_token_id)?)?;
            for (name, p) in cfg.labels.iter().zip(crate::classify::softmax(&logits)) {
                println!("{p:.4}  {name}");
            }
        } else {
            let template = get("--template").unwrap_or(DEFAULT_TEMPLATE);
            let multi = get("--multi-label").is_some();
            for (name, p) in model.zero_shot(&tk, text, &labels, template, multi)? {
                println!("{p:.4}  {name}");
            }
        }
    }
    if a.verbose {
        eprintln!("{:.2?}, graph builds included", t.elapsed());
    }
    Ok(())
}
