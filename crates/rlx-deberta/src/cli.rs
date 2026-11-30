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

//! `rlx-deberta` (and `rlx-run deberta`): features, classification, token
//! tags, replaced-token scores, and (feature `train`) fine-tuning.

use anyhow::{Result, anyhow, bail};
use rlx_cli::{parse_standard_device, req};

use crate::{Attention, Deberta, Encoded, Head, Skew, cosine};

const HELP: &str = "\
rlx-deberta — DeBERTa / DeBERTa-v2 / v3 encoders and their heads (EdgeCoder, NLI, NER,
SQuAD and multiple-choice fine-tunes, microsoft/deberta-base, …)

USAGE:
  rlx-deberta [embed]  --weights <DIR> --text \"…\" [--text \"…\" …] [--hidden]
  rlx-deberta classify --weights <DIR> --text \"…\" [--pair \"…\"] [--text … --pair …]
  rlx-deberta tag      --weights <DIR> --text \"…\" […]
  rlx-deberta qa       --weights <DIR> --text <QUESTION> --pair <CONTEXT> […]
  rlx-deberta choose   --weights <DIR> --text <PROMPT> --choice \"…\" --choice \"…\" […]
  rlx-deberta fill     --weights <DIR> --text \"… [MASK] …\" […]
  rlx-deberta rtd      --weights <DIR> --text \"…\" […]
  rlx-deberta finetune --weights <DIR> --task sequence|token|qa|choice|mlm
                       --data <FILE.jsonl> --out <DIR> [training options]
                       (built with the `train` feature)

embed     one mean-pooled, L2-normalized vector per text (JSON), cosine matrix on
          stderr; --hidden prints the last hidden state instead. Base checkpoints
          are pre-trained encoders, not trained embedders.
classify  a *ForSequenceClassification checkpoint: label and probabilities per text
          (or per text pair: give a --pair after its --text, e.g. premise and
          hypothesis for an NLI model).
tag       a *ForTokenClassification checkpoint: each token's label.
qa        a *ForQuestionAnswering checkpoint: the answer span in each context.
choose    a *ForMultipleChoice checkpoint: the likeliest --choice for the --text.
fill      a masked-LM head (*ForMaskedLM, or one a bare checkpoint ships, as
          microsoft/deberta-base does): the 5 likeliest tokens at each [MASK].
rtd       a checkpoint with a replaced-token-detection head (EdgeCoder-Multilingual):
          each token's probability of being a replacement.
finetune  train a head and write it in the Hugging Face layout. --data is JSON lines:
            sequence: {\"text\": \"…\", \"text_pair\": \"…\" (optional), \"label\": \"name\" | id}
            token:    {\"text\": \"…\", \"labels\": [one per token of the tokenizer's
                       output, special tokens included; null = no loss]}
            qa:       {\"question\": \"…\", \"context\": \"…\", \"answer_start\": <char>,
                       \"answer_text\": \"…\"} (SQuAD), or {\"ids\", \"start\", \"end\"} in tokens
            choice:   {\"prompt\": \"…\", \"choices\": [\"…\", …], \"label\": <index>}
            mlm:      {\"text\": \"…\"} (15 % of tokens masked BERT-style, seeded), or
                       {\"ids\": [masked ids], \"labels\": [original id or null]}
            any:      {\"ids\": [token ids], \"token_types\": […] (optional), …} in
                       place of text.

OPTIONS:
  --weights <DIR>     checkpoint directory (config.json, model.safetensors or
                      pytorch_model.bin, tokenizer.json)
  --device <NAME>     cpu | metal | mlx | cuda | rocm | gpu | vulkan (default cpu)
  --attention <KIND>  fused | explicit (default: explicit on metal from 1024 tokens,
                      fused elsewhere)
  --skew <KIND>       reshape | gather: how position scores are laid out per token
                      pair (default: gather on cuda, reshape elsewhere)
  -h, --help          show this help

TRAINING OPTIONS:
  --labels <A,B,…>    classifier label names (default: the checkpoint's head's, else
                      every label in --data, sorted)
  --steps <N>         optimizer steps (default 100)        --lr <F>  (default 5e-5)
  --batch <N>         examples per step (default 16)       --max-len <N> (default 128)
  --warmup <N|none>   linear warmup then linear decay (default 10); none = constant
  --weight-decay <F>  decoupled, as torch AdamW (default 0.01)
  --no-dropout        train without dropout (default: the config's rates)
  --freeze-tables     keep the token / position / type tables as they are
  --mlm-tokens <N>    masked-LM: at most N labelled tokens a step (default batch ×
                      max-len / 4)
  --seed <N>          a new head's initialization, dropout and masking (default 0)
  --save-init <DIR>   also write the checkpoint as it starts (the new head included)
";

/// Parsed common flags; `rest` keeps the subcommand's own.
struct Common {
    weights: String,
    device: rlx_runtime::Device,
    attention: Option<Attention>,
    skew: Option<Skew>,
    /// `(text, pair)` in order.
    texts: Vec<(String, Option<String>)>,
    /// Each `--text`'s `--choice`s.
    choices: Vec<Vec<String>>,
    hidden: bool,
    rest: Vec<(String, String)>,
    flags: Vec<String>,
}

fn parse(args: &[String]) -> Result<Common> {
    let mut weights = None;
    let mut device = "cpu".to_string();
    let (mut attention, mut skew, mut hidden) = (None, None, false);
    let mut texts: Vec<(String, Option<String>)> = Vec::new();
    let mut choices: Vec<Vec<String>> = Vec::new();
    let (mut rest, mut flags) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--weights" => weights = Some(req(args, &mut i)?),
            "--device" => device = req(args, &mut i)?,
            "--text" => {
                texts.push((req(args, &mut i)?, None));
                choices.push(Vec::new());
            }
            "--choice" => {
                let v = req(args, &mut i)?;
                choices
                    .last_mut()
                    .ok_or_else(|| anyhow!("--choice must follow its --text"))?
                    .push(v);
                continue;
            }
            "--pair" => {
                let p = req(args, &mut i)?;
                match texts.last_mut() {
                    Some((_, slot @ None)) => *slot = Some(p),
                    _ => bail!("--pair must follow its --text"),
                }
            }
            "--hidden" => {
                hidden = true;
                i += 1;
            }
            "--attention" => {
                let a = req(args, &mut i)?;
                attention =
                    Some(Attention::parse(&a).ok_or_else(|| {
                        anyhow!("--attention takes fused or explicit, not {a:?}")
                    })?);
            }
            "--skew" => {
                let a = req(args, &mut i)?;
                skew = Some(
                    Skew::parse(&a)
                        .ok_or_else(|| anyhow!("--skew takes reshape or gather, not {a:?}"))?,
                );
            }
            "--freeze-tables" | "--no-dropout" => {
                flags.push(a.to_string());
                i += 1;
            }
            _ if a.starts_with("--") => {
                let v = req(args, &mut i)?;
                rest.push((a.to_string(), v));
            }
            other => bail!("unexpected argument {other:?} (try --help)"),
        }
    }
    Ok(Common {
        weights: weights.ok_or_else(|| anyhow!("--weights is required"))?,
        device: parse_standard_device("deberta", &device)?,
        attention,
        skew,
        texts,
        choices,
        hidden,
        rest,
        flags,
    })
}

impl Common {
    fn open(&self) -> Result<Deberta> {
        let mut m = Deberta::open(&self.weights, self.device)?;
        if let Some(a) = self.attention {
            m = m.with_attention(a);
        }
        if let Some(k) = self.skew {
            m = m.with_skew(k);
        }
        Ok(m)
    }

    fn need_texts(&self) -> Result<()> {
        if self.texts.is_empty() {
            bail!("give at least one --text");
        }
        Ok(())
    }

    fn encoded(&self, m: &Deberta) -> Result<Vec<Encoded>> {
        self.texts
            .iter()
            .map(|(t, p)| match p {
                Some(p) => m.tokenize_pair(t, p),
                None => Ok(m.tokenize(t)?.into()),
            })
            .collect()
    }

    fn unknown(&self) -> Result<()> {
        if let Some((k, _)) = self.rest.first() {
            bail!("unknown flag {k} (try --help)");
        }
        if let Some(k) = self.flags.first() {
            bail!("{k} is a finetune option");
        }
        Ok(())
    }
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let m = v.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
    let z: f32 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

/// Entry for `rlx-deberta` and `rlx-run deberta`.
pub fn run(args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    // The subcommand may follow flags (`rlx-run auto` puts `--weights PATH`
    // first): the first bare word that is not a flag's value.
    const COMMANDS: [&str; 8] = [
        "embed", "classify", "tag", "qa", "choose", "fill", "rtd", "finetune",
    ];
    let bare = |k: usize| {
        k == 0
            || matches!(args[k - 1].as_str(), "--hidden" | "--freeze-tables")
            || !args[k - 1].starts_with("--")
    };
    let at = (0..args.len()).find(|&k| COMMANDS.contains(&args[k].as_str()) && bare(k));
    let (cmd, args): (&str, Vec<String>) = match at {
        Some(k) => {
            let mut rest = args.to_vec();
            let cmd = rest.remove(k);
            (
                COMMANDS
                    .iter()
                    .find(|c| **c == cmd)
                    .copied()
                    .unwrap_or("embed"),
                rest,
            )
        }
        None => ("embed", args.to_vec()),
    };
    let c = parse(&args)?;
    match cmd {
        "embed" => embed(&c),
        "classify" => classify(&c),
        "tag" => tag(&c),
        "rtd" => rtd(&c),
        "qa" => qa(&c),
        "choose" => choose(&c),
        "fill" => fill(&c),
        "finetune" => finetune(&c),
        _ => unreachable!("matched above"),
    }
}

fn embed(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut model = c.open()?;
    let t0 = std::time::Instant::now();
    let ids: Vec<Vec<u32>> = c.encoded(&model)?.into_iter().map(|e| e.ids).collect();
    let tokens: usize = ids.iter().map(Vec::len).sum();
    let mut out = Vec::new();
    if c.hidden {
        for h in model.hidden_states_batch(&ids)? {
            let rows: Vec<&[f32]> = h.chunks(model.dim()).collect();
            println!("{}", serde_json::to_string(&rows)?);
        }
    } else {
        out = model.embed_batch(&ids)?;
        for e in &out {
            println!("{}", serde_json::to_string(e)?);
        }
    }
    eprintln!(
        "[rlx-deberta] {} texts, {tokens} tokens in {:.2?}",
        c.texts.len(),
        t0.elapsed()
    );
    if out.len() > 1 {
        for (i, a) in out.iter().enumerate() {
            let row: Vec<String> = out.iter().map(|b| format!("{:.4}", cosine(a, b))).collect();
            eprintln!("[{i}] {}", row.join("  "));
        }
    }
    Ok(())
}

/// `labels[i]`, or `LABEL_i` when the config names none.
fn label(labels: &[String], i: usize) -> String {
    labels
        .get(i)
        .cloned()
        .unwrap_or_else(|| format!("LABEL_{i}"))
}

fn classify(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut m = c.open()?;
    let seqs = c.encoded(&m)?;
    let logits = m.classify_batch(&seqs)?;
    for ((text, pair), l) in c.texts.iter().zip(logits) {
        let p = softmax(&l);
        let best = (0..p.len())
            .max_by(|&a, &b| p[a].total_cmp(&p[b]))
            .unwrap_or(0);
        let probs: serde_json::Map<String, serde_json::Value> = p
            .iter()
            .enumerate()
            .map(|(i, x)| (label(m.labels(), i), serde_json::json!(x)))
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "text": text, "pair": pair, "label": label(m.labels(), best),
                "probabilities": probs, "logits": l,
            })
        );
    }
    Ok(())
}

/// Each token's surface form, for printing.
fn pieces(m: &Deberta, ids: &[u32]) -> Vec<String> {
    ids.iter()
        .map(|&id| m.token_text(id).unwrap_or_else(|| id.to_string()))
        .collect()
}

fn tag(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut m = c.open()?;
    let Head::TokenClassification { labels } = m.head() else {
        bail!("not a token classifier (head {:?})", m.head());
    };
    let seqs = c.encoded(&m)?;
    let logits = m.tag_batch(&seqs)?;
    for ((text, _), (s, l)) in c.texts.iter().zip(seqs.iter().zip(logits)) {
        let tags: Vec<String> = l
            .chunks(labels)
            .map(|row| {
                let best = (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .unwrap_or(0);
                label(m.labels(), best)
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({"text": text, "tokens": pieces(&m, &s.ids), "labels": tags})
        );
    }
    Ok(())
}

fn qa(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut m = c.open()?;
    let pairs = c
        .texts
        .iter()
        .map(|(q, ctx)| {
            let ctx = ctx
                .clone()
                .ok_or_else(|| anyhow!("give each question's context with --pair"))?;
            Ok((q.clone(), ctx))
        })
        .collect::<Result<Vec<_>>>()?;
    for ((q, ctx), (answer, start, end, score)) in pairs.iter().zip(m.answer_texts(&pairs, 30)?) {
        println!(
            "{}",
            serde_json::json!({"question": q, "context": ctx, "answer": answer,
                               "start_token": start, "end_token": end, "score": score})
        );
    }
    Ok(())
}

fn choose(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut m = c.open()?;
    let mut questions = Vec::new();
    for ((prompt, _), list) in c.texts.iter().zip(&c.choices) {
        if list.len() < 2 {
            bail!("give at least two --choice after {prompt:?}");
        }
        questions.push(
            list.iter()
                .map(|ch| m.tokenize_pair(prompt, ch))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    for (((prompt, _), list), scores) in c
        .texts
        .iter()
        .zip(&c.choices)
        .zip(m.choose_batch(&questions)?)
    {
        let p = softmax(&scores);
        let best = (0..p.len())
            .max_by(|&a, &b| p[a].total_cmp(&p[b]))
            .unwrap_or(0);
        println!(
            "{}",
            serde_json::json!({"prompt": prompt, "choice": list[best], "index": best,
                               "probabilities": p, "logits": scores})
        );
    }
    Ok(())
}

fn fill(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut m = c.open()?;
    let texts: Vec<&str> = c.texts.iter().map(|(t, _)| t.as_str()).collect();
    for (text, at) in texts.iter().zip(m.fill_mask(&texts, 5)?) {
        let fills: Vec<Vec<serde_json::Value>> = at
            .iter()
            .map(|top| {
                top.iter()
                    .map(|(t, p)| serde_json::json!({"token": t, "probability": p}))
                    .collect()
            })
            .collect();
        println!("{}", serde_json::json!({"text": text, "masks": fills}));
    }
    Ok(())
}

fn rtd(c: &Common) -> Result<()> {
    c.unknown()?;
    c.need_texts()?;
    let mut m = c.open()?;
    let ids: Vec<Vec<u32>> = c.encoded(&m)?.into_iter().map(|e| e.ids).collect();
    let logits = m.replaced_token_logits_batch(&ids)?;
    for ((text, _), (ids, l)) in c.texts.iter().zip(ids.iter().zip(logits)) {
        let p: Vec<f32> = l.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        println!(
            "{}",
            serde_json::json!({"text": text, "tokens": pieces(&m, ids), "replaced": p})
        );
    }
    Ok(())
}

#[cfg(not(feature = "train"))]
fn finetune(_: &Common) -> Result<()> {
    bail!("this rlx-deberta was built without the `train` feature")
}

#[cfg(feature = "train")]
fn finetune(c: &Common) -> Result<()> {
    use crate::train::{Example, FineTune, Target, Task, TrainOptions, mask_tokens};
    use serde_json::Value;

    let opt = |k: &str| c.rest.iter().find(|(f, _)| f == k).map(|(_, v)| v.as_str());
    for (k, _) in &c.rest {
        let known = [
            "--task",
            "--data",
            "--out",
            "--labels",
            "--steps",
            "--lr",
            "--batch",
            "--max-len",
            "--warmup",
            "--weight-decay",
            "--seed",
            "--save-init",
            "--mlm-tokens",
        ];
        if !known.contains(&k.as_str()) {
            bail!("unknown flag {k} (try --help)");
        }
    }
    let kind = opt("--task").unwrap_or("");
    if !["sequence", "token", "qa", "choice", "mlm"].contains(&kind) {
        bail!("--task sequence|token|qa|choice|mlm is required, not {kind:?}");
    }
    let data = opt("--data").ok_or_else(|| anyhow!("--data is required"))?;
    let out = opt("--out").ok_or_else(|| anyhow!("--out is required"))?;
    let num = |k: &str, d: f64| -> Result<f64> {
        opt(k)
            .map(|v| v.parse().map_err(|e| anyhow!("{k} {v}: {e}")))
            .unwrap_or(Ok(d))
    };
    let mut opts = TrainOptions {
        lr: num("--lr", 5e-5)? as f32,
        steps: num("--steps", 100.0)? as usize,
        batch: num("--batch", 16.0)? as usize,
        max_len: num("--max-len", 128.0)? as usize,
        weight_decay: num("--weight-decay", 0.01)? as f32,
        seed: num("--seed", 0.0)? as u64,
        device: c.device,
        train_tables: !c.flags.iter().any(|f| f == "--freeze-tables"),
        dropout: !c.flags.iter().any(|f| f == "--no-dropout"),
        mlm_tokens: opt("--mlm-tokens").map(str::parse).transpose()?,
        ..TrainOptions::default()
    };
    opts.warmup = match opt("--warmup") {
        Some("none") => None,
        Some(v) => Some(v.parse()?),
        None => Some(10),
    };

    let probe = Deberta::open(&c.weights, rlx_runtime::Device::Cpu)?;
    let rows: Vec<Value> = std::fs::read_to_string(data)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    let u32s = |v: &Value| -> Vec<u32> {
        v.as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as u32)
                    .collect()
            })
            .unwrap_or_default()
    };
    // A row's sequence: given ids, else its text (and pair).
    let encoded = |r: &Value, k: usize| -> Result<Encoded> {
        if r["ids"].is_array() {
            return Ok(Encoded {
                ids: u32s(&r["ids"]),
                token_types: u32s(&r["token_types"]),
            });
        }
        let text = r["text"]
            .as_str()
            .ok_or_else(|| anyhow!("line {}: no text or ids", k + 1))?;
        match r["text_pair"].as_str() {
            Some(p) => probe.tokenize_pair(text, p),
            None => Ok(probe.tokenize(text)?.into()),
        }
    };

    let (task, examples) = match kind {
        "sequence" | "token" => {
            let token_task = kind == "token";
            let mut names: Vec<String> = match opt("--labels") {
                Some(l) => l.split(',').map(|s| s.trim().to_string()).collect(),
                None => match (probe.head(), token_task) {
                    (Head::SequenceClassification { labels }, false)
                    | (Head::TokenClassification { labels }, true) => {
                        (0..labels).map(|i| label(probe.labels(), i)).collect()
                    }
                    _ => Vec::new(),
                },
            };
            let label_values = |r: &Value| -> Vec<Value> {
                if token_task {
                    r["labels"].as_array().cloned().unwrap_or_default()
                } else {
                    vec![r["label"].clone()]
                }
            };
            if names.is_empty() {
                let mut seen: Vec<String> = rows
                    .iter()
                    .flat_map(label_values)
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
                seen.sort();
                seen.dedup();
                if seen.is_empty() {
                    bail!(
                        "give --labels: the data's labels are ids, the checkpoint has no \
                         matching head"
                    );
                }
                names = seen;
            }
            let class = |v: &Value| -> Result<Option<usize>> {
                Ok(match v {
                    Value::Null => None,
                    Value::Number(n) => {
                        Some(n.as_u64().ok_or_else(|| anyhow!("label {n}"))? as usize)
                    }
                    Value::String(s) => Some(
                        names
                            .iter()
                            .position(|n| n == s)
                            .ok_or_else(|| anyhow!("label {s:?} is not one of {names:?}"))?,
                    ),
                    other => bail!("label {other}"),
                })
            };
            let mut ex = Vec::with_capacity(rows.len());
            for (k, r) in rows.iter().enumerate() {
                let target = if token_task {
                    Target::Tokens(label_values(r).iter().map(class).collect::<Result<_>>()?)
                } else {
                    Target::Class(
                        class(&r["label"])?.ok_or_else(|| anyhow!("line {}: no label", k + 1))?,
                    )
                };
                ex.push(Example::new(encoded(r, k)?, target));
            }
            let task = if token_task {
                Task::TokenClassification { labels: names }
            } else {
                Task::SequenceClassification { labels: names }
            };
            (task, ex)
        }
        "qa" => {
            let mut ex = Vec::with_capacity(rows.len());
            let mut skipped = 0;
            for (k, r) in rows.iter().enumerate() {
                let (input, span) = if r["ids"].is_array() {
                    let s = |f: &str| r[f].as_u64().map(|x| x as usize);
                    (encoded(r, k)?, s("start").zip(s("end")))
                } else {
                    let q = r["question"].as_str();
                    let ctx = r["context"].as_str();
                    let (Some(q), Some(ctx)) = (q, ctx) else {
                        bail!("line {}: qa needs question and context (or ids)", k + 1);
                    };
                    let start = r["answer_start"].as_u64().unwrap_or(0) as usize;
                    let text = r["answer_text"].as_str().unwrap_or("");
                    probe.answer_span(q, ctx, start, text.chars().count())?
                };
                let Some((start, end)) = span else {
                    skipped += 1;
                    continue;
                };
                ex.push(Example::new(input, Target::Span { start, end }));
            }
            if skipped > 0 {
                eprintln!("[rlx-deberta] {skipped} examples whose answer no token covers: skipped");
            }
            (Task::QuestionAnswering, ex)
        }
        "choice" => {
            let mut choices = 0;
            let mut ex = Vec::with_capacity(rows.len());
            for (k, r) in rows.iter().enumerate() {
                let prompt = r["prompt"].as_str().unwrap_or("");
                let list = r["choices"]
                    .as_array()
                    .ok_or_else(|| anyhow!("line {}: no choices", k + 1))?;
                if choices == 0 {
                    choices = list.len();
                } else if list.len() != choices {
                    bail!(
                        "line {}: {} choices, earlier lines {choices}",
                        k + 1,
                        list.len()
                    );
                }
                let inputs = list
                    .iter()
                    .map(|c| probe.tokenize_pair(prompt, c.as_str().unwrap_or("")))
                    .collect::<Result<Vec<_>>>()?;
                let right = r["label"]
                    .as_u64()
                    .ok_or_else(|| anyhow!("line {}: no label", k + 1))?
                    as usize;
                ex.push(Example {
                    inputs,
                    target: Target::Class(right),
                });
            }
            (Task::MultipleChoice { choices }, ex)
        }
        _ => {
            // Masked-LM: pre-masked `{ids, labels}`, else text masked here.
            let tok_mask = probe.token_id("[MASK]");
            let special: std::collections::HashSet<u32> =
                ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "<s>", "</s>", "<pad>"]
                    .iter()
                    .filter_map(|t| probe.token_id(t))
                    .collect();
            let mut ex = Vec::with_capacity(rows.len());
            for (k, r) in rows.iter().enumerate() {
                if r["labels"].is_array() {
                    let labels = r["labels"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().map(|x| x as usize))
                        .collect();
                    ex.push(Example::new(encoded(r, k)?, Target::Tokens(labels)));
                } else {
                    let mask = tok_mask.ok_or_else(|| anyhow!("the tokenizer has no [MASK]"))?;
                    let ids = encoded(r, k)?.ids;
                    ex.push(mask_tokens(
                        &ids,
                        mask,
                        probe.config().vocab_size,
                        &special,
                        opts.seed,
                        k,
                    ));
                }
            }
            (Task::MaskedLm, ex)
        }
    };
    drop(probe);
    if examples.is_empty() {
        bail!("no training examples");
    }
    let mut run = FineTune::new(&c.weights, task, &opts)?;
    if let Some(init) = opt("--save-init") {
        run.save(std::path::Path::new(init))?;
    }
    let (batch, seq) = run.shape();
    eprintln!(
        "[rlx-deberta] {} examples, {} steps of {batch} × {seq} tokens, dropout {}",
        examples.len(),
        opts.steps,
        if opts.dropout { "on" } else { "off" }
    );
    let mut losses = Vec::with_capacity(opts.steps);
    let t0 = std::time::Instant::now();
    for step in 0..opts.steps {
        let start = (step * batch) % examples.len();
        let batch_ex: Vec<Example> = (0..batch.min(examples.len()))
            .map(|k| examples[(start + k) % examples.len()].clone())
            .collect();
        let m = run.step(&batch_ex)?;
        if step % 10 == 0 || step + 1 == opts.steps {
            eprintln!("step {step:>5}  loss {:.5}  lr {:.2e}", m.loss, m.lr);
        }
        losses.push(m.loss);
    }
    run.save(std::path::Path::new(out))?;
    eprintln!("[rlx-deberta] trained in {:.2?}; wrote {out}", t0.elapsed());
    println!("{}", serde_json::json!({"losses": losses}));
    Ok(())
}
