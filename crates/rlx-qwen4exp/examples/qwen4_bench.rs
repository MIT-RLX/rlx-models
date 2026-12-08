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

//! Run and benchmark a `qwen4exp` GGUF checkpoint (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`).

use anyhow::{Context, Result, bail};
use rlx_qwen4exp::ple::{PleRowSource, ngram_embeddings, ple_embed_input};
use rlx_qwen4exp::rope::{mrope_tables, text_section_pos};
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::{
    DecodeNames, DecodeSession, GgufPleRows, OutputKind, PleHash, Qwen4ExpConfig, ROPE_COS_INPUT,
    ROPE_SIN_INPUT, RamPleRows, ScanState, SplitMergedSource, build_qwen4exp_step_flow_with,
};
use rlx_runtime::Device;
use std::time::Instant;

fn parse_device(s: &str) -> Result<Device> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::Cuda),
        "metal" => Ok(Device::Metal),
        "vulkan" => Ok(Device::Vulkan),
        "rocm" => Ok(Device::Rocm),
        "gpu" => Ok(Device::Gpu),
        other => bail!("unsupported device {other:?}"),
    }
}

fn top_k_logits(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if best.len() < k || v > best.last().unwrap().1 {
            let pos = best.partition_point(|&(_, bv)| bv >= v);
            best.insert(pos, (i as u32, v));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_prefill_only_chunk(
    gguf: &str,
    ple_table: Option<&str>,
    device: Device,
    cap: usize,
    chunk: usize,
    host_embed: bool,
    ple_ram: bool,
) -> Result<()> {
    let cfg = Qwen4ExpConfig::from_gguf_path(gguf)?;
    let cap = if cap == 0 {
        cfg.indexer_budget.saturating_sub(chunk - 1)
    } else {
        cap
    };
    let t_open = Instant::now();
    let mut loader = rlx_core::weight_loader::load_from_path(gguf)?;
    let embed_host = if host_embed {
        let (emb, shape) = loader.take(rlx_qwen4exp::EMBED_KEY)?;
        if shape != [cfg.vocab_size, cfg.hidden_size] {
            bail!(
                "unexpected embed shape {shape:?}, expected [{}, {}]",
                cfg.vocab_size,
                cfg.hidden_size
            );
        }
        Some(emb)
    } else {
        None
    };
    let mut inner = rlx_core::flow_bridge::PackedWeightLoaderSource(loader.as_mut());
    let mut src = SplitMergedSource::new(&cfg, &mut inner);
    let (built, layout) = build_qwen4exp_step_flow_with(
        &cfg,
        &mut src,
        cap,
        chunk,
        OutputKind::Logits,
        ScanState::Portable,
        host_embed,
    )?;
    let mut compiled = rlx_core::flow_util::compile_built(built, device)?;
    let ple_path = ple_table.unwrap_or(gguf);
    let hd = cfg.ple_head_dim;
    let mut ple: Box<dyn PleRowSource + Send> = if ple_ram {
        Box::new(RamPleRows::open(ple_path, hd)?)
    } else {
        Box::new(GgufPleRows::open(ple_path, hd)?)
    };
    let open_s = t_open.elapsed().as_secs_f64();
    eprintln!("[qwen4-prefill-only] opened chunk={chunk} cap={cap} in {open_s:.2}s");

    let names = DecodeNames::new(&cfg);
    let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
        .filter_map(|l| cfg.ple_layer_index(l))
        .collect();

    let run_once = |ids: &[u32],
                    compiled: &mut rlx_runtime::CompiledGraph,
                    ple: &mut dyn PleRowSource|
     -> Result<(f64, u32, Vec<(u32, f32)>, u64)> {
        let mut session = DecodeSession::with_chunk(&cfg, layout.clone(), cap, chunk);
        let mut consumed = 0usize;
        let mut ple_bytes = 0u64;
        let mut last_logits = Vec::new();
        let t0 = Instant::now();
        let mut at = 0usize;
        while at < ids.len() {
            let real = (ids.len() - at).min(chunk);
            let mut toks = Vec::with_capacity(chunk);
            let mut fids = Vec::with_capacity(chunk);
            for i in 0..chunk {
                let t = if i < real {
                    ids[at + i]
                } else {
                    cfg.ple_eos_token_id
                };
                toks.push(t);
                fids.push(t as f32);
            }
            let positions: Vec<[usize; 4]> =
                (0..chunk).map(|i| text_section_pos(consumed + i)).collect();
            let (cos, sin) = mrope_tables(&cfg, chunk, Some(&positions));
            let mut ple_bufs: Vec<(String, Vec<f32>)> = Vec::with_capacity(ple_modules.len());
            let history = session.ngram_history().to_vec();
            for &idx in &ple_modules {
                let hash = PleHash::derive(&cfg, idx);
                let emb =
                    ngram_embeddings(&hash, &toks, &history, cfg.ple_head_dim, |r| ple.row(r))?;
                ple_bytes += (emb.len() * std::mem::size_of::<f32>()) as u64;
                ple_bufs.push((ple_embed_input(idx), emb));
            }
            let host_embeds = embed_host.as_ref().map(|table| {
                let h = cfg.hidden_size;
                let mut out = Vec::with_capacity(chunk * h);
                for &tok in &toks {
                    let row = (tok as usize).min(cfg.vocab_size.saturating_sub(1));
                    let off = row * h;
                    out.extend_from_slice(&table[off..off + h]);
                }
                out
            });
            session.set_real_len(real)?;
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", fids.as_slice()),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
            ];
            if let Some(embeds) = host_embeds.as_ref() {
                inputs.push(("inputs_embeds", embeds.as_slice()));
            }
            for (name, buf) in &ple_bufs {
                inputs.push((name.as_str(), buf.as_slice()));
            }
            inputs.extend(session.inputs(&cfg, &names));
            let packed = compiled
                .run(&inputs)
                .pop()
                .context("prefill-only step produced no output")?;
            let logits = session.commit(&packed)?;
            let v = cfg.vocab_size;
            last_logits = logits[(real - 1) * v..real * v].to_vec();
            for &t in &toks[..real] {
                session.push_token(t);
            }
            consumed += real;
            at += real;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let first = rlx_runtime::search::argmax_u32(&last_logits);
        let top5 = top_k_logits(&last_logits, 5);
        Ok((ms, first, top5, ple_bytes))
    };

    for pp in [512usize, 2048usize] {
        if pp > cap {
            eprintln!("[qwen4-prefill-only] skip pp{pp}: exceeds cap {cap}");
            continue;
        }
        let ids: Vec<u32> = (0..pp).map(|i| ((i % 1000) + 100) as u32).collect();
        let (cold_ms, _, _, _) = run_once(&ids, &mut compiled, ple.as_mut())?;
        let mut best_ms = f64::MAX;
        let mut first = 0u32;
        let mut top5 = Vec::new();
        let mut ple_bytes = 0u64;
        for _ in 0..2 {
            let (ms, f, t5, pb) = run_once(&ids, &mut compiled, ple.as_mut())?;
            if ms < best_ms {
                best_ms = ms;
                first = f;
                top5 = t5;
                ple_bytes = pb;
            }
        }
        let tps = pp as f64 / (best_ms / 1e3);
        println!(
            "prefill_only chunk={chunk} pp{pp}_cold_ms={cold_ms:.2} pp{pp}_warm_ms={best_ms:.2} pp{pp}_tok_s={tps:.2} first={first} top5={top5:?} ple_bytes={ple_bytes}"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut gguf: Option<String> = None;
    let mut ple_table: Option<String> = None;
    let mut device = Device::Cpu;
    let mut prompt = "Explain why 2 + 2 = 4 in one sentence.".to_string();
    let mut n_new = 32usize;
    let mut cap = 0usize;
    let mut chunk = 1usize;
    let mut prefill_only_chunk: Option<usize> = None;
    let mut host_embed = false;
    let mut ple_ram = false;
    let mut single_sequence = false;
    let mut pp_sweep = false;
    let mut pp_only: Option<usize> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--gguf" => gguf = Some(args.next().context("--gguf requires a path")?),
            "--ple-table" => ple_table = Some(args.next().context("--ple-table requires a path")?),
            "--device" => {
                device = parse_device(&args.next().context("--device requires a value")?)?
            }
            "--prompt" => prompt = args.next().context("--prompt requires text")?,
            "--max-tokens" => {
                n_new = args
                    .next()
                    .context("--max-tokens requires a number")?
                    .parse()?
            }
            "--cap" => cap = args.next().context("--cap requires a number")?.parse()?,
            "--chunk" => chunk = args.next().context("--chunk requires a number")?.parse()?,
            "--prefill-only-chunk" => {
                prefill_only_chunk = Some(
                    args.next()
                        .context("--prefill-only-chunk requires a number")?
                        .parse()?,
                )
            }
            "--host-embed" => host_embed = true,
            "--ple-ram" => ple_ram = true,
            "--single-sequence" => single_sequence = true,
            "--pp-sweep" => pp_sweep = true,
            "--pp-only" => {
                pp_only = Some(
                    args.next()
                        .context("--pp-only requires a number")?
                        .parse()?,
                )
            }
            other => bail!("unknown flag {other:?}"),
        }
    }

    let gguf = gguf.context("usage: qwen4_bench --gguf <shard1.gguf> [--device cpu|metal|cuda] [--ple-table <shard2.gguf>] [--host-embed] [--ple-ram] [--single-sequence] [--pp-sweep] [--prefill-only-chunk N]")?;

    if let Some(pchunk) = prefill_only_chunk {
        return run_prefill_only_chunk(
            &gguf,
            ple_table.as_deref(),
            device,
            cap,
            pchunk,
            host_embed,
            ple_ram,
        );
    }

    let mut opts = RunnerOptions::new(device)
        .prefill_chunk(chunk)
        .host_embed(host_embed)
        .ple_ram_resident(ple_ram);
    opts.cap = cap;
    if single_sequence {
        opts.scan = Some(ScanState::InPlace);
    }
    if let Some(p) = ple_table {
        opts = opts.ple_table(p);
    }

    let t_open = Instant::now();
    let mut runner = Qwen4ExpRunner::open(&gguf, opts)?;
    let open_s = t_open.elapsed().as_secs_f64();
    eprintln!(
        "[qwen4] opened in {open_s:.2}s: layers={} hidden={} experts={} top_k={} cap={} state_bytes={}",
        runner.config().num_hidden_layers,
        runner.config().hidden_size,
        runner.config().num_experts,
        runner.config().num_experts_per_tok,
        runner.capacity(),
        runner.state_bytes()
    );
    if let Some(m) = runner.memory_stats() {
        eprintln!("[qwen4] device memory: {m:?}");
    }

    if let Some(pp) = pp_only {
        if pp > runner.capacity() {
            bail!("pp{pp} exceeds capacity {}", runner.capacity());
        }
        let ids: Vec<u32> = (0..pp).map(|i| ((i % 1000) + 100) as u32).collect();
        let t0 = Instant::now();
        let logits = runner.prefill_logits(&ids)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let tps = pp as f64 / (ms / 1e3);
        let first = rlx_runtime::search::argmax_u32(&logits);
        println!(
            "pp_only={pp} pp{pp}_ms={ms:.2} pp{pp}_tok_s={tps:.2} first={first} ple_bytes_transferred={}",
            runner.ple_bytes_transferred()
        );
        return Ok(());
    }

    #[cfg(feature = "tokenizer")]
    let prompt_ids = {
        let tok = rlx_qwen4exp::Qwen4Tokenizer::open(&gguf);
        tok.encode_chat(
            &[rlx_qwen4exp::ChatTurn::user(&prompt)],
            rlx_qwen4exp::ReasoningEffort::Off,
            true,
        )?
    };
    #[cfg(not(feature = "tokenizer"))]
    let prompt_ids: Vec<u32> = vec![9707, 11];

    let t_pre = Instant::now();
    let logits = runner.prefill_logits(&prompt_ids)?;
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
    let first = rlx_runtime::search::argmax_u32(&logits);
    let top5 = top_k_logits(&logits, 5);
    eprintln!(
        "[qwen4] prompt_len={} prefill_ms={pre_ms:.2} first_token={first} first_top5={top5:?} ple_bytes_transferred={}",
        prompt_ids.len(),
        runner.ple_bytes_transferred()
    );

    let mut generated = Vec::with_capacity(n_new);
    let mut step_ms = Vec::with_capacity(n_new);
    let t_dec = Instant::now();
    let mut cur = first;
    for _ in 0..n_new {
        generated.push(cur);
        if cur == rlx_qwen4exp::QWEN4_IM_END_TOKEN_ID
            || cur == rlx_qwen4exp::QWEN4_BOS_TOKEN_ID
            || runner.position() >= runner.capacity()
            || generated.len() >= n_new
        {
            break;
        }
        let ts = Instant::now();
        let step_logits = runner.decode_logits(cur)?;
        step_ms.push(ts.elapsed().as_secs_f64() * 1e3);
        cur = rlx_runtime::search::argmax_u32(&step_logits);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let tok_s = if dec_s > 0.0 {
        step_ms.len().max(1) as f64 / dec_s
    } else {
        0.0
    };
    let mut sorted = step_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let itl_p50 = percentile(&sorted, 0.50);
    let itl_p99 = percentile(&sorted, 0.99);
    let warm_tok_s = if step_ms.len() > 1 {
        let warm_ms: f64 = step_ms[1..].iter().sum();
        if warm_ms > 0.0 {
            (step_ms.len() - 1) as f64 / (warm_ms / 1e3)
        } else {
            0.0
        }
    } else {
        tok_s
    };

    #[cfg(feature = "tokenizer")]
    let decoded = rlx_qwen4exp::Qwen4Tokenizer::open(&gguf).decode(&generated, false)?;
    #[cfg(not(feature = "tokenizer"))]
    let decoded = format!("{generated:?}");

    let tel = runner.ple_telemetry();
    println!("prompt_ids={prompt_ids:?}");
    println!("generated_ids={generated:?}");
    println!("generated_text={decoded:?}");
    println!(
        "decode_tokens={} decode_steps={} decode_s={dec_s:.3} decode_tok_s={tok_s:.2} warm_tok_s={warm_tok_s:.2} itl_p50_ms={itl_p50:.2} itl_p99_ms={itl_p99:.2} ple_rows={} ple_cache_hits={} ple_packed_bytes_read={} ple_bytes_transferred={}",
        generated.len(),
        step_ms.len(),
        tel.rows_requested,
        tel.cache_hits,
        tel.packed_bytes_read,
        runner.ple_bytes_transferred(),
    );

    if pp_sweep {
        for pp in [512usize, 2048usize] {
            if pp > runner.capacity() {
                eprintln!("[qwen4] skip pp{pp}: exceeds cap {}", runner.capacity());
                continue;
            }
            runner.reset()?;
            let ids: Vec<u32> = (0..pp).map(|i| ((i % 1000) + 100) as u32).collect();
            let t0 = Instant::now();
            let _ = runner.prefill_logits(&ids)?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let tps = pp as f64 / (ms / 1e3);
            println!("pp{pp}_ms={ms:.2} pp{pp}_tok_s={tps:.2}");
        }
    }

    Ok(())
}
