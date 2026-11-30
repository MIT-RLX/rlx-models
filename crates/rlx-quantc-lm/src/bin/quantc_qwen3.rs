// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Qwen3 through the quantization compiler.
//!
//! 1. Build the f32 prefill graph (logits at every position).
//! 2. Measure every linear and the embedding alone at every menu code: KL from
//!    the original on calibration windows (resumable: `<out>/sens.json`).
//! 3. Per stock mix (Q3_K_M, Q4_K_M, Q5_K_M): the mix as a plan, and the
//!    compiled plan at the mix's size.
//! 4. Score both on held-out windows; write `<out>/report.md` and the plans.
//!
//! ```sh
//! cargo run -p rlx-quantc-lm --release --features metal --bin quantc-qwen3 -- \
//!     --model <Qwen3-0.6B dir> --text <wikitext-2-raw dir> --out <dir> --device metal
//! ```
//!
//! `--text` holds `wiki.train.raw` (calibration) and `wiki.test.raw`
//! (held out). `--list` prints the items and stops.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_core::weight_map::WeightMap;
use rlx_quantc::cache::{self, CACHE_MENU, CacheRecord};
use rlx_quantc::ldlq::HessianTap;
use rlx_quantc::{Budget, Code, Item, Measurements, Measurer, Plan, Target, item, pack};
use rlx_quantc_lm::mix::Mix;
use rlx_quantc_lm::names::{Role, role};
use rlx_quantc_lm::text;
use rlx_qwen3::{Qwen3Config, build_qwen3_graph_sized};
use rlx_runtime::{Device, Session};

struct Args {
    model: PathBuf,
    text: PathBuf,
    out: PathBuf,
    device: Device,
    seq: usize,
    cal: usize,
    eval: usize,
    menu: Vec<Code>,
    mixes: Vec<Mix>,
    min_weights: usize,
    /// LDLQ error feedback from the calibration Hessians.
    ldlq: bool,
    /// What a plan is priced for (`laptop` / `server` price the KV cache).
    target: Target,
    list: bool,
    /// Also write each plan as a packed GGUF and run it from its files.
    packed: bool,
    /// Write and run the unquantized model the same way (the f32 baseline).
    f32_baseline: bool,
    /// Child mode: run the packed plan in this directory.
    run_packed: Option<PathBuf>,
}

fn args() -> Result<Args> {
    let mut a = Args {
        model: rlx_ir::env::var_result("RLX_QWEN_DIR")
            .map(PathBuf::from)
            .unwrap_or_default(),
        text: PathBuf::new(),
        out: PathBuf::from("quantc-out"),
        device: Device::Cpu,
        seq: 256,
        cal: 8,
        eval: 16,
        menu: Code::parse_menu("Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_0,F16")?,
        mixes: Mix::ALL.to_vec(),
        min_weights: 1 << 16,
        ldlq: false,
        target: Target::disk(),
        list: false,
        packed: false,
        f32_baseline: false,
        run_packed: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--model" => a.model = v()?.into(),
            "--text" => a.text = v()?.into(),
            "--out" => a.out = v()?.into(),
            "--seq" => a.seq = v()?.parse()?,
            "--cal" => a.cal = v()?.parse()?,
            "--eval" => a.eval = v()?.parse()?,
            "--menu" => a.menu = Code::parse_menu(&v()?)?,
            "--mixes" => {
                a.mixes = v()?
                    .split(',')
                    .map(|m| Mix::parse(m).with_context(|| format!("unknown mix {m}")))
                    .collect::<Result<_>>()?
            }
            "--min-weights" => a.min_weights = v()?.parse()?,
            "--ldlq" => a.ldlq = true,
            "--target" => {
                let t = v()?;
                a.target = Target::named(&t).with_context(|| format!("unknown target {t}"))?
            }
            "--device" => {
                a.device = match v()?.as_str() {
                    "cpu" => Device::Cpu,
                    "metal" => Device::Metal,
                    d => bail!("unknown device {d} (cpu|metal)"),
                }
            }
            "--list" => a.list = true,
            "--packed" => a.packed = true,
            "--f32-baseline" => a.f32_baseline = true,
            "--run-packed" => a.run_packed = Some(v()?.into()),
            _ => bail!("unknown argument {k}"),
        }
    }
    if a.model.as_os_str().is_empty() {
        bail!("--model <dir> (or RLX_QWEN_DIR) is required");
    }
    Ok(a)
}

fn mb(bits: u64) -> f64 {
    bits as f64 / 8.0 / 1e6
}

fn save(path: &Path, s: &str) -> Result<()> {
    std::fs::write(path, s).with_context(|| path.display().to_string())
}

/// Child mode: load `dir`'s packed plan (graph + GGUF + manifest, nothing
/// else), run the held-out windows, print `{"kl":…,"footprint_loaded":…,
/// "footprint_run":…}`.
fn run_packed(a: &Args, dir: &Path) -> Result<()> {
    let man: pack::Manifest =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json"))?)?;
    let windows: Vec<Vec<u32>> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("../windows.json"))?)?;
    let graph = rlx_ir::rlxmodel::from_text(&std::fs::read_to_string(dir.join("graph.rlxmodel"))?)?;
    let vocab = graph
        .shape(graph.outputs[0])
        .dims()
        .last()
        .map(|d| d.unwrap_static())
        .unwrap_or(0);
    let path = dir.join("model.gguf");
    let file = rlx_gguf::GgufFile::from_path_mmap(&path)?;
    let t0 = Instant::now();
    let mut exec = Session::new(a.device).compile(graph);
    pack::load(&mut exec, &file, &man)?;
    let t_load = t0.elapsed().as_secs_f64();
    let (mut t_rows, mut t_fwd, mut t_kl) = (0f64, 0f64, 0f64);
    let emb = man.items.iter().find(|p| p.gather_input.is_some());
    // The executable holds its copy now: unmap the file, read embedding rows
    // from disk per token.
    let rows_of = emb
        .map(|e| pack::RowReader::new(&path, &file, e))
        .transpose()?;
    drop(file);
    let reference = dir.join("../reference.f32");
    let mut f = std::io::BufReader::new(std::fs::File::open(&reference)?);
    let (mut sum, mut n) = (0f64, 0usize);
    let mut loaded = None;
    for w in &windows {
        let ids: Vec<f32> = w.iter().map(|&t| t as f32).collect();
        let t = Instant::now();
        let rows = match &rows_of {
            Some(r) => r.rows(&ids)?,
            None => Vec::new(),
        };
        let mut inputs: Vec<(&str, &[f32])> = vec![("input_ids", &ids)];
        if let Some(e) = emb {
            inputs.push((e.gather_input.as_deref().unwrap(), &rows));
        }
        t_rows += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let q = exec.run(&inputs).swap_remove(0);
        t_fwd += t.elapsed().as_secs_f64();
        loaded.get_or_insert_with(pack::footprint_bytes);
        let t = Instant::now();
        let (s, k) = rlx_quantc_lm::kl_from_reader(&mut f, &q, vocab)?;
        sum += s;
        n += k;
        t_kl += t.elapsed().as_secs_f64();
    }
    println!(
        "{}",
        serde_json::json!({
            "kl": sum / n.max(1) as f64,
            "footprint_loaded": loaded.flatten(),
            "footprint_run": pack::footprint_bytes(),
            "seconds": {"compile_load": t_load, "rows": t_rows, "forward": t_fwd, "kl": t_kl},
            "arena": exec.memory_stats().map(|m| m.arena_bytes),
            "weight_buffer": exec.memory_stats().map(|m| m.weight_buffer_bytes),
        })
    );
    Ok(())
}

// Decoded f32 weights are freed after loading; macOS malloc would keep them.
#[global_allocator]
static ALLOC: rlx_runtime::LargeUnmapAlloc = rlx_runtime::LargeUnmapAlloc;

fn main() -> Result<()> {
    let a = args()?;
    if let Some(dir) = a.run_packed.clone() {
        return run_packed(&a, &dir);
    }
    std::fs::create_dir_all(&a.out)?;
    let cfg = Qwen3Config::from_file(&a.model.join("config.json"))?;
    let mut wm = WeightMap::from_file(a.model.join("model.safetensors").to_str().unwrap())
        .context("model.safetensors")?;
    let (graph, mut params) = build_qwen3_graph_sized(&cfg, &mut wm, 1, a.seq, true, false)?;
    drop(wm);
    // A target that reads the cache prices it: simulate it on every attention.
    let (graph, sites) = if a.target.context > 0.0 {
        let (g, sites, cparams) = cache::instrument(&graph)?;
        params.extend(cparams);
        (g, sites)
    } else {
        (graph, Vec::new())
    };
    // The tied head is a separate (transposed) param: one item, stored once.
    let mut items = item::discover(&graph, a.min_weights);
    items.retain(|i| !cache::is_cache_param(&i.param));
    let items = item::tie_identical(items, &params)?;
    let tied = !items.iter().any(|i| role(&i.param) == Role::Output);
    let n_layers = cfg.num_hidden_layers;
    let weights: u64 = items.iter().map(|i| i.weights()).sum();
    eprintln!(
        "{} items, {:.1}M weights, {n_layers} layers, tied embedding: {tied}; logits {:?}",
        items.len(),
        weights as f64 / 1e6,
        graph.shape(graph.outputs[0]).dims()
    );
    if a.f32_baseline {
        let dir = a.out.join("packed").join("f32");
        std::fs::create_dir_all(&dir)?;
        let man = pack::Manifest::default();
        pack::write_gguf(
            &dir.join("model.gguf"),
            &graph,
            &man,
            &HashMap::new(),
            &params,
        )?;
        save(
            &dir.join("graph.rlxmodel"),
            &rlx_ir::rlxmodel::to_text(&graph)?,
        )?;
        save(
            &dir.join("manifest.json"),
            &serde_json::to_string_pretty(&man)?,
        )?;
        let (r, peak) = run_child(&a, &dir)?;
        println!("{r}\npeak footprint {:.0} MB", peak / 1e6);
        return Ok(());
    }
    if a.list {
        for i in &items {
            let tied: Vec<&str> = i.tied.iter().map(|t| t.param.as_str()).collect();
            println!(
                "{}\t{:?}\t{:?}\t{}",
                i.name,
                i.shape,
                i.layout,
                tied.join(",")
            );
        }
        return Ok(());
    }
    let session = Session::new(a.device);
    let tokenizer = a.model.join("tokenizer.json");
    let ids = text::tokens(&tokenizer, &a.text.join("wiki.train.raw"), 2 << 20)?;
    let cal = text::batches(&text::windows(&ids, a.seq, a.cal)?, "input_ids");

    // ── Hessians for LDLQ (calibration inputs of every linear) ─────────
    let hessians = if a.ldlq {
        let t = Instant::now();
        let tap = std::rc::Rc::new(HessianTap::new(1 << 14));
        rlx_runtime::taps::with_tap(tap.clone(), || {
            let mut c = session.compile(graph.clone());
            for (n, d) in &params {
                c.set_param(n, d);
            }
            for b in &cal {
                c.run(&[(b[0].0.as_str(), b[0].1.as_slice())]);
            }
        });
        eprintln!("Hessians in {:.0}s", t.elapsed().as_secs_f64());
        tap.hessians()
    } else {
        HashMap::new()
    };

    // ── measure (resumable) ─────────────────────────────────────────────
    let sens_path = a.out.join(if a.ldlq {
        "sens-ldlq.json"
    } else {
        "sens.json"
    });
    let mut sens = match std::fs::read_to_string(&sens_path) {
        Ok(s) => Measurements::from_json(&s)?,
        Err(_) => Measurements::default(),
    };
    let todo: Vec<(&Item, Vec<Code>)> = items
        .iter()
        .map(|i| {
            let codes = a
                .menu
                .iter()
                .copied()
                .filter(|&c| sens.get(&i.name, c).is_none());
            (i, codes.collect::<Vec<_>>())
        })
        .filter(|(_, c)| !c.is_empty())
        .collect();
    let cache_path = a.out.join("cache.json");
    let mut cache_recs: Vec<CacheRecord> = std::fs::read_to_string(&cache_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    if !todo.is_empty() || (cache_recs.is_empty() && !sites.is_empty()) {
        let mut m = Measurer::new(&session, graph.clone(), params.clone(), cal.clone(), 0)?
            .with_hessians(hessians.clone());
        if cache_recs.is_empty() && !sites.is_empty() {
            cache_recs = cache::measure(&mut m, &sites, &CACHE_MENU, |r| {
                eprintln!("  {:<48} {:>2} bits KL {:.6}", r.site.name, r.bits, r.kl)
            })?;
            save(&cache_path, &serde_json::to_string_pretty(&cache_recs)?)?;
        }
        let t0 = Instant::now();
        for (k, (it, codes)) in todo.iter().enumerate() {
            let r = m.measure(std::slice::from_ref(*it), codes, |r| {
                eprintln!("  {:<48} {:<5} KL {:.6}", r.item, r.code, r.kl)
            })?;
            sens.extend(r);
            save(&sens_path, &sens.to_json())?;
            eprintln!(
                "[{}/{}] {:.0}s",
                k + 1,
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // ── plans ───────────────────────────────────────────────────────────
    let target = &a.target;
    let mut plans: Vec<(String, Plan)> = Vec::new();
    for &mix in &a.mixes {
        // The stock mix keeps llama.cpp's default f16 cache.
        let stock = Plan::assign(&items, &sens, target, |i| mix.code(i, n_layers, tied))?
            .with_cache_bits(&cache_recs, 16)?;
        let compiled = if cache_recs.is_empty() {
            Plan::allocate(&items, &sens, target, Budget::Cost(stock.cost))?
        } else {
            Plan::allocate_with_cache(&items, &sens, &cache_recs, target, stock.cost)?
        };
        plans.push((mix.name().to_string(), stock));
        plans.push((format!("compiled@{}", mix.name()), compiled));
    }
    for (name, p) in &plans {
        save(&a.out.join(format!("plan_{name}.json")), &p.to_json())?;
    }

    // ── score on held-out text ──────────────────────────────────────────
    let ids = text::tokens(&tokenizer, &a.text.join("wiki.test.raw"), usize::MAX)?;
    let ev = text::batches(&text::windows(&ids, a.seq, a.eval)?, "input_ids");
    let mut m =
        Measurer::new(&session, graph.clone(), params.clone(), ev, 0)?.with_hessians(hessians);
    let mut report = String::new();
    writeln!(
        report,
        "# Qwen3 quantization compiler\n\nModel `{}`, target `{}` (context {}), {}, {} items ({:.1}M weights), calibration {}×{} tokens of WikiText-2 train, held out {}×{} of test. KL = mean per-position KL(original ‖ quantized), nats.\n",
        a.model.display(),
        a.target.name,
        a.target.context,
        if a.ldlq {
            "LDLQ-placed codes"
        } else {
            "rounded codes"
        },
        items.len(),
        weights as f64 / 1e6,
        a.cal,
        a.seq,
        a.eval,
        a.seq
    )?;
    writeln!(
        report,
        "| Plan | MB | bits/weight | cache bits/token | predicted KL (calibration) | held-out KL | codes |\n|---|---:|---:|---:|---:|---:|---|"
    )?;
    let mut held: HashMap<String, f64> = HashMap::new();
    for (name, p) in &plans {
        let kl = m.kl_of_plan(p)?;
        held.insert(name.clone(), kl);
        let hist: Vec<String> = p
            .code_histogram()
            .iter()
            .map(|(c, w)| format!("{c} {:.0}%", 100.0 * *w as f64 / p.weights() as f64))
            .collect();
        let line = format!(
            "| {name} | {:.1} | {:.3} | {} | {:.5} | {kl:.5} | {} |",
            mb(p.bits()),
            p.bits_per_weight(),
            p.cache_bits_per_token(),
            p.predicted_kl,
            hist.join(", ")
        );
        eprintln!("{line}");
        writeln!(report, "{line}")?;
    }
    writeln!(report)?;
    for &mix in &a.mixes {
        let (s, c) = (held[mix.name()], held[&format!("compiled@{}", mix.name())]);
        writeln!(
            report,
            "- At {} size: compiled KL is {}.",
            mix.name(),
            rlx_quantc_lm::ratio_words(s / c)
        )?;
    }
    if a.packed {
        packed_runs(&a, &graph, &params, &plans, &tokenizer, &mut report)?;
    }
    save(&a.out.join("report.md"), &report)?;
    print!("{report}");
    Ok(())
}

/// Write every plan as a packed GGUF + graph and run each in a child process
/// (`--run-packed`) under `/usr/bin/time -l`: file size, the footprint once
/// loaded and after the windows, the peak, and the KL from files alone.
fn packed_runs(
    a: &Args,
    graph: &rlx_ir::Graph,
    params: &HashMap<String, Vec<f32>>,
    plans: &[(String, Plan)],
    tokenizer: &Path,
    report: &mut String,
) -> Result<()> {
    let root = a.out.join("packed");
    std::fs::create_dir_all(&root)?;
    let ids = text::tokens(tokenizer, &a.text.join("wiki.test.raw"), usize::MAX)?;
    let windows = text::windows(&ids, a.seq, a.eval)?;
    save(
        &root.join("windows.json"),
        &serde_json::to_string(&windows)?,
    )?;
    // The original's log-probabilities, once (f32 here only).
    let reference = root.join("reference.f32");
    if !reference.exists() {
        let mut c = Session::new(a.device).compile(graph.clone());
        for (n, d) in params {
            c.set_param(n, d);
        }
        let vocab = graph
            .shape(graph.outputs[0])
            .dims()
            .last()
            .map(|d| d.unwrap_static())
            .unwrap_or(0);
        let mut f = std::io::BufWriter::new(std::fs::File::create(&reference)?);
        for w in &windows {
            let x: Vec<f32> = w.iter().map(|&t| t as f32).collect();
            let mut l = c.run(&[("input_ids", &x)]).swap_remove(0);
            rlx_quantc::measure::log_softmax_rows(&mut l, vocab);
            for v in l {
                std::io::Write::write_all(&mut f, &v.to_le_bytes())?;
            }
        }
    }
    writeln!(
        report,
        "\n## Packed runs (weights never widened to f32)\n\nEach plan written as a GGUF (packed K-quants, f32 norms) and run from that file alone in its own process on {:?}: the matmuls read the packed bytes (`DequantMatMul`), the embedding rows are decoded on the host per token. Metal runs the fused GGUF GEMMs at every row count (`RLX_METAL_Q4K_GEMM_MAX_M`), so no matmul widens a weight into an f32 scratch; CPU runs the fused blocks (`RLX_GGUF_MATMUL_LEGACY=1`), not the f32 dequant cache. Footprint = macOS `footprint` (includes the GPU's unified memory).\n\n| Plan | file MB | footprint loaded MB | peak footprint MB | held-out KL (packed) |\n|---|---:|---:|---:|---:|",
        a.device
    )?;
    for (name, plan) in plans {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir)?;
        let (pg, man) = pack::packed_graph(graph, plan)?;
        let bytes = pack::packed_weights(plan, &man, params)?;
        pack::write_gguf(&dir.join("model.gguf"), &pg, &man, &bytes, params)?;
        save(
            &dir.join("graph.rlxmodel"),
            &rlx_ir::rlxmodel::to_text(&pg)?,
        )?;
        save(
            &dir.join("manifest.json"),
            &serde_json::to_string_pretty(&man)?,
        )?;
        let (r, peak) = run_child(a, &dir)?;
        let mbf = |v: &serde_json::Value| {
            v.as_f64()
                .map_or("–".to_string(), |b| format!("{:.0}", b / 1e6))
        };
        let size = std::fs::metadata(dir.join("model.gguf"))?.len() as f64 / 1e6;
        let line = format!(
            "| {name} | {size:.1} | {} | {:.0} | {:.5} |",
            mbf(&r["footprint_loaded"]),
            peak / 1e6,
            r["kl"].as_f64().unwrap_or(f64::NAN)
        );
        eprintln!("{line}");
        writeln!(report, "{line}")?;
    }
    Ok(())
}

/// Run `--run-packed dir` in a child under `/usr/bin/time -l`: its JSON line
/// and its peak footprint in bytes.
fn run_child(a: &Args, dir: &Path) -> Result<(serde_json::Value, f64)> {
    let exe = std::env::current_exe()?;
    let dev = match a.device {
        Device::Metal => "metal",
        _ => "cpu",
    };
    let out = std::process::Command::new("/usr/bin/time")
        .arg("-l")
        .arg(&exe)
        .args(["--run-packed"])
        .arg(dir)
        // Packed bytes only: the fused GGUF GEMMs at every row count on
        // Metal (no f32 dequant scratch), the fused blocks on CPU (no f32
        // dequant cache).
        .env("RLX_METAL_Q4K_GEMM_MAX_M", "1048576")
        .env("RLX_GGUF_MATMUL_LEGACY", "1")
        .args(["--device", dev, "--model", "-"])
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        bail!("packed run {} failed:\n{stderr}", dir.display());
    }
    let r: serde_json::Value = serde_json::from_str(stdout.lines().last().unwrap_or("{}"))?;
    let peak = stderr
        .lines()
        .find(|l| l.contains("peak memory footprint"))
        .and_then(|l| l.split_whitespace().next())
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(f64::NAN);
    Ok((r, peak))
}
