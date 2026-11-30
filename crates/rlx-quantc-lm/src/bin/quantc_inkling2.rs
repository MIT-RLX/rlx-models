// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Inkling-2-Mini through the quantization compiler.
//!
//! 1. **Measure**, in phases that keep one model of ~19 GB resident: the
//!    teacher (`UD-Q8_K_XL`: BF16 linears, native NVFP4 banks) with every
//!    linear in a Q8_0 carrier and its banks as stored, then again with a
//!    group of banks carried at a time. Each item alone at the anchor code
//!    (the full menu on the sampled layers and non-layer items), the rest
//!    predicted; each tensor's stored code costs no KL. Resumable
//!    (`<out>/sens.json`).
//! 2. **Reference**: the first phase's log-probabilities on held-out windows
//!    (`<out>/reference.f32`; the carrier's Q8_0 linears are common to every
//!    file scored against it).
//! 3. Per stock GGUF (Unsloth's UD mixes): the compiled plan at the stock
//!    file's item bytes, written as that file with only the items re-encoded
//!    from the teacher (`<out>/compiled@<stock>.gguf`), so every other
//!    tensor — embedding, norms, the f32-served attention projections — is the
//!    stock file's own. Both files run as they are and are scored on the
//!    held-out windows.
//!
//! ```sh
//! cargo run -p rlx-quantc-lm --release --features metal --bin quantc-inkling2 -- \
//!     --model <Inkling-2-Mini-UD-Q8_K_XL.gguf> --text <wikitext-2-raw dir> \
//!     --out <dir> --stock <UD-Q2_K_XL.gguf>,<UD-Q3_K_XL.gguf>
//! ```

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_inkling::inkling2::{Inkling2Model, Inkling2Options, Inkling2Source};
use rlx_quantc::{Budget, Code, Item, Measurements, Plan, Scorer, Target};
use rlx_quantc_lm::inkling::{self, InklingModel};
use rlx_quantc_lm::text;
use rlx_runtime::Device;

struct Args {
    model: PathBuf,
    stock: Vec<PathBuf>,
    text: PathBuf,
    out: PathBuf,
    device: Device,
    seq: usize,
    cal: usize,
    eval: usize,
    anchor: Code,
    fallback: Code,
    menu: Vec<Code>,
    sample: Vec<usize>,
    group: usize,
    min_weights: u64,
    bank_codes: Vec<Code>,
    imatrix_windows: usize,
    list: bool,
}

fn args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::new(),
        stock: Vec::new(),
        text: PathBuf::new(),
        out: PathBuf::from("quantc-inkling2"),
        device: Device::Metal,
        seq: 128,
        cal: 4,
        eval: 8,
        anchor: "Q3_K".parse()?,
        fallback: "Q4_0".parse()?,
        // The 32/64-block codes for rows no 256-block code divides (the
        // 1152-wide down banks, the 64-wide loop controllers).
        menu: Code::parse_menu(
            "IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS,IQ2_S,Q2_K,IQ3_XXS,IQ3_S,Q3_K,IQ4_XS,Q4_K,Q5_K,Q6_K,Q8_0,\
             Q2_0,Q4_0,Q5_0,IQ4_NL,MXFP4",
        )?,
        sample: vec![2, 12, 21],
        group: 8,
        // The router and the loop controllers (≤ 0.3M weights each, 0.1% of
        // the model together) stay as each file stores them.
        min_weights: 1 << 20,
        // Measured on every bank (where they divide the rows), not predicted:
        // the low-bit codes a small plan spends most of its bytes on.
        bank_codes: Code::parse_menu("IQ1_S,IQ2_XXS,IQ2_S,Q2_0,MXFP4")?,
        imatrix_windows: 16,
        list: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--model" => a.model = v()?.into(),
            "--stock" => a.stock = v()?.split(',').map(PathBuf::from).collect(),
            "--text" => a.text = v()?.into(),
            "--out" => a.out = v()?.into(),
            "--seq" => a.seq = v()?.parse()?,
            "--cal" => a.cal = v()?.parse()?,
            "--eval" => a.eval = v()?.parse()?,
            "--anchor" => a.anchor = v()?.parse()?,
            "--fallback" => a.fallback = v()?.parse()?,
            "--menu" => a.menu = Code::parse_menu(&v()?)?,
            "--group" => a.group = v()?.parse()?,
            "--min-weights" => a.min_weights = v()?.parse()?,
            "--bank-codes" => a.bank_codes = Code::parse_menu(&v()?)?,
            "--imatrix-windows" => a.imatrix_windows = v()?.parse()?,
            "--sample" => {
                a.sample = v()?
                    .split(',')
                    .map(|s| s.trim().parse())
                    .collect::<Result<_, _>>()?
            }
            "--device" => {
                a.device = match v()?.as_str() {
                    "cpu" => Device::Cpu,
                    "metal" => Device::Metal,
                    d => bail!("unknown device {d} (cpu|metal)"),
                }
            }
            "--list" => a.list = true,
            _ => bail!("unknown argument {k}"),
        }
    }
    if a.model.as_os_str().is_empty() {
        bail!("--model <teacher .gguf> is required");
    }
    Ok(a)
}

fn save(path: &Path, s: &str) -> Result<()> {
    std::fs::write(path, s).with_context(|| path.display().to_string())
}

fn gb(bits: u64) -> f64 {
    bits as f64 / 8e9
}

fn is_bank(i: &Item) -> bool {
    i.param.ends_with("_exps.weight")
}

/// The teacher with its linears and `banks` carried in Q8_0.
fn carried_model(
    a: &Args,
    opts: &Inkling2Options,
    banks: HashSet<String>,
) -> Result<Inkling2Model> {
    let src = Inkling2Source::open(&a.model)?
        .with_carrier(Some(rlx_gguf::GgmlType::Q8_0))
        .with_carried_banks(Some(banks));
    Inkling2Model::from_source(src, opts.clone())
}

/// Code → share of `weights`, largest first.
fn hist(codes: Vec<(String, u64)>, weights: u64) -> String {
    let mut h: Vec<(String, u64)> = Vec::new();
    for (c, w) in codes {
        match h.iter_mut().find(|(k, _)| *k == c) {
            Some((_, n)) => *n += w,
            None => h.push((c, w)),
        }
    }
    h.sort_by_key(|(_, w)| std::cmp::Reverse(*w));
    h.iter()
        .map(|(c, w)| format!("{c} {:.0}%", 100.0 * *w as f64 / weights as f64))
        .collect::<Vec<_>>()
        .join(", ")
}

// Decoded f32 weights are freed after loading; macOS malloc would keep them.
#[global_allocator]
static ALLOC: rlx_runtime::LargeUnmapAlloc = rlx_runtime::LargeUnmapAlloc;

fn main() -> Result<()> {
    let a = args()?;
    std::fs::create_dir_all(&a.out)?;
    let tokenizer = a
        .model
        .parent()
        .map(|d| d.join("tokenizer.json"))
        .context("model path has no directory")?;
    let opts = Inkling2Options {
        device: a.device,
        context: a.seq.max(256),
        prefill_chunk: a.seq,
        ..Default::default()
    };
    let ids = text::tokens(&tokenizer, &a.text.join("wiki.train.raw"), 2 << 20)?;
    let cal = text::windows(&ids, a.seq, a.cal)?;
    let ids = text::tokens(&tokenizer, &a.text.join("wiki.test.raw"), usize::MAX)?;
    let eval = text::windows(&ids, a.seq, a.eval)?;

    // ── importance matrix (as llama-imatrix), once ──────────────────────
    let imatrix_path = a.out.join("imatrix.bin");
    if !imatrix_path.exists() {
        let t = Instant::now();
        let ids = text::tokens(&tokenizer, &a.text.join("wiki.train.raw"), 4 << 20)?;
        let windows = text::windows(&ids, a.seq, a.imatrix_windows)?;
        let src = Inkling2Source::open(&a.model)?
            .with_carrier(Some(rlx_gguf::GgmlType::Q8_0))
            .with_carried_banks(Some(HashSet::new()));
        inkling::collect_imatrix(src, &opts, &windows)?.save(&imatrix_path)?;
        eprintln!(
            "imatrix on {} windows in {:.0}s",
            windows.len(),
            t.elapsed().as_secs_f64()
        );
    }
    let imatrix = std::sync::Arc::new(rlx_quantc::Imatrix::load(&imatrix_path)?);

    // ── phase 0: linears carried, banks as stored ──────────────────────
    let t0 = Instant::now();
    let mut im = InklingModel::new(carried_model(&a, &opts, HashSet::new())?, cal.clone())?;
    im.imatrix = Some(imatrix.clone());
    im.warm()?;
    eprintln!("phase 0 compiled in {:.0}s", t0.elapsed().as_secs_f64());
    let mut items = inkling::items(&im.model)?;
    items.retain(|i| i.weights() >= a.min_weights);
    let stored: Vec<inkling::Stored> = items
        .iter()
        .map(|i| inkling::stored(im.model.source(), &i.param))
        .collect::<Result<_>>()?;
    let weights: u64 = items.iter().map(|i| i.weights()).sum();
    eprintln!(
        "{} items ({} banks), {:.2}B weights, {:.2} GB as stored",
        items.len(),
        items.iter().filter(|i| is_bank(i)).count(),
        weights as f64 / 1e9,
        stored.iter().map(|s| s.bytes as f64).sum::<f64>() / 1e9
    );
    if a.list {
        for (i, s) in items.iter().zip(&stored) {
            println!("{}\t{:?}\t{}\t{}", i.name, i.shape, s.dtype, s.bytes);
        }
        return Ok(());
    }
    let reference = a.out.join("reference.f32");
    if !reference.exists() {
        let t = Instant::now();
        inkling::save_reference(&mut im.model, &eval, &reference)?;
        eprintln!(
            "reference on {} windows in {:.0}s",
            eval.len(),
            t.elapsed().as_secs_f64()
        );
    }

    // ── measure (resumable) ─────────────────────────────────────────────
    let sens_path = a.out.join("sens.json");
    let mut sens = match std::fs::read_to_string(&sens_path) {
        Ok(s) => Measurements::from_json(&s)?,
        Err(_) => Measurements::default(),
    };
    sens.records.retain(|r| !r.predicted);
    // Codes measured before the imatrix (and before rlx-gguf's encoders
    // matched llama.cpp's) used other encoders: measure them again.
    let weighted_flag = a.out.join("sens.imatrix2");
    if !weighted_flag.exists() {
        sens.records.retain(|r| !r.code.takes_importance());
        save(&sens_path, &sens.to_json())?;
        save(&weighted_flag, "weighted records use imatrix.bin\n")?;
    }
    let menu_of = |i: &Item| -> Vec<Code> {
        if inkling::layer(&i.param).is_none_or(|l| a.sample.contains(&l)) {
            return a.menu.clone();
        }
        let mut m = vec![if i.bits(a.anchor).is_some() {
            a.anchor
        } else {
            a.fallback
        }];
        if is_bank(i) {
            m.extend(a.bank_codes.iter().copied());
        }
        m
    };
    let todo = |sens: &Measurements, i: &Item| {
        menu_of(i)
            .iter()
            .any(|&c| i.bits(c).is_some() && sens.get(&i.name, c).is_none())
    };
    let t0 = Instant::now();
    let measure = |im: InklingModel, which: &[&Item], sens: &mut Measurements| -> Result<()> {
        let mut scorer = Scorer::new(im)?;
        for it in which {
            scorer.measure_into(sens, std::slice::from_ref(*it), &menu_of(it), |r, all| {
                eprintln!("  {:<40} {:<7} KL {:.6}", r.item, r.code, r.kl);
                let _ = save(&sens_path, &all.to_json());
            })?;
            eprintln!("[{}] {:.0}s", it.name, t0.elapsed().as_secs_f64());
        }
        Ok(())
    };
    let linears: Vec<&Item> = items
        .iter()
        .filter(|i| !is_bank(i) && todo(&sens, i))
        .collect();
    measure(im, &linears, &mut sens)?;
    let banks: Vec<&Item> = items
        .iter()
        .filter(|i| is_bank(i) && todo(&sens, i))
        .collect();
    for group in banks.chunks(a.group.max(1)) {
        let keys: HashSet<String> = group.iter().map(|i| i.param.clone()).collect();
        let t = Instant::now();
        let mut im = InklingModel::new(carried_model(&a, &opts, keys)?, cal.clone())?;
        im.imatrix = Some(imatrix.clone());
        im.warm()?;
        eprintln!(
            "bank phase ({} banks) compiled in {:.0}s",
            group.len(),
            t.elapsed().as_secs_f64()
        );
        measure(im, group, &mut sens)?;
    }
    for (it, s) in items.iter().zip(&stored) {
        sens.keep(it, Code(s.dtype))?;
    }
    let n = sens.predict(&items, &a.menu, a.anchor, |i| inkling::role(&i.param))
        + sens.predict(&items, &a.menu, a.fallback, |i| inkling::role(&i.param));
    eprintln!("{n} options predicted");
    save(&sens_path, &sens.to_json())?;

    // ── plans, written as GGUFs and scored ──────────────────────────────
    let teacher = Inkling2Source::open(&a.model)?;
    let disk = Target::disk();
    let mut report = String::new();
    writeln!(
        report,
        "# Inkling-2-Mini quantization compiler\n\nTeacher `{}`, {} items ({:.2}B weights: the linears of at least {} weights read through `lin`, and the expert banks; the embedding, the router, the loop controllers and the f32-served attention projections are not items and stay as each stock file stores them). Calibration {}×{} tokens of WikiText-2 train: the full menu on layers {:?} and non-layer items, anchor {} (or {} where it does not divide the rows) elsewhere, the rest predicted. IQ codes encoded with an importance matrix from {}×{} train tokens (as llama-imatrix). Held out {}×{} of test against the teacher with Q8_0-carried linears. KL = mean per-position KL(teacher ‖ file), nats.\n",
        a.model.display(),
        items.len(),
        weights as f64 / 1e9,
        a.min_weights,
        a.cal,
        a.seq,
        a.sample,
        a.anchor,
        a.fallback,
        a.imatrix_windows,
        a.seq,
        a.eval,
        a.seq
    )?;
    writeln!(
        report,
        "| File | file GB | items GB | items bits/weight | predicted KL | held-out KL | item codes |\n|---|---:|---:|---:|---:|---:|---|"
    )?;
    let score = |path: &Path| -> Result<f64> {
        let t = Instant::now();
        let mut m = Inkling2Model::open(path, opts.clone())?;
        let kl = inkling::kl_vs_reference(&mut m, &eval, &reference)?;
        eprintln!(
            "{}: KL {kl:.5} in {:.0}s",
            path.display(),
            t.elapsed().as_secs_f64()
        );
        Ok(kl)
    };
    let size = |p: &Path| std::fs::metadata(p).map_or(0.0, |m| m.len() as f64 / 1e9);
    let mut ratios = Vec::new();
    for path in &a.stock {
        let stock = Inkling2Source::open(path)?;
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let st: Vec<inkling::Stored> = items
            .iter()
            .map(|i| inkling::stored(&stock, &i.param))
            .collect::<Result<_>>()?;
        let bits: u64 = st.iter().map(|s| s.bytes as u64 * 8).sum();
        let kl_stock = score(path)?;
        let codes = items
            .iter()
            .zip(&st)
            .map(|(i, s)| (s.dtype.name().to_string(), i.weights()))
            .collect();
        let l = format!(
            "| {name} | {:.2} | {:.2} | {:.3} | – | {kl_stock:.5} | {} |",
            size(path),
            gb(bits),
            bits as f64 / weights as f64,
            hist(codes, weights)
        );
        eprintln!("{l}");
        writeln!(report, "{l}")?;

        let plan = Plan::allocate(&items, &sens, &disk, Budget::Cost(bits as f64))?;
        let cname = format!("compiled@{name}");
        save(&a.out.join(format!("plan_{cname}.json")), &plan.to_json())?;
        let out = a.out.join(format!("{cname}.gguf"));
        let t = Instant::now();
        inkling::write_plan_gguf(&stock, &teacher, &plan, Some(&imatrix), &out)?;
        eprintln!(
            "wrote {} in {:.0}s",
            out.display(),
            t.elapsed().as_secs_f64()
        );
        let kl = score(&out)?;
        let codes = plan
            .choices
            .iter()
            .map(|c| (c.code.name().to_string(), c.item.weights()))
            .collect();
        let l = format!(
            "| {cname} | {:.2} | {:.2} | {:.3} | {:.5} | {kl:.5} | {} |",
            size(&out),
            gb(plan.bits()),
            plan.bits_per_weight(),
            plan.predicted_kl,
            hist(codes, weights)
        );
        eprintln!("{l}");
        writeln!(report, "{l}")?;
        ratios.push((name, kl_stock / kl));
        save(&a.out.join("report.md"), &report)?;
    }
    writeln!(report)?;
    for (name, r) in &ratios {
        writeln!(
            report,
            "- At {name}'s item bytes: compiled KL is {}.",
            rlx_quantc_lm::ratio_words(*r)
        )?;
    }
    save(&a.out.join("report.md"), &report)?;
    print!("{report}");
    Ok(())
}
