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

//! One measurement per process, printed as a JSON line (driven by
//! `scripts/deberta_bench.py`, which runs it under `/usr/bin/time` for memory).
//!
//! ```sh
//! # speed: load, first call (compile + run), warm forward passes at LEN tokens
//! # (`--batch N`: N sequences per call, for throughput)
//! cargo run -p rlx-deberta --release --example bench -- \
//!     --weights weights/embed/edgecoder-31m --device cpu --len 512 --iters 20
//! # precision: every text of a `scripts/deberta_reference.py` file vs HF f32
//! RLX_NUMBER_FORMAT=bf16 cargo run -p rlx-deberta --release --example bench -- \
//!     --weights weights/embed/edgecoder-31m --device cpu --ref /tmp/edgecoder-31m.ref.json
//! ```

use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use rlx_cli::{parse_device, req};
use rlx_deberta::{Attention, Deberta, Skew};

/// Long multilingual text the token ids are cut from; this bench and the HF
/// baseline (`scripts/deberta_bench_hf.py`) both tokenize it repeated and keep
/// the first `len` ids. The trailing space keeps repetitions separate words.
const BENCH_TEXT: &str = "The archive keeps letters, maps and ledgers from the harbour office, \
    sorted by year and by the ship that carried them. Архів зберігає листи, мапи та книги обліку \
    портової контори. El archivo guarda cartas, mapas y libros de cuentas de la oficina del puerto. \
    港の事務所の手紙、地図、帳簿が年ごとに保管されている。 ";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut weights, mut device, mut len, mut iters, mut reference) =
        (None, "cpu".to_string(), 128usize, 20usize, None);
    let mut attention = None;
    let mut skew = None;
    let mut batch = 1usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights = Some(req(&args, &mut i)?),
            "--device" => device = req(&args, &mut i)?,
            "--len" => len = req(&args, &mut i)?.parse()?,
            "--iters" => iters = req(&args, &mut i)?.parse()?,
            "--batch" => batch = req(&args, &mut i)?.parse()?,
            "--ref" => reference = Some(req(&args, &mut i)?),
            "--attention" => {
                let a = req(&args, &mut i)?;
                attention = Some(
                    Attention::parse(&a).ok_or_else(|| anyhow!("--attention fused|explicit"))?,
                );
            }
            "--skew" => {
                let a = req(&args, &mut i)?;
                skew = Some(Skew::parse(&a).ok_or_else(|| anyhow!("--skew reshape|gather"))?);
            }
            other => bail!("unknown flag {other}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required"))?;
    let format = rlx_ir::env::var("RLX_NUMBER_FORMAT").unwrap_or_else(|| "f32".into());

    let t0 = Instant::now();
    let mut model = Deberta::open(&weights, parse_device(&device)?)?;
    if let Some(a) = attention {
        model = model.with_attention(a);
    }
    if let Some(k) = skew {
        model = model.with_skew(k);
    }

    let load_s = t0.elapsed().as_secs_f64();

    if let Some(path) = reference {
        let attention = match attention {
            Some(a) => format!("{a:?}").to_lowercase(),
            None => "auto".into(),
        };
        return precision(&mut model, &path, &device, &format, &attention);
    }

    let mut reps = 1;
    let mut ids = model.tokenize(BENCH_TEXT)?;
    while ids.len() < len {
        reps *= 2;
        ids = model.tokenize(&BENCH_TEXT.repeat(reps))?;
    }
    ids.truncate(len);
    // `--batch N`: N copies through `hidden_states_batch` (one forward pass
    // when N and N·len fit the batch limits, which the bench raises to N).
    let seqs = vec![ids.clone(); batch];
    model = model
        .with_max_batch(batch)
        .with_batch_tokens(batch * rlx_deberta::padded_len(len));

    let t1 = Instant::now();
    let first = model.hidden_states_batch(&seqs)?;
    let first_s = t1.elapsed().as_secs_f64();
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let h = model.hidden_states_batch(&seqs)?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(h.len(), first.len());
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| times[((times.len() - 1) as f64 * p).round() as usize];
    let median = pct(0.5);
    println!(
        "{}",
        serde_json::json!({
            "impl": "rlx", "device": device, "format": format, "len": len,
            "attention": format!("{:?}", model.attention_for(len)).to_lowercase(),
            "skew": format!("{:?}", model.skew()).to_lowercase(),
            "padded_len": rlx_deberta::padded_len(len),
            "batch": batch,
            "load_s": load_s, "first_s": first_s,
            "median_ms": median, "p10_ms": pct(0.1), "p90_ms": pct(0.9),
            "tokens_per_s": (batch * len) as f64 / (median / 1e3),
        })
    );
    Ok(())
}

/// Error of every reference text against HF f32.
fn precision(
    model: &mut Deberta,
    path: &str,
    device: &str,
    format: &str,
    attention: &str,
) -> Result<()> {
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let h = model.dim();
    let (mut max_abs, mut min_cos, mut sum_abs, mut count, mut max_rel) =
        (0f32, 1f32, 0f64, 0usize, 0f32);
    for row in r["rows"].as_array().unwrap() {
        let ids: Vec<u32> = row["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want: Vec<f32> = row["hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let got = model.hidden_states(&ids)?;
        for (a, b) in got.chunks(h).zip(want.chunks(h)) {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            min_cos = min_cos.min(dot / (na * nb));
            let err = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt();
            max_rel = max_rel.max(err / nb);
            for (x, y) in a.iter().zip(b) {
                let d = (x - y).abs();
                max_abs = max_abs.max(d);
                sum_abs += d as f64;
                count += 1;
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "impl": "rlx", "device": device, "format": format, "attention": attention,
            "max_abs": max_abs, "mean_abs": sum_abs / count as f64,
            "min_token_cosine": min_cos, "max_token_rel_l2": max_rel,
        })
    );
    Ok(())
}
