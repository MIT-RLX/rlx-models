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

//! EdgeCoder-Multilingual-61M and EdgeCoder-31M, the two ways their cards
//! suggest using a base RTD encoder without fine-tuning it:
//!
//! 1. **Features.** Mean-pooled last hidden states of a few labelled
//!    sentences per topic make one centroid each; a query takes the topic of
//!    the nearest centroid (cosine). Raw vectors share one large direction
//!    (every cosine is about 0.97), so each dimension is first standardized
//!    with the examples' mean and spread. On this data that gets every query
//!    right with both models; raw vectors miss one, centring alone two (the
//!    same in `transformers`). The 61M is multilingual, so German,
//!    French, Spanish and Russian queries are classified against English
//!    examples; the 31M is English-only and skips them.
//! 2. **Replaced-token detection** (the 61M's `rtd_head`): each token's
//!    probability of having been swapped in, on sentences with one wrong
//!    word. The wrong word scores highest, though well under 0.5 (about
//!    0.2-0.3): the head was trained on its generator's replacements, which
//!    are subtler. The 31M ships no RTD head.
//!
//! ```sh
//! just fetch-edgecoder multilingual-61m      # and/or 31m
//! cargo run -p rlx-deberta --release --example edgecoder -- \
//!     --weights weights/embed/edgecoder-multilingual-61m [--device metal] [--json]
//! ```
//!
//! `--json` prints one summary line instead (the browser self-test compares
//! the page's against it: `just edgecoder-web-selftest`).
//!
//! The data (`examples/edgecoder.json`) is shared with the browser page
//! `crates/rlx-models-web/web/edgecoder.html`, which does the same.

use anyhow::{Context, Result, bail};
use rlx_deberta::Deberta;
use serde_json::{Value, json};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (n(a) * n(b)).max(1e-12)
}

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / n).collect()
}

fn average(vs: &[&Vec<f32>]) -> Vec<f32> {
    let mut c = vec![0f32; vs[0].len()];
    for v in vs {
        for (a, b) in c.iter_mut().zip(v.iter()) {
            *a += b / vs.len() as f32;
        }
    }
    c
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let Some(weights) = flag("--weights") else {
        bail!("usage: edgecoder --weights <EdgeCoder dir> [--device cpu|metal|…]");
    };
    let device = rlx_cli::parse_device(&flag("--device").unwrap_or_else(|| "cpu".into()))?;
    let as_json = args.iter().any(|a| a == "--json");
    // Lines for people; `--json` prints only the summary.
    let say = |s: String| {
        if !as_json {
            println!("{s}");
        }
    };
    let data: Value = serde_json::from_str(include_str!("edgecoder.json"))?;
    let mut m = Deberta::open(&weights, device)?;
    let multilingual = m.config().vocab_size > 200_000;
    say(format!(
        "{weights}: {} layers, hidden {}, vocab {} ({})",
        m.config().num_hidden_layers,
        m.config().hidden_size,
        m.config().vocab_size,
        if multilingual {
            "multilingual"
        } else {
            "English"
        }
    ));

    // 1. Nearest-centroid topics, on vectors standardized per dimension.
    let topics = data["topics"].as_object().context("topics")?;
    let queries: Vec<&Value> = data["queries"]
        .as_array()
        .context("queries")?
        .iter()
        .filter(|q| multilingual || !q["multilingual"].as_bool().unwrap_or(false))
        .collect();
    // Every sentence in one call: each batch shape compiles its own graph,
    // which costs far more than running it.
    let mut names = Vec::new();
    let mut texts: Vec<&str> = Vec::new();
    let mut sizes = Vec::new();
    for (name, examples) in topics {
        let ex = examples.as_array().context("topic examples")?;
        names.push(name.as_str());
        sizes.push(ex.len());
        texts.extend(ex.iter().filter_map(Value::as_str));
    }
    texts.extend(queries.iter().filter_map(|q| q["text"].as_str()));
    let mut vecs = m.embed_texts(&texts)?.into_iter();
    let groups: Vec<Vec<Vec<f32>>> = sizes
        .iter()
        .map(|&n| vecs.by_ref().take(n).collect())
        .collect();
    let query_vecs: Vec<Vec<f32>> = vecs.collect();
    let all: Vec<&Vec<f32>> = groups.iter().flatten().collect();
    let mean = average(&all);
    let spread: Vec<f32> = (0..mean.len())
        .map(|d| {
            let var = all.iter().map(|v| (v[d] - mean[d]).powi(2)).sum::<f32>() / all.len() as f32;
            var.sqrt() + 1e-6
        })
        .collect();
    let centred =
        |v: &[f32]| -> Vec<f32> { (0..v.len()).map(|d| (v[d] - mean[d]) / spread[d]).collect() };
    let centroids: Vec<Vec<f32>> = groups
        .iter()
        .map(|g| {
            let unit: Vec<Vec<f32>> = g.iter().map(|v| unit(&centred(v))).collect();
            average(&unit.iter().collect::<Vec<_>>())
        })
        .collect();
    let mut right = 0;
    let (mut picked, mut best_sims) = (Vec::new(), Vec::new());
    say(format!(
        "\ntopic by nearest centroid ({} examples each):",
        all.len() / names.len()
    ));
    for (q, v) in queries.iter().zip(query_vecs) {
        let v = centred(&v);
        let sims: Vec<f32> = centroids.iter().map(|c| cosine(&v, c)).collect();
        let best = (0..sims.len())
            .max_by(|&a, &b| sims[a].total_cmp(&sims[b]))
            .unwrap_or(0);
        let want = q["topic"].as_str().unwrap_or("");
        right += usize::from(names[best] == want);
        picked.push(names[best]);
        best_sims.push(sims[best]);
        say(format!(
            "  {:<4} {:<10} {:+.3}  {}",
            if names[best] == want { "ok" } else { "MISS" },
            names[best],
            sims[best],
            q["text"].as_str().unwrap_or("")
        ));
    }
    say(format!("  {right}/{} right", queries.len()));
    let mut replaced = Vec::new();

    // 2. Replaced tokens.
    let rtd_texts = if m.has_rtd_head() {
        say("\nreplaced-token probability per token (highest in brackets):".into());
        data["replaced"].as_array().context("replaced")?.clone()
    } else {
        say("\nno rtd_head in this checkpoint (EdgeCoder-31M ships none): skipping RTD".into());
        Vec::new()
    };
    let all_ids = rtd_texts
        .iter()
        .map(|t| m.tokenize(t.as_str().unwrap_or("")))
        .collect::<Result<Vec<_>>>()?;
    let all_logits = if all_ids.is_empty() {
        Vec::new()
    } else {
        m.replaced_token_logits_batch(&all_ids)?
    };
    for (ids, logits) in all_ids.iter().zip(&all_logits) {
        // Without [CLS] and [SEP].
        let inner = 1..ids.len() - 1;
        let p: Vec<f32> = logits[inner.clone()]
            .iter()
            .map(|l| 1.0 / (1.0 + (-l).exp()))
            .collect();
        let top = (0..p.len())
            .max_by(|&a, &b| p[a].total_cmp(&p[b]))
            .unwrap_or(0);
        let mut line = String::new();
        let mut top_word = String::new();
        for (k, &id) in ids[inner].iter().enumerate() {
            let piece = m
                .token_text(id)
                .unwrap_or_default()
                .replace('\u{2581}', " ");
            if k == top {
                let word = piece.trim_start();
                top_word = word.to_string();
                line.push_str(&piece[..piece.len() - word.len()]);
                line.push_str(&format!("[{word} {:.2}]", p[k]));
            } else {
                line.push_str(&piece);
            }
        }
        let rest = p
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != top)
            .map(|(_, &x)| x)
            .fold(0f32, f32::max);
        say(format!("  {}   (next highest {rest:.2})", line.trim()));
        replaced.push(json!([top_word, p[top]]));
    }
    if as_json {
        println!(
            "{}",
            json!({"right": right, "total": queries.len(), "topics": picked,
                   "sims": best_sims, "rtd": replaced})
        );
    }
    Ok(())
}
