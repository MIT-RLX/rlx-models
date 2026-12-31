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

//! False-table check (`table_verify.json`): a logistic model over features of
//! every block the layout step calls a table. A block it rejects gets its best
//! other class, so it is written as text, a list and so on.

use crate::imgproc::Gray;
use crate::order::Rect;
use crate::text::is_space;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
struct ModelJson {
    features: Vec<String>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    weights: Vec<f64>,
    bias: f64,
    threshold: f64,
}

/// The weight set for pages read by OCR (the file's `layer` set is for PDF
/// text layers, which this crate does not read).
pub struct TableVerifier {
    m: ModelJson,
}

/// What the check knows about one table block.
pub struct Candidate<'a> {
    /// The block's line boxes and texts.
    pub boxes: &'a [Rect],
    pub texts: &'a [&'a str],
    /// All line boxes of the page.
    pub page_boxes: &'a [Rect],
    /// Summed class logits of the block.
    pub class_logits: &'a [f32],
    /// The table as it would be written.
    pub html: &'a str,
    /// Table blocks on the page.
    pub n_tables: usize,
    /// The order model's table heads were plausible here.
    pub heads_ok: bool,
    /// The table was read by the relation model.
    pub from_relations: bool,
}

/// `np.median` in f64.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => v[n / 2],
        _ => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn std_dev(v: &[f64]) -> f64 {
    let m = mean(v);
    mean(&v.iter().map(|x| (x - m) * (x - m)).collect::<Vec<_>>()).sqrt()
}

/// `v` or 1.0 when it is 0 (Python's `v or 1.0`).
fn or_one(v: f64) -> f64 {
    if v == 0.0 { 1.0 } else { v }
}

/// Rows of cell texts from the HTML this crate writes; a column span adds
/// empty cells.
fn parse_table(html: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for r in html.split("<tr>").skip(1) {
        let r = r.split("</tr>").next().unwrap_or("");
        let mut cells = Vec::new();
        let mut rest = r;
        while let Some(i) = rest.find("<t") {
            let Some(gt) = rest[i..].find('>') else { break };
            let (attr, body) = (&rest[i..i + gt], &rest[i + gt + 1..]);
            let Some(end) = body.find("</t") else { break };
            let span = attr
                .split_once("colspan=\"")
                .and_then(|(_, v)| v.split('"').next()?.parse().ok())
                .unwrap_or(1usize);
            let text = body[..end]
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
            cells.push(text.trim().to_string());
            cells.extend((1..span).map(|_| String::new()));
            rest = &body[end + 3..];
        }
        rows.push(cells);
    }
    rows
}

/// `^[\s$€£¥%()+\-–.,:/0-9]+$`
fn is_numeric(t: &str) -> bool {
    !t.is_empty()
        && t.chars()
            .all(|c| is_space(c) || c.is_ascii_digit() || "$€£¥%()+-–.,:/".contains(c))
}

/// Math tokens: a dollar sign, a LaTeX command, or an operator.
fn math_tokens(t: &str) -> usize {
    let c: Vec<char> = t.chars().collect();
    (0..c.len())
        .filter(|&i| {
            "$=+×÷±∑∫√∞≤≥≠≈^_{}".contains(c[i])
                || (c[i] == '\\' && c.get(i + 1).is_some_and(char::is_ascii_alphabetic))
        })
        .count()
}

/// Per line of pixels: whether a run of `len` ink pixels survives an opening
/// whose border counts as ink.
fn any_run(px: impl Iterator<Item = bool>, n: usize, len: usize) -> bool {
    let (a, b) = (len / 2, len - 1 - len / 2);
    let (mut run, mut lead, mut best) = (0, 0, 0);
    for (i, on) in px.enumerate() {
        run = if on { run + 1 } else { 0 };
        if run == i + 1 {
            lead = run;
        }
        best = best.max(run);
    }
    // `run` is now the run that reaches the end.
    lead == n || (b < n && lead > b) || (a < n && run > a) || best >= len
}

/// Shares of the block's height (width) with long horizontal (vertical) strokes.
fn ruling(gray: &Gray, b: [f64; 4]) -> (f64, f64) {
    let lim = |v: f64, hi: usize| v.clamp(0.0, hi as f64) as usize;
    let (x0, y0) = (lim(b[0] - 4.0, gray.width), lim(b[1] - 4.0, gray.height));
    let (x1, y1) = (lim(b[2] + 4.0, gray.width), lim(b[3] + 4.0, gray.height));
    if x1 < x0 + 4 || y1 < y0 + 4 {
        return (0.0, 0.0);
    }
    let c = gray.crop(x0, y0, x1, y1);
    let mut hist = [0usize; 256];
    c.data.iter().for_each(|&v| hist[v as usize] += 1);
    let at = |k: usize| {
        let mut acc = 0;
        hist.iter()
            .position(|&h| {
                acc += h;
                acc > k
            })
            .unwrap_or(255)
    };
    let n = c.data.len();
    let med = (at((n - 1) / 2) + at(n / 2)) / 2;
    let thr = (med as i64 - 30).clamp(0, 160) as u8;
    let (w, h) = (c.width, c.height);
    let (lw, lh) = ((w / 3).max(8), (h / 3).max(8));
    let rows = (0..h)
        .filter(|&y| any_run(c.row(y).iter().map(|&v| v < thr), w, lw))
        .count();
    let cols = (0..w)
        .filter(|&x| any_run((0..h).map(|y| c.at(x, y) < thr), h, lh))
        .count();
    (rows as f64 / h as f64, cols as f64 / w as f64)
}

type Features = HashMap<String, f64>;

/// Line geometry inside the block.
fn alignment(b: &[[f64; 4]], f: &mut Features) {
    let n = b.len();
    let h = or_one(median(b.iter().map(|r| r[3] - r[1]).collect()));
    let cy = |i: usize| (b[i][1] + b[i][3]) / 2.0;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| cy(i).total_cmp(&cy(j)));
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match rows.last_mut() {
            Some(r)
                if (cy(i) - r.iter().map(|&j| cy(j)).sum::<f64>() / r.len() as f64).abs()
                    < 0.5 * h =>
            {
                r.push(i);
            }
            _ => rows.push(vec![i]),
        }
    }
    let mut gaps = Vec::new();
    for r in &rows {
        let mut r = r.clone();
        r.sort_by(|&i, &j| b[i][0].total_cmp(&b[j][0]));
        gaps.extend(r.windows(2).map(|w| (b[w[1]][0] - b[w[0]][2]) / h));
    }
    let edges = |k: usize| {
        let mut v: Vec<f64> = b.iter().map(|r| r[k]).collect();
        v.sort_by(f64::total_cmp);
        1 + v.windows(2).filter(|w| w[1] - w[0] > 0.5 * h).count()
    };
    let widths: Vec<f64> = b.iter().map(|r| r[2] - r[0]).collect();
    let span = b.iter().map(|r| r[2]).fold(f64::NEG_INFINITY, f64::max)
        - b.iter().map(|r| r[0]).fold(f64::INFINITY, f64::min);
    let multi = rows.iter().filter(|r| r.len() >= 2).count();
    let abs: Vec<f64> = gaps.iter().map(|g| g.abs()).collect();
    let nf = n.max(1) as f64;
    let mut set = |k: &str, v: f64| f.insert(k.into(), v);
    set("g_rows", (rows.len() as f64).ln_1p());
    set("g_lines_row", n as f64 / rows.len().max(1) as f64);
    set("g_multi_rows", multi as f64 / rows.len().max(1) as f64);
    set(
        "g_gap",
        if gaps.is_empty() {
            0.0
        } else {
            median(gaps.clone()).max(0.0).ln_1p()
        },
    );
    set(
        "g_gap_cv",
        if gaps.len() > 1 {
            std_dev(&gaps) / mean(&abs).max(1e-6)
        } else {
            0.0
        },
    );
    set("g_left_edges", edges(0) as f64 / nf);
    set("g_right_edges", edges(2) as f64 / nf);
    set("g_width_cv", std_dev(&widths) / mean(&widths).max(1e-6));
    set(
        "g_wide_lines",
        widths.iter().filter(|&&w| w > 0.6 * span).count() as f64 / nf,
    );
}

fn features(c: &Candidate<'_>, gray: &Gray) -> Features {
    let f64s = |b: &Rect| b.map(f64::from);
    let b: Vec<[f64; 4]> = c.boxes.iter().map(f64s).collect();
    let (pw, ph) = (gray.width as f64, gray.height as f64);
    let idx: Vec<usize> = (0..b.len()).collect();
    let bb = f64s(&crate::layout::union(c.boxes, &idx));
    let hts: Vec<f64> = b.iter().map(|r| r[3] - r[1]).collect();
    let page_h = or_one(median(
        c.page_boxes
            .iter()
            .map(|r| f64::from(r[3] - r[1]))
            .collect(),
    ));
    let rows = parse_table(c.html);
    let ncol: Vec<f64> = if rows.is_empty() {
        vec![0.0]
    } else {
        rows.iter().map(|r| r.len() as f64).collect()
    };
    let maxc = ncol.iter().copied().fold(0.0, f64::max);
    let n_cells: usize = rows.iter().map(Vec::len).sum();
    let full: Vec<&String> = rows.iter().flatten().filter(|c| !c.is_empty()).collect();
    let texts: Vec<&str> = c.texts.iter().map(|t| t.trim()).collect();
    let all = texts.join(" ");
    let nr = rows.len() as f64;
    let kv = if maxc == 2.0 {
        let ok = |r: &&Vec<String>| {
            matches!(r.as_slice(), [k, v] if !k.is_empty() && !v.is_empty()
                && (k.ends_with(':') || (k.chars().count() <= 40 && !is_numeric(k))))
        };
        rows.iter().filter(ok).count() as f64 / nr
    } else {
        0.0
    };
    let share = |p: &dyn Fn(&str) -> bool| {
        texts.iter().filter(|t| p(t)).count() as f64 / texts.len().max(1) as f64
    };
    let words: Vec<f64> = full
        .iter()
        .map(|c| c.split_whitespace().count() as f64)
        .collect();
    let chars: Vec<f64> = texts.iter().map(|t| t.chars().count() as f64).collect();
    let (rule_h, rule_v) = ruling(gray, bb);
    let mut f = Features::new();
    let mut set = |k: &str, v: f64| f.insert(k.into(), v);
    set("lines", (b.len() as f64).ln_1p());
    set("rows", nr.ln_1p());
    set("cols", median(ncol).ln_1p());
    set("maxcols", maxc.ln_1p());
    set("cells", (n_cells as f64).ln_1p());
    set("rows_le3", f64::from(rows.len() <= 3));
    set("cols_2", f64::from(maxc == 2.0));
    set("fill", full.len() as f64 / (nr * maxc).max(1.0));
    set("words_cell", mean(&words).ln_1p());
    set(
        "num_cells",
        full.iter().filter(|c| is_numeric(c)).count() as f64 / full.len().max(1) as f64,
    );
    set("kv2", kv);
    set(
        "math_tok",
        math_tokens(&all) as f64 / all.split_whitespace().count().max(1) as f64,
    );
    set("whole_math", share(&crate::layout::whole_math));
    set(
        "sent_end",
        share(&|t| t.ends_with(['.', '!', '?', '。', '！', '？'])),
    );
    set("chars_line", mean(&chars).ln_1p());
    set("lh_cv", std_dev(&hts) / mean(&hts).max(1e-6));
    set("lh_rel", median(hts) / page_h);
    set(
        "area",
        (bb[2] - bb[0]) * (bb[3] - bb[1]) / (pw * ph).max(1.0),
    );
    set("width", (bb[2] - bb[0]) / pw.max(1.0));
    set("tables_page", (c.n_tables as f64).ln_1p());
    set("rule_h", rule_h);
    set("rule_v", rule_v);
    set("heads_ok", f64::from(c.heads_ok));
    set("tsr", f64::from(c.from_relations));
    let z: Vec<f64> = c.class_logits.iter().map(|&v| f64::from(v)).collect();
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
    for (k, v) in z.iter().enumerate() {
        set(&format!("cls_{k}"), (v - top).exp() / sum);
    }
    alignment(&b, &mut f);
    f
}

impl TableVerifier {
    pub fn load(path: &Path) -> Result<Self> {
        let m: ModelJson = serde_json::from_str(&std::fs::read_to_string(path)?)
            .with_context(|| format!("reading {}", path.display()))?;
        let n = m.features.len();
        if [m.mean.len(), m.scale.len(), m.weights.len()] != [n; 3] {
            bail!("{}: {n} features, other weight counts", path.display());
        }
        Ok(Self { m })
    }

    /// The probability that a table block is no table.
    pub fn p_false(&self, c: &Candidate<'_>, gray: &Gray) -> Result<f64> {
        let f = features(c, gray);
        let m = &self.m;
        let mut z = m.bias;
        for (i, name) in m.features.iter().enumerate() {
            let v = *f
                .get(name)
                .with_context(|| format!("table_verify: unknown feature {name}"))?;
            let v = if v.is_nan() { 0.0 } else { v };
            z += (v - m.mean[i]) / m.scale[i] * m.weights[i];
        }
        Ok(1.0 / (1.0 + (-z.clamp(-50.0, 50.0)).exp()))
    }

    pub fn is_false_table(&self, c: &Candidate<'_>, gray: &Gray) -> Result<bool> {
        Ok(self.p_false(c, gray)? >= self.m.threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_own_tables() {
        let t = "<table>\n<tr><th colspan=\"2\">A &amp; B</th></tr>\n<tr><td>1</td><td></td></tr>\n</table>";
        let want: Vec<Vec<String>> = vec![
            vec!["A & B".into(), String::new()],
            vec!["1".into(), String::new()],
        ];
        assert_eq!(parse_table(t), want);
    }

    #[test]
    fn runs() {
        let r = |s: &str, len| any_run(s.chars().map(|c| c == '#'), s.len(), len);
        assert!(r("..########..", 8));
        assert!(!r("..#######...", 8));
        // The border counts as ink: 4 leading (len − len/2) or 5 trailing pixels do.
        assert!(r("####........", 8));
        assert!(!r("###.........", 8));
        assert!(r(".......#####", 8));
        assert!(!r("........####", 8));
    }

    #[test]
    fn counts_math() {
        assert_eq!(math_tokens(r"$\alpha = x_1$ \ 2"), 5);
    }
}
