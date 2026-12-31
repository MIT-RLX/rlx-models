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

//! Which letters spell which phoneme: "thought" TH AO T is th|ough|t.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value;

/// Most letters one phoneme is given.
const MAX_RUN: usize = 4;

/// A phoneme without its stress digit.
pub fn base(symbol: &str) -> &str {
    symbol.trim_end_matches(['0', '1', '2'])
}

/// Log probability of a run of letters for each phoneme.
pub struct Aligner(HashMap<String, HashMap<String, f64>>);

impl Aligner {
    /// From `align.json`.
    pub fn read(json: &Value) -> Result<Self> {
        let mut table = HashMap::new();
        for (phone, runs) in json.as_object().context("not an object")? {
            let mut scores = HashMap::new();
            for (run, score) in runs.as_object().context("not an object")? {
                scores.insert(run.clone(), score.as_f64().context("not a number")?);
            }
            table.insert(phone.clone(), scores);
        }
        Ok(Self(table))
    }

    fn score(&self, phone: &str, run: &str) -> f64 {
        let known = self.0.get(phone).and_then(|runs| runs.get(run));
        known
            .copied()
            .unwrap_or_else(|| -14.0 - 2.0 * (run.len() as f64 - 1.0).abs())
    }

    /// A run of letters of `word` (ASCII) per phoneme, or `None` when the word is too long
    /// for the pronunciation, as an abbreviation is.
    pub fn align(&self, word: &str, phones: &[String]) -> Option<Vec<String>> {
        let (letters, count) = (word.len(), phones.len());
        if count == 0 || letters > MAX_RUN * count || !word.is_ascii() {
            return None;
        }
        let mut best = vec![vec![f64::NEG_INFINITY; letters + 1]; count + 1];
        let mut taken = vec![vec![0; letters + 1]; count + 1];
        best[0][0] = 0.0;
        for j in 1..=count {
            let phone = base(&phones[j - 1]);
            for i in 0..=letters {
                for k in 0..=MAX_RUN.min(i) {
                    let previous = best[j - 1][i - k];
                    if previous > f64::NEG_INFINITY {
                        let value = previous + self.score(phone, &word[i - k..i]);
                        if value > best[j][i] {
                            (best[j][i], taken[j][i]) = (value, k);
                        }
                    }
                }
            }
        }
        let (mut runs, mut i) = (vec![], letters);
        for j in (1..=count).rev() {
            let k = taken[j][i];
            runs.push(word[i - k..i].to_string());
            i -= k;
        }
        runs.reverse();
        Some(runs)
    }
}
