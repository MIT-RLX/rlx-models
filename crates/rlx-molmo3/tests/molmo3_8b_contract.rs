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

//! `allenai/Molmo3-8B`'s real config and tensor manifest (all 733 tensors,
//! read from the eight shard headers): the LM tensors the text path reads are
//! exactly the release's, with the shapes the config implies.

use rlx_qwen3::Qwen3Config;
use std::collections::BTreeMap;

const CONFIG: &str = include_str!("fixtures/molmo3_8b_config.json");
const TENSORS: &str = include_str!("fixtures/molmo3_8b_tensors.tsv");

fn manifest() -> BTreeMap<String, Vec<usize>> {
    TENSORS
        .lines()
        .map(|l| {
            let mut f = l.split('\t');
            let name = f.next().unwrap().to_string();
            let shape = f
                .next()
                .unwrap()
                .trim_matches(['[', ']'])
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect();
            (name, shape)
        })
        .collect()
}

#[test]
fn the_text_path_reads_every_lm_tensor_of_the_release() {
    let v: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    let cfg = Qwen3Config::from_json_str(&v["text_config"].to_string()).unwrap();
    assert_eq!(
        (
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.head_dim,
            cfg.rope_theta
        ),
        (4096, 36, 128, 1_000_000.0)
    );
    assert!(!cfg.tie_word_embeddings);

    let all = manifest();
    assert_eq!(all.len(), 733);
    let lm: BTreeMap<&String, &Vec<usize>> = all
        .iter()
        .filter(|(k, _)| k.starts_with("model.transformer.") || *k == "lm_head.weight")
        .collect();
    let expected: BTreeMap<String, Vec<usize>> =
        rlx_molmo3::expected_lm_tensors(&cfg).into_iter().collect();
    for (name, shape) in &expected {
        assert_eq!(lm.get(name), Some(&shape), "{name}");
    }
    let extra: Vec<&&String> = lm
        .keys()
        .filter(|k| !expected.contains_key(**k) && !k.contains(".wte."))
        .collect();
    assert!(
        extra.is_empty(),
        "LM tensors the text path ignores: {extra:?}"
    );

    let rows = |k: &str| all[&format!("model.transformer.wte.{k}")][0];
    assert_eq!(rows("embedding") + rows("new_embedding"), cfg.vocab_size);
}
