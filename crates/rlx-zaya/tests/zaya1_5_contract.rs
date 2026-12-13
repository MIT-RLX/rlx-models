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

//! `Zyphra/ZAYA1.5-8B-Diffusion`'s real config and all 1286 tensors (from the
//! 42 shard headers): the autoregressive model reads every tensor except the
//! three `diffusion_*` draft-head tensors, with the shapes the config implies.

use std::collections::BTreeMap;

const CONFIG: &str = include_str!("fixtures/zaya1_5_config.json");
const TENSORS: &str = include_str!("fixtures/zaya1_5_tensors.tsv");

#[test]
fn the_release_manifest_is_read_both_ways() {
    let cfg = rlx_zaya::ZayaConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    assert_eq!(
        (cfg.hidden, cfg.layers, cfg.experts, cfg.rot, cfg.rope_theta),
        (2048, 40, 16, 64, 5_000_000.0)
    );
    let mut have: BTreeMap<String, Vec<usize>> = TENSORS
        .lines()
        .map(|l| {
            let mut f = l.split('\t');
            let name = f.next().unwrap().to_string();
            let shape = f
                .next()
                .unwrap()
                .trim_matches(['[', ']'])
                .split(',')
                .map(|s| s.trim().parse().unwrap())
                .collect();
            (name, shape)
        })
        .collect();
    assert_eq!(have.len(), 1286);
    let drafts: Vec<String> = have
        .keys()
        .filter(|k| k.starts_with("diffusion_"))
        .cloned()
        .collect();
    assert_eq!(drafts.len(), 3);
    for k in drafts {
        have.remove(&k);
    }
    let want: BTreeMap<String, Vec<usize>> = rlx_zaya::expected_tensors(&cfg).into_iter().collect();
    assert_eq!(have, want);
}
