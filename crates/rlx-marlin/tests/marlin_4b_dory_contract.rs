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

//! `SimeronAI/Marlin-4B-Dory`'s real config and all 774 tensors (from the
//! safetensors header): every tensor is read, with the shape the config
//! implies.

use std::collections::BTreeMap;

use rlx_marlin::{Dory2Config, LayerKind, expected_tensors};

const CONFIG: &str = include_str!("fixtures/marlin_4b_dory_config.json");
const TENSORS: &str = include_str!("fixtures/marlin_4b_dory_tensors.tsv");

#[test]
fn the_release_manifest_is_read_both_ways() {
    let cfg = Dory2Config::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    let count = |k| cfg.layers.iter().filter(|&&l| l == k).count();
    assert_eq!(
        (cfg.hidden, cfg.layers.len(), cfg.n_input, cfg.n_recurrent),
        (3072, 52, 14, 24)
    );
    assert_eq!(
        count(LayerKind::Gdp) + count(LayerKind::Attention) + count(LayerKind::Mlp),
        52
    );
    assert_eq!((cfg.executions(1), cfg.executions(2)), (52, 76));
    let have: BTreeMap<String, Vec<usize>> = TENSORS
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f[1], "BF16", "{}", f[0]);
            let shape = f[2].split(',').map(|s| s.trim().parse().unwrap()).collect();
            (f[0].to_string(), shape)
        })
        .collect();
    assert_eq!(have.len(), 774);
    let want: BTreeMap<String, Vec<usize>> = expected_tensors(&cfg).into_iter().collect();
    assert_eq!(have, want);
}
