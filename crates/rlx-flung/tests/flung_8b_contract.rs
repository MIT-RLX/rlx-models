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

//! `black-forest-labs/flung-8b`'s real config and all 287 tensor names/shapes
//! (from the safetensors header): the model reads exactly the release's
//! tensors, with the shapes the config implies.

use std::collections::BTreeMap;

const CONFIG: &str = include_str!("fixtures/flung_8b_config.json");
const TENSORS: &str = include_str!("fixtures/flung_8b_tensors.tsv");

#[test]
fn the_release_manifest_is_read_both_ways() {
    let cfg = rlx_flung::FlungConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    assert_eq!(
        (
            cfg.d_model,
            cfg.n_heads,
            cfg.depth,
            cfg.mlp_width,
            cfg.head_dim()
        ),
        (3584, 56, 34, 9600, 64)
    );
    let have: BTreeMap<String, Vec<usize>> = TENSORS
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
    let want: BTreeMap<String, Vec<usize>> =
        rlx_flung::expected_tensors(&cfg).into_iter().collect();
    assert_eq!(have, want);
}
