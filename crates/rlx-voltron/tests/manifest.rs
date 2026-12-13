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

//! The published `ngram_mmap/manifest.json` of `Akahsizrr/voltron-1.2-mini`,
//! no weights: six modules, and for each a table whose derived size (primes
//! from the module's index) matches the size of the `.pt` file the release
//! ships for it.

use rlx_voltron::{NgramHash, read_manifest};
use std::path::Path;

/// `ngram_mmap/layer_{m}_embed.pt` sizes in bytes, from the Hub's file list.
const PT_BYTES: [u64; 6] = [
    403_196_288,
    404_081_024,
    404_932_992,
    1_617_201_536,
    1_618_938_240,
    1_620_773_248,
];

#[test]
fn the_six_modules_and_their_table_sizes() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/voltron_1_2_mini");
    let specs = read_manifest(&dir).unwrap();
    // Listed by module index (which seeds the hash), not by depth.
    let layers: Vec<usize> = specs.iter().map(|s| s.inject_layer).collect();
    assert_eq!(layers, vec![2, 10, 18, 6, 14, 22]);
    let mut total = 0u64;
    for (m, s) in specs.iter().enumerate() {
        assert_eq!(
            (s.layer_index, s.ngram_size, s.heads_per_ngram),
            (m as u64, 4, 8)
        );
        let h = NgramHash::derive(s);
        let table = h.rows * s.head_dim() as u64 * 2; // bf16
        total += h.rows * s.head_dim() as u64;
        // The rest of the file is the zip and pickle framing and the three
        // small hash-constant tensors.
        let framing = PT_BYTES[m] - table;
        assert!(
            table <= PT_BYTES[m] && framing < 64 * 1024,
            "module {m}: {framing} B of framing"
        );
        assert!(h.sizes.iter().all(|&p| p as u64 >= s.base_bucket));
    }
    // The release's own count of table parameters.
    assert_eq!(total, 3_034_554_368);
}
