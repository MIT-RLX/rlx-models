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

//! `SimeronAI/Marlin-4B-Dory` on its released weights against the float64
//! reference of `scripts/marlin_dory_reference.py`.
//!
//! Skipped unless `RLX_MARLIN_REF` (the script's output) and
//! `RLX_MARLIN_DIR` (the checkpoint) are set; `RLX_MARLIN_DEVICE` picks the
//! device.

use rlx_marlin::Dory2;
use rlx_marlin::marlin::argmax;
use rlx_runtime::Device;
use safetensors::SafeTensors;

#[test]
fn release_logits_match_the_reference() {
    let var = rlx_ir::env::var;
    let (Some(reference), Some(dir)) = (var("RLX_MARLIN_REF"), var("RLX_MARLIN_DIR")) else {
        eprintln!("skipped: set RLX_MARLIN_REF and RLX_MARLIN_DIR");
        return;
    };
    let device: Device = var("RLX_MARLIN_DEVICE")
        .unwrap_or_else(|| "cpu".into())
        .parse()
        .unwrap();
    let bytes = std::fs::read(reference).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let ids: Vec<u32> = st
        .tensor("input_ids")
        .unwrap()
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b) as u32)
        .collect();
    let mut checked = 0;
    for loops in [1usize, 2, 4] {
        let Ok(want) = st.tensor(&format!("logits.{loops}")) else {
            continue;
        };
        let want: Vec<f32> = want
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        // Opened anew: the graphs of one loop count at a time in memory.
        let mut m = Dory2::open(&dir, device).unwrap();
        let vocab = m.config().vocab;
        m.set_loops(loops).unwrap();
        // A chunk, then the last four ids one at a time.
        let cut = ids.len() - 4;
        let mut got = m.feed_all_logits(&ids[..cut]).unwrap();
        for &id in &ids[cut..] {
            got.extend(m.feed(&[id]).unwrap());
        }
        let (mut worst, mut worst_rel) = (0f32, 0f64);
        let mut same = 0;
        for (g, w) in got.chunks_exact(vocab).zip(want.chunks_exact(vocab)) {
            let (mut num, mut den) = (0f64, 0f64);
            for (&g, &w) in g.iter().zip(w) {
                assert!(g.is_finite());
                worst = worst.max((g - w).abs());
                num += ((g - w) as f64).powi(2);
                den += (w as f64).powi(2);
            }
            worst_rel = worst_rel.max((num / den).sqrt());
            same += (argmax(g) == argmax(w)) as usize;
        }
        eprintln!(
            "{device:?}, {loops} loops: max |Δ| {worst:.2e}, worst position relative error \
             {worst_rel:.2e}, argmax {same}/{}",
            ids.len()
        );
        assert_eq!(same, ids.len());
        assert!(worst_rel < 1e-3, "{worst_rel}");
        checked += 1;
    }
    assert!(checked > 0, "the reference holds no logits");
}
