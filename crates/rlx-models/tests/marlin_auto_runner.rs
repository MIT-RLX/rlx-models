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

//! `auto_runner` finds the Dory 2.0 runner from a checkpoint directory's
//! `config.json` and gives the crate's own logits.
#![cfg(feature = "marlin")]

use rlx_models::marlin::Dory2;
use rlx_runtime::Device;

#[test]
fn auto_runner_opens_a_dory2_directory() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rlx-marlin/tests/fixtures/dory2_tiny");
    if !dir.exists() {
        eprintln!("skipped: no {} (packaged crate)", dir.display());
        return;
    }
    let ids = [3u32, 41, 7, 19, 60];
    let want = Dory2::open(&dir, Device::Cpu).unwrap().feed(&ids).unwrap();
    let mut r = rlx_models::run::auto_runner(&dir).unwrap();
    assert_eq!((r.family(), r.vocab_size()), ("dory2", 64));
    let got = r.predict_logits(&ids).unwrap();
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4));
}
