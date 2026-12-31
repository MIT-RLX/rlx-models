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

//! `auto_runner` finds the Muse runner from a checkpoint directory's
//! `config.json` and gives the reference's logits. Needs `RLX_MUSE_REF_DIR`
//! (`scripts/muse_reference.py`).
#![cfg(all(feature = "muse", feature = "runner"))]

use rlx_models::muse::{MuseModel, MuseOptions, Prompt};
use rlx_runtime::Device;

#[test]
fn auto_runner_opens_muse_directories() {
    let Some(root) = rlx_ir::env::var("RLX_MUSE_REF_DIR") else {
        eprintln!("skipped: set RLX_MUSE_REF_DIR (scripts/muse_reference.py)");
        return;
    };
    let ids = [3u32, 17, 42, 5, 9, 28];
    for kind in ["glimmer", "spark"] {
        let dir = std::path::Path::new(&root).join(kind);
        let mut o = MuseOptions::new(Device::Cpu);
        o.context = 64;
        let mut m = MuseModel::open(&dir, o).unwrap();
        let want = m.step(&Prompt::from(&ids[..]), false).unwrap().logits;
        let mut r = rlx_models::run::auto_runner(&dir).unwrap();
        let got = r.predict_logits(&ids).unwrap();
        assert_eq!(got.len(), want.len(), "{kind}");
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-3, "{kind}: {a} vs {b}");
        }
    }
}
