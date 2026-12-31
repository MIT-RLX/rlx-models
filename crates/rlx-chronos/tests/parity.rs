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

//! A real checkpoint against the reference package.
//! `$RLX_CHRONOS_MODEL`: the model folder; `$RLX_CHRONOS_FIXTURE`: its dump, from
//! `scripts/chronos_dump_reference.py real <model> <dump>`. Prints SKIP when either is
//! unset.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::{Dump, error, forecast};
use rlx_chronos::Chronos;
use rlx_runtime::Device;

#[test]
fn cpu() {
    let env = |k: &str| rlx_ir::env::var_os(k).map(PathBuf::from);
    let (Some(model), Some(dump)) = (env("RLX_CHRONOS_MODEL"), env("RLX_CHRONOS_FIXTURE")) else {
        eprintln!("SKIP: RLX_CHRONOS_MODEL / RLX_CHRONOS_FIXTURE unset");
        return;
    };
    let mut m = Chronos::load(&model, Device::Cpu).expect("model");
    let mut worst = 0f32;
    for c in Dump::read(&dump).cases() {
        let want: Vec<Vec<f32>> = c.want.iter().map(|w| w.0.clone()).collect();
        let time = |m: &mut Chronos| {
            let t = Instant::now();
            (forecast(m, &c), t.elapsed().as_secs_f64())
        };
        let (_, cold) = time(&mut m);
        let (got, warm) = time(&mut m);
        let e = error(&c, &got, &want);
        eprintln!(
            "{:20} {} tasks, {:4} steps: error {e:.1e}, {cold:.2} s then {warm:.2} s (PyTorch {:.2} s)",
            c.name,
            c.tasks.len(),
            c.horizon,
            c.reference_seconds
        );
        worst = worst.max(e);
    }
    eprintln!("worst error {worst:.1e}");
    assert!(worst < 5e-5, "{worst}");
}
