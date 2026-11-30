// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Meta-training produces zero-shot transitive inference: after a short outer
//! loop on a reduced setting, accuracy on critical test pairs (never shown
//! together, no end items) is well above chance.

use rlx_autohebb::{AutoHebbConfig, MetaTrainOptions, MetaTrainer, TiTask};
use rlx_runtime::Device;

#[test]
fn meta_training_learns_zero_shot_ti() {
    let cfg = AutoHebbConfig {
        hidden: 32,
        ctrl_hidden: 8,
        ..AutoHebbConfig::ah2()
    };
    let task = TiTask {
        n_items: 6,
        item_dim: 32,
        n_test: 8,
        ..TiTask::default()
    };
    let opts = MetaTrainOptions {
        batch: 16,
        lr: 3e-3,
        train_lengths: vec![10, 20, 30],
        seed: 1,
        ..Default::default()
    };
    let mut tr = MetaTrainer::new(cfg, task, opts, Device::Cpu);
    let before = tr.evaluate(30, 8, 99);
    let mut first = 0.0;
    let mut last = 0.0;
    let steps = 200;
    for step in 0..steps {
        let loss = tr.step();
        if step < 20 {
            first += loss / 20.0;
        }
        if step >= steps - 20 {
            last += loss / 20.0;
        }
    }
    let after = tr.evaluate(30, 8, 99);
    eprintln!(
        "loss {first:.4} → {last:.4}; critical {:.3} → {:.3}",
        before.critical, after.critical
    );
    assert!(last < first - 0.03, "loss did not fall: {first} → {last}");
    assert!(
        after.critical > 0.8,
        "critical-pair accuracy {} not above chance",
        after.critical
    );
}
