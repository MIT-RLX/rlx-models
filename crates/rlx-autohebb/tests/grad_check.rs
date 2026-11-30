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

//! Gradient check: the autodiff gradient through the unrolled Hebbian
//! updates matches central differences of the episode loss.

use rlx_autohebb::graph::ReadoutPost;
use rlx_autohebb::task::{Rng, TrainSchedule};
use rlx_autohebb::{AutoHebbConfig, MetaTrainOptions, MetaTrainer, TestPairs, TiTask};
use rlx_runtime::Device;

fn small() -> (AutoHebbConfig, TiTask) {
    let cfg = AutoHebbConfig {
        hidden: 6,
        layers: 2,
        ctrl_hidden: 4,
        n_mod: 2,
        post: ReadoutPost::Logit,
        decay: true,
    };
    let task = TiTask {
        n_items: 5,
        item_dim: 4,
        n_train: 8,
        n_test: 3,
        schedule: TrainSchedule::Covered,
    };
    (cfg, task)
}

#[test]
fn grad_matches_central_differences() {
    let (cfg, task) = small();
    let opts = MetaTrainOptions {
        batch: 3,
        lr: 0.0,
        train_lengths: vec![task.n_train],
        seed: 7,
        ..Default::default()
    };
    let mut tr = MetaTrainer::new(cfg, task, opts.clone(), Device::Cpu);
    // Perturb every parameter away from its structured init so no
    // gradient is trivially zero.
    let mut rng = Rng::new(11);
    let params: Vec<Vec<f32>> = tr
        .params()
        .iter()
        .map(|p| p.iter().map(|v| v + 0.3 * rng.normal()).collect())
        .collect();
    tr.set_params(params.clone());
    let ep = task.sample(&mut Rng::new(3), opts.batch, TestPairs::All);

    let (loss, grads) = tr.loss_and_grads(task.n_train, &ep);
    let fwd_loss = tr.loss(task.n_train, &ep);
    assert!(
        (loss - fwd_loss).abs() < 1e-5,
        "grad-graph loss {loss} vs forward {fwd_loss}"
    );

    let names: Vec<String> = tr.param_specs().iter().map(|s| s.name.clone()).collect();
    let eps = 1e-2f32;
    let mut checked = 0;
    for (pi, g) in grads.iter().enumerate() {
        // A few entries per tensor keeps the test fast.
        for &j in [0, g.len() / 2, g.len() - 1].iter() {
            let mut plus = params.clone();
            plus[pi][j] += eps;
            tr.set_params(plus);
            let lp = tr.loss(task.n_train, &ep);
            let mut minus = params.clone();
            minus[pi][j] -= eps;
            tr.set_params(minus);
            let lm = tr.loss(task.n_train, &ep);
            let fd = (lp - lm) / (2.0 * eps);
            let tol = 2e-3 + 2e-2 * fd.abs();
            assert!(
                (g[j] - fd).abs() < tol,
                "{}[{j}]: autodiff {} vs central difference {fd}",
                names[pi],
                g[j]
            );
            checked += 1;
        }
    }
    tr.set_params(params);
    assert_eq!(checked, 3 * grads.len());
}
