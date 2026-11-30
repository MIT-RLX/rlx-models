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

//! Meta-train AutoHebb on transitive inference (8 items, 100-dim items,
//! covered training schedule, 10 test trials) and report zero-shot accuracy
//! on critical pairs after 20 and 100 training trials.
//!
//! ```sh
//! cargo run --release -p rlx-autohebb --example meta_train_ti -- \
//!     steps=3000 nm=2 hidden=100 layers=1 post=logit lr=1e-3 batch=32 \
//!     lengths=20,40,60,80,100 seed=0 save=/tmp/ah.bin
//! ```

use rlx_autohebb::graph::ReadoutPost;
use rlx_autohebb::{AutoHebbConfig, MetaTrainOptions, MetaTrainer, TiTask};
use rlx_runtime::Device;

fn main() {
    let mut steps = 3000usize;
    let mut cfg = AutoHebbConfig::ah1();
    let mut opts = MetaTrainOptions::default();
    let mut save: Option<String> = None;
    let mut eval_every = 250usize;
    for arg in std::env::args().skip(1) {
        let (k, v) = arg.split_once('=').expect("options are key=value");
        match k {
            "steps" => steps = v.parse().unwrap(),
            "nm" => cfg.n_mod = v.parse().unwrap(),
            "hidden" => cfg.hidden = v.parse().unwrap(),
            "layers" => cfg.layers = v.parse().unwrap(),
            "ctrl" => cfg.ctrl_hidden = v.parse().unwrap(),
            "decay" => cfg.decay = v.parse().unwrap(),
            "post" => {
                cfg.post = match v {
                    "logit" => ReadoutPost::Logit,
                    "response" => ReadoutPost::Response,
                    _ => panic!("post=logit|response"),
                }
            }
            "lr" => opts.lr = v.parse().unwrap(),
            "batch" => opts.batch = v.parse().unwrap(),
            "clip" => opts.clip = v.parse().unwrap(),
            "seed" => opts.seed = v.parse().unwrap(),
            "lengths" => opts.train_lengths = v.split(',').map(|s| s.parse().unwrap()).collect(),
            "eval_every" => eval_every = v.parse().unwrap(),
            "save" => save = Some(v.to_string()),
            _ => panic!("unknown option {k}"),
        }
    }
    println!("{cfg:?} {opts:?}");
    let mut tr = MetaTrainer::new(cfg, TiTask::default(), opts, Device::Cpu);
    let report = |tr: &mut MetaTrainer, label: &str| {
        let r20 = tr.evaluate(20, 8, 1234);
        let r100 = tr.evaluate(100, 8, 1234);
        println!(
            "{label}: critical@20 {:.3} critical@100 {:.3} last-train@20 {:.3}",
            r20.critical, r100.critical, r20.train
        );
    };
    report(&mut tr, "step 0");
    let t0 = std::time::Instant::now();
    let mut avg = 0.0f32;
    for step in 1..=steps {
        let loss = tr.step();
        avg = if step == 1 {
            loss
        } else {
            0.98 * avg + 0.02 * loss
        };
        if step % eval_every == 0 || step == steps {
            let label = format!(
                "step {step} loss {avg:.4} ({:.0} ms/step)",
                t0.elapsed().as_secs_f32() * 1e3 / step as f32
            );
            report(&mut tr, &label);
        }
    }
    // Accuracy over the meta-training length distribution.
    let lengths = tr.opts.train_lengths.clone();
    let accs: Vec<f32> = lengths
        .iter()
        .map(|&n| tr.evaluate(n, 32, 4321).critical)
        .collect();
    for (n, a) in lengths.iter().zip(&accs) {
        println!("final critical@{n}: {a:.4}");
    }
    println!(
        "final critical, mean over lengths: {:.4}",
        accs.iter().sum::<f32>() / accs.len() as f32
    );
    if let Some(path) = save {
        let bytes: Vec<u8> = tr
            .params()
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).expect("write params");
        println!("saved fixed parameters to {path}");
    }
}
