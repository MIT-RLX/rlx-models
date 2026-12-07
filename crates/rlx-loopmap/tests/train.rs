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

//! Training without weights: the in-graph loss against the host's `f64`
//! loss, gradients against central differences, random-depth detached steps
//! fitting a scene, and the exported checkpoint reproducing the trainer.

use rlx_depth_pro2::Weights;
use rlx_loopmap::nn::Net;
use rlx_loopmap::synthetic::{Rng, scene};
use rlx_loopmap::tiny::{TinyDims, random_checkpoint, tiny_config};
use rlx_loopmap::train::{
    LossLayout, LossOptions, RddTrainer, Sample, TrainOptions, compile_forward, loss_graph,
    param_nodes, targets, training_graph,
};
use rlx_loopmap::{Geometry, LoopMap, Model};
use rlx_runtime::{Device, Session};
use std::collections::HashMap;

const G: Geometry = Geometry {
    frames: 3,
    height: 32,
    width: 32,
};

/// A prediction near the ground truth: noisy pose encodings and depth.
fn noisy_prediction(s: &Sample, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut pose = Vec::new();
    for (e, k) in s.cam_from_world.iter().zip(&s.intrinsics) {
        let r = [
            [e[0][0], e[0][1], e[0][2]],
            [e[1][0], e[1][1], e[1][2]],
            [e[2][0], e[2][1], e[2][2]],
        ];
        // Quaternion (x y z w) of r, then noise.
        let w = (1.0 + r[0][0] + r[1][1] + r[2][2]).max(1e-6).sqrt() / 2.0;
        let q = [
            (r[2][1] - r[1][2]) / (4.0 * w),
            (r[0][2] - r[2][0]) / (4.0 * w),
            (r[1][0] - r[0][1]) / (4.0 * w),
            w,
        ];
        for i in 0..3 {
            pose.push(e[i][3] * 0.7 + 0.1 * rng.normal());
        }
        for v in q {
            pose.push(v * 0.9 + 0.05 * rng.normal());
        }
        let fov_h = 2.0 * ((s.geometry.height as f32 / 2.0) / k[1][1]).atan();
        let fov_w = 2.0 * ((s.geometry.width as f32 / 2.0) / k[0][0]).atan();
        pose.push(fov_h + 0.05 * rng.normal());
        pose.push(fov_w + 0.05 * rng.normal());
    }
    let depth = s
        .depth
        .iter()
        .map(|d| d.max(0.5) * (1.3 + 0.2 * rng.normal()).max(0.2))
        .collect();
    (pose, depth)
}

/// The loss over `pose` / `depth` held as parameters (to differentiate).
fn loss_with_params(
    w: &Weights,
    layout: &LossLayout,
    opts: &LossOptions,
    pose: &[f32],
    depth: &[f32],
) -> rlx_loopmap::nn::Built {
    let g = layout.geometry;
    let mut n = Net::new("loss_params", w);
    let p = n.b.constant("pred_pose", pose.to_vec(), &[g.frames, 9]);
    let d =
        n.b.constant("pred_depth", depth.to_vec(), &[g.frames, g.height, g.width]);
    let loss = loss_graph(&mut n, p, d, layout, opts).unwrap();
    n.finish(vec![loss]).unwrap()
}

fn run_loss(c: &mut rlx_runtime::CompiledGraph, inputs: &[(String, Vec<f32>)]) -> f32 {
    let feed: Vec<(&str, &[f32])> = inputs
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    c.run(&feed)[0][0]
}

#[test]
fn graph_loss_matches_host() {
    let s = scene(7, G);
    let opts = LossOptions::default();
    let layout = LossLayout::new(G, &opts);
    let (pose, depth) = noisy_prediction(&s, 1);
    let tg = targets(&s, &pose, &depth, &layout, &opts, &mut Rng::new(3)).unwrap();
    let empty = Weights::default();
    let mut c = compile_forward(
        loss_with_params(&empty, &layout, &opts, &pose, &depth),
        Device::Cpu,
    );
    let got = run_loss(&mut c, &tg.inputs) as f64;
    let want = tg.terms.total;
    eprintln!("graph {got:.6} host {want:.6} terms {:?}", tg.terms);
    assert!(tg.terms.point > 0.0 && tg.terms.relative > 0.0 && tg.terms.normal > 0.0);
    assert!(
        ((got - want) / want).abs() < 1e-4,
        "graph {got} vs host {want}"
    );
}

/// Central differences at two step sizes; accept the closer.
fn check_grads(
    built_fwd: rlx_loopmap::nn::Built,
    built_bwd: rlx_loopmap::nn::Built,
    inputs: &[(String, Vec<f32>)],
    probes: &[(&str, usize)],
) {
    let params: HashMap<String, Vec<f32>> = built_bwd.params.clone();
    let nodes = param_nodes(&built_bwd.graph);
    let wrt: Vec<_> = probes.iter().map(|(n, _)| nodes[*n]).collect();
    let back = rlx_autodiff::grad_with_loss(&built_bwd.graph, &wrt);
    let mut cb = Session::new(Device::Cpu).compile(back);
    for (n, v) in &params {
        cb.set_param(n, v);
    }
    let mut feed: Vec<(&str, &[f32])> = inputs
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    let seed = [1.0f32];
    feed.push(("d_output", &seed));
    let outs = cb.run(&feed);
    let mut cf = compile_forward(built_fwd, Device::Cpu);
    for (k, (name, idx)) in probes.iter().enumerate() {
        let grad = outs[1 + k][*idx] as f64;
        let base = params[*name].clone();
        let fd = |cf: &mut rlx_runtime::CompiledGraph, h: f32| {
            let mut p = base.clone();
            p[*idx] += h;
            cf.set_param(name, &p);
            let up = run_loss(cf, inputs) as f64;
            p[*idx] -= 2.0 * h;
            cf.set_param(name, &p);
            let dn = run_loss(cf, inputs) as f64;
            cf.set_param(name, &base);
            (up - dn) / (2.0 * h as f64)
        };
        let scale = base[*idx].abs().max(0.3);
        let d1 = fd(&mut cf, 3e-2 * scale);
        let d2 = fd(&mut cf, 1e-2 * scale);
        let err = |d: f64| (grad - d).abs() / (grad.abs().max(d.abs()).max(1e-3));
        let e = err(d1).min(err(d2));
        // f32 differences of a loss near 10 resolve ~1e-4 at these steps.
        let abs = (grad - d1).abs().min((grad - d2).abs());
        eprintln!(
            "{name}[{idx}]: backward {grad:+.5e}, differences {d1:+.5e} / {d2:+.5e}, rel {e:.1e}"
        );
        assert!(e < 3e-2 || abs < 3e-4, "{name}[{idx}] gradient mismatch");
    }
}

#[test]
fn loss_gradients_match_differences() {
    let s = scene(11, G);
    let opts = LossOptions::default();
    let layout = LossLayout::new(G, &opts);
    let (pose, depth) = noisy_prediction(&s, 2);
    let tg = targets(&s, &pose, &depth, &layout, &opts, &mut Rng::new(5)).unwrap();
    let empty = Weights::default();
    let probes: Vec<(&str, usize)> = vec![
        ("pred_pose", 0),
        ("pred_pose", 4),
        ("pred_pose", 7),
        ("pred_pose", 9 + 8),
        ("pred_pose", 18 + 2),
        ("pred_depth", 37),
        ("pred_depth", 1024 + 500),
    ];
    check_grads(
        loss_with_params(&empty, &layout, &opts, &pose, &depth),
        loss_with_params(&empty, &layout, &opts, &pose, &depth),
        &tg.inputs,
        &probes,
    );
}

fn tiny() -> (Weights, Model) {
    let cfg = tiny_config();
    let w = random_checkpoint(&cfg, TinyDims::default(), 42);
    let model = Model::new(cfg, &w).unwrap();
    (w, model)
}

#[test]
fn training_graph_gradients_match_differences() {
    let g = Geometry {
        frames: 2,
        height: 32,
        width: 32,
    };
    let (w, model) = tiny();
    let s = scene(3, g);
    let opts = LossOptions::default();
    let layout = LossLayout::new(g, &opts);
    // Targets from the model's own first-pass prediction, as training does.
    let mut lm = LoopMap::from_weights(w.clone(), model.config.clone(), Device::Cpu).unwrap();
    let mut st = lm.encode(&s.images, g).unwrap();
    lm.step(&mut st).unwrap();
    lm.step(&mut st).unwrap();
    let pred = lm.decode(&st).unwrap();
    let tg = targets(
        &s,
        &pred.pose_enc,
        &pred.depth,
        &layout,
        &opts,
        &mut Rng::new(9),
    )
    .unwrap();
    let (z, gate) = st.last_input().unwrap();
    let mut inputs = tg.inputs.clone();
    inputs.push((
        "images".into(),
        rlx_loopmap::runner::normalize(&s.images, g),
    ));
    inputs.push(("z".into(), z.to_vec()));
    inputs.push(("gate".into(), gate.to_vec()));
    // The training graph reproduces the forward decode's loss.
    let mut cf = compile_forward(
        training_graph(&model, &w, &layout, &opts, true).unwrap(),
        Device::Cpu,
    );
    let l = run_loss(&mut cf, &inputs) as f64;
    eprintln!(
        "training graph loss {l:.6}, host at the decode {:.6}",
        tg.terms.total
    );
    assert!(((l - tg.terms.total) / tg.terms.total).abs() < 1e-3);
    let probes: Vec<(&str, usize)> = vec![
        ("token_fusion.weight.t", 64 * 64 + 5),
        ("aggregator.frame_blocks.0.norm1.weight", 3),
        ("aggregator.inter_frame_blocks.3.attn.q_norm.weight", 2),
        ("aggregator.inter_frame_blocks.1.ls2.gamma", 10),
        ("camera_head.camera_branch.2.bias", 3),
        ("dense_head.proj.weight", 37),
        ("dense_head.scratch.layer4_rn.weight", 103),
        ("dense_head.resize_layers.0.weight", 7),
        ("image_encoder.patch_embed.blocks.1.attn.qkv.weight.2", 17),
        ("camera_token", 64 + 1),
    ];
    check_grads(
        training_graph(&model, &w, &layout, &opts, true).unwrap(),
        training_graph(&model, &w, &layout, &opts, true).unwrap(),
        &inputs,
        &probes,
    );
}

/// The host loss of `lm`'s decode after `k` passes on `s`.
fn loss_at(lm: &mut LoopMap, s: &Sample, k: usize, opts: &LossOptions) -> f64 {
    let mut st = lm.encode(&s.images, s.geometry).unwrap();
    for _ in 0..k {
        lm.step(&mut st).unwrap();
    }
    let d = lm.decode(&st).unwrap();
    rlx_loopmap::train::host_terms(s, &d.pose_enc, &d.depth, opts, 0)
        .unwrap()
        .total
}

#[test]
fn rdd_steps_fit_a_scene_and_export() {
    let g = Geometry {
        frames: 2,
        height: 32,
        width: 32,
    };
    let (w, model) = tiny();
    let s = scene(5, g);
    let lm = LoopMap::from_weights(w, model.config.clone(), Device::Cpu).unwrap();
    let opts = TrainOptions {
        k_train: 3,
        lr: 2e-3,
        weight_decay: 0.0,
        warmup: 0,
        decay: 0,
        steps: 60,
        ..TrainOptions::default()
    };
    let mut tr = RddTrainer::new(lm, opts).unwrap();
    let before: Vec<f64> = (1..=3)
        .map(|k| loss_at(tr.loopmap(), &s, k, &opts.loss))
        .collect();
    for _ in 0..opts.steps {
        let r = tr.step(&s).unwrap();
        if r.step.is_multiple_of(10) {
            eprintln!(
                "step {} k={} loss {:.4} (host {:.4}) {:.0} ms",
                r.step, r.k, r.loss, r.terms.total, r.ms
            );
        }
    }
    let after: Vec<f64> = (1..=3)
        .map(|k| loss_at(tr.loopmap(), &s, k, &opts.loss))
        .collect();
    eprintln!("loss at k = 1, 2, 3: before {before:.4?}, after {after:.4?}");
    for (b, a) in before.iter().zip(&after) {
        assert!(a < &(0.6 * b), "loss did not fall: {b} → {a}");
    }

    // The exported checkpoint is the trainer's model.
    let dir = tempfile::tempdir().unwrap();
    tr.export(dir.path()).unwrap();
    let mut re = LoopMap::open(dir.path(), Device::Cpu).unwrap();
    let k = 2;
    let mut a = tr.loopmap().encode(&s.images, g).unwrap();
    let mut b = re.encode(&s.images, g).unwrap();
    for _ in 0..k {
        tr.loopmap().step(&mut a).unwrap();
        re.step(&mut b).unwrap();
    }
    let (da, db) = (tr.loopmap().decode(&a).unwrap(), re.decode(&b).unwrap());
    let diff = da
        .pose_enc
        .iter()
        .zip(&db.pose_enc)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    assert!(diff < 1e-5, "exported pose differs by {diff}");
    let diff = da
        .depth
        .iter()
        .zip(&db.depth)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs() / y.abs()));
    assert!(diff < 1e-5, "exported depth differs by {diff}");
}
