// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Training under tensor parallelism: every rank builds the whole-model loss
//! graph on its shard (`TpScope::training`), and the gradients are the
//! single-rank ones — split params by the elements each rank holds, replicated
//! params whole on every rank. Checked per param without reassembling the
//! shards: every element of a split param lives on exactly one rank, so the
//! ranks' sums and squared norms add up to the single-rank ones (a partial
//! gradient, or one multiplied by the group size, does not).

mod common;
use common::TempDir;
use rlx_kimi_k3::source::{CheckpointSource, load_flow_weights};
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_kimi_k3::tp::{TpScope, local_config, run_local_ranks, shard_flow};
use rlx_kimi_k3::train::{Batch, TrainSpec, batch_inputs, build_train_graph};
use rlx_runtime::{Device, Session};
use std::collections::HashMap;
use std::path::Path;

const SEQ: usize = 5;

type Grads = HashMap<String, Vec<f32>>;

/// Loss and the gradient of every trainable param, on this rank's shard.
fn grads(dir: &Path, tp: rlx_kimi_k3::tp::TpGroup) -> (f32, Grads) {
    let mut src = CheckpointSource::open(dir).unwrap();
    let cfg = src.text_config().flow_config(1, SEQ);
    let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
    let (w, cfg_r) = (
        shard_flow(&w, &cfg, &tp).unwrap(),
        local_config(&cfg, &tp).unwrap(),
    );
    let _scope = TpScope::training(tp);
    let tg = build_train_graph(&w, &embed, &cfg_r, &TrainSpec::full(), &HashMap::new(), 0).unwrap();
    let ids: Vec<rlx_ir::NodeId> = tg.slots.iter().map(|s| s.node).collect();
    let bwd = rlx_autodiff::grad_with_loss(&tg.graph, &ids);
    let mut c = Session::new(Device::Cpu).compile(bwd);
    for (n, v) in &tg.params {
        c.set_param(n, v);
    }
    let v = cfg.vocab;
    let b = Batch {
        tokens: (0..SEQ).map(|i| ((i * 7 + 3) % v) as u32).collect(),
        labels: (0..SEQ).map(|i| ((i * 5 + 11) % v) as f32).collect(),
        mask: vec![1.0; SEQ],
    };
    let inputs = batch_inputs(&b);
    let one = [1.0f32];
    let mut feeds: Vec<(&str, &[f32])> = inputs
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    feeds.push(("d_output", &one));
    let outs = c.run(&feeds);
    let g = tg
        .slots
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.clone(), outs[1 + i].clone()))
        .collect();
    (outs[0][0], g)
}

fn check(world: u32, shares: Option<Vec<f64>>) {
    let dir = TempDir::new(&format!("rlx-kimi-tp-train-{world}"));
    let spec = SynthSpec {
        kda_heads: 6,
        mla_heads: 6,
        ..SynthSpec::default()
    };
    write_synthetic_checkpoint(&dir, &spec).unwrap();
    let (loss_ref, want) = grads(&dir, rlx_kimi_k3::tp::TpGroup::single());
    let path = dir.to_path_buf();
    let ranks = run_local_ranks(world, move |tp| {
        if let Some(s) = &shares {
            tp.set_shares(s).unwrap();
        }
        grads(&path, tp)
    });
    let (mut split, mut whole) = (0, 0);
    for (name, g) in &want {
        let scale = g.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
        let got: Vec<&Vec<f32>> = ranks.iter().map(|(_, gr)| &gr[name]).collect();
        if got.iter().all(|r| r.len() == g.len()) {
            whole += 1;
            for (r, gr) in got.iter().enumerate() {
                let d = gr
                    .iter()
                    .zip(g)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    d < 1e-4 * scale.max(1.0),
                    "{name}: rank {r} gradient off by {d:.3e}"
                );
            }
        } else {
            split += 1;
            assert_eq!(
                got.iter().map(|r| r.len()).sum::<usize>(),
                g.len(),
                "{name}: shard sizes"
            );
            let sq = |v: &[f32]| v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>();
            let sum = |v: &[f32]| v.iter().map(|x| f64::from(*x)).sum::<f64>();
            let (sq_r, sum_r): (f64, f64) = (
                got.iter().map(|r| sq(r)).sum(),
                got.iter().map(|r| sum(r)).sum(),
            );
            let (sq_w, sum_w) = (sq(g), sum(g));
            assert!(
                (sq_r - sq_w).abs() <= 1e-4 * sq_w.max(1e-12),
                "{name}: squared norm {sq_r:.6e} over the ranks, {sq_w:.6e} on one"
            );
            let abs_sum: f64 = g.iter().map(|x| f64::from(x.abs())).sum();
            assert!(
                (sum_r - sum_w).abs() <= 1e-4 * abs_sum.max(1e-12),
                "{name}: sum {sum_r:.6e} over the ranks, {sum_w:.6e} on one"
            );
        }
    }
    for (r, (loss, _)) in ranks.iter().enumerate() {
        assert!(
            (loss - loss_ref).abs() < 1e-5 * loss_ref.abs().max(1.0),
            "rank {r} loss {loss} vs {loss_ref}"
        );
    }
    eprintln!("world {world}: {split} split and {whole} replicated params match");
    assert!(split > 0 && whole > 0);
}

#[test]
fn two_ranks_train_like_one() {
    check(2, None);
}

#[test]
fn uneven_three_ranks_train_like_one() {
    check(3, Some(vec![1.0, 2.0, 3.0]));
}

/// `merge_trained` puts every element of every sharded param back where it
/// came from: merging the untrained shards gives the unsharded weights
/// exactly (2 ranks, and 3 at uneven shares).
#[test]
fn merging_shards_restores_the_weights() {
    use rlx_kimi_k3::tp::merge_trained;
    for (world, shares) in [(2u32, None), (3, Some(vec![1.0, 2.0, 3.0]))] {
        let dir = TempDir::new(&format!("rlx-kimi-tp-merge-{world}"));
        let spec = SynthSpec {
            kda_heads: 6,
            mla_heads: 6,
            ..SynthSpec::default()
        };
        write_synthetic_checkpoint(&dir, &spec).unwrap();
        let path = dir.to_path_buf();
        let want = {
            let mut src = CheckpointSource::open(&path).unwrap();
            let cfg = src.text_config().flow_config(1, SEQ);
            let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
            build_train_graph(&w, &embed, &cfg, &TrainSpec::full(), &HashMap::new(), 0).unwrap()
        };
        let p = path.clone();
        let merged = run_local_ranks(world, move |tp| {
            if let Some(s) = &shares {
                tp.set_shares(s).unwrap();
            }
            let mut src = CheckpointSource::open(&p).unwrap();
            let cfg = src.text_config().flow_config(1, SEQ);
            let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
            let (ws, cs) = (
                shard_flow(&w, &cfg, &tp).unwrap(),
                local_config(&cfg, &tp).unwrap(),
            );
            let local = {
                let _scope = TpScope::training(tp);
                let tg =
                    build_train_graph(&ws, &embed, &cs, &TrainSpec::full(), &HashMap::new(), 0)
                        .unwrap();
                tg.slots
                    .iter()
                    .map(|s| (s.name.clone(), tg.params[&s.name].clone()))
                    .collect::<HashMap<_, _>>()
            };
            let mut load = || load_flow_weights(&mut CheckpointSource::open(&p)?, &cfg);
            merge_trained(&tp, &local, &mut load, &cfg, &TrainSpec::full()).unwrap()
        });
        for (r, (params, shapes)) in merged.iter().enumerate() {
            assert!(!params.is_empty());
            for (name, v) in params {
                let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(v),
                    bits(&want.params[name]),
                    "rank {r}: {name} differs"
                );
                assert_eq!(shapes[name], want.shapes[name], "rank {r}: {name} shape");
            }
        }
        eprintln!("world {world}: {} params restored", merged[0].0.len());
    }
}

/// A fixed batch, the same on every rank and in every run.
fn batch(vocab: usize) -> Batch {
    Batch {
        tokens: (0..SEQ).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
        labels: (0..SEQ).map(|i| ((i * 5 + 11) % vocab) as f32).collect(),
        mask: vec![1.0; SEQ],
    }
}

const STEPS: usize = 3;
const LR: f32 = 1e-2;
const SEED: u64 = 7;

fn train_cfg() -> rlx_tune::DpConfig {
    // A clip far below the gradient norm: every step rescales, so a norm
    // that misses a rank's slices (or counts whole params once per rank)
    // shows up in every update.
    rlx_tune::DpConfig::new(LR).device(Device::Cpu).clip(1e-3)
}

/// `STEPS` optimizer steps on one rank → the trained params.
fn train_single(dir: &Path, spec: &TrainSpec) -> (HashMap<String, Vec<f32>>, usize) {
    use rlx_kimi_k3::train::WholeTrainer;
    let mut src = CheckpointSource::open(dir).unwrap();
    let cfg = src.text_config().flow_config(1, SEQ);
    let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
    let tg = build_train_graph(&w, &embed, &cfg, spec, &HashMap::new(), SEED).unwrap();
    let mut wt = WholeTrainer::new(tg, STEPS, None, &train_cfg()).unwrap();
    let b = batch(cfg.vocab);
    for _ in 0..STEPS {
        wt.step(&b).unwrap();
    }
    (wt.trained(), cfg.vocab)
}

/// The same run on `world` ranks, merged back to whole params.
fn train_ranks(
    dir: &Path,
    spec: &TrainSpec,
    world: u32,
    shares: Option<Vec<f64>>,
    tp_norm: bool,
) -> HashMap<String, Vec<f32>> {
    use rlx_kimi_k3::tp::TpLayout;
    use rlx_kimi_k3::train::WholeTrainer;
    let (path, spec) = (dir.to_path_buf(), spec.clone());
    let mut outs = run_local_ranks(world, move |tp| {
        if let Some(s) = &shares {
            tp.set_shares(s).unwrap();
        }
        let mut src = CheckpointSource::open(&path).unwrap();
        let cfg = src.text_config().flow_config(1, SEQ);
        let mut load = || load_flow_weights(&mut CheckpointSource::open(&path)?, &cfg);
        let layout = TpLayout::new(&tp, &mut load, &cfg, &spec, SEED).unwrap();
        let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
        let (ws, cs) = (
            shard_flow(&w, &cfg, &tp).unwrap(),
            local_config(&cfg, &tp).unwrap(),
        );
        let tg = layout
            .rank_graph(&tp, &ws, &embed, &cs, &spec, &HashMap::new())
            .unwrap();
        let mut wt = WholeTrainer::new(tg, STEPS, None, &train_cfg()).unwrap();
        if tp_norm {
            wt.tensor_parallel(tp, &|n| layout.is_sharded(n)).unwrap();
        }
        let b = batch(cfg.vocab);
        for _ in 0..STEPS {
            wt.step(&b).unwrap();
        }
        layout.merge(&tp, &wt.trained()).unwrap().0
    });
    outs.swap_remove(0)
}

/// Largest difference over all params, relative to the learning rate (each
/// Adam step moves a value by about `LR`).
fn worst(want: &HashMap<String, Vec<f32>>, got: &HashMap<String, Vec<f32>>) -> (f32, String) {
    assert_eq!(
        want.len(),
        got.len(),
        "trained param sets differ: {:?} vs {:?}",
        want.keys().collect::<Vec<_>>(),
        got.keys().collect::<Vec<_>>()
    );
    let mut out = (0f32, String::new());
    for (name, w) in want {
        let g = &got[name];
        assert_eq!(w.len(), g.len(), "{name}: size");
        let d = w.iter().zip(g).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / LR;
        if d > out.0 {
            out = (d, name.clone());
        }
    }
    out
}

fn trains_like_one(spec: TrainSpec, tag: &str) {
    let dir = TempDir::new(&format!("rlx-kimi-tp-steps-{tag}"));
    let synth = SynthSpec {
        kda_heads: 6,
        mla_heads: 6,
        ..SynthSpec::default()
    };
    write_synthetic_checkpoint(&dir, &synth).unwrap();
    let (want, _) = train_single(&dir, &spec);
    for (world, shares) in [(2u32, None), (3, Some(vec![1.0, 2.0, 3.0]))] {
        let got = train_ranks(&dir, &spec, world, shares.clone(), true);
        let (d, name) = worst(&want, &got);
        eprintln!(
            "{tag} world {world}: {} params, worst {d:.2e}·lr ({name})",
            want.len()
        );
        // Rounding differences only: Adam turns a tiny gradient's relative
        // noise into a visible step, but a missing or doubled sum moves
        // values by about `LR` (see the control).
        assert!(d < 5e-2, "{tag} world {world}: {name} off by {d:.3e}·lr");
        if world == 2 {
            // Control: the per-rank norm (no tensor-parallel completion).
            let (d, name) = worst(&want, &train_ranks(&dir, &spec, world, shares, false));
            eprintln!("{tag} world {world}, rank-local norm: worst {d:.2e}·lr ({name})");
            assert!(d > 0.5, "the control should not match ({d:.3e}·lr)");
        }
    }
}

/// LoRA on every default target, 3 Adam steps with clipping, on 2 ranks and
/// on 3 at uneven shares: the merged adapters are the single-rank ones.
#[test]
fn lora_trains_like_one_rank() {
    trains_like_one(TrainSpec::lora(4, 8.0, &[]), "lora");
}

/// Full fine-tuning, same check — the clip norm spans every rank's slices.
#[test]
fn full_steps_with_clip_train_like_one_rank() {
    trains_like_one(TrainSpec::full(), "full");
}

/// Replica `r`'s batch (replica 0's is [`batch`]).
fn replica_batch(vocab: usize, r: usize) -> Batch {
    let mut b = batch(vocab);
    for t in &mut b.tokens {
        *t = ((*t as usize + 13 * r) % vocab) as u32;
    }
    for l in &mut b.labels {
        *l = ((*l as usize + 29 * r) % vocab) as f32;
    }
    b
}

/// Data parallel × tensor parallel: 2 replicas, each one batch, each split
/// over `tp` ranks (in-process comms in place of processes). Averaging over
/// the replicas is gradient accumulation over their batches, so the merged
/// params equal a single rank's that accumulates both batches per step.
#[test]
fn data_parallel_times_tensor_parallel_trains_like_one_rank() {
    use rlx_kimi_k3::tp::TpLayout;
    use rlx_kimi_k3::train::WholeTrainer;
    let dir = TempDir::new("rlx-kimi-dp-tp");
    let synth = SynthSpec {
        kda_heads: 6,
        mla_heads: 6,
        ..SynthSpec::default()
    };
    write_synthetic_checkpoint(&dir, &synth).unwrap();
    for (spec, tag) in [
        (TrainSpec::full(), "full"),
        (TrainSpec::lora(4, 8.0, &[]), "lora"),
    ] {
        let want = {
            let mut src = CheckpointSource::open(&dir).unwrap();
            let cfg = src.text_config().flow_config(1, SEQ);
            let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
            let tg = build_train_graph(&w, &embed, &cfg, &spec, &HashMap::new(), SEED).unwrap();
            let mut wt = WholeTrainer::new(tg, STEPS, None, &train_cfg().grad_accum(2)).unwrap();
            for _ in 0..STEPS {
                let mut r = 0;
                wt.step_with(&mut || {
                    r += 1;
                    replica_batch(cfg.vocab, r - 1)
                })
                .unwrap();
            }
            wt.trained()
        };
        for (tp_world, shares) in [(2u32, None), (3, Some(vec![1.0, 2.0, 3.0]))] {
            let replicas: Vec<_> = rlx_tune::in_process_grad_comms(2)
                .into_iter()
                .enumerate()
                .map(|(r, comm)| {
                    let (path, spec, shares) = (dir.to_path_buf(), spec.clone(), shares.clone());
                    std::thread::spawn(move || {
                        let comms = std::sync::Mutex::new(
                            rlx_tune::share_grad_comm(comm, tp_world as usize)
                                .into_iter()
                                .map(Some)
                                .collect::<Vec<_>>(),
                        );
                        let mut outs = run_local_ranks(tp_world, move |tp| {
                            let dpc = comms.lock().unwrap()[tp.rank() as usize].take().unwrap();
                            if let Some(s) = &shares {
                                tp.set_shares(s).unwrap();
                            }
                            let mut src = CheckpointSource::open(&path).unwrap();
                            let cfg = src.text_config().flow_config(1, SEQ);
                            let mut load =
                                || load_flow_weights(&mut CheckpointSource::open(&path)?, &cfg);
                            let layout = TpLayout::new(&tp, &mut load, &cfg, &spec, SEED).unwrap();
                            let (w, embed) = load_flow_weights(&mut src, &cfg).unwrap();
                            let (ws, cs) = (
                                shard_flow(&w, &cfg, &tp).unwrap(),
                                local_config(&cfg, &tp).unwrap(),
                            );
                            let tg = layout
                                .rank_graph(&tp, &ws, &embed, &cs, &spec, &HashMap::new())
                                .unwrap();
                            let mut wt =
                                WholeTrainer::new(tg, STEPS, Some(&dpc), &train_cfg()).unwrap();
                            wt.tensor_parallel(tp, &|n| layout.is_sharded(n)).unwrap();
                            let b = replica_batch(cfg.vocab, r);
                            for _ in 0..STEPS {
                                wt.step(&b).unwrap();
                            }
                            layout.merge(&tp, &wt.trained()).unwrap().0
                        });
                        outs.swap_remove(0)
                    })
                })
                .collect();
            for (r, h) in replicas.into_iter().enumerate() {
                let got = h.join().unwrap();
                let (d, name) = worst(&want, &got);
                eprintln!(
                    "{tag} 2 replicas × {tp_world} ranks, replica {r}: worst {d:.2e}·lr ({name})"
                );
                assert!(
                    d < 5e-2,
                    "{tag} replica {r} × {tp_world}: {name} off by {d:.3e}·lr"
                );
            }
        }
    }
}

/// The streamed trainer (one layer resident at a time) under tensor
/// parallelism: each rank reads its layers through a `TpSource`, and after 3
/// clipped steps the merged params equal the single-rank streamed run's —
/// full fine-tuning and LoRA, 2 ranks and 3 at uneven shares.
#[test]
fn streamed_trainer_under_tensor_parallelism_trains_like_one_rank() {
    use rlx_kimi_k3::tp::{TpSource, merge_streamed};
    use rlx_kimi_k3::train_stream::{StreamOptions, StreamTrainer};
    let dir = TempDir::new("rlx-kimi-tp-stream");
    let synth = SynthSpec {
        kda_heads: 6,
        mla_heads: 6,
        ..SynthSpec::default()
    };
    write_synthetic_checkpoint(&dir, &synth).unwrap();
    let opts = StreamOptions {
        lr: LR,
        clip: Some(1e-3),
        seed: SEED,
        ..StreamOptions::default()
    };
    for (spec, tag) in [
        (TrainSpec::full(), "full"),
        (TrainSpec::lora(4, 8.0, &[]), "lora"),
    ] {
        let want = {
            let src = CheckpointSource::open(&dir).unwrap();
            let cfg = src.text_config().flow_config(1, SEQ);
            let b = batch(cfg.vocab);
            let mut st = StreamTrainer::new(Box::new(src), cfg, spec.clone(), opts.clone(), None);
            for _ in 0..STEPS {
                st.train_step(std::slice::from_ref(&b)).unwrap();
            }
            st.trained().clone()
        };
        for (world, shares) in [(2u32, None), (3, Some(vec![1.0, 2.0, 3.0]))] {
            let (path, spec2, opts) = (dir.to_path_buf(), spec.clone(), opts.clone());
            let mut outs = run_local_ranks(world, move |tp| {
                if let Some(s) = &shares {
                    tp.set_shares(s).unwrap();
                }
                let _scope = TpScope::training(tp);
                let src = CheckpointSource::open(&path).unwrap();
                let cfg = src.text_config().flow_config(1, SEQ);
                let b = batch(cfg.vocab);
                let tps = TpSource::new(Box::new(src), cfg.clone(), tp, spec2.clone(), SEED);
                let state = tps.state();
                let cs = local_config(&cfg, &tp).unwrap();
                let mut st =
                    StreamTrainer::new(Box::new(tps), cs, spec2.clone(), opts.clone(), None)
                        .tensor_parallel(tp, state);
                for _ in 0..STEPS {
                    st.train_step(std::slice::from_ref(&b)).unwrap();
                }
                let mut full = CheckpointSource::open(&path).unwrap();
                merge_streamed(
                    &tp,
                    &mut full,
                    &cfg,
                    &spec2,
                    SEED,
                    st.trained(),
                    &st.stage.shapes,
                )
                .unwrap()
                .0
            });
            let (d, name) = worst(&want, &outs.swap_remove(0));
            eprintln!(
                "streamed {tag} world {world}: {} params, worst {d:.2e}·lr ({name})",
                want.len()
            );
            assert!(
                d < 5e-2,
                "streamed {tag} world {world}: {name} off by {d:.3e}·lr"
            );
        }
    }
}
