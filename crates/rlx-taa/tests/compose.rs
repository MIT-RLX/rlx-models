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

//! The exported heads plus `compose` are the trained network: what a
//! renderer runs equals what was trained, for every architecture.

use rlx_runtime::{Device, Session};
use rlx_taa::{FrameBatch, FrameInputs, Net, Runner, compose};

fn ramp(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 11) % 23) as f32) / 23.0)
        .collect()
}

#[test]
fn heads_and_compose_are_the_network() {
    let s = 16usize;
    let px = s * s;
    for net in [
        Net {
            lite: false,
            kernel: true,
            ..Net::default()
        },
        Net {
            lite: true,
            kernel: true,
            ..Net::default()
        },
        Net {
            lite: true,
            kernel: false,
            ..Net::default()
        },
        Net {
            lite: true,
            kernel: true,
            full_kernel: true,
            ..Net::default()
        },
        Net {
            lite: true,
            kernel: true,
            full_kernel: true,
            quarter: true,
            ..Net::default()
        },
    ] {
        // Trained-looking weights: the initial ones, perturbed so every head
        // varies across the frame.
        let params: Vec<Vec<f32>> = net
            .init(9)
            .into_iter()
            .zip(net.params())
            .enumerate()
            .map(|(k, (v, spec))| {
                if spec.learned {
                    v.iter()
                        .enumerate()
                        .map(|(i, x)| x + 0.05 * ((i * 7 + k) % 11) as f32 / 11.0 - 0.025)
                        .collect()
                } else {
                    v
                }
            })
            .collect();
        let no_history: Vec<f32> = (0..px)
            .map(|i| if i % 13 == 0 { 1.0 } else { 0.0 })
            .collect();
        let f = FrameInputs {
            color: ramp(3 * px, 1),
            history: ramp(3 * px, 2),
            no_history: no_history.clone(),
            cues: ramp(3 * px, 3),
        };
        let mut b = FrameBatch::default();
        b.push(&f);
        let mut runner = Runner::new(net, 1, s, s, Device::Cpu);
        let whole = runner.run(&params, &b);

        let mut heads = Session::new(Device::Cpu).compile(net.heads(1, s, s));
        for (spec, v) in net.params().iter().zip(&params) {
            heads.set_param(&spec.name, v);
        }
        let outs = if net.lite {
            // The 2×2 average of the concatenated inputs.
            let planes: Vec<&[f32]> = (0..3)
                .map(|c| &f.color[c * px..(c + 1) * px])
                .chain((0..3).map(|c| &f.history[c * px..(c + 1) * px]))
                .chain(std::iter::once(&f.no_history[..]))
                .chain((0..3).map(|c| &f.cues[c * px..(c + 1) * px]))
                .collect();
            let fs = net.feature_scale();
            let h = s / fs;
            let features: Vec<f32> = planes
                .iter()
                .flat_map(|p| {
                    (0..h * h).map(move |i| {
                        let (x, y) = (fs * (i % h), fs * (i / h));
                        let mut acc = 0.0;
                        for dy in 0..fs {
                            for dx in 0..fs {
                                acc += p[(y + dy) * s + x + dx];
                            }
                        }
                        acc / (fs * fs) as f32
                    })
                })
                .collect();
            heads.run(&[("features", &features)])
        } else {
            heads.run(&[
                ("color", &f.color),
                ("history", &f.history),
                ("no_history", &f.no_history),
                ("cues", &f.cues),
            ])
        };
        let head_size = s / net.feature_scale();
        let composed = if net.full_kernel {
            let at = |name: &str| net.params().iter().position(|p| p.name == name).unwrap();
            let branch = rlx_taa::FilterBranch {
                fk0: &params[at("fk0")],
                fk0_b: &params[at("fk0_b")],
                head_k: &params[at("head_k")],
                head_k_b: &params[at("head_k_b")],
            };
            rlx_taa::compose_full_kernel(
                s,
                head_size,
                &outs[0],
                &outs[1],
                &outs[2],
                &branch,
                &f.color,
                &f.history,
                &no_history,
                &f.cues,
            )
        } else {
            compose(
                s,
                head_size,
                if net.full_kernel { s } else { head_size },
                &outs[0],
                &outs[1],
                net.kernel.then(|| outs[2].as_slice()),
                &f.color,
                &f.history,
                &no_history,
            )
        };
        let worst = whole
            .iter()
            .zip(&composed)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-5,
            "{net:?}: heads + compose differ from the network by {worst:e}"
        );
    }
}

/// The unrolled trainer's warp is the CPU warp, and its gradient reaches the
/// frame before: one step through two frames moves the loss as finite
/// differences of the network's output say it should — checked by the loss
/// falling over a few steps on a fixed batch.
#[test]
fn the_unrolled_warp_matches_and_trains() {
    use rlx_taa::{TrainConfig, UnrollFrame, UnrollTrainer, WarpTable, warp};
    let s = 16usize;
    let px = s * s;
    // A sub-pixel shift, the same everywhere.
    let (mx, my) = (vec![0.4f32; px], vec![-0.3f32; px]);
    let img = ramp(3 * px, 5);
    let (cpu, valid) = warp(&img, 3, s, &mx, &my);
    let mut t = WarpTable::default();
    t.push(0, s, &mx, &my);
    for i in 0..px {
        if !valid[i] {
            continue;
        }
        for c in 0..3 {
            let mut acc = 0.0;
            for k in 0..4 {
                let row = t.rows[k][i] as usize;
                acc += img[c * px + row] * t.weights[k][i];
            }
            assert!(
                (acc - cpu[c * px + i]).abs() < 1e-5,
                "pixel {i}: table {acc} against warp {}",
                cpu[c * px + i]
            );
        }
    }
    let net = Net {
        lite: true,
        ..Net::default()
    };
    let mut tr = UnrollTrainer::new(
        net,
        2,
        1,
        s,
        s,
        rlx_runtime::Device::Cpu,
        TrainConfig {
            learning_rate: 3e-3,
            ..Default::default()
        },
    );
    let frame = |history: bool| {
        let mut f = UnrollFrame::default();
        f.x.push(&FrameInputs {
            color: ramp(3 * px, 1),
            history: if history { ramp(3 * px, 2) } else { vec![] },
            no_history: valid.iter().map(|&v| if v { 0.0 } else { 1.0 }).collect(),
            cues: vec![0.0; 3 * px],
        });
        f.target = ramp(3 * px, 7);
        f.target_change = vec![0.0; 3 * px];
        f.table = t.clone();
        f
    };
    let frames = [frame(true), frame(false)];
    let first = tr.step(&frames).unwrap();
    let mut last = first;
    for _ in 0..30 {
        last = tr.step(&frames).unwrap();
    }
    assert!(
        last < first * 0.9,
        "training through two frames lowers the loss: {first} -> {last}"
    );
}
