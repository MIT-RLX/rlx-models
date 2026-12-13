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

//! Against `scripts/flung_reference.py` (a torch transcription of the
//! release's modeling and sampling code, tiny random model). `RLX_FLUNG_REF`
//! names its `--out`; `RLX_FLUNG_DEVICE` the device (default `cpu`).
//!
//! Checked: one denoiser forward after a cached past (logits, flow velocity,
//! the block's layer-0 K/V), then a whole generation — prompt prefill on the
//! block grid, two reply blocks, SDE backtracks, top-p clean estimates and
//! re-noising — replaying the reference's Gaussian draws. (The Euler jump is
//! unreachable with the release's fixed `t_min = 0.01 > eps_min`.)

use rlx_flung::{Flung, Noise, SampleSettings};
use rlx_runtime::Device;
use std::path::PathBuf;

fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn u32s(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

struct Replay(std::vec::IntoIter<Vec<f32>>);

impl Noise for Replay {
    fn fill(&mut self, out: &mut [f32]) {
        let z = self.0.next().expect("more draws than the reference made");
        assert_eq!(z.len(), out.len(), "draw shape");
        out.copy_from_slice(&z);
    }
}

#[test]
fn flung_matches_the_reference() {
    let Some(dir) = rlx_ir::env::var("RLX_FLUNG_REF").map(PathBuf::from) else {
        eprintln!("RLX_FLUNG_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_FLUNG_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_FLUNG_DEVICE"),
    };
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let mut m = Flung::open(&dir.join("model"), device).unwrap();

    let f = &r["forward"];
    let range = |v: &serde_json::Value| -> Vec<usize> {
        let a = u32s(v);
        (a[0] as usize..a[1] as usize).collect()
    };
    let (logits, flow, kv) = m
        .denoise_once(
            &u32s(&f["past_ids"]),
            &range(&f["past_pos"]),
            &floats(&f["x"]),
            &floats(&f["hint"]),
            f["t"].as_f64().unwrap() as f32,
            f["t_ref"].as_f64().unwrap() as f32,
            &range(&f["pos"]),
        )
        .unwrap();
    for (name, got, want) in [
        ("logits", &logits, floats(&f["logits"])),
        ("flow", &flow, floats(&f["r"])),
        ("k0", &kv[0], floats(&f["k0"])),
        ("v0", &kv[1], floats(&f["v0"])),
    ] {
        let e = rel(got, &want);
        eprintln!("{name}: relative error {e:.2e}");
        assert!(e < 1e-4, "{name}: {e:.2e}");
    }

    let g = &r["generate"];
    let draws: Vec<Vec<f32>> = g["noise"].as_array().unwrap().iter().map(floats).collect();
    let n_draws = draws.len();
    let mut noise = Replay(draws.into_iter());
    let s = SampleSettings {
        steps: g["steps"].as_u64().unwrap() as usize,
        stable_stop: g["stable_stop"].as_u64().unwrap() as usize,
        temperature: g["temperature"].as_f64().unwrap() as f32,
        top_p: g["top_p"].as_f64().unwrap() as f32,
        max_new_tokens: g["max_new"].as_u64().unwrap() as usize,
    };
    let ids = m
        .generate(&u32s(&g["prompt"]), u32::MAX, &s, &mut noise)
        .unwrap();
    assert_eq!(noise.0.len(), 0, "used fewer of the {n_draws} draws");
    assert_eq!(ids, u32s(&g["ids"]), "generated ids");
}
