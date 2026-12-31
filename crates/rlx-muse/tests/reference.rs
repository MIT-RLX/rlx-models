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

//! Tiny random checkpoints against transformers in float64
//! (`scripts/muse_reference.py`). Skipped without `RLX_MUSE_REF_DIR`, the
//! directory holding `glimmer`, `glimmer15`, `spark` and `spark-nvfp4`. `RLX_MUSE_DEVICE`
//! picks the backend.

use rlx_muse::audio::AudioTower;
use rlx_muse::media::Patches;
use rlx_muse::vision::VisionTower;
use rlx_muse::{Experts, MuseModel, MuseOptions, MuseSource, Prompt};
use rlx_runtime::Device;
use std::path::PathBuf;

const KINDS: [&str; 4] = ["glimmer", "glimmer15", "spark", "spark-nvfp4"];

struct Reference {
    dir: PathBuf,
    bytes: Vec<u8>,
}

impl Reference {
    fn open(kind: &str) -> Option<Self> {
        let Some(root) = rlx_ir::env::var("RLX_MUSE_REF_DIR") else {
            eprintln!("skip: set RLX_MUSE_REF_DIR (scripts/muse_reference.py)");
            return None;
        };
        let dir = PathBuf::from(root).join(kind);
        let bytes = std::fs::read(dir.join("reference.safetensors")).unwrap();
        Some(Self { dir, bytes })
    }

    fn raw(&self, k: &str) -> Vec<[u8; 4]> {
        let st = safetensors::SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor(k).unwrap();
        t.data().as_chunks::<4>().0.to_vec()
    }

    fn f(&self, k: &str) -> Vec<f32> {
        self.raw(k).into_iter().map(f32::from_le_bytes).collect()
    }

    fn i(&self, k: &str) -> Vec<usize> {
        self.raw(k)
            .into_iter()
            .map(|b| i32::from_le_bytes(b) as usize)
            .collect()
    }

    fn ids(&self, k: &str) -> Vec<u32> {
        self.i(k).into_iter().map(|x| x as u32).collect()
    }
}

/// CUDA's default TF32 matmuls are good to ~1e-3; parity is checked in f32.
fn device() -> Device {
    rlx_ir::env::set("RLX_CUDA_NO_TF32", "1");
    rlx_ir::env::var("RLX_MUSE_DEVICE").map_or(Device::Cpu, |d| rlx_cli::parse_device(&d).unwrap())
}

fn options() -> MuseOptions {
    let mut o = MuseOptions::new(device());
    o.context = 96;
    o.prefill_chunk = Some(7);
    o
}

/// Largest difference over the reference's RMS.
fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
    let d = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, |m: f32, d| {
            // `f32::max` would drop a NaN.
            if d.is_nan() { f32::INFINITY } else { m.max(d) }
        });
    d / rms
}

#[track_caller]
fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    let o = off(got, want);
    eprintln!("{what}: {o:.1e}");
    assert!(o < tol, "{what}: off by {o:e}");
}

#[test]
fn text_logits_and_layer_outputs() {
    for kind in KINDS {
        let Some(r) = Reference::open(kind) else {
            return;
        };
        let mut o = options();
        o.taps = (0..5).collect();
        let mut m = MuseModel::open(&r.dir, o).unwrap();
        let ids = r.ids("ids");
        let got = m.step(&Prompt::from(&ids[..]), true).unwrap();
        for l in 0..5 {
            close(
                &format!("{kind} layer {l}"),
                &got.taps[l],
                &r.f(&format!("hidden.{l}")),
                1e-3,
            );
        }
        close(&format!("{kind} logits"), &got.logits, &r.f("logits"), 1e-3);
    }
}

/// A prompt of several chunks returns its last token's logits and no others,
/// whether or not each executable replaces the one before.
#[test]
fn chunked_prompt_returns_one_row() {
    for kind in ["glimmer", "spark"] {
        let Some(r) = Reference::open(kind) else {
            return;
        };
        let (ids, want) = (r.ids("ids"), r.f("logits"));
        for one_graph in [true, false] {
            let mut o = options();
            o.one_graph = one_graph;
            let mut m = MuseModel::open(&r.dir, o).unwrap();
            let v = m.cfg.vocab;
            // 2 full chunks and a part, then one token.
            for (from, to) in [(0, 17), (17, 18), (18, 27)] {
                let got = m.step(&Prompt::from(&ids[from..to]), false).unwrap();
                let what = format!("{kind} one_graph {one_graph}, {to} tokens");
                close(&what, &got.logits, &want[(to - 1) * v..][..v], 1e-3);
            }
        }
    }
}

/// One token at a time, past the sliding window, with and without resident K/V.
#[test]
fn decode_matches() {
    for kind in ["glimmer", "spark"] {
        let Some(r) = Reference::open(kind) else {
            return;
        };
        for resident in [true, false] {
            let mut o = options();
            o.resident_kv = resident;
            let mut m = MuseModel::open(&r.dir, o).unwrap();
            let (ids, want) = (r.ids("ids"), r.f("logits"));
            let mut got = m.step(&Prompt::from(&ids[..5]), true).unwrap().logits;
            for id in &ids[5..] {
                got.extend(m.feed(&[*id]).unwrap());
            }
            close(
                &format!("{kind} decode, resident {resident}"),
                &got,
                &want,
                1e-3,
            );
        }
    }
}

/// Take back tokens and feed them again, as speculative decoding does.
#[test]
fn rollback_matches() {
    for kind in ["glimmer", "spark"] {
        let Some(r) = Reference::open(kind) else {
            return;
        };
        let mut o = options();
        o.rollback = 6;
        let mut m = MuseModel::open(&r.dir, o).unwrap();
        let (ids, want) = (r.ids("ids"), r.f("logits"));
        m.step(&Prompt::from(&ids[..15]), false).unwrap();
        // One right token and four wrong ones.
        m.verify(&[ids[15], 3, 4, 5, 6], 6).unwrap();
        m.truncate(16).unwrap();
        let got = m.verify(&ids[16..21], 6).unwrap();
        close(
            &format!("{kind} after rollback"),
            &got.logits,
            &want[16 * 128..21 * 128],
            1e-3,
        );
    }
}

#[test]
fn paged_experts_match() {
    for kind in ["spark", "spark-nvfp4"] {
        let Some(r) = Reference::open(kind) else {
            return;
        };
        let mut o = options();
        o.experts = Experts::Paged;
        // Room for everything, and for about two experts.
        for cache in [1 << 30, 36_000] {
            o.cache_bytes = cache;
            let mut m = MuseModel::open(&r.dir, o.clone()).unwrap();
            let ids = r.ids("ids");
            let mut got = m.step(&Prompt::from(&ids[..20]), true).unwrap().logits;
            for id in &ids[20..] {
                got.extend(m.feed(&[*id]).unwrap());
            }
            assert!(m.paged().unwrap().reads().1 > 0);
            close(
                &format!("{kind} paged, cache {cache}"),
                &got,
                &r.f("logits"),
                1e-3,
            );
        }
    }
}

#[test]
fn media_rows_and_logits() {
    for kind in KINDS {
        let Some(r) = Reference::open(kind) else {
            return;
        };
        let src = MuseSource::open(&r.dir).unwrap();
        let mut tower = VisionTower::new(&src, device()).unwrap();
        let mut rows = Vec::new();
        for (name, video) in [("image", false), ("video", true)] {
            let (px, grid) = (r.f(&format!("{name}_px")), r.i(&format!("{name}_grid")));
            let mut got = Vec::new();
            for part in px.chunks(px.len() / grid[0]) {
                let p = Patches {
                    gh: grid[1],
                    gw: grid[2],
                    data: part.to_vec(),
                };
                got.extend(tower.encode(&src, &p, video).unwrap());
            }
            close(
                &format!("{kind} {name} rows"),
                &got,
                &r.f(&format!("{name}_rows")),
                1e-3,
            );
            rows.extend(got);
        }
        if kind.starts_with("spark") {
            // Whole, and in pieces shorter than the clip.
            let want = r.f("audio_rows");
            for piece in [48, 17] {
                let mut t = AudioTower::with_piece(&src, device(), piece).unwrap();
                let got = t.encode(&r.f("pcm")).unwrap();
                close(&format!("audio rows, pieces of {piece}"), &got, &want, 1e-3);
                if piece == 17 {
                    rows.extend(got);
                }
            }
        }
        let mut m = MuseModel::from_source(src, options()).unwrap();
        let p = Prompt {
            ids: r.ids("mm_ids"),
            rows,
        };
        let got = m.step(&p, true).unwrap();
        close(
            &format!("{kind} logits with media"),
            &got.logits,
            &r.f("mm_logits"),
            2e-3,
        );
    }
}

/// The first layers of released weights against `muse_reference.py int4-prefix`.
/// `RLX_MUSE_PREFIX_DIR` holds `int4` (`muse_fetch.py prefix`) and `q4_k.gguf`
/// (`muse_fetch.py gguf-prefix`), two releases of the same INT4 weights; the GGUF
/// rounds the layer norms to bf16, so it has its own reference logits.
#[test]
fn released_prefix() {
    let Some(dir) = rlx_ir::env::var("RLX_MUSE_PREFIX_DIR").map(PathBuf::from) else {
        eprintln!("skip: set RLX_MUSE_PREFIX_DIR (scripts/muse_fetch.py prefix)");
        return;
    };
    let Some(r) = Reference::open("int4-prefix") else {
        return;
    };
    let ids = r.ids("ids");
    for (file, key) in [("int4", "logits"), ("q4_k.gguf", "logits_gguf")] {
        let want = r.f(key);
        let mut o = MuseOptions::new(device());
        o.context = 64;
        let mut m = MuseModel::open(dir.join(file), o).unwrap();
        let v = m.cfg.vocab;
        let mut got = m.step(&Prompt::from(&ids[..30]), true).unwrap().logits;
        for id in &ids[30..] {
            got.extend(m.feed(&[*id]).unwrap());
        }
        let top = |x: &[f32]| rlx_runtime::samplers::argmax_logits(x);
        let same = got
            .chunks(v)
            .zip(want.chunks(v))
            .filter(|(a, b)| top(a) == top(b))
            .count();
        eprintln!("released {file}: same argmax at {same} of {}", ids.len());
        close(&format!("released {file} logits"), &got, &want, 5e-3);
    }
}
