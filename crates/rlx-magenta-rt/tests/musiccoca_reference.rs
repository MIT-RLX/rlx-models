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

//! MusicCoCa against the release's TFLite models run by LiteRT
//! (`scripts/musiccoca_reference.py`), each stage fed the reference's own
//! input. `RLX_MUSICCOCA_DIR` names `resources/musiccoca`,
//! `RLX_MUSICCOCA_REF` the reference, `RLX_MUSICCOCA_DEVICE` the device.

use rlx_magenta_rt::musiccoca::{self, MusicCoCa};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "lengths");
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n).sqrt() as f32
}

fn f32s(st: &SafeTensors, k: &str) -> Vec<f32> {
    let t = st.tensor(k).unwrap();
    t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn i32s(st: &SafeTensors, k: &str) -> Vec<i32> {
    let t = st.tensor(k).unwrap();
    t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

#[test]
fn musiccoca_matches_the_reference() {
    let (Some(dir), Some(r)) = (
        rlx_ir::env::var("RLX_MUSICCOCA_DIR").map(PathBuf::from),
        rlx_ir::env::var("RLX_MUSICCOCA_REF").map(PathBuf::from),
    ) else {
        eprintln!("RLX_MUSICCOCA_DIR / RLX_MUSICCOCA_REF unset — skipping");
        return;
    };
    let device = match rlx_ir::env::var("RLX_MUSICCOCA_DEVICE").as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => d.parse().expect("RLX_MUSICCOCA_DEVICE"),
    };
    let bytes = std::fs::read(r).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let mut m = MusicCoCa::open(&dir, device).unwrap();
    let texts = [
        "flute",
        "Dark ambient techno with heavy, distorted bass!",
        "jazz piano trio, brushes on snare",
    ];
    let ids = i32s(&st, "text_ids");
    let raw = f32s(&st, "text_raw");
    let noise = f32s(&st, "mapper_noise");
    let mapped = f32s(&st, "mapper_out");
    let mut worst = 0f32;
    for (i, t) in texts.iter().enumerate() {
        let (mine, _) = m.text_ids(t);
        assert_eq!(mine, ids[i * 128..(i + 1) * 128], "ids of {t:?}");
        let e = m.text_raw(t).unwrap();
        let err = rel(&e, &raw[i * 768..(i + 1) * 768]);
        let n = musiccoca::numpy_randn(i as u32, 768);
        assert_eq!(n, noise[i * 768..(i + 1) * 768], "numpy noise, seed {i}");
        let mo = m.mapper_raw(&raw[i * 768..(i + 1) * 768], &n).unwrap();
        let err2 = rel(&mo, &mapped[i * 768..(i + 1) * 768]);
        eprintln!("text {i}: encoder {err:.2e}, mapper {err2:.2e}");
        worst = worst.max(err).max(err2);
    }
    let mel = m.log_mel(&f32s(&st, "wave")).unwrap();
    let e_mel = rel(&mel, &f32s(&st, "mel"));
    let music = m.music_raw(&f32s(&st, "mel")).unwrap();
    let e_music = rel(&music, &f32s(&st, "music_raw"));
    eprintln!("log-mel {e_mel:.2e}, music encoder {e_music:.2e}");
    let tok_in = f32s(&st, "tok_in");
    let tokens = i32s(&st, "tokens");
    for (i, e) in tok_in.chunks(768).enumerate() {
        let t = m.tokenize(e).unwrap();
        let want: Vec<u32> = tokens[i * 12..(i + 1) * 12]
            .iter()
            .map(|&x| x as u32)
            .collect();
        assert_eq!(t.to_vec(), want, "tokens of row {i}");
    }
    eprintln!(
        "tokens {} / {} rows equal",
        tok_in.len() / 768,
        tok_in.len() / 768
    );
    assert!(
        worst.max(e_mel).max(e_music) < 1e-4,
        "{worst:.2e} {e_mel:.2e} {e_music:.2e}"
    );
}
