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

//! The released checkpoints' own headers: configuration, every tensor the
//! graphs read, its shape and a storage format with a decoder.
//!
//! `scripts/muse_fetch.py headers REPO DIR/NAME` makes the files (real
//! headers, holes for weights). Skipped without `RLX_MUSE_HEADERS_DIR`.

use rlx_muse::audio::AudioConfig;
use rlx_muse::chat::Template;
use rlx_muse::vision::VisionConfig;
use rlx_muse::{Family, MuseSource};
use std::path::{Path, PathBuf};

fn root() -> Option<PathBuf> {
    let r = rlx_ir::env::var("RLX_MUSE_HEADERS_DIR").map(PathBuf::from);
    if r.is_none() {
        eprintln!("skip: set RLX_MUSE_HEADERS_DIR (scripts/muse_fetch.py headers)");
    }
    r
}

fn check(src: &MuseSource, what: &str, expected: Vec<(String, Vec<usize>)>) {
    let mut kinds: Vec<String> = Vec::new();
    for (key, shape) in &expected {
        let i = src.info(key).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(&i.shape, shape, "{what}: {key}");
        i.bytes().unwrap_or_else(|e| panic!("{what}: {key}: {e}"));
        let k = format!("{:?}", i.dtype);
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    eprintln!("{what}: {} tensors, {kinds:?}", expected.len());
}

fn text(path: &Path, family: Family, template: Template) {
    let src = MuseSource::open(path).unwrap();
    let c = src.config().unwrap();
    let (layers, d) = match family {
        Family::Glimmer => (52, 6656),
        Family::Spark => (62, 8192),
    };
    assert_eq!(
        (c.family, c.layers, c.hidden, c.vocab, c.window),
        (family, layers, d, 202_048, 2048)
    );
    // Three sliding layers for each global one, which has no rotation.
    assert_eq!(c.swa.iter().filter(|s| !**s).count(), layers.div_ceil(4));
    assert_eq!(c.swa, c.rope);
    assert!(
        c.eos.contains(&200_001) && c.eos.contains(&200_008),
        "{:?}",
        c.eos
    );
    check(&src, &path.display().to_string(), c.expected_tensors());
    assert_eq!(Template::detect(&src), template);
}

fn vision(path: &Path, out: usize, v15: bool) {
    let src = MuseSource::open(path).unwrap();
    let c = VisionConfig::from_source(&src).unwrap();
    assert_eq!(
        (c.layers, c.hidden, c.heads, c.patch, c.merge, c.grid),
        (50, 1536, 16, 14, 2, 32)
    );
    assert_eq!(
        (c.swapped_table, c.video_pool),
        (!v15, if v15 { 2 } else { 1 })
    );
    assert_eq!(c.global.iter().filter(|g| **g).count(), 13);
    check(
        &src,
        &format!("{} vision", path.display()),
        c.expected_tensors(8960, 4096, out),
    );
}

#[test]
fn glimmer() {
    let Some(r) = root() else { return };
    for (dir, v15) in [
        ("Muse-Glimmer-30B", false),
        ("Muse-Glimmer-1.5-30B", true),
        ("Muse-Glimmer-1.5-30B-INT4", true),
        ("Muse-Glimmer-1.5-30B-NVFP4", true),
    ] {
        let t = if v15 {
            Template::Glimmer15
        } else {
            Template::Glimmer1
        };
        text(&r.join(dir), Family::Glimmer, t);
        vision(&r.join(dir), 6656, v15);
    }
    let g = r.join("Muse-Glimmer-30B-GGUF");
    text(
        &g.join("Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"),
        Family::Glimmer,
        Template::Glimmer1,
    );
    text(
        &g.join("Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf"),
        Family::Glimmer,
        Template::Glimmer1,
    );
    vision(&g.join("mmproj-Muse-Glimmer-30B-Q4_K_M.gguf"), 6656, false);
    let g = r.join("Muse-Glimmer-1.5-30B-GGUF");
    // A directory with one text GGUF beside its mmproj and drafter.
    text(&g, Family::Glimmer, Template::Glimmer15);
    vision(&g.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"), 6656, true);
}

#[test]
fn spark() {
    let Some(r) = root() else { return };
    for dir in [
        "Muse-Spark-Open-816B-A42B",
        "Muse-Spark-Open-816B-A42B-NVFP4",
        "spark-gguf",
    ] {
        text(&r.join(dir), Family::Spark, Template::Spark);
        let media = if dir == "spark-gguf" {
            r.join(dir).join("mmproj-BF16.gguf")
        } else {
            r.join(dir)
        };
        vision(&media, 8192, false);
        let src = MuseSource::open(&media).unwrap();
        let a = AudioConfig::from_source(&src).unwrap();
        assert_eq!(
            (a.samples_per_token(), a.widths.last()),
            (1920, Some(&2048))
        );
        check(
            &src,
            &format!("{} audio", media.display()),
            a.expected_tensors(4, 8192),
        );
    }
}

/// Meta's drafters read by `rlx-dflash`, for these models' taps.
#[test]
fn drafters() {
    let Some(r) = root() else { return };
    for f in [
        "Muse-Glimmer-30B-GGUF/dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
        "Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    ] {
        let g = rlx_gguf::GgufFile::header_from_path(r.join(f)).unwrap();
        let c = rlx_dflash::DflashConfig::from_gguf(&g).unwrap();
        eprintln!("{f}: block {}, taps {:?}", c.block_size, c.target_layers);
        assert_eq!((c.hidden_size, c.vocab_size), (6656, 202_048));
        assert!(c.target_layers.iter().all(|&l| (1..=52).contains(&l)));
    }
}
