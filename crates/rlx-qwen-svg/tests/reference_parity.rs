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

//! Sample-for-sample parity with Qwen-SVG's JavaScript decoder.
//!
//! `QWEN_SVG_REFERENCE=a.svg[:b.svg…]` names published Qwen-SVG documents
//! that carry an audio track; the decoder is taken from the `<script>` of
//! the first one that has it and run in Node (`scripts/codeaudio_reference.mjs`, `NODE` to
//! pick the binary). Every listed document is decoded, plus documents this
//! crate's encoder writes. Without the variable the test passes trivially.

use std::path::{Path, PathBuf};
use std::process::Command;

use rlx_qwen_svg::codeaudio::synthesize_file;
use rlx_qwen_svg::{EncodeOptions, encode_svg, synthesize};

fn reference_samples(reference: &Path, doc: &Path, out: &Path) -> Vec<f32> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/codeaudio_reference.mjs");
    let node = std::env::var("NODE").unwrap_or_else(|_| "node".into());
    let status = Command::new(node)
        .arg(script)
        .args([reference, doc, out])
        .status()
        .expect("running node");
    assert!(
        status.success(),
        "reference decoder failed on {}",
        doc.display()
    );
    std::fs::read(out)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn assert_identical(name: &str, ours: &[f32], theirs: &[f32]) {
    assert_eq!(ours.len(), theirs.len(), "{name}: length");
    let differing: Vec<usize> = (0..ours.len())
        .filter(|&i| ours[i].to_bits() != theirs[i].to_bits())
        .collect();
    let worst = differing
        .iter()
        .map(|&i| (ours[i] - theirs[i]).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "{name}: {} samples, {} differ (max {worst:e})",
        ours.len(),
        differing.len()
    );
    assert!(
        differing.is_empty(),
        "{name}: {} samples differ, max {worst:e}",
        differing.len()
    );
}

#[test]
fn matches_the_reference_decoder() {
    let Ok(list) = std::env::var("QWEN_SVG_REFERENCE") else {
        eprintln!("QWEN_SVG_REFERENCE unset: skipping");
        return;
    };
    let docs: Vec<PathBuf> = std::env::split_paths(&list).collect();
    let reference = docs
        .iter()
        .find(|d| std::fs::read_to_string(d).is_ok_and(|s| s.contains("function synthesizeAudio")))
        .expect("no listed document carries the CodeAudio decoder script");
    let dir = std::env::temp_dir().join(format!("rlx-qwen-svg-parity-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    for doc in &docs {
        // A scene carries its track in metadata; unwrap it as the player does.
        let ours = synthesize_file(&std::fs::read_to_string(doc).unwrap()).unwrap();
        let theirs = reference_samples(reference, doc, &dir.join("ref.f32"));
        assert_identical(&doc.display().to_string(), &ours.samples, &theirs);
    }

    // Encoder output, decoded by both: noise fill and peak limiting included.
    for (rate, hop, seconds) in [
        (16000u32, 512usize, 1.5f64),
        (16000, 1024, 1.0),
        (24000, 576, 1.0),
    ] {
        let n = (rate as f64 * seconds) as usize;
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / rate as f64;
                let tone = (2.0 * std::f64::consts::PI * 330.0 * t).sin() * 0.6;
                let buzz = ((i * 7919) % 101) as f64 / 101.0 - 0.5;
                (tone + 0.3 * buzz) as f32
            })
            .collect();
        let svg = encode_svg(
            &x,
            rate,
            &EncodeOptions {
                hop,
                ..Default::default()
            },
        )
        .unwrap();
        let path = dir.join(format!("enc-{rate}-{hop}.svg"));
        std::fs::write(&path, &svg).unwrap();
        let ours = synthesize(&svg).unwrap();
        let theirs = reference_samples(reference, &path, &dir.join("ref.f32"));
        assert_identical(&path.display().to_string(), &ours.samples, &theirs);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
