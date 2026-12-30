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

//! The published weights against transformers. Each test needs files named by variables of the
//! environment, and does nothing without them:
//!
//! * `MUSE_GLIMMER_MMPROJ`, an mmproj GGUF file, with `MUSE_GLIMMER_VISION`, files of
//!   `scripts/muse_glimmer_dump_reference.py vision` separated by commas;
//! * `MUSE_GLIMMER_MODEL`, the GGUF file of the language model, with `MUSE_GLIMMER_TEXT`, files of
//!   `... text`;
//! * `MUSE_GLIMMER_MODEL` with `MUSE_GLIMMER_TOKENIZER`, a directory with the published
//!   `tokenizer.json` and `chat_template.jinja`.
//!
//! `MUSE_GLIMMER_LIMIT` is the largest accepted error relative to the largest value.

use std::time::Instant;

use rlx_muse_glimmer::{Message, Patches, Prompt, Setting, Text, Vision};
use rlx_runtime::Device;
use safetensors::SafeTensors;

fn files(model: &str, reference: &str) -> Option<(String, Vec<(String, Vec<u8>)>)> {
    let (Ok(model), Ok(list)) = (std::env::var(model), std::env::var(reference)) else {
        eprintln!("SKIPPED: {model} and {reference} are not set");
        return None;
    };
    let read = |p: &str| (p.to_string(), std::fs::read(p).unwrap());
    Some((model, list.split(',').map(read).collect()))
}

fn floats(file: &SafeTensors, name: &str) -> Vec<f32> {
    let t = file.tensor(name).unwrap();
    let (words, _) = t.data().as_chunks::<4>();
    words.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

fn ints(file: &SafeTensors, name: &str) -> Vec<u32> {
    floats(file, name).into_iter().map(f32::to_bits).collect()
}

#[track_caller]
fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let off = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let square = |v: &mut dyn Iterator<Item = f32>| v.map(|x| f64::from(x).powi(2)).sum::<f64>();
    let error = square(&mut got.iter().zip(want).map(|(a, b)| a - b));
    let all = square(&mut want.iter().copied());
    println!(
        "{what}: largest {:.1e}, rms {:.1e}",
        off / max,
        (error / all).sqrt()
    );
    let limit = std::env::var("MUSE_GLIMMER_LIMIT").map_or(5e-3, |v| v.parse().unwrap());
    assert!(off <= limit * max, "{what}: off by {off} of {max}");
}

#[test]
fn encoder() {
    let Some((model, references)) = files("MUSE_GLIMMER_MMPROJ", "MUSE_GLIMMER_VISION") else {
        return;
    };
    let mut vision = Vision::open(model.as_ref(), Device::Cpu).unwrap();
    for (name, data) in references {
        let file = SafeTensors::deserialize(&data).unwrap();
        let grid = ints(&file, "grid");
        let data = floats(&file, "patches");
        // The frames of a picture are the same.
        let row = vision.config().patch_len();
        let video = data.chunks(row).any(|p| p[..row / 2] != p[row / 2..]);
        let patches = Patches {
            height: grid[1] as usize,
            width: grid[2] as usize,
            data,
            video,
        };
        let start = Instant::now();
        let got = vision.encode(&patches).unwrap();
        let first = start.elapsed();
        let start = Instant::now();
        assert_eq!(got, vision.encode(&patches).unwrap());
        println!(
            "{name}: grid {grid:?}, {first:.1?} with loading, then {:.1?}",
            start.elapsed()
        );
        close(&got, &floats(&file, "tokens"), &name);
    }
    assert_eq!(vision.unused().unwrap(), Vec::<String>::new());
}

#[test]
fn language_model() {
    let Some((model, references)) = files("MUSE_GLIMMER_MODEL", "MUSE_GLIMMER_TEXT") else {
        return;
    };
    let mut text = Text::open(model.as_ref(), Device::Cpu).unwrap();
    let vocab = text.config().vocab;
    for (name, data) in references {
        let file = SafeTensors::deserialize(&data).unwrap();
        let ids = ints(&file, "ids");
        let want = floats(&file, "logits");
        text.clear();
        let mut start = 0;
        for (at, want) in ints(&file, "at").into_iter().zip(want.chunks(vocab)) {
            let end = at as usize + 1;
            let clock = Instant::now();
            let got = text.read(&text.embed(&ids[start..end]).unwrap()).unwrap();
            println!("{name}: {} tokens in {:.1?}", end - start, clock.elapsed());
            close(&got, want, &format!("{name} after {end}"));
            let best = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
            assert_eq!(best(&got), best(want), "{name} after {end}");
            start = end;
        }
    }
    assert_eq!(text.unused().unwrap(), Vec::<String>::new());
}

/// The vocabulary and template in a GGUF file against the ones of the repository.
#[test]
fn tokenizer() {
    let (Ok(model), Ok(dir)) = (
        std::env::var("MUSE_GLIMMER_MODEL"),
        std::env::var("MUSE_GLIMMER_TOKENIZER"),
    ) else {
        eprintln!("SKIPPED: MUSE_GLIMMER_MODEL and MUSE_GLIMMER_TOKENIZER are not set");
        return;
    };
    let dir = std::path::Path::new(&dir);
    let template = dir.join("chat_template.jinja");
    let clock = Instant::now();
    let ours = Prompt::open(model.as_ref(), None, None).unwrap();
    println!("vocabulary of the GGUF file: {:.1?}", clock.elapsed());
    let clock = Instant::now();
    let want = Prompt::open(model.as_ref(), Some(dir), Some(&template)).unwrap();
    println!("tokenizer.json: {:.1?}", clock.elapsed());
    let mut texts: Vec<String> = [
        "Hello, world!  Two  spaces\n\n\tand a tab\r\n",
        "don't I'LL we've 1234567890 3.14 1,000,000",
        "na\u{ef}ve caf\u{e9} e\u{301} \u{fb01} \u{a0}\u{3000}\u{200b}",
        "\u{4f60}\u{597d}\u{4e16}\u{754c} \u{3053}\u{3093}\u{306b}\u{3061}\u{306f} \u{d55c}\u{ae00}",
        "\u{627}\u{644}\u{639}\u{631}\u{628}\u{64a}\u{629} \u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940}",
        "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467} \u{1f3f3}\u{fe0f}",
        "fn main() { println!(\"{}\", x[0] >> 2); } // <|patch|> <|start|>",
        "",
        " ",
    ]
    .map(String::from)
    .into();
    texts.push(std::fs::read_to_string(&template).unwrap());
    // Each code point of the first planes, with what comes before and after it.
    let all: Vec<char> = (1..0x3000)
        .chain(0x1f300..0x1f700)
        .filter_map(char::from_u32)
        .collect();
    texts.extend(all.chunks(97).map(|c| c.iter().collect::<String>()));
    texts.extend(
        all.chunks(97)
            .map(|c| c.iter().map(|c| format!("a{c} ")).collect::<String>()),
    );
    for text in &texts {
        let ids = want.encode(text).unwrap();
        assert_eq!(ours.encode(text).unwrap(), ids, "{text:?}");
        assert_eq!(
            ours.decode(&ids).unwrap(),
            want.decode(&ids).unwrap(),
            "{text:?}"
        );
    }
    let messages = [
        Message::new("system", "Be brief."),
        Message::new("user", "Hi"),
    ];
    let setting = Setting {
        date: Some("2026-03-04".into()),
        ..Setting::default()
    };
    let text = want.render(&messages, &setting).unwrap();
    assert_eq!(ours.render(&messages, &setting).unwrap(), text);
    println!("{} texts\n{text}", texts.len());
}
