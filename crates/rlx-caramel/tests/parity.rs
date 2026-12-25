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

//! Against the published code run in f32 (`scripts/caramel_dump_reference.py`): tiny random
//! models always, the published one when `RLX_CARAMEL_DIR` is set.

use std::collections::HashMap;

use rlx_caramel::config::Config;
use rlx_caramel::noise::Noise;
use rlx_caramel::sound::{Take, choose, master};
use rlx_caramel::tokenizer::Tokenizer;
use rlx_caramel::{Caramel, Guidance, Options, Precision, Tone};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

const TINY: [&[u8]; 2] = [
    include_bytes!("fixtures/tiny_a.safetensors"),
    include_bytes!("fixtures/tiny_b.safetensors"),
];
const SOUND: &[u8] = include_bytes!("fixtures/sound.safetensors");
const VOICES: [&str; 2] = ["caramel-2-female", "caramel-2-male"];

fn floats(file: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let t = file.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    let raw = t.data();
    match t.dtype() {
        Dtype::F32 => (raw.chunks_exact(4))
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        Dtype::I32 => (raw.chunks_exact(4))
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        Dtype::I16 => (raw.chunks_exact(2))
            .map(|b| f32::from(i16::from_le_bytes(b.try_into().unwrap())) / 32768.0)
            .collect(),
        other => panic!("{name} is {other:?}"),
    }
}

fn metadata(bytes: &[u8], key: &str) -> String {
    let (_, meta) = SafeTensors::read_metadata(bytes).unwrap();
    meta.metadata().as_ref().unwrap()[key].clone()
}

/// The checkpoint inside a fixture, file by file.
fn checkpoint(bytes: &[u8]) -> HashMap<String, Vec<u8>> {
    let file = SafeTensors::deserialize(bytes).unwrap();
    let mut out = HashMap::from([
        ("config.json".into(), metadata(bytes, "config").into_bytes()),
        (
            "tokenizer.json".into(),
            metadata(bytes, "tokenizer").into_bytes(),
        ),
    ]);
    for part in ["model", "vocoder", "voices"] {
        let own: Vec<(String, TensorView<'_>)> = (file.tensors().into_iter())
            .filter_map(|(k, v)| Some((k.strip_prefix(&format!("{part}/"))?.to_string(), v)))
            .collect();
        let data = safetensors::serialize(own, None).unwrap();
        out.insert(format!("{part}.safetensors"), data);
    }
    out
}

fn load(files: HashMap<String, Vec<u8>>, precision: Precision) -> anyhow::Result<Caramel> {
    let files = AssetSource::memory(files);
    Caramel::from_source_with(&files, None, Some(precision), Device::Cpu)
}

fn error(files: HashMap<String, Vec<u8>>) -> String {
    match load(files, Precision::Float) {
        Ok(_) => panic!("loaded"),
        Err(e) => format!("{e:#}"),
    }
}

/// The largest difference over the largest reference value.
fn distance(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "lengths");
    let top = want.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
        / top
}

fn plain(seed: u64, steps: usize, guidance: Guidance, best_of: usize) -> Options {
    Options {
        seed,
        steps,
        guidance,
        best_of,
        ..Options::default()
    }
}

#[test]
fn tiny_models_match_the_published_code() {
    for (bytes, variant) in TINY.iter().zip(["a", "b"]) {
        let want = SafeTensors::deserialize(bytes).unwrap();
        let mut tts = load(checkpoint(bytes), Precision::Float).unwrap();
        let mut ids: Vec<u32> = floats(&want, "ids").iter().map(|v| *v as u32).collect();
        ids.push(101);
        for (v, voice) in VOICES.iter().enumerate() {
            let stream = tts.takes(&ids, v, &Options::streaming()).unwrap();
            let e = distance(&stream[0].audio, &floats(&want, &format!("stream.{voice}")));
            println!("{variant} {voice} stream {e:.1e}");
            // Each patch feeds the next, and the vocoder's sines of random weights add to it.
            assert!(e < 1e-4, "stream {e}");

            let opts = plain(5, 4, Guidance::Linear120To185, 1);
            let one = tts.takes(&ids, v, &opts).unwrap();
            let e = distance(&one[0].latents, &floats(&want, &format!("one.{voice}")));
            println!("{variant} {voice} one {e:.1e}");
            assert!(e < 1e-5, "one take {e}");

            let four = tts
                .takes(&ids, v, &plain(9, 3, Guidance::Flat125, 4))
                .unwrap();
            for (k, take) in four.iter().enumerate() {
                let name = format!("batch.{voice}.{k}");
                let e = distance(&take.latents, &floats(&want, &name));
                println!("{variant} {name} {e:.1e}");
                assert!(e < 1e-5, "{name} {e}");
                let stop = floats(&want, &format!("{name}.stop"))[0] == 1.0;
                assert_eq!(take.stopped, stop, "{name}");
            }
        }
    }
}

/// A take is the same alone, next to others, and for a longer cache.
#[test]
fn takes_do_not_depend_on_their_neighbours() {
    let mut tts = load(checkpoint(TINY[1]), Precision::Float).unwrap();
    let ids: Vec<u32> = (0..70).map(|i| 3 + i % 90).chain([101]).collect();
    let four = tts
        .takes(&ids[..8], 0, &plain(9, 3, Guidance::Flat125, 4))
        .unwrap();
    // More than one run of text rows, and more than the first capacity.
    let long = tts
        .takes(&ids, 0, &plain(9, 3, Guidance::Flat125, 1))
        .unwrap();
    assert!(!long[0].latents.is_empty());
    for (k, take) in four.iter().enumerate() {
        let opts = plain(9 + k as u64, 3, Guidance::Flat125, 1);
        let alone = tts.takes(&ids[..8], 0, &opts).unwrap().swap_remove(0);
        // Without the others it is not cut off.
        let n = take.latents.len();
        assert!(alone.latents.len() >= n && (alone.latents.len() == n || !take.stopped));
        assert!(distance(&take.latents, &alone.latents[..n]) < 1e-5);
    }
}

/// Text fed row by row, as in a page, is the text fed in one run.
#[test]
fn text_rows_one_by_one_are_the_text_at_once() {
    use rlx_caramel::model::Model;
    use rlx_caramel::weights::Weights;
    let files = checkpoint(TINY[0]);
    let cfg = Config::parse(&metadata(TINY[0], "config")).unwrap();
    let voices = Weights::new(files["voices.safetensors"].clone().into(), None).unwrap();
    let voice = Model::voice(&cfg, &voices, VOICES[1]).unwrap();
    let w = Weights::new(
        files["model.safetensors"].clone().into(),
        Some(Precision::Float),
    );
    let source = Some((
        AssetSource::memory(files.clone()),
        "model.safetensors".to_string(),
    ));
    let mut model = Model::new(&cfg, w.unwrap(), source, Device::Cpu).unwrap();
    let ids: Vec<u32> = (0..40).map(|i| (7 * i) % 120).collect();
    // Before `prepare` there is only the graph of one row.
    let (mut slow_cache, slow) = model.start(&voice, &ids, 1).unwrap();
    model.prepare(1, 200).unwrap();
    let (mut fast_cache, fast) = model.start(&voice, &ids, 1).unwrap();
    assert!(distance(&slow.steer, &fast.steer) < 1e-5);
    assert!(distance(&slow.stop, &fast.stop) < 1e-5);
    let patch = vec![0.3; cfg.patch * cfg.feat];
    let a = model.feed(&mut slow_cache, &patch).unwrap();
    let b = model.feed(&mut fast_cache, &patch).unwrap();
    assert!(distance(&a.steer, &b.steer) < 1e-5);
    // The audio row went somewhere.
    assert!(distance(&a.steer, &fast.steer) > 1e-2);
}

#[test]
fn a_stream_is_the_take_in_blocks() {
    let mut tts = load(checkpoint(TINY[0]), Precision::Float).unwrap();
    let opts = Options::streaming();
    let whole = tts.speak("hello there", None, &opts).unwrap();
    let mut blocks = Vec::new();
    tts.speak_streaming("hello there", None, &mut |b| {
        blocks.push(b.to_vec());
        true
    })
    .unwrap();
    assert_eq!(blocks.concat(), whole);
    // Two patches of four frames of six samples; the last block may be half of that.
    let (last, full) = blocks.split_last().unwrap();
    assert!(!full.is_empty() && full.iter().all(|b| b.len() == 48));
    assert!(last.len() == 48 || last.len() == 24);

    // Stopping early leaves nothing behind.
    let mut n = 0;
    tts.speak_streaming("hello there", None, &mut |_| {
        n += 1;
        false
    })
    .unwrap();
    assert_eq!(n, 1);
    assert_eq!(tts.speak("hello there", None, &opts).unwrap(), whole);

    // Tones, voices and seeds each change something.
    let other = [
        tts.speak("hello there", Some(VOICES[1]), &opts).unwrap(),
        tts.speak(
            "hello there",
            None,
            &Options {
                tone: Tone::Happy,
                ..opts.clone()
            },
        )
        .unwrap(),
        tts.speak(
            "hello there",
            None,
            &Options {
                seed: 1,
                ..opts.clone()
            },
        )
        .unwrap(),
    ];
    assert!(other.iter().all(|o| *o != whole));
}

#[test]
fn a_long_text_is_spoken_in_pieces() {
    let mut tts = load(checkpoint(TINY[0]), Precision::Float).unwrap();
    let parts = ["hello there.", "what is that?"];
    let tok = Tokenizer::from_json(metadata(TINY[0], "tokenizer").as_bytes()).unwrap();
    let most = parts
        .map(|p| tok.encode(p).len())
        .into_iter()
        .max()
        .unwrap();
    let opts = Options {
        max_tokens: most,
        ..Options::streaming()
    };
    let mut want = Vec::new();
    for p in parts {
        want.extend(tts.speak(p, None, &opts).unwrap());
    }
    let got = tts.speak(&parts.join(" "), None, &opts).unwrap();
    assert!(distance(&got, &want) < 1e-4);
}

#[test]
fn quantized_files_are_what_loading_makes() {
    let files = checkpoint(TINY[0]);
    let dir = std::env::temp_dir().join(format!("rlx-caramel-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.q8.gguf");
    let to = Precision::Q8;
    rlx_caramel::quantize(&AssetSource::memory(files.clone()), &path, to).unwrap();
    let packed = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(packed.len() < files["model.safetensors"].len() * 3 / 4);

    let opts = Options::streaming();
    let float = load(files.clone(), Precision::Float)
        .unwrap()
        .speak("hello", None, &opts);
    let made = load(files.clone(), to)
        .unwrap()
        .speak("hello", None, &opts)
        .unwrap();
    assert_ne!(made, float.unwrap(), "nothing was quantized");
    let mut files = files;
    files.remove("model.safetensors");
    files.insert("model.q8.gguf".into(), packed.clone());
    let read = Caramel::from_source(&AssetSource::memory(files.clone()), Device::Cpu);
    assert_eq!(read.unwrap().speak("hello", None, &opts).unwrap(), made);
    assert!(error(files.clone()).contains("quantized"));
    // Cut anywhere, it is an error.
    for n in [0, 3, 30, 5000, packed.len() / 2, packed.len() - 40] {
        files.insert("model.q8.gguf".into(), packed[..n].to_vec());
        assert!(load(files.clone(), to).is_err(), "cut at {n}");
    }
}

#[test]
fn text_becomes_the_published_tokens() {
    let tok = Tokenizer::from_json(metadata(TINY[0], "tokenizer").as_bytes()).unwrap();
    same_tokens(&tok, &metadata(SOUND, "tokens"));
}

fn same_tokens(tok: &Tokenizer, cases: &str) {
    let cases: Vec<(String, Vec<u32>)> = serde_json::from_str(cases).unwrap();
    assert!(cases.len() > 10);
    for (text, want) in cases {
        assert_eq!(tok.encode(&text), want, "{text:?}");
    }
}

#[test]
fn a_seed_gives_the_noise_of_mlx() {
    let file = SafeTensors::deserialize(SOUND).unwrap();
    for (seed, n) in [(0, 7), (697, 1024), ((1 << 40) + 3, 9)] {
        let mut noise = Noise::new(seed);
        for draw in 0..2 {
            assert_eq!(
                noise.normal(n),
                floats(&file, &format!("noise.{seed}.{n}.{draw}"))
            );
        }
    }
}

#[test]
fn mastering_matches_the_published_code() {
    let file = SafeTensors::deserialize(SOUND).unwrap();
    for i in 0..4 {
        let out = master(&floats(&file, &format!("master.{i}.in")));
        let out: Vec<f32> = out.into_iter().step_by(7).collect();
        let e = distance(&out, &floats(&file, &format!("master.{i}.out")));
        assert!(e < 1e-6, "{i}: {e}");
    }
    assert!(master(&[]).is_empty());
    assert_eq!(master(&[0.5]).len(), 1);
}

#[test]
fn the_published_take_is_chosen() {
    let file = SafeTensors::deserialize(SOUND).unwrap();
    let voice = floats(&file, "score.vec");
    let mut best = Vec::new();
    for case in 0..3 {
        let take = |k| Take {
            audio: floats(&file, &format!("score.{case}.{k}.wav")),
            latents: floats(&file, &format!("score.{case}.{k}.patches")),
            stopped: floats(&file, &format!("score.{case}.{k}.stop"))[0] == 1.0,
        };
        let takes: Vec<Take> = (0..4).map(take).collect();
        best.push(choose(&takes, &voice) as f32);
    }
    assert_eq!(best, floats(&file, "score.best"));
}

#[test]
fn bad_requests_are_errors_and_the_next_one_works() {
    let mut tts = load(checkpoint(TINY[0]), Precision::Float).unwrap();
    let opts = Options::streaming();
    let good = tts.speak("hello", None, &opts).unwrap();
    // The tiny vocabulary has no pauses.
    for text in ["", "  \n\u{1c}", "a <p:500> b"] {
        assert!(tts.speak(text, None, &opts).is_err());
    }
    assert!(tts.speak("hello", Some("nobody"), &opts).is_err());
    for bad in [
        Options {
            steps: 1,
            ..opts.clone()
        },
        Options {
            best_of: 0,
            ..opts.clone()
        },
        Options {
            best_of: 5,
            ..opts.clone()
        },
        Options {
            max_tokens: 0,
            ..opts.clone()
        },
    ] {
        assert!(tts.speak("hello", None, &bad).is_err());
    }
    let mut never = |_: &[f32]| panic!("made audio");
    assert!(
        tts.speak_streaming_with("a", None, &Options::default(), &mut never)
            .is_err()
    );
    assert_eq!(tts.speak("hello", None, &opts).unwrap(), good);
    // Odd but speakable. The tiny tokenizer needs many tokens for these.
    for text in ["İẞ\u{fb01}\u{0301}", &"x".repeat(900), "<s></s><unk>"] {
        assert!(
            !tts.speak(text, None, &opts).unwrap().is_empty(),
            "{text:?}"
        );
    }
    // The cache is longer now, which changes the order of some sums.
    assert!(distance(&tts.speak("hello", None, &opts).unwrap(), &good) < 1e-4);
}

#[test]
fn broken_checkpoints_are_errors() {
    let files = checkpoint(TINY[0]);
    let change = |name: &str, f: &dyn Fn(Vec<u8>) -> Vec<u8>| {
        let mut files = files.clone();
        let data = files.remove(name).unwrap();
        files.insert(name.to_string(), f(data));
        error(files)
    };
    for name in files.keys() {
        let mut files = files.clone();
        files.remove(name);
        error(files);
        change(name, &|d| d[..d.len() / 2].to_vec());
        change(name, &|_| Vec::new());
    }
    let config = |from: &str, to: &str| {
        change("config.json", &|d| {
            let text = String::from_utf8(d).unwrap();
            assert!(text.contains(from));
            text.replacen(from, to, 1).into_bytes()
        })
    };
    assert!(config("\"fsq_dim\": 12", "\"fsq_dim\": 13").contains("fsq_layer"));
    let less = config(
        "\"num_layers\": 2, \"num_heads\": 2",
        "\"num_layers\": 1, \"num_heads\": 2",
    );
    assert!(less.contains("does not know"), "{less}");
    assert!(config("\"fsq_scale\"", "\"new\": 1, \"fsq_scale\"").contains("unknown option"));
    assert!(config("48000", "24000").contains("sample rate"));
    assert!(config("\"num_heads\": 4", "\"num_heads\": 0").contains("num_heads"));
}

/// The process would run out of memory if these sizes were believed.
#[test]
fn huge_sizes_in_a_config_are_errors() {
    let text = metadata(TINY[0], "config");
    let huge = |keys: &[(&str, &str)]| {
        let mut text = text.clone();
        for (key, old) in keys {
            let from = format!("\"{key}\": {old}");
            assert!(text.contains(&from));
            text = text.replacen(&from, &format!("\"{key}\": 16777216"), 1);
        }
        let mut files = checkpoint(TINY[0]);
        files.insert("config.json".into(), text.into_bytes());
        error(files)
    };
    let e = huge(&[("num_layers", "2")]);
    assert!(e.contains("the config asks for"), "{e}");
    let heads = [("num_heads", "4"), ("num_heads", "2"), ("num_heads", "2")];
    let e = huge(&[&heads[..], &[("num_kv_heads", "2")]].concat());
    assert!(e.contains("the config asks for"), "{e}");
    let e = huge(&[("patch_size", "4")]);
    assert!(e.contains("patch_size"), "{e}");
}

/// A folder of its own for a test, removed at the end.
struct Folder(std::path::PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("rlx-caramel-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Matrices of 256 KB and more are shared between graphs, by name and size.
#[test]
fn vocoders_do_not_share_their_weights() {
    use rlx_caramel::vocoder::Vocoder;
    use rlx_caramel::weights::Weights;
    let mut cfg = Config::parse(&metadata(TINY[0], "config")).unwrap();
    (cfg.feat, cfg.vocoder_rates) = (64, vec![2]);
    let wide = 1024;
    let vocoder = |seed: u64| {
        let mut shapes: Vec<(String, Vec<usize>)> = vec![
            ("in0.w".into(), vec![64, 7, 1]),
            ("in0.b".into(), vec![64]),
            ("in1.w".into(), vec![wide, 1, 64]),
            ("in1.b".into(), vec![wide]),
            ("b0.sr_scale".into(), vec![1, 1, wide]),
            ("b0.sr_bias".into(), vec![1, 1, wide]),
            ("b0.up_a".into(), vec![1, 1, wide]),
            ("b0.up_w".into(), vec![1, 4, wide]),
            ("b0.up_b".into(), vec![1]),
            ("out.a".into(), vec![1, 1, 1]),
            ("out.w".into(), vec![1, 7, 1]),
            ("out.b".into(), vec![1]),
        ];
        for r in ["b0.r0", "b0.r1", "b0.r2"] {
            for (name, shape) in [
                ("a0", vec![1, 1, 1]),
                ("w1", vec![1, 7, 1]),
                ("b1", vec![1]),
                ("a2", vec![1, 1, 1]),
                ("w3", vec![1, 1, 1]),
                ("b3", vec![1]),
            ] {
                shapes.push((format!("{r}.{name}"), shape));
            }
        }
        // Only the large matrix differs.
        let data: Vec<Vec<u8>> = (shapes.iter())
            .map(|(name, shape)| {
                let seed = if name == "in1.w" { seed } else { 0 };
                let values = Noise::new(seed).normal(shape.iter().product());
                let scaled = values.iter().map(|v| 0.02 * v.abs() + 0.01);
                scaled.flat_map(f32::to_le_bytes).collect()
            })
            .collect();
        let views = shapes.iter().zip(&data).map(|((name, shape), data)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), data).unwrap();
            (name.clone(), view)
        });
        let file = safetensors::serialize(views, None).unwrap();
        let w = Weights::new(file.into(), None).unwrap();
        Vocoder::new(&cfg, &w, 2, Device::Cpu).unwrap()
    };
    let latents = Noise::new(3).normal(2 * 64);
    let alone = vocoder(2).decode(&latents).unwrap();
    let mut first = vocoder(1);
    let second = vocoder(2).decode(&latents).unwrap();
    assert_eq!(second, alone);
    assert_ne!(first.decode(&latents).unwrap(), alone);
}

#[test]
fn pieces_have_words_and_end_with_sentences() {
    let tok = Tokenizer::from_json(metadata(TINY[0], "tokenizer").as_bytes()).unwrap();
    let count = |s: &str| tok.encode(s).len();
    let cut = |text: &str, max| rlx_caramel::text::pieces(&tok, text, max);
    let one = "hello there what is that.";

    // A pause before a sentence that must be cut, and one after a sentence that just fits.
    let long = "hello there what is that ".repeat(4);
    let got = cut(&format!("<p:500> {long}"), count(one));
    assert!(
        got.len() > 1 && got[0].starts_with("<p:500> hello"),
        "{got:?}"
    );
    assert_eq!(got.join(" "), format!("<p:500> {}", long.trim()));
    let got = cut(&format!("{one} <p:900> {one}"), count(one));
    assert_eq!(got, [&format!("{one} <p:900>"), one]);
    // Any number of marks stays within twice the budget.
    let got = cut(&format!("{}{one}", "<p:200> ".repeat(500)), count(one));
    assert!(got.iter().all(|p| count(p) <= 2 * count(one)), "{got:?}");
    assert!(got[0].contains("hello"), "{got:?}");

    // No spaces around the marks.
    let text = [one; 3].join("<p:500>");
    let marked = format!("{one} <p:500>");
    let max = count(&marked) + count("hello there");
    assert_eq!(cut(&text, max), [&marked, &marked, one]);
}

/// Without large matrices nothing is shared, so new graphs read the file again.
#[test]
fn the_cache_changes_size_and_survives_an_error() {
    use rlx_caramel::model::Model;
    use rlx_caramel::weights::Weights;
    let dir = Folder::new("cache");
    let files = checkpoint(TINY[0]);
    let mut cfg = Config::parse(&metadata(TINY[0], "config")).unwrap();
    cfg.max_length = 4096;
    let voices = Weights::new(files["voices.safetensors"].clone().into(), None).unwrap();
    let voice = Model::voice(&cfg, &voices, VOICES[0]).unwrap();
    let name = "model.safetensors";
    let file = dir.path(name);
    std::fs::write(&file, &files[name]).unwrap();
    let w = Weights::new(files[name].clone().into(), Some(Precision::Q8)).unwrap();
    let source = Some((AssetSource::from_path(&dir.0), name.to_string()));
    let mut model = Model::new(&cfg, w, source, Device::Cpu).unwrap();
    let ids: Vec<u32> = (0..40).map(|i| (7 * i) % 120).collect();
    let patch = vec![0.3; cfg.patch * cfg.feat];

    model.prepare(1, 200).unwrap();
    let (mut small, _) = model.start(&voice, &ids, 1).unwrap();
    let want = model.feed(&mut small.clone(), &patch).unwrap();

    std::fs::remove_file(&file).unwrap();
    assert!(model.prepare(1, 400).is_err());
    std::fs::write(&file, &files[name]).unwrap();
    model.prepare(1, 200).unwrap();
    let (mut cache, _) = model.start(&voice, &ids, 1).unwrap();
    let got = model.feed(&mut cache, &patch).unwrap();
    assert!(distance(&got.steer, &want.steer) < 1e-5);

    // A cache only goes with graphs of its size.
    model.prepare(1, 3000).unwrap();
    assert!(model.feed(&mut small.clone(), &patch).is_err());
    model.prepare(1, 200).unwrap();
    let got = model.feed(&mut small, &patch).unwrap();
    assert!(distance(&got.steer, &want.steer) < 1e-5);
}

#[test]
fn quantizing_replaces_a_file_only_when_done() {
    let dir = Folder::new("quantize");
    let files = AssetSource::memory(checkpoint(TINY[0]));
    let (path, before) = (dir.path("model.q8.gguf"), dir.path("before"));
    std::fs::write(&path, "old").unwrap();
    // The same file under another name shows whether it was written to.
    std::fs::hard_link(&path, &before).unwrap();
    rlx_caramel::quantize(&files, path.as_ref(), Precision::Q8).unwrap();
    assert_eq!(std::fs::read(&before).unwrap(), b"old");
    assert!(std::fs::read(&path).unwrap().starts_with(b"GGUF"));
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 2);
}

#[test]
fn the_precision_chooses_the_file() {
    let dir = Folder::new("precision");
    let mut files = checkpoint(TINY[0]);
    let path = dir.path("model.q8.gguf");
    let source = AssetSource::memory(files.clone());
    rlx_caramel::quantize(&source, path.as_ref(), Precision::Q8).unwrap();
    let speak = |precision, files: &HashMap<String, Vec<u8>>| {
        let mut tts = load(files.clone(), precision).unwrap();
        tts.speak("hello", None, &Options::streaming()).unwrap()
    };
    let float = speak(Precision::Float, &files);
    files.insert("model.q8.gguf".into(), std::fs::read(&path).unwrap());
    assert_eq!(speak(Precision::Float, &files), float);
    assert_ne!(speak(Precision::Q8, &files), float);
    speak(Precision::Q4K, &files);
}

#[test]
fn the_output_file_is_tried_before_speaking() {
    let dir = Folder::new("cli");
    for (name, data) in checkpoint(TINY[0]) {
        std::fs::write(dir.path(&name), data).unwrap();
    }
    let run = |voice: &str, out: &str| {
        let model = dir.path("");
        let args = ["--model", &model, "--text", "hello", "--stream", "--out"];
        let args = args.into_iter().chain([out, "--voice", voice]);
        rlx_caramel::cli::run(&args.map(String::from).collect::<Vec<_>>())
    };
    // The voice is looked up when speaking starts.
    let e = run("nobody", &dir.path("missing/a.wav")).unwrap_err();
    assert!(format!("{e:#}").contains("missing"), "{e:#}");
    // An error leaves things as they were.
    let out = dir.path("a.wav");
    assert!(run("nobody", &out).is_err());
    assert!(!std::path::Path::new(&out).exists());
    run(VOICES[0], &out).unwrap();
    let made = std::fs::read(&out).unwrap();
    assert!(made.starts_with(b"RIFF") && made.len() > 44);
    assert!(run("nobody", &out).is_err());
    assert_eq!(std::fs::read(&out).unwrap(), made);
}

/// Needs `RLX_CARAMEL_DIR`; `RLX_CARAMEL_REFERENCE` and `RLX_CARAMEL_TEXT` are the files of the
/// script's `real` and `text`. `RLX_CARAMEL_PRECISION` is float (the default), q8 or q4k.
#[test]
fn published_checkpoint() {
    let var = |name: &str| std::env::var(format!("RLX_CARAMEL_{name}")).ok();
    let Some(dir) = var("DIR") else {
        println!("skipped: RLX_CARAMEL_DIR is not set");
        return;
    };
    let files = AssetSource::from_path(&dir);
    if let Some(path) = var("TEXT") {
        let tok = Tokenizer::from_json(&files.read("tokenizer.json").unwrap()).unwrap();
        same_tokens(&tok, &metadata(&std::fs::read(path).unwrap(), "tokens"));
        println!("tokens match");
    }
    let Some(path) = var("REFERENCE") else {
        println!("skipped: RLX_CARAMEL_REFERENCE is not set");
        return;
    };
    published::compare(
        &files,
        &std::fs::read(path).unwrap(),
        var("PRECISION").as_deref(),
    );
}

mod published {
    use super::*;
    use rlx_caramel::model::Model;
    use rlx_caramel::vocoder::Vocoder;
    use rlx_caramel::weights::Weights;

    pub fn compare(files: &AssetSource, reference: &[u8], precision: Option<&str>) {
        let precision = match precision {
            Some("q8") => Precision::Q8,
            Some("q4k") => Precision::Q4K,
            _ => Precision::Float,
        };
        let exact = precision == Precision::Float;
        // A saved file gives the same numbers in less memory.
        let saved = format!(
            "model.{}.gguf",
            if precision == Precision::Q8 {
                "q8"
            } else {
                "q4k"
            }
        );
        let file = match !exact && files.exists(&saved) {
            true => saved.as_str(),
            false => "model.safetensors",
        };
        let want = SafeTensors::deserialize(reference).unwrap();
        let texts: Vec<[String; 3]> = serde_json::from_str(&metadata(reference, "texts")).unwrap();
        let cfg = Config::parse(&files.read_to_string("config.json").unwrap()).unwrap();
        let tok = Tokenizer::from_json(&files.read("tokenizer.json").unwrap()).unwrap();
        let open = |name: &str, p| Weights::new(files.read(name).unwrap(), p).unwrap();
        let voices = open("voices.safetensors", None);
        let w = open(file, Some(precision));
        let source = Some((files.clone(), file.to_string()));
        let mut model = Model::new(&cfg, w, source, Device::Cpu).unwrap();
        model.prepare(1, 512).unwrap();
        let w = open("vocoder.safetensors", None);
        let mut vocoder = Vocoder::new(&cfg, &w, 2 * cfg.patch, Device::Cpu).unwrap();
        let size = cfg.patch * cfg.feat;

        // Each part by itself, given the reference's values.
        let schedule = model.schedule(7, |u| {
            1.25 + 0.55 * (1.0 - (std::f64::consts::PI * u).cos()) / 2.0
        });
        let schedule = schedule.unwrap();
        for (i, [voice, tone, text]) in texts.iter().enumerate() {
            let patches = floats(&want, &format!("{i}.patches"));
            let steer = floats(&want, &format!("{i}.mu"));
            let stop = floats(&want, &format!("{i}.stop"));
            let mut ids = tok.encode(&format!("{}{text}", words(tone)));
            ids.push(101);
            let cap = 6 * (ids.len() - 1) + 10;
            let noise = Noise::new(697).normal(cap * size);
            let voice = Model::voice(&cfg, &voices, voice).unwrap();
            let (mut cache, mut state) = model.start(&voice, &ids, 1).unwrap();
            let (mut lm, mut flow, mut stops) = (0f32, 0f32, 0f32);
            let mut before = vec![0.0; size];
            for (n, patch) in patches.chunks_exact(size).enumerate() {
                let wide = state.steer.len();
                lm = lm.max(distance(&state.steer, &steer[n * wide..(n + 1) * wide]));
                stops = stops.max(distance(&state.stop, &stop[2 * n..2 * n + 2]));
                let mut given = state.clone();
                given
                    .steer
                    .copy_from_slice(&steer[n * wide..(n + 1) * wide]);
                let noise = &noise[n * size..(n + 1) * size];
                let got = model.patch(&given, &before, noise, &schedule).unwrap();
                flow = flow.max(distance(&got, patch));
                before = patch.to_vec();
                state = model.feed(&mut cache, patch).unwrap();
            }
            vocoder.reset();
            let blocks = patches.chunks(2 * size);
            let audio: Vec<f32> = blocks.flat_map(|b| vocoder.decode(b).unwrap()).collect();
            let sound = distance(&audio, &floats(&want, &format!("{i}.wav")));
            println!(
                "{i}: language models {lm:.1e}, stop {stops:.1e}, flow {flow:.1e}, vocoder {sound:.1e}"
            );
            assert!(sound < 1e-4);
            if exact {
                assert!(lm < 1e-4 && stops < 1e-4 && flow < 1e-4);
            }
        }
        drop(model);

        // Then everything together, each patch feeding the next.
        let mut tts =
            Caramel::from_source_with(files, Some(file), Some(precision), Device::Cpu).unwrap();
        let prompt = |tone: &str, text: &str| {
            let mut ids = tok.encode(&format!("{}{text}", words(tone)));
            ids.push(101);
            ids
        };
        let mut whole = |name: &str, voice: &str, ids: &[u32], opts: Options, want: &[f32]| {
            let voice = VOICES.iter().position(|v| *v == voice).unwrap();
            let take = tts.takes(ids, voice, &opts).unwrap().swap_remove(0);
            println!(
                "{name}: {} patches, the reference {}",
                take.latents.len() / size,
                want.len() / size
            );
            if exact {
                // Rounding to the grid can turn a tiny difference into one step of it, and each
                // patch feeds the next: the start is close, the rest only alike.
                let each: Vec<f32> = (take.latents.chunks_exact(size))
                    .zip(want.chunks_exact(size))
                    .map(|(a, b)| distance(a, b))
                    .collect();
                let shown: Vec<String> = each.iter().map(|e| format!("{e:.0e}")).collect();
                println!("{name}: patch by patch {}", shown.join(" "));
                assert_eq!(take.latents.len(), want.len());
                assert!(each[..4].iter().all(|e| *e < 1e-3) && each.iter().all(|e| *e < 0.2));
            }
            take.audio
        };
        for (i, [voice, tone, text]) in texts.iter().enumerate() {
            let patches = floats(&want, &format!("{i}.patches"));
            let ids = prompt(tone, text);
            let audio = whole(&i.to_string(), voice, &ids, Options::streaming(), &patches);
            if exact {
                let e = distance(&audio, &floats(&want, &format!("{i}.wav")));
                println!("{i}: audio {e:.1e}");
            }
        }
        if exact {
            let ids = prompt(&texts[0][1], &texts[0][2]);
            let opts = Options {
                best_of: 1,
                ..Options::default()
            };
            let steps16 = floats(&want, "steps16");
            whole("16 steps", &texts[0][0], &ids, opts, &steps16);
        }
    }

    fn words(tone: &str) -> &'static str {
        match tone {
            "happy" => "(warm, smiling, cheerful tone)",
            "serious" => "(serious, lower pitched, slow and restrained)",
            _ => "",
        }
    }
}
