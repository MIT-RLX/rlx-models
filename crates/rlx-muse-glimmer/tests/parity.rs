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

//! Tiny random models against transformers (`scripts/muse_glimmer_dump_reference.py fixtures`).

use std::collections::HashMap;
use std::path::Path;

use rlx_muse_glimmer::{
    Answer, Call, Chat, Files, Json, Message, Options, Part, Patches, Picture, Prompt, Sampling,
    Setting, Slot, Text, Video, Vision, VisionConfig, config, preprocess,
};
use rlx_runtime::Device;
use safetensors::SafeTensors;
use serde_json::Value;

mod common;
use common::*;

#[track_caller]
fn close(got: &[f32], want: &[f32], limit: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let off = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(off <= limit * max, "{what}: off by {off} of {max}");
    println!("{what}: {:.1e}", off / max);
}

fn check_vision(path: &Path, tag: &str) {
    let mut vision = Vision::open(path, Device::Cpu).unwrap();
    for (height, width) in [(4, 6), (10, 6), (6, 14), (4, 6)] {
        let patches = Patches {
            height,
            width,
            data: floats(&format!("{tag}.patches.{height}x{width}")),
            video: false,
        };
        let got = vision.encode(&patches).unwrap();
        let want = floats(&format!("{tag}.tokens.{height}x{width}"));
        close(&got, &want, 1e-5, &format!("{tag} {height}x{width}"));
    }
    let data = floats(&format!("{tag}.patches.video"));
    let moments = data.chunks(data.len() / 2).flat_map(|data| {
        let patches = Patches {
            height: 8,
            width: 12,
            data: data.to_vec(),
            video: true,
        };
        vision.encode(&patches).unwrap()
    });
    let got: Vec<f32> = moments.collect();
    close(
        &got,
        &floats(&format!("{tag}.tokens.video")),
        1e-5,
        &format!("{tag} video"),
    );
    let unused = vision.unused().unwrap();
    assert!(unused.iter().all(|u| u.ends_with("of the language model")));
}

#[test]
fn encoder() {
    for (release, (tag, _)) in TINY.iter().enumerate() {
        let dir = Dir::repository(&format!("encoder{tag}"), release);
        check_vision(&dir.0, tag);
    }
    let dir = Dir::new("mmproj");
    let file = dir.0.join("mmproj.gguf");
    std::fs::write(&file, bytes("15.mmproj.gguf").1).unwrap();
    check_vision(&file, "15");
}

fn check_text(path: &Path, tag: &str) {
    let mut text = Text::open(path, Device::Cpu).unwrap();
    let ids = ints(&format!("{tag}.ids"));
    let at = ints(&format!("{tag}.at"));
    let vocab = text.config().vocab;
    let want = floats(&format!("{tag}.logits"));
    let want: HashMap<usize, &[f32]> = at
        .iter()
        .map(|&i| i as usize)
        .zip(want.chunks(vocab))
        .collect();
    // A prompt at a time.
    for &end in &at {
        let end = end as usize;
        text.clear();
        let x = text.embed(&ids[..=end]).unwrap();
        let got = text.read(&x).unwrap();
        close(&got, want[&end], 3e-5, &format!("{tag} up to {end}"));
        assert_eq!(text.len(), end + 1);
    }
    // Token by token, with room that grows, and in uneven pieces.
    for sizes in [&[1][..], &[3, 1, 70, 1, 128]] {
        let mut text = Text::open(path, Device::Cpu).unwrap();
        let mut start = 0;
        for &size in sizes.iter().cycle() {
            let end = (start + size).min(ids.len());
            let got = text.read(&text.embed(&ids[start..end]).unwrap()).unwrap();
            if let Some(want) = want.get(&(end - 1)) {
                close(
                    &got,
                    want,
                    3e-5,
                    &format!("{tag} by {size} up to {}", end - 1),
                );
            }
            start = end;
            if end == ids.len() {
                break;
            }
        }
    }
    let unused = text.unused().unwrap();
    assert!(unused.iter().all(|u| u.ends_with("of the encoder")));
}

#[test]
fn language_model() {
    for (release, (tag, _)) in TINY.iter().enumerate() {
        let dir = Dir::repository(&format!("text{tag}"), release);
        check_text(&dir.0, tag);
    }
    let dir = Dir::new("text-gguf");
    let file = dir.0.join("text.gguf");
    std::fs::write(&file, bytes("15.text.gguf").1).unwrap();
    check_text(&file, "15");
}

#[test]
fn preprocessing() {
    let notes = &notes()["preprocess"];
    let number = |v: &Value| v.as_u64().unwrap() as usize;
    let cases = notes["fit"].as_array().unwrap();
    assert_eq!(cases.len(), 400);
    for c in cases {
        let [h, w, unit, limit, y, x] = [0, 1, 2, 3, 4, 5].map(|i| number(&c[i]));
        assert_eq!(preprocess::fit(h, w, unit, limit), (y, x), "{c}");
    }
    let configs = TINY.map(|(_, t)| config::from_json(&note(t, "config")).unwrap().1);
    let cases = notes["sample"].as_array().unwrap();
    assert_eq!(cases.len(), 400);
    for c in cases {
        let vision = &configs[usize::from(c[0] == 15)];
        let limits = config::Limits::for_model(vision);
        let at = preprocess::sample(number(&c[1]), c[2].as_f64().unwrap(), &limits, vision);
        let sum = at
            .iter()
            .enumerate()
            .map(|(i, x)| (i + 1) * x)
            .sum::<usize>();
        assert_eq!(
            [at.len(), sum % 1_000_003],
            [0, 1].map(|i| number(&c[3][i])),
            "{c}"
        );
    }
    let vision = VisionConfig {
        patch: 14,
        ..configs[0].clone()
    };
    for name in ["small", "large", "same"] {
        let (shape, rgb) = bytes(&format!("picture.{name}"));
        let picture = Picture {
            height: shape[0],
            width: shape[1],
            rgb,
        };
        let got = preprocess::picture(&picture, &vision, 6).unwrap();
        let grid = ints(&format!("picture.{name}.grid"));
        assert_eq!([1, got.height as u32, got.width as u32], grid[..]);
        let (_, want) = bytes(&format!("picture.{name}.patches"));
        let frame = 3 * 14 * 14;
        assert_eq!(got.data.len(), 2 * want.len());
        for (got, want) in got.data.chunks(2 * frame).zip(want.chunks(frame)) {
            let (a, b) = got.split_at(frame);
            assert_eq!(a, b);
            let want: Vec<f32> = want.iter().map(|&v| f32::from(v) / 127.5 - 1.0).collect();
            close(a, &want, 1e-6, name);
        }
    }
}

fn message(m: &Json) -> Message {
    let none = Picture {
        width: 1,
        height: 1,
        rgb: vec![0; 3],
    };
    let parts = match m.get("content").unwrap() {
        Json::Str(s) => vec![Part::Text(s.clone())],
        Json::Array(parts) => {
            let part = |p: &Json| match p.get("type").unwrap().as_str().unwrap() {
                "image" => Part::Picture(none.clone()),
                "video" => Part::Video(Video {
                    frames: vec![none.clone()],
                    fps: None,
                    chosen: None,
                }),
                _ => Part::Text(p.get("text").unwrap().as_str().unwrap().into()),
            };
            parts.iter().map(part).collect()
        }
        other => panic!("{other:?}"),
    };
    let own = |k: &str| k == "role" || k == "content";
    let fields = m.as_object().unwrap().iter().filter(|(k, _)| !own(k));
    Message {
        role: m.get("role").unwrap().as_str().unwrap().into(),
        parts,
        fields: fields.cloned().collect(),
    }
}

#[test]
fn chat_format() {
    for (release, (tag, _)) in TINY.iter().enumerate() {
        let dir = Dir::repository(&format!("format{tag}"), release);
        let prompt = Prompt::open(&dir.0, None, None).unwrap();
        // In the order they were written.
        let (_, meta) = SafeTensors::read_metadata(REFERENCE).unwrap();
        let notes = Json::parse(&meta.metadata().as_ref().unwrap()["notes"]).unwrap();
        let cases = notes.get(tag).unwrap().get("rendered").unwrap();
        let cases = cases.as_array().unwrap();
        assert_eq!(cases.len(), 6);
        for c in cases {
            let messages: Vec<Message> = c
                .get("messages")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(message)
                .collect();
            let setting = Setting {
                effort: c.get("effort").unwrap().as_str().map(str::to_string),
                date: Some("2026-03-04".into()),
                tools: c.get("tools").unwrap().as_array().unwrap().to_vec(),
                ..Setting::default()
            };
            let got = prompt.render(&messages, &setting).unwrap();
            assert_eq!(got, c.get("text").unwrap().as_str().unwrap(), "{tag}");
        }
        assert!(prompt.render(&[], &Setting::default()).is_err());
        assert!(
            prompt
                .render(&[Message::new("robot", "x")], &Setting::default())
                .is_err()
        );
    }
}

/// What the model wrote is in the prompt of the next turn as it wrote it, calls included.
#[test]
fn answers_as_messages() {
    let dir = Dir::repository("answers", 1);
    let prompt = Prompt::open(&dir.0, None, None).unwrap();
    let call = |name: &str, arguments: &[(&str, &str)]| Call {
        name: name.into(),
        arguments: arguments
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    };
    let answer = Answer {
        reasoning: "Two places.".into(),
        text: "I look.".into(),
        calls: vec![
            call(
                "sky",
                &[("at", "0123"), ("list", "[1, {\"b\": 2, \"a\": 1}]")],
            ),
            call("a.b", &[]),
        ],
        ids: Vec::new(),
        finished: true,
    };
    let messages = [
        Message::new("user", "Hi"),
        answer.message(),
        Message::new("user", "And?"),
    ];
    let text = prompt.render(&messages, &Setting::default()).unwrap();
    let want = "<|start|>assistant to=self<|message|>Two places.<|eom|>\
        <|start|>assistant to=commentary<|message|>I look.<|eom|>\
        <|start|>assistant to=sky<|message|><atem:function_calls>\n<atem:invoke name=\"sky\">\n\
        <atem:parameter name=\"at\">0123</atem:parameter>\n\
        <atem:parameter name=\"list\">[1, {\"b\": 2, \"a\": 1}]</atem:parameter>\n\
        </atem:invoke>\n</atem:function_calls><|eom|>\
        <|start|>assistant to=a.b<|message|><atem:function_calls>\n<atem:invoke name=\"a.b\">\n\
        </atem:invoke>\n</atem:function_calls><|eot|><|start|>user<|message|>And?";
    assert!(text.contains(want), "{text}");
}

fn question(tag: &str) -> Vec<Message> {
    let (shape, rgb) = bytes(&format!("{tag}.chat.picture"));
    let picture = Picture {
        height: shape[0],
        width: shape[1],
        rgb,
    };
    let (shape, rgb) = bytes(&format!("{tag}.chat.frames"));
    let frames = rgb.chunks(shape[1] * shape[2] * 3).map(|rgb| Picture {
        height: shape[1],
        width: shape[2],
        rgb: rgb.to_vec(),
    });
    vec![Message::user(vec![
        Part::Picture(picture),
        Part::Video(Video {
            frames: frames.collect(),
            fps: Some(4.0),
            chosen: None,
        }),
        Part::Text("What?".into()),
    ])]
}

fn greedy(tokens: usize) -> Options {
    Options {
        setting: Setting {
            date: Some("2026-03-04".into()),
            ..Setting::default()
        },
        sampling: Sampling {
            temperature: 0.0,
            ..Sampling::default()
        },
        max_new_tokens: tokens,
    }
}

fn open(dir: &Dir) -> Chat {
    let files = Files {
        model: dir.0.clone(),
        ..Files::default()
    };
    let mut chat = Chat::open(&files, Device::Cpu).unwrap();
    let limits = chat.limits_mut().unwrap();
    limits.image_tokens = 30;
    limits.frame_tokens = 12;
    chat
}

/// Reading the chosen frames only gives the patches and times of the whole video.
#[test]
fn video_files() {
    let dir = Dir::new("frames");
    let frames: Vec<Picture> = (0..61u8)
        .map(|i| Picture {
            width: 40,
            height: 24,
            rgb: (0..2880).map(|k| (k % 251) as u8 ^ i).collect(),
        })
        .collect();
    let mut paths = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        let path = dir.0.join(format!("{i:03}.png"));
        let (w, h) = (f.width as u32, f.height as u32);
        image::save_buffer(&path, &f.rgb, w, h, image::ColorType::Rgb8).unwrap();
        paths.push(path);
    }
    let whole = Video {
        frames,
        fps: Some(12.0),
        chosen: None,
    };
    for (_, weights) in TINY {
        let (_, vision) = config::from_json(&note(weights, "config")).unwrap();
        let limits = config::Limits::for_model(&vision);
        let some = preprocess::read_video(&paths, whole.fps, &vision, &limits).unwrap();
        assert_eq!(some.frames.len(), 10);
        let cut = |v: &Video| -> Vec<(f64, Patches)> {
            let moments = preprocess::video(v, &vision, &limits).unwrap();
            moments
                .into_iter()
                .map(|m| (m.seconds, m.patches))
                .collect()
        };
        assert!(cut(&some) == cut(&whole));
    }
}

/// Pictures and a video through preprocessing, prompt, encoder and language model.
#[test]
fn conversation() {
    for (release, (tag, _)) in TINY.iter().enumerate() {
        let dir = Dir::repository(&format!("chat{tag}"), release);
        let mut chat = open(&dir);
        let messages = question(tag);
        let options = greedy(24);

        // The prompt, with the tokens of a picture or moment as one.
        let mut want = ints(&format!("{tag}.chat.ids"));
        let total = want.len();
        let special = chat.prompt().special;
        let media = [special.picture, special.video];
        want.dedup_by(|a, b| a == b && media.contains(a));
        let text = chat.prompt().render(&messages, &options.setting).unwrap();
        let slots = chat.prompt().slots(&text, 1, &[vec![0.0]]).unwrap();
        let ids = slots.iter().map(|s| match s {
            Slot::Token(id) => *id,
            Slot::Picture(_) => special.picture,
            Slot::Moment { .. } => special.video,
        });
        assert!(ids.eq(want));

        let mut shown = Vec::new();
        let answer = chat
            .answer(&messages, &options, &mut |to, text| {
                shown.push((to.to_string(), text.to_string()));
                true
            })
            .unwrap();
        assert_eq!(chat.usage().prompt, total);
        assert_eq!(chat.usage().known, 0);
        assert_eq!(answer.ids, ints(&format!("{tag}.chat.answer")), "{tag}");
        chat.unused().unwrap();

        // The same again, after a call that was stopped and one that failed.
        assert!(
            chat.answer(&messages, &greedy(0), &mut |_, _| true)
                .is_err()
        );
        let again = chat.answer(&messages, &options, &mut |_, _| true).unwrap();
        assert_eq!(again, answer);
    }
}

/// An answer that is read on from is the same as one from the start.
#[test]
fn next_turn() {
    let dir = Dir::repository("turns", 1);
    let ask = |chat: &mut Chat, messages: &[Message]| -> Answer {
        chat.answer(messages, &greedy(5), &mut |_, _| true).unwrap()
    };
    let mut chat = open(&dir);
    let mut messages = question("15");
    ask(&mut chat, &messages);
    // What was read of the answer is not part of this prompt.
    messages.push(Message::new("assistant", "Yes"));
    messages.push(Message::new("user", "Why?"));
    let first = ask(&mut chat, &messages);
    assert_eq!(chat.usage().known, 0);
    assert_eq!(first, ask(&mut open(&dir), &messages));

    // A prompt that begins with all that was read, as when a caller goes on with one token.
    let mut chat = open(&dir);
    let messages = question("15");
    let one = chat
        .answer(&messages, &greedy(1), &mut |_, _| true)
        .unwrap();
    assert_eq!(one.ids.len(), 1);
    let known = chat.usage().prompt;
    let mut longer = messages.clone();
    let mut extra = Message::new("assistant", "No");
    extra.fields.push(("recipient".into(), "self".into()));
    longer.push(extra);
    longer.push(Message::new("user", "?"));
    let got = ask(&mut chat, &longer);
    assert_eq!(chat.usage().known, known);
    assert_eq!(got, ask(&mut open(&dir), &longer));
}

/// `rlx-llama32`, which also reads these GGUF files, for text alone.
#[test]
fn llama32() {
    let dir = Dir::new("llama32");
    let file = dir.0.join("text.gguf");
    std::fs::write(&file, bytes("15.text.gguf").1).unwrap();
    let ids = ints("15.ids");
    let want = floats("15.logits");
    let vocab = want.len() / ints("15.at").len();
    for packed in [false, true] {
        let mut runner = rlx_llama32::Llama32Runner::builder()
            .weights(&file)
            .packed_weights(packed)
            .max_seq(512)
            .build()
            .unwrap();
        for (&end, want) in ints("15.at").iter().zip(want.chunks(vocab)) {
            let got = runner.predict_logits(&ids[..=end as usize]).unwrap();
            close(
                &got,
                want,
                3e-5,
                &format!("rlx-llama32, packed {packed}, up to {end}"),
            );
        }
    }
}

/// The vocabulary and template of a GGUF file, whose pre-tokenizer goes by its name alone.
#[test]
fn gguf_tokenizer() {
    use rlx_gguf::{GgufWriter, MetaValue};
    let dir = Dir::repository("vocabulary", 1);
    let plain = Prompt::open(&dir.0, None, None).unwrap();
    let json: Value = serde_json::from_str(notes()["tokenizer"].as_str().unwrap()).unwrap();
    let mut letters: Vec<(u64, String)> = json["model"]["vocab"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (v.as_u64().unwrap(), k.clone()))
        .collect();
    letters.sort_unstable();
    let mut tokens: Vec<String> = letters.into_iter().map(|(_, t)| t).collect();
    let merges = ["\u{120} a", "a b", "a 1", "1 2", "\u{120} !", "! \u{120}"];
    tokens.extend(merges.map(|pair| pair.replace(' ', "")));
    let special = json["added_tokens"].as_array().unwrap();
    tokens.extend(
        special
            .iter()
            .map(|t| t["content"].as_str().unwrap().to_string()),
    );
    let list = |v: Vec<String>| MetaValue::Array(v.into_iter().map(MetaValue::String).collect());
    let mut file = GgufWriter::new();
    file.set_arch("muse-glimmer");
    file.set_meta("tokenizer.ggml.tokens", list(tokens.clone()));
    let merges = merges.map(String::from).to_vec();
    file.set_meta("tokenizer.ggml.merges", list(merges));
    let kind = |k: &str| MetaValue::String(k.to_string());
    file.set_meta("tokenizer.ggml.model", kind("gpt2"));
    file.set_meta("tokenizer.ggml.pre", kind("inkling2"));
    file.set_meta("tokenizer.chat_template", kind("{{ messages[0].content }}"));
    let path = dir.0.join("vocabulary.gguf");
    file.write_to_path(&path).unwrap();
    let prompt = Prompt::open(&path, None, None).unwrap();

    // Merges reach neither from letters to digits, nor over three digits, nor from a sign to the
    // space after it.
    let text = "b a ab a1 1212 !! !";
    let got = prompt.encode(text).unwrap();
    let pieces: Vec<&str> = got.iter().map(|&id| tokens[id as usize].as_str()).collect();
    let want = "b \u{120}a \u{120}a b \u{120}a 1 \u{120} 12 1 2 \u{120}! ! \u{120}!";
    assert_eq!(pieces.join(" "), want);
    assert_eq!(prompt.decode(&got).unwrap(), text);
    let odd = "\u{e9}\u{4e16} <|start|>x<|patch|>";
    let got = prompt.encode(odd).unwrap();
    assert_eq!(got.len(), plain.encode(odd).unwrap().len());
    assert_eq!(got.last(), Some(&prompt.special.picture));
    let hello = [Message::new("user", "Hello")];
    assert_eq!(prompt.render(&hello, &Setting::default()).unwrap(), "Hello");

    // A token after the special ones would shift their numbers.
    tokens.push("z".into());
    file.set_meta("tokenizer.ggml.tokens", list(tokens));
    file.write_to_path(&path).unwrap();
    assert!(Prompt::open(&path, None, None).is_err());
    file.set_meta("tokenizer.ggml.pre", kind("llama-bpe"));
    file.write_to_path(&path).unwrap();
    assert!(Prompt::open(&path, None, None).is_err());
}
