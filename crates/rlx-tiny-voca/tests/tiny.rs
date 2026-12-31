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

//! A tiny random model against the reference implementation, and sizes against each other.
//! The fixture is made by `scripts/tiny_voca_dump_reference.py fixture`.

mod common;

use common::{Reference, error, errors, read};
use rlx_runtime::Device;
use rlx_tiny_voca::dizione::g2p::G2p;
use rlx_tiny_voca::{Config, Network, Options, Synth, Weights};

fn fixture() -> Reference {
    read(include_bytes!("fixtures/tiny.safetensors"))
}

fn config(file: &Reference) -> Config {
    Config::read(&serde_json::from_str(&file.metadata["config"]).unwrap()).unwrap()
}

fn network(file: &Reference) -> Network {
    Network::new(config(file), file.weights("model."), Device::Cpu).unwrap()
}

#[test]
fn network_and_sound_match_the_reference() {
    let file = fixture();
    let synth = Synth::new(&config(&file));
    let mut network = network(&file);
    for i in 0..file.cases() {
        let case = file.case(i);
        for exact in [true, false] {
            network.exact = exact;
            let frames = network
                .run(&case.tokens, case.voice, &case.options)
                .unwrap()
                .unwrap();
            let worst = errors(&frames, &case).into_iter().fold(0.0, f32::max);
            assert!(worst < 1e-5, "case {i}, exact {exact}: {worst:e}");
            let audio = synth.run(&frames, case.options.pitch_shift, case.options.seed);
            // the phase adds up rounding of the pitch over the whole utterance
            let worst = error(&audio, &case.audio);
            assert!(worst < 1e-3, "case {i}, exact {exact}: audio {worst:e}");
        }
        // what is left is one rounding of the pitch in hertz
        let audio = synth.run(&case.frames(), case.options.pitch_shift, case.options.seed);
        let worst = error(&audio, &case.audio);
        assert!(worst < 1e-4, "case {i}: sound alone {worst:e}");
    }
}

#[test]
fn unknown_word_model_matches_the_reference() {
    let file = fixture();
    let settings = serde_json::from_str(&file.metadata["g2p"]).unwrap();
    let mut model = G2p::new(&settings, file.weights("g2p."), Device::Cpu).unwrap();
    for word in ["tabby", "incomprehensibilities's"] {
        let worst = error(
            &model.logits(word).unwrap(),
            file.get(&format!("word.{word}")),
        );
        assert!(worst < 1e-5, "{word}: {worst:e}");
    }
    assert_eq!(model.spellable("Café-Ñu'"), "cafenu");
}

#[test]
fn checkpoints_are_checked() {
    let file = fixture();
    let load = |weights: Weights| {
        let error = Network::new(config(&file), weights, Device::Cpu).err();
        error.map(|e| format!("{e:#}")).unwrap_or_default()
    };
    let weights = || file.weights("model.");
    let mut extra = weights();
    extra.insert("mel_head.weight", vec![1], vec![0.0]).unwrap();
    assert!(load(extra).contains("mel_head.weight"));
    let mut wrong = weights();
    wrong
        .insert("stress.weight", vec![1, 16], vec![0.0; 16])
        .unwrap();
    assert!(load(wrong).contains("stress.weight: expected [3, 16]"));
    assert!(load(Weights::default()).contains("no tensor"));

    let json = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut json = serde_json::from_str(&file.metadata["config"]).unwrap();
        edit(&mut json);
        format!("{:#}", Config::read(&json).unwrap_err())
    };
    assert!(json(&|j| j["vocab_size"] = 73.into()).contains("73"));
    assert!(json(&|j| j["synth_hop"] = 100.into()).contains("hop of 100"));
    assert!(json(&|j| j["model_format"] = "kartoffel-tinyvoca-v4".into()).contains("Kartoffel"));
}

#[test]
fn options_and_tokens_are_checked() {
    let file = fixture();
    let mut network = network(&file);
    let case = file.case(0);
    let speed = |speed| Options {
        speed,
        ..Default::default()
    };
    assert!(network.run(&case.tokens, 0, &speed(0.1)).is_err());
    assert!(network.run(&case.tokens, 0, &speed(f32::NAN)).is_err());
    assert!(network.run(&case.tokens, 2, &speed(1.0)).is_err());
    let mut tokens = case.tokens.clone();
    tokens.ids[0] = 76;
    assert!(network.run(&tokens, 0, &speed(1.0)).is_err());
    // more frames than the model has
    let short = Config {
        max_frames: 5,
        ..config(&file)
    };
    let mut network = Network::new(short, file.weights("model."), Device::Cpu).unwrap();
    assert!(network.run(&case.tokens, 0, &speed(1.0)).unwrap().is_none());
}
