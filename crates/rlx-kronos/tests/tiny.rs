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

//! Tiny randomly initialised models against the published code, without a download:
//! `tests/fixtures` holds their weights, inputs and outputs
//! (`scripts/kronos_dump_reference.py tiny`).

mod common;

use common::{Dump, error, follow, predict};
use rlx_kronos::{
    Codes, ForecastOptions, KronosModel, KronosPredictor, KronosTokenizer, ModelConfig,
    TokenizerConfig,
};
use rlx_runtime::Device;
use safetensors::Dtype;

const DUMPS: [&str; 2] = ["learned", "fixed"];

#[test]
fn histories_are_normalised_bit_for_bit() {
    for name in DUMPS {
        for c in Dump::fixture(name).cases() {
            let all = c.histories.iter();
            let x: Vec<f32> = all
                .flat_map(|h| h.normalize().expect("history").0)
                .collect();
            assert_eq!(x, c.x, "{name} {}", c.name);
        }
    }
}

#[test]
fn codes_match_the_reference() {
    for name in DUMPS {
        let d = Dump::fixture(name);
        let mut t = d.tokenizer();
        for c in d.cases() {
            let codes = t.encode(&c.x, c.histories.len()).expect("encode");
            assert_eq!(codes, c.codes, "{name} {}", c.name);
        }
    }
}

#[test]
fn logits_match_the_reference() {
    let mut worst = 0f32;
    for name in DUMPS {
        let d = Dump::fixture(name);
        let mut m = d.model();
        for c in d.cases() {
            let e = follow(&mut m, &c);
            eprintln!("{name:8} {:13} s1 {:.1e} s2 {:.1e}", c.name, e[0], e[1]);
            worst = worst.max(e[0]).max(e[1]);
        }
    }
    assert!(worst < 1e-5, "{worst}");
}

/// The choices are the same as well, sampled or not: [`predict`] asserts it.
#[test]
fn forecasts_match_the_reference() {
    let mut worst = 0f32;
    for name in DUMPS {
        let d = Dump::fixture(name);
        let mut p = d.predictor();
        for c in d.cases() {
            let e = predict(&mut p, &c);
            eprintln!("{name:8} {:13} {e:.1e}", c.name);
            worst = worst.max(e);
        }
    }
    assert!(worst < 1e-5, "{worst}");
}

/// Cached keys and values, in the graph or passed to it, against whole windows.
#[test]
fn caches_change_nothing() {
    for name in DUMPS {
        let d = Dump::fixture(name);
        let logits = |cache: bool, resident: bool, case: &str, reserve: Option<usize>| {
            let (mut m, c) = (d.model(), d.named(case));
            (m.cache, m.resident) = (cache, resident);
            m.set_max_context(c.max_context).expect("context");
            let (n, samples) = (c.histories.len(), c.options.samples);
            let horizon = reserve.unwrap_or(c.horizon());
            let mut out = m
                .start(&c.codes, &c.time(), n, samples, horizon)
                .expect("start");
            for t in 0..c.horizon() {
                let (codes, time) = c.chosen_at(t);
                out.extend(m.second(&codes.s1).expect("second"));
                out.extend(m.push(&codes, &time).expect("push"));
            }
            out
        };
        for case in ["top_p", "slides", "one_candle", "long_history", "top_k"] {
            let whole = logits(false, true, case, None);
            for (cache, resident, reserve) in [
                (true, true, None),
                (true, false, None),
                // the graphs get too small on the way
                (true, true, Some(2)),
                (true, false, Some(1)),
            ] {
                let e = error(&logits(cache, resident, case, reserve), &whole);
                assert!(
                    e < 5e-6,
                    "{name} {case} {cache} {resident} {reserve:?}: {e}"
                );
            }
        }
    }
}

/// Skipping the second head for a candle leaves no hole in its cache.
#[test]
fn second_is_optional() {
    let d = Dump::fixture("learned");
    let c = d.named("greedy");
    let (mut a, mut b) = (d.model(), d.model());
    for m in [&mut a, &mut b] {
        m.set_max_context(c.max_context).expect("context");
        m.start(&c.codes, &c.time(), 1, 1, 9).expect("start");
    }
    for t in 0..4 {
        let (codes, time) = c.chosen_at(t);
        a.second(&codes.s1).expect("second");
        a.push(&codes, &time).expect("push");
        b.push(&codes, &time).expect("push");
    }
    let s1 = c.chosen_at(4).0.s1;
    let (a, b) = (a.second(&s1).expect("a"), b.second(&s1).expect("b"));
    assert!(error(&a, &b) < 5e-6);
}

/// More series than one run takes, each as if alone.
#[test]
fn series_are_independent() {
    for name in DUMPS {
        let d = Dump::fixture(name);
        let mut p = d.predictor();
        let c = d.named("top_p");
        let (n, h) = (c.histories.len(), c.horizon());
        let histories: Vec<_> = (0..11)
            .map(|i| c.histories[i % n].tail(12 + i / 11))
            .collect();
        let futures: Vec<_> = (0..11).map(|i| c.futures[i % n].clone()).collect();
        let options = ForecastOptions::greedy();
        let all = p
            .predict_batch(&histories, &futures, &options)
            .expect("all");
        assert!(all[0].tokens != all[1].tokens);
        for i in 0..11 {
            let one = p
                .predict(&histories[i], &futures[i], &options)
                .expect("one");
            assert_eq!(one.tokens, all[i].tokens, "{name} {i}");
            assert_eq!(one.candles.len(), h);
            let (_, scale) = histories[i].normalize().expect("history");
            for (a, b) in one.candles.iter().zip(&all[i].candles) {
                for (k, (a, b)) in a.iter().zip(b).enumerate() {
                    assert!((a - b).abs() <= 1e-5 * scale.std[k] + f32::EPSILON * b.abs());
                }
            }
        }
    }
}

/// The mean of the samples, which differ.
#[test]
fn samples_are_averaged() {
    let d = Dump::fixture("learned");
    let mut p = d.predictor();
    let c = d.named("top_p");
    let options = ForecastOptions {
        samples: 20,
        ..c.options.clone()
    };
    let f = p
        .predict(&c.histories[0], &c.futures[0], &options)
        .expect("forecast");
    assert_eq!(f.tokens.len(), 20);
    assert!(f.tokens.iter().any(|t| *t != f.tokens[0]));
    let past = p
        .tokenizer
        .encode(&c.histories[0].normalize().expect("x").0, 1);
    let past = past.expect("codes");
    let (_, scale) = c.histories[0].normalize().expect("history");
    let mut mean = vec![0f32; 6 * c.horizon()];
    for t in &f.tokens {
        let join = |a: &[u32], b: &[u32]| [a, b].concat();
        let codes = Codes {
            s1: join(&past.s1, &t.s1),
            s2: join(&past.s2, &t.s2),
        };
        let y = p.tokenizer.decode(&codes, 1).expect("decode");
        for (m, v) in mean.iter_mut().zip(&y[past.s1.len() * 6..]) {
            *m += v / 20.0;
        }
    }
    for (got, m) in f.candles.iter().zip(mean.as_chunks::<6>().0) {
        assert!(error(got, &scale.restore(m)) < 1e-5);
    }
}

#[test]
fn checkpoints_are_checked() {
    let d = Dump::fixture("fixed");
    type Tensors = Vec<(String, Dtype, Vec<usize>, Vec<u8>)>;
    let load = |part: &str, edit: &dyn Fn(&mut Tensors)| {
        let file = d.checkpoint(part, edit);
        let e = if part == "model" {
            let cfg = ModelConfig::from_json(d.meta(part)).expect("config");
            KronosModel::from_bytes(cfg, file, Device::Cpu).err()
        } else {
            let cfg = TokenizerConfig::from_json(d.meta(part)).expect("config");
            KronosTokenizer::from_bytes(cfg, file, Device::Cpu).err()
        };
        e.map(|e| format!("{e:#}")).unwrap_or_default()
    };
    for part in ["model", "tokenizer"] {
        assert_eq!(load(part, &|_| ()), "");
        let extra = |t: &mut Tensors| {
            let mut x = t[0].clone();
            x.0 = "other.x".into();
            t.push(x);
        };
        assert!(load(part, &extra).contains("other.x"));
        let names = std::cell::RefCell::new(vec![]);
        load(part, &|t| {
            *names.borrow_mut() = t.iter().map(|t| t.0.clone()).collect()
        });
        for (i, name) in names.borrow().iter().enumerate() {
            let e = load(part, &|t| drop(t.remove(i)));
            assert!(e.contains(name), "{name} missing: {e}");
            let e = load(part, &|t| t[i].2.push(1));
            assert!(e.contains(name), "{name} misshapen: {e}");
        }
        let other = |t: &mut Tensors| {
            let mut all = t.iter_mut().filter(|t| t.0.ends_with("inv_freq"));
            all.next_back().expect("rotary").3[2] ^= 1;
        };
        assert!(load(part, &other).contains("inv_freq"));
    }
    let cfg = || ModelConfig::from_json(d.meta("model")).expect("config");
    let mut file = d.checkpoint("model", |_| ());
    file.truncate(file.len() / 2);
    assert!(KronosModel::from_bytes(cfg(), file, Device::Cpu).is_err());
    assert!(KronosModel::from_bytes(cfg(), vec![], Device::Cpu).is_err());
    assert_eq!(d.tokenizer().unused_tensors().len(), 4);
    assert_eq!(d.model().unused_tensors().len(), 1);
    // a weight that is not a number is found when a graph reads it
    let nan = |t: &mut Tensors| {
        let mut all = t.iter_mut().filter(|t| t.0 == "norm.weight");
        all.next().expect("norm").3[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    };
    let m = KronosModel::from_bytes(cfg(), d.checkpoint("model", nan), Device::Cpu);
    let mut m = m.expect("model");
    let c = d.named("plain");
    let e = m.start(&c.codes, &c.time(), 1, 1, 2).expect_err("nan");
    assert!(format!("{e:#}").contains("norm.weight"));
}

#[test]
fn unsupported_configs_are_errors() {
    let d = Dump::fixture("learned");
    let parse = |part: &str, text: String| {
        let e = if part == "model" {
            ModelConfig::from_json(&text).err()
        } else {
            TokenizerConfig::from_json(&text).err()
        };
        e.map(|e| format!("{e:#}")).unwrap_or_default()
    };
    for (part, from, to, say) in [
        ("model", "\"s1_bits\": 4", "\"s1_bits\": 5", "s1_bits"),
        ("model", "\"s1_bits\": 4", "\"s1_bits\": 40", "s1_bits"),
        ("model", "\"n_heads\": 2", "\"n_heads\": 16", "head"),
        ("model", "\"n_heads\": 2", "\"n_heads\": 0", "n_heads"),
        ("model", "\"d_model\": 16", "\"d_model\": 12", "head"),
        ("model", "\"learn_te\": true", "\"learn_te\": 1", "learn_te"),
        ("model", "\"n_layers\"", "\"n_other\"", "n_layers"),
        ("model", "{", "{\"new\": 1, ", "new"),
        ("tokenizer", "\"d_in\": 6", "\"d_in\": 5", "d_in"),
        (
            "tokenizer",
            "\"group_size\": 4",
            "\"group_size\": 3",
            "group_size",
        ),
        ("tokenizer", "\"beta\": 0.05, ", "", "beta"),
        ("tokenizer", "{", "[", "config.json"),
    ] {
        let text = d.meta(part);
        assert_eq!(parse(part, text.into()), "");
        assert!(text.contains(from), "{from}");
        let e = parse(part, text.replacen(from, to, 1));
        assert!(e.contains(say), "{from} -> {to}: {e:?}");
    }
}

/// The published sizes know their context and their tokenizer.
#[test]
fn published_sizes() {
    let model = |d: usize, layers: usize, heads: usize| {
        let text = Dump::fixture("learned").meta("model").to_string();
        let text = text.replace("\"d_model\": 16", &format!("\"d_model\": {d}"));
        let text = text.replace("\"n_layers\": 2", &format!("\"n_layers\": {layers}"));
        let text = text.replace("\"n_heads\": 2", &format!("\"n_heads\": {heads}"));
        let text = text.replace("_bits\": 4", "_bits\": 10");
        ModelConfig::from_json(&text).expect("config")
    };
    let tokenizer = |group: usize| {
        let text = Dump::fixture("learned").meta("tokenizer").to_string();
        let text = text.replace("\"group_size\": 4", &format!("\"group_size\": {group}"));
        TokenizerConfig::from_json(&text.replace("_bits\": 4", "_bits\": 10")).expect("config")
    };
    for (m, context, good, bad) in [
        (model(256, 4, 4), 2048, 5, 4),
        (model(512, 8, 8), 512, 4, 5),
        (model(832, 12, 16), 512, 4, 5),
    ] {
        assert_eq!(m.context(), context);
        assert!(m.check_tokenizer(&tokenizer(good)).is_ok());
        assert!(m.check_tokenizer(&tokenizer(bad)).is_err());
    }
}

/// Errors, and the next call works.
#[test]
fn bad_requests_are_errors() {
    let d = Dump::fixture("learned");
    let mut p: KronosPredictor = d.predictor();
    let c = d.named("greedy");
    p.model.set_max_context(c.max_context).expect("context");
    let (h, f) = (&c.histories[0], &c.futures[0]);
    let o = ForecastOptions::greedy();
    let want = p.predict(h, f, &o).expect("forecast");
    let mut broken = h.clone();
    broken.close[3] = f64::INFINITY;
    assert!(p.predict(&broken, f, &o).is_err());
    assert!(p.predict(h, &[], &o).is_err());
    assert!(p.predict(&h.tail(0), f, &o).is_err());
    assert!(p.predict(h, &h.timestamps[..4], &o).is_err(), "the past");
    let mut back = f.clone();
    back.reverse();
    assert!(p.predict(h, &back, &o).is_err());
    let long: Vec<_> = (0..65).map(|_| f[0]).collect();
    assert!(p.predict(h, &long, &o).is_err(), "more than the context");
    let cold = ForecastOptions {
        temperature: 0.0,
        ..o.clone()
    };
    assert!(p.predict(h, f, &cold).is_err());
    let frozen = ForecastOptions {
        temperature: 1e-39,
        ..o.clone()
    };
    assert!(
        p.predict(h, f, &frozen).is_err(),
        "infinite logits choose nothing"
    );
    let two = [h.clone(), h.tail(5)];
    assert!(p.predict_batch(&two, &[f.clone(), f.clone()], &o).is_err());
    assert!(p.predict_batch(&two, std::slice::from_ref(f), &o).is_err());
    assert!(p.predict_batch(&[], &[], &o).expect("nothing").is_empty());
    assert!(p.model.set_max_context(0).is_err() && p.model.set_max_context(513).is_err());
    let m = &mut p.model;
    assert!(m.start(&c.codes, &c.time()[1..], 1, 1, 1).is_err());
    let mut codes = c.codes.clone();
    codes.s2[0] = 16;
    assert!(m.start(&codes, &c.time(), 1, 1, 1).is_err());
    let mut time = c.time();
    time[0][1] = 24;
    assert!(m.start(&c.codes, &time, 1, 1, 1).is_err());
    assert!(m.second(&[0, 0]).is_err());
    assert_eq!(p.predict(h, f, &o).expect("again"), want);
}
