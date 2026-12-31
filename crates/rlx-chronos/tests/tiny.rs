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

//! Tiny randomly initialised models against the reference package, without a download:
//! `tests/fixtures` holds their weights, inputs and forecasts
//! (`scripts/chronos_dump_reference.py tiny`).

mod common;

use std::path::Path;

use common::{Dump, Tensors, error, forecast};
use rlx_chronos::{
    Chronos, ChronosConfig, KnownCovariate, PredictOptions, Task, bolt_unused_tensors,
};
use rlx_core::weight_map::WeightMap;
use rlx_runtime::Device;

const MODELS: [&str; 4] = ["bolt", "bolt_no_reg", "chronos2", "chronos2_plain"];

fn dump(name: &str) -> Dump {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    Dump::read(&dir.join(format!("{name}.safetensors")))
}

#[test]
fn forecasts_match_the_reference() {
    let mut worst = 0f32;
    for name in MODELS {
        let d = dump(name);
        let mut m = d.model();
        for c in d.cases() {
            let want: Vec<Vec<f32>> = c.want.iter().map(|w| w.0.clone()).collect();
            let e = error(&c, &forecast(&mut m, &c), &want);
            eprintln!("{name:15} {:20} {e:.1e}", c.name);
            worst = worst.max(e);
        }
    }
    assert!(worst < 1e-5, "{worst}");
}

/// Masked padding, on the left of the patches and inside the first one, changes nothing.
#[test]
fn padding_changes_nothing() {
    for name in MODELS {
        let d = dump(name);
        let (mut bucketed, mut exact) = (d.model(), d.model());
        exact.set_bucketing(false);
        let context = bucketed.core().context_length;
        for mut c in d.cases() {
            let a = forecast(&mut bucketed, &c);
            let b = forecast(&mut exact, &c);
            assert!(error(&c, &a, &b) < 1e-5, "{name} {}", c.name);
            if c.opts.context_length.is_some() {
                continue;
            }
            for t in &mut c.tasks {
                let len = t.targets[0].len();
                let known = t.known_covariates.iter_mut().map(|k| &mut k.past);
                for x in t
                    .targets
                    .iter_mut()
                    .chain(&mut t.past_covariates)
                    .chain(known)
                {
                    let pad = context.saturating_sub(len);
                    x.splice(..0, std::iter::repeat_n(f32::NAN, pad));
                }
            }
            let b = forecast(&mut exact, &c);
            assert!(error(&c, &a, &b) < 1e-5, "{name} {} padded", c.name);
        }
    }
}

/// Tasks of different sizes in one call do not see each other unless asked to.
#[test]
fn tasks_are_independent() {
    let d = dump("chronos2");
    let mut m = d.model();
    let opts = PredictOptions::default();
    for horizon in [7, 30] {
        let mut tasks: Vec<Task> = d
            .cases()
            .into_iter()
            .flat_map(|c| c.tasks)
            .filter(|t| t.known_covariates.is_empty())
            .collect();
        let known = KnownCovariate {
            past: (0..20).map(|t| (t % 5) as f32).collect(),
            future: (20..20 + horizon).map(|t| (t % 5) as f32).collect(),
        };
        let mut with = Task::univariate((0..20).map(|t| (t % 3) as f32).collect::<Vec<_>>());
        let without = with.clone();
        with.known_covariates.push(known);
        tasks.push(with);
        tasks.push(without);
        let all = m.predict(&tasks, horizon, &opts).expect("all");
        for (t, together) in tasks.iter().zip(&all) {
            let alone = m.predict(std::slice::from_ref(t), horizon, &opts);
            let alone = alone.expect("alone").remove(0);
            assert_eq!(alone.len(), together.len());
            for (a, b) in alone.iter().zip(together) {
                let size = a.values.iter().fold(1f32, |m, v| m.max(v.abs()));
                let same = |(x, y): (&f32, &f32)| (x - y).abs() < 1e-5 * size;
                assert!(a.values.iter().zip(&b.values).all(same));
            }
        }
        // the last two tasks differ by a covariate only, and it matters
        let n = all.len();
        assert!(all[n - 1] != all[n - 2]);
        let joint = PredictOptions {
            cross_learning: true,
            ..opts.clone()
        };
        let joint = m.predict(&tasks, horizon, &joint).expect("joint");
        assert!(joint[0] != all[0]);
    }
}

#[test]
fn checkpoints_are_checked() {
    for name in ["bolt", "chronos2"] {
        let d = dump(name);
        let cfg = ChronosConfig::from_json(d.config.as_deref().expect("config")).expect("config");
        let load = |edit: &dyn Fn(&mut Tensors)| {
            let mut w = d.weights();
            edit(&mut w);
            Chronos::from_weights(cfg.clone(), &mut WeightMap::from_tensors(w), Device::Cpu)
                .err()
                .map(|e| format!("{e:#}"))
                .unwrap_or_default()
        };
        assert_eq!(load(&|_| ()), "");
        let extra = |w: &mut Tensors| drop(w.insert("other.x".into(), (vec![0.0], vec![1])));
        assert!(load(&extra).contains("other.x"));
        for key in d.weights().keys() {
            let e = load(&|w| drop(w.remove(key)));
            assert!(e.contains(key), "{key} missing: {e}");
            let e = load(&|w| w.get_mut(key).expect("key").1.push(1));
            assert!(e.contains(key), "{key} misshapen: {e}");
        }
        if let ChronosConfig::Bolt(c) = &cfg {
            let weights = d.weights();
            assert!(
                bolt_unused_tensors(c)
                    .iter()
                    .all(|k| weights.contains_key(k))
            );
            let tied = |w: &mut Tensors| {
                let t = w["shared.weight"].clone();
                w.insert("encoder.embed_tokens.weight".into(), t);
            };
            assert_eq!(load(&tied), "");
        }
    }
}

#[test]
fn unsupported_configs_are_errors() {
    let bolt = dump("bolt").config.expect("config");
    let two = dump("chronos2").config.expect("config");
    let err = |s: String| {
        let e = ChronosConfig::from_json(&s).err();
        e.map(|e| format!("{e:#}")).unwrap_or_default()
    };
    assert_eq!(err(bolt.clone()), "");
    for (text, from, to, say) in [
        (&bolt, "\"relu\"", "\"gated-gelu\"", "gated-gelu"),
        (
            &bolt,
            "ChronosBoltModelForForecasting",
            "T5Model",
            "T5Model",
        ),
        (
            &bolt,
            "\"input_patch_stride\": 4",
            "\"input_patch_stride\": 2",
            "stride",
        ),
        (
            &bolt,
            "\"prediction_length\"",
            "\"new_option\"",
            "new_option",
        ),
        (
            &two,
            "\"output_patch_size\": 4",
            "\"output_patch_size\": 8",
            "output_patch_size",
        ),
        (
            &two,
            "\"use_reg_token\": true",
            "\"use_reg_token\": false",
            "use_reg_token",
        ),
        (&two, "\"d_kv\": 6", "\"d_kv\": 7", "even"),
        (&two, "0.95]", "0.5]", "increasing"),
    ] {
        assert!(text.contains(from), "{from}");
        let e = err(text.replacen(from, to, 1));
        assert!(e.contains(say), "{from} -> {to}: {e:?}");
    }
}

#[test]
fn bad_requests_are_errors() {
    let (mut bolt, mut two) = (dump("bolt").model(), dump("chronos2").model());
    let opts = PredictOptions::default();
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let mut task = Task::univariate(x.clone());
    for m in [&mut bolt, &mut two] {
        assert!(m.predict(&[task.clone()], 0, &opts).is_err());
        assert!(m.predict(&[Task::univariate(vec![])], 4, &opts).is_err());
        let inf = Task::univariate(vec![1.0, f32::INFINITY]);
        assert!(m.predict(&[inf], 4, &opts).is_err());
        assert!(m.predict(&[], 4, &opts).expect("nothing").is_empty());
    }
    task.known_covariates.push(KnownCovariate {
        past: x.clone(),
        future: vec![0.0; 3],
    });
    assert!(
        two.predict(&[task.clone()], 4, &opts).is_err(),
        "3 of 4 steps"
    );
    assert!(two.predict(&[task.clone()], 3, &opts).is_ok());
    assert!(
        bolt.predict(&[task.clone()], 3, &opts).is_err(),
        "covariates"
    );
    task.past_covariates.push(vec![0.0; 2]);
    assert!(two.predict(&[task], 3, &opts).is_err(), "lengths differ");
}
