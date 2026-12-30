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

//! A published checkpoint against the published code. Skipped unless RLX_KRONOS_MODEL,
//! RLX_KRONOS_TOKENIZER (folders) and RLX_KRONOS_FIXTURE
//! (`scripts/kronos_dump_reference.py real`) are set.

mod common;

use std::path::Path;
use std::time::Instant;

use common::{Dump, error, follow, predict};
use rlx_kronos::KronosPredictor;
use rlx_runtime::Device;

#[test]
fn published_checkpoint() {
    let var = |name: &str| std::env::var(name).ok();
    let (Some(model), Some(tokenizer), Some(fixture)) = (
        var("RLX_KRONOS_MODEL"),
        var("RLX_KRONOS_TOKENIZER"),
        var("RLX_KRONOS_FIXTURE"),
    ) else {
        eprintln!("SKIP: RLX_KRONOS_MODEL, RLX_KRONOS_TOKENIZER or RLX_KRONOS_FIXTURE is unset");
        return;
    };
    let d = Dump::read(Path::new(&fixture));
    let t0 = Instant::now();
    let mut p = KronosPredictor::load(model, tokenizer, Device::Cpu).expect("load");
    eprintln!("loaded in {:.2} s", t0.elapsed().as_secs_f32());
    let (mut logits, mut out) = (0f32, 0f32);
    for c in d.cases() {
        let all = c.histories.iter();
        let x: Vec<f32> = all
            .flat_map(|h| h.normalize().expect("history").0)
            .collect();
        assert_eq!(x, c.x, "{}", c.name);
        let codes = p.tokenizer.encode(&x, c.histories.len()).expect("encode");
        assert_eq!(codes, c.codes, "{}", c.name);
        let time = |p: &mut KronosPredictor| {
            let t = Instant::now();
            (predict(p, &c), t.elapsed().as_secs_f32())
        };
        let (_, first) = time(&mut p);
        let (e, again) = time(&mut p);
        let [s1, s2] = follow(&mut p.model, &c);
        eprintln!(
            "{:15} {} x {} + {}: s1 {s1:.1e} s2 {s2:.1e} out {e:.1e}; {first:.2} s, again {again:.2} s, reference {:.2} s",
            c.name,
            c.rows(),
            c.histories[0].len(),
            c.horizon(),
            c.reference_seconds
        );
        logits = logits.max(s1).max(s2);
        out = out.max(e);
    }
    assert!(logits < 5e-5, "{logits}");
    assert!(out < 5e-5, "{out}");
    // the caches against whole windows, without the reference
    let c = d.named("top_k");
    let run = |p: &mut KronosPredictor, cache| {
        p.model.cache = cache;
        let f = p.predict_batch(&c.histories, &c.futures, &c.options);
        f.expect("forecast").remove(0)
    };
    let (a, b) = (run(&mut p, true), run(&mut p, false));
    assert_eq!(a.tokens, b.tokens);
    assert!(error(&a.candles.concat(), &b.candles.concat()) < 1e-6);
}
