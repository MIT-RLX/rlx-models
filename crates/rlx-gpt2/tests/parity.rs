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

//! Real checkpoints against `transformers` (`scripts/gpt2_dump_reference.py real`).
//!
//! `$RLX_GPT2_PARITY` lists `MODEL_DIR=REFERENCE_FILE` pairs, comma-separated.
//! Prints SKIP when it is unset.

mod common;

use std::path::Path;
use std::time::Instant;

use common::{Reference, rel_err};
use rlx_gpt2::{Gpt2Model, Gpt2Tokenizer};
use rlx_runtime::Device;
use rlx_runtime::lm::LmRunner;
use rlx_runtime::samplers::argmax_logits;

/// Over each position's largest logit. Rounding: up to 8e-6 here, at positions where
/// PyTorch's own float32 has 7e-6; positions off by one give 6e-1 and more.
const TOL: f32 = 2e-5;

fn check(dir: &Path, reference: &Path) {
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let r = Reference::open(reference);
    let (ids, want) = (r.ids("ids"), r.f32s("logits"));
    let mut m = Gpt2Model::open(dir, Device::Cpu).expect("build");
    let vocab = m.config().vocab_size;
    assert_eq!(want.len(), ids.len() * vocab);

    let tokenizer = Gpt2Tokenizer::from_dir(dir, m.config().arch).expect("tokenizer");
    let texts: Vec<String> = serde_json::from_str(&r.meta["texts"]).expect("texts");
    for (i, text) in texts.iter().enumerate() {
        let got = tokenizer.encode(text).expect("encode");
        assert_eq!(got, r.ids(&format!("text_{i}")), "{name}: {text:?}");
    }
    assert_eq!(tokenizer.encode(&texts[0]).expect("encode"), ids);

    let full = m.logits(&ids).expect("logits");
    let e_full = (full.chunks(vocab).zip(want.chunks(vocab)))
        .map(|(a, b)| rel_err(a, b))
        .fold(0.0, f32::max);
    let torch = r.f32s("logits_f32");
    let e_torch = (torch.chunks(vocab).zip(want.chunks(vocab)))
        .map(|(a, b)| rel_err(a, b))
        .fold(0.0, f32::max);
    // the same through the cache, token by token
    let mut e_cached = 0f32;
    let mut same = 0;
    for (i, &id) in ids.iter().enumerate() {
        let y = m.feed(&[id]).expect("feed");
        let w = &want[i * vocab..(i + 1) * vocab];
        e_cached = e_cached.max(rel_err(&y, w));
        same += (argmax_logits(&y) == argmax_logits(w)) as usize;
    }
    m.truncate(0);
    let y = m.feed(&ids).expect("feed");
    let e_chunk = rel_err(&y, &want[want.len() - vocab..]);
    eprintln!(
        "{name}: {} positions, relative error: full {e_full:.1e}, cached {e_cached:.1e}, \
         chunked {e_chunk:.1e} (PyTorch float32: {e_torch:.1e}); argmax equal at {same}",
        ids.len()
    );

    let greedy = r.ids("greedy");
    assert!(greedy.len() >= 64, "a short reference");
    let mut times = vec![];
    let got = m.generate(&ids, greedy.len(), &mut |_| {
        times.push(Instant::now());
        true
    });
    assert_eq!(got.expect("generate"), greedy, "{name}: greedy tokens");
    let mut ms: Vec<f64> = times
        .windows(2)
        .map(|w| (w[1] - w[0]).as_secs_f64() * 1e3)
        .collect();
    ms.sort_by(f64::total_cmp);
    m.truncate(0);
    let start = Instant::now();
    m.feed(&ids).expect("feed");
    eprintln!(
        "{name}: {} greedy tokens equal; {:.1} ms/token median, {:.1} fastest; prompt of {} in {:.0} ms",
        greedy.len(),
        ms[ms.len() / 2],
        ms[0],
        ids.len(),
        start.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(
        tokenizer.decode(&greedy).expect("decode"),
        r.meta["continuation"]
    );
    assert!(e_full < TOL && e_cached < TOL && e_chunk < TOL, "{name}");
}

#[test]
fn cpu() {
    let Some(list) = rlx_ir::env::var("RLX_GPT2_PARITY") else {
        eprintln!("SKIP: RLX_GPT2_PARITY unset");
        return;
    };
    for pair in list.split(',') {
        let (dir, reference) = pair.split_once('=').expect("MODEL_DIR=REFERENCE_FILE");
        check(Path::new(dir), Path::new(reference));
    }
}
