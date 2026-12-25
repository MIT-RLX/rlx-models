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

//! Tiny random cross-encoders against `transformers`: BERT's head, and
//! XLM-RoBERTa's with its position offset
//! (`scripts/text_encoders_dump_reference.py fixtures`). Always runs.

mod common;

use rlx_embed::RlxReranker;
use rlx_runtime::Device;

#[test]
fn scores_match_transformers() {
    for name in ["rerank_bert", "rerank_xlmr"] {
        let f = common::unpack(name, |t| t);
        let dir = f.dir.path();
        let weights = dir.join("model.safetensors");
        let open = |seq| {
            let w = weights.to_str().unwrap();
            RlxReranker::from_files(&dir.join("config.json"), w, dir, Device::Cpu, seq)
        };
        // the padded length does not matter
        for seq in [16, 40] {
            let mut m = open(seq).unwrap();
            for ((q, p), want) in f.pairs.iter().zip(&f.scores) {
                let got = m.score(q, p).unwrap();
                assert!((got - want).abs() < 2e-6, "{name}: {got}, expected {want}");
            }
            let passages: Vec<&str> = f.pairs.iter().map(|(_, p)| p.as_str()).collect();
            let ranked = m.rerank(&f.pairs[0].0, &passages).unwrap();
            assert!(ranked.windows(2).all(|w| w[0].1 >= w[1].1));
            for (i, got) in ranked {
                assert!((got - f.scores[i]).abs() < 2e-6, "{name}: batched {got}");
            }
        }
        // 64 positions, of which XLM-RoBERTa reserves two
        assert!(open(65).is_err());
        assert_eq!(open(64).is_err(), name == "rerank_xlmr");
    }
}
