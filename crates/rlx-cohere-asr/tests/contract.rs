// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! The real checkpoints' contract, without their weights: each published
//! `config.json` verbatim and the header of its `model.safetensors` —
//! cohere-transcribe-2.0-nano (939 tensors, `tensors.tsv`) and
//! cohere-transcribe-2.0 (1827 tensors, `tensors-2.0.tsv`). Every graph is built against shape-only
//! tensors, so a wrong name or orientation fails shape inference, and the
//! tensors read must be exactly the checkpoint's, less the known unused ones.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, anyhow, bail};
use rlx_cohere_asr::{CohereAsrConfig, graph, keys};
use rlx_flow::WeightSource;

const NANO_CONFIG: &str = include_str!("fixtures/config.json");
const NANO_TENSORS: &str = include_str!("fixtures/tensors.tsv");
const FULL_CONFIG: &str = include_str!("fixtures/config-2.0.json");
const FULL_TENSORS: &str = include_str!("fixtures/tensors-2.0.tsv");

/// Serves the manifest's shapes; transposed (large) tensors carry no data.
struct Manifest {
    shapes: BTreeMap<String, Vec<usize>>,
    taken: BTreeSet<String>,
}

impl Manifest {
    fn load(tensors: &str) -> Self {
        let shapes = tensors
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| {
                let mut f = l.split('\t');
                let name = f.next().unwrap().to_string();
                let _dtype = f.next().unwrap();
                let shape = f
                    .next()
                    .unwrap()
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect();
                (name, shape)
            })
            .collect();
        Self {
            shapes,
            taken: BTreeSet::new(),
        }
    }
}

impl WeightSource for Manifest {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let shape = self
            .shapes
            .get(key)
            .ok_or_else(|| anyhow!("not in the checkpoint: {key}"))?
            .clone();
        self.taken.insert(key.to_string());
        if transpose {
            let n = shape
                .iter()
                .rposition(|&d| d != 1)
                .map_or(0, |i| i + 1)
                .max(2);
            let &[r, c] = &shape[..n] else {
                bail!("transpose of {key} {shape:?}");
            };
            return Ok((Vec::new(), vec![c, r]));
        }
        Ok((vec![0.0; shape.iter().product()], shape))
    }

    fn has(&self, key: &str) -> bool {
        self.shapes.contains_key(key)
    }
}

#[test]
fn configs_parse() {
    let cfg = CohereAsrConfig::from_json(NANO_CONFIG).unwrap();
    let (e, d, a) = (&cfg.encoder, &cfg.decoder, &cfg.alignment);
    assert_eq!(
        (e.hidden_size, e.num_hidden_layers, e.head_dim),
        (768, 24, 96)
    );
    assert_eq!(e.subsampling_stages(), 3);
    assert_eq!(e.subsampled_mel_bins(), 16);
    // 35 s at hop 160 → 3501 mel frames → 438 encoder frames.
    assert_eq!(e.subsampled_len(3501), 438);
    assert_eq!(
        (d.hidden_size, d.num_hidden_layers, d.kv_dim()),
        (1024, 4, 512)
    );
    assert_eq!((a.word_timestamp_layer, a.word_boundary_layer), (8, 18));
    assert_eq!(a.word_boundary_dilations, vec![1, 2, 4, 8]);
    assert_eq!(cfg.decoder_start_token_id, 13764);
    assert_eq!(cfg.eos_token_id, 3);

    let full = CohereAsrConfig::from_json(FULL_CONFIG).unwrap();
    let (e, d, a) = (&full.encoder, &full.decoder, &full.alignment);
    assert_eq!(
        (e.hidden_size, e.num_hidden_layers, e.head_dim),
        (1280, 48, 160)
    );
    assert_eq!(e.intermediate_size, 3840);
    assert_eq!(
        (d.hidden_size, d.num_hidden_layers, d.kv_dim()),
        (1024, 8, 512)
    );
    assert_eq!((a.word_timestamp_layer, a.word_boundary_layer), (8, 24));
}

fn read_exactly(config: &str, tensors: &str, count: usize) {
    let cfg = CohereAsrConfig::from_json(config).unwrap();
    let mut w = Manifest::load(tensors);
    assert_eq!(w.shapes.len(), count);
    let a = &cfg.alignment;
    let (_, outs) = graph::build_encoder(
        &cfg,
        &mut w,
        64,
        &[a.word_timestamp_layer, a.word_boundary_layer],
    )
    .unwrap();
    assert_eq!(outs.frames, cfg.encoder.subsampled_len(64));
    assert_eq!(
        outs.taps,
        vec![
            1 + 2 * cfg.decoder.num_hidden_layers,
            2 + 2 * cfg.decoder.num_hidden_layers
        ]
    );
    graph::build_decode_step(&cfg, &mut w, 16, outs.frames).unwrap();
    graph::build_decoder_full(&cfg, &mut w, 5, outs.frames).unwrap();
    graph::build_alignment(&cfg, &mut w, outs.frames, 64).unwrap();
    // The host keeps the token embedding (also the tied LM head).
    w.take(keys::DEC_EMBED, false).unwrap();

    let unread: Vec<&String> = w
        .shapes
        .keys()
        .filter(|k| !w.taken.contains(*k) && !keys::is_unused(k))
        .collect();
    assert!(
        unread.is_empty(),
        "checkpoint tensors no graph reads: {unread:?}"
    );
    let unused_read: Vec<&String> = w.taken.iter().filter(|k| keys::is_unused(k)).collect();
    assert!(
        unused_read.is_empty(),
        "read but listed unused: {unused_read:?}"
    );
}

#[test]
fn nano_graphs_read_exactly_the_checkpoint() {
    read_exactly(NANO_CONFIG, NANO_TENSORS, 939);
}

#[test]
fn full_graphs_read_exactly_the_checkpoint() {
    read_exactly(FULL_CONFIG, FULL_TENSORS, 1827);
}
