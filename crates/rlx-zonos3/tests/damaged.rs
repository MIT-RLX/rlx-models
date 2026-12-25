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

//! Checkpoints that are malformed in a way their headers do not show are errors.

use rlx_gguf::GgufFile;
use rlx_zonos3::config::{Config, RELEASE};
use rlx_zonos3::weights::Weights;

/// A GGUF file of F32 tensors: name, dimensions with the innermost first, offset. Written by
/// hand, for a writer would refuse them.
fn gguf(tensors: &[(&str, &[u64], u64)], values: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(0u64.to_le_bytes());
    for (name, dims, offset) in tensors {
        out.extend((name.len() as u64).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend((dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(0u32.to_le_bytes());
        out.extend(offset.to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(32), 0);
    for _ in 0..values {
        out.extend(1f32.to_le_bytes());
    }
    out
}

/// A safetensors file of F32 tensors that are all one.
fn safetensors(tensors: &[(&str, &[usize])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut at = 0;
    for (name, shape) in tensors {
        let end = at + 4 * shape.iter().product::<usize>();
        let entry = serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, end]});
        header.insert(name.to_string(), entry);
        at = end;
    }
    let header = serde_json::Value::Object(header).to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    for _ in 0..at / 4 {
        out.extend(1f32.to_le_bytes());
    }
    out
}

fn read_gguf(bytes: &[u8]) -> anyhow::Result<Vec<String>> {
    let cuts = Config::parse(RELEASE)?.cuts();
    let header = GgufFile::header_from_bytes(bytes)?;
    let mut w = Weights::default();
    w.add_gguf(&header, bytes, &cuts)?;
    Ok(w.names().map(str::to_string).collect())
}

fn read_package(bytes: &[u8]) -> anyhow::Result<Vec<String>> {
    let cuts = Config::parse(RELEASE)?.cuts();
    let w = Weights::safetensors(bytes, &cuts)?;
    Ok(w.names().map(str::to_string).collect())
}

#[test]
fn a_tensor_without_values_is_an_error() {
    let huge = 1 << 40;
    for (name, dims) in [
        ("attnres_q.weight", &[0, huge][..]),
        ("blk.3.attn_q_norm.weight", &[0, 16]),
        ("a.gen.wav.res.table", &[8, 0]),
        ("output_norm.weight", &[0]),
    ] {
        assert!(read_gguf(&gguf(&[(name, dims, 0)], 8)).is_err(), "{name}");
    }
    for (name, shape) in [
        ("lm.block_attnres_queries", &[1 << 40, 0][..]),
        (
            "lm.layers.1.feed_forward.experts.gate_up_proj",
            &[2, 0, 4][..],
        ),
        ("speaker_encoder.x.conv1.weight", &[4, 2, 0, 3]),
        ("speaker_encoder.x.conv1.weight", &[0, 1 << 40, 1, 1]),
    ] {
        assert!(
            read_package(&safetensors(&[(name, shape)])).is_err(),
            "{name}"
        );
    }
}

#[test]
fn a_tensor_of_too_few_axes_is_an_error() {
    for (name, dims) in [
        ("blk.3.attn_q_norm.weight", &[32][..]),
        ("blk.3.attn_gate.weight", &[]),
        ("attnres_q.weight", &[]),
        ("token_embd.weight", &[]),
    ] {
        assert!(read_gguf(&gguf(&[(name, dims, 0)], 32)).is_err(), "{name}");
    }
    let scalar = safetensors(&[("lm.block_attnres_queries", &[])]);
    assert!(read_package(&scalar).is_err());
}

#[test]
fn a_tensor_past_the_end_of_the_file_is_an_error() {
    let name = "output_norm.weight";
    let good = read_gguf(&gguf(&[(name, &[8], 0)], 8)).expect("a good file");
    assert_eq!(good, ["output_norm"]);
    // 96 bytes before the first tensor by wrapping around, and a size that wraps to nothing.
    for (dims, offset) in [
        (&[8][..], 0u64.wrapping_sub(96)),
        (&[8], 8),
        (&[1 << 32, 1 << 32], 0),
        (&[1 << 62], 0),
    ] {
        let read = read_gguf(&gguf(&[(name, dims, offset)], 8));
        assert!(read.is_err(), "{dims:?} at {offset}: {read:?}");
    }
}

/// What is folded into one tensor has to fit together, for the shape of the result says nothing
/// about the parts.
#[test]
fn norms_of_another_length_are_errors() {
    let router = |n: usize| {
        let part = "lm.layers.1.feed_forward.router";
        let (linear, norm) = (
            format!("{part}.router_linear.weight"),
            format!("{part}.rmsnorm_eda.weight"),
        );
        read_package(&safetensors(&[(&linear, &[2, 8]), (&norm, &[n])]))
    };
    assert_eq!(router(8).expect("a router"), ["blk.1.router"]);
    for n in [1, 2, 4, 16] {
        assert!(router(n).is_err(), "a norm of {n}");
    }
    let batch_norm = |lengths: [usize; 4]| {
        let names = ["weight", "bias", "running_mean", "running_var"]
            .map(|part| format!("speaker_encoder.bn.{part}"));
        let shapes = lengths.map(|n| [n]);
        let tensors: Vec<(&str, &[usize])> = (names.iter().zip(&shapes))
            .map(|(name, shape)| (&name[..], &shape[..]))
            .collect();
        read_package(&safetensors(&tensors))
    };
    assert_eq!(
        batch_norm([4; 4]).expect("a norm"),
        ["spk.bn.scale", "spk.bn.shift"]
    );
    for i in 0..4 {
        let mut lengths = [4; 4];
        lengths[i] = 2;
        assert!(batch_norm(lengths).is_err(), "{lengths:?}");
    }
}

#[test]
fn a_context_no_memory_can_hold_is_an_error() {
    Config::parse(RELEASE).expect("the release");
    let huge = RELEASE.replacen("\"context_frames\":150", "\"context_frames\":16000000", 1);
    assert_ne!(huge, RELEASE);
    let e = Config::parse(&huge).expect_err("82 GB a layer");
    assert!(format!("{e:#}").contains("context_frames"), "{e:#}");
}
