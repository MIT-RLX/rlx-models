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

//! One real NVFP4 expert (`blk.0.ffn_down_exps`, expert 0) of Inkling-2-Mini,
//! decoded from Unsloth's `UD-Q4_K_M` in both layouts and from the released
//! ModelOpt safetensors, must give the same weights — the check that the
//! per-expert `.scale` convention (no extra ×½) and the ggml block layout are
//! right on the published files, not just on fixtures written here.
//!
//! Needs the slices `crates/rlx-inkling/scripts/inkling2_fetch_expert.py DIR`
//! range-fetches (~4.4 MB); set `RLX_INKLING2_PROBE_DIR=DIR`.

use std::path::PathBuf;

fn dir() -> Option<PathBuf> {
    rlx_ir::env::var_result("RLX_INKLING2_PROBE_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn read(d: &std::path::Path, f: &str) -> Vec<u8> {
    std::fs::read(d.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"))
}

fn f32_at(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}

#[test]
fn real_nvfp4_expert_agrees_across_layouts() {
    let Some(d) = dir() else {
        eprintln!("skipping: set RLX_INKLING2_PROBE_DIR");
        return;
    };
    let (rows, cols) = (2304usize, 1152usize);
    let n = rows * cols;

    // HF ModelOpt: interleaved nibbles + E4M3 per 16, × amax / denominator.
    let packed = read(&d, "hf_packed.bin");
    let scales = read(&d, "hf_scale.bin");
    let global = f32_at(&read(&d, "hf_amax.bin")) / f32_at(&read(&d, "hf_den.bin"));
    let mut blocks = vec![0u8; n / 64 * 36];
    rlx_inkling::inkling2::nvfp4_modelopt_to_ggml(&packed, &scales, &mut blocks);
    let hf: Vec<f32> = rlx_gguf::mx_dequant::dequant_nvfp4(&blocks, n)
        .unwrap()
        .into_iter()
        .map(|v| v * global)
        .collect();
    assert!(hf.iter().any(|v| *v != 0.0), "HF expert decoded to zeros");

    for tag in ["unrolled", "loop"] {
        let slab = read(&d, &format!("{tag}_slab.bin"));
        let s = f32_at(&read(&d, &format!("{tag}_scale.bin")));
        let gguf: Vec<f32> = rlx_gguf::mx_dequant::dequant_nvfp4(&slab, n)
            .unwrap()
            .into_iter()
            .map(|v| v * s)
            .collect();
        let scale = hf.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = hf
            .iter()
            .zip(&gguf)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{tag}: .scale = {s:e}, amax/den = {global:e}, max |Δ| = {worst:e} of {scale:e}");
        assert!(
            worst <= scale * 1e-6,
            "{tag}: GGUF expert differs from the HF one by {worst:e} (max |w| {scale:e})"
        );
    }
}
