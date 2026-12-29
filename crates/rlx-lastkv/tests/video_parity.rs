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

//! The video stages against the LastKV PyTorch code itself.
//!
//! `tests/fixtures/wan/tiny_*` come from `scripts/wan_reference.py tiny`:
//! random small models run through the reference `generate_latents`,
//! `T5Encoder` and `WanVAE_.decode`, in f32.

use std::path::PathBuf;

use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_lastkv::video::WanConfig;
use rlx_lastkv::video::pipeline::{Sampling, compile_dit, generate_latents, pad_context};
use rlx_runtime::Device;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wan")
        .join(name)
}

fn read_f32(name: &str) -> Vec<f32> {
    std::fs::read(fixture(name))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn weights(name: &str) -> WeightMap {
    WeightMap::from_file(fixture(name).to_str().unwrap()).unwrap()
}

fn device() -> Device {
    std::env::var("RLX_LASTKV_TEST_DEVICE")
        .ok()
        .map(|d| d.parse().expect("RLX_LASTKV_TEST_DEVICE"))
        .unwrap_or(Device::Cpu)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn tiny_dit_config() -> WanConfig {
    WanConfig::from_file(fixture("tiny_dit_config.json")).unwrap()
}

fn rollout(cfg: &WanConfig, steps: usize) -> Vec<f32> {
    rollout_with(cfg, steps, |_| {})
}

fn rollout_with(cfg: &WanConfig, steps: usize, edit: impl FnOnce(&mut WeightMap)) -> Vec<f32> {
    let mut w = weights("tiny_dit.safetensors");
    edit(&mut w);
    let mut dit = compile_dit(cfg, &mut WeightMapSource(&mut w), 9, 4, 4, device()).unwrap();
    // The two prompts each keep their history in their own graph copy,
    // sharing the weights, where the backend can share them (Metal).
    if device() == Device::Metal {
        assert_eq!(dit.graph_copies(), 2);
    }
    assert!(
        w.is_empty(),
        "unread tensors: {:?}",
        w.keys().collect::<Vec<_>>()
    );
    let pos = pad_context(cfg, &read_f32("tiny_dit_positive.f32")).unwrap();
    let neg = pad_context(cfg, &read_f32("tiny_dit_negative.f32")).unwrap();
    let sampling = Sampling {
        steps,
        ..Sampling::default()
    };
    generate_latents(
        &mut dit,
        &read_f32("tiny_dit_noise.f32"),
        &pos,
        &neg,
        sampling,
        |_, _| {},
    )
    .unwrap()
}

/// Three blocks, so the third reads the own prefix, the shared final-layer
/// history and the blended previous block; `keep = 3` splits the first frame.
#[test]
fn rollout_matches_the_reference() {
    let cfg = tiny_dit_config();
    assert_eq!((cfg.frames_per_block, cfg.keep_tokens), (3, 3));
    for steps in [1, 3] {
        let got = rollout(&cfg, steps);
        let want = read_f32(&format!("tiny_dit_latents_s{steps}.f32"));
        let d = max_diff(&got, &want);
        eprintln!("{steps} UniPC steps: max |Δ| = {d:.3e}");
        assert!(d < 1e-4, "{steps} steps: max |Δ| = {d:e}");
    }
}

/// The bucket function against torch's for every offset of a 512-token
/// prompt (and beyond), including the exact-integer log boundaries.
#[test]
fn relative_buckets_match_torch() {
    use rlx_lastkv::video::umt5::relative_bucket;
    let want: Vec<usize> =
        serde_json::from_str(&std::fs::read_to_string(fixture("umt5_buckets_pm600.json")).unwrap())
            .unwrap();
    for (i, &w) in want.iter().enumerate() {
        let rel = i as i64 - 600;
        assert_eq!(relative_bucket(rel, 32, 128), w, "offset {rel}");
    }
}

#[test]
fn umt5_matches_the_reference() {
    use rlx_lastkv::video::umt5::{Umt5Config, Umt5Encoder};
    let ids: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_t5_ids.json")).unwrap())
            .unwrap();
    let len = ids["len"].as_u64().unwrap() as usize;
    let ids: Vec<u32> = serde_json::from_value(ids["ids"].clone()).unwrap();
    let cfg = Umt5Config {
        vocab: 40,
        dim: 32,
        dim_attn: 32,
        dim_ffn: 48,
        heads: 4,
        layers: 2,
        buckets: 32,
        max_dist: 128,
        seq_len: ids.len(),
    };
    let mut w = weights("tiny_t5.safetensors");
    let table = w.take("token_embedding.weight").unwrap().0;
    let embed = Box::new(move |ids: &[u32]| {
        Ok(ids
            .iter()
            .flat_map(|&i| table[i as usize * 32..][..32].to_vec())
            .collect())
    });
    let mut enc = Umt5Encoder::new(cfg, &mut WeightMapSource(&mut w), embed, device()).unwrap();
    assert!(w.is_empty());
    let got = enc.encode(&ids[..len]).unwrap();
    let d = max_diff(&got, &read_f32("tiny_t5_out.f32"));
    eprintln!("UMT5: max |Δ| = {d:.3e}");
    assert!(d < 1e-5, "{d:e}");
}

/// Three latent frames: the first chunk (no temporal upsampling) and two
/// later ones reading the causal caches, `[3, 9, 32, 48]` out.
#[test]
fn vae_decode_matches_the_reference() {
    use rlx_lastkv::video::vae::{VaeConfig, VaeDecoder};
    let cfg = VaeConfig {
        dim: 4,
        z_dim: 4,
        dim_mult: vec![1, 2, 4, 4],
        num_res_blocks: 2,
        temporal_upsample: vec![true, true, false],
    };
    let (mut w1, mut w2) = (
        weights("tiny_vae.safetensors"),
        weights("tiny_vae.safetensors"),
    );
    let mut vae = VaeDecoder::new(
        cfg,
        &mut WeightMapSource(&mut w1),
        &mut WeightMapSource(&mut w2),
        4,
        6,
        device(),
    )
    .unwrap();
    // The first chunk passes the temporal upsamplers through.
    assert!(
        w1.keys().all(|k| k.contains(".time_conv.")) && w1.keys().count() == 4,
        "first chunk left {:?}",
        w1.keys().collect::<Vec<_>>()
    );
    let unused: Vec<_> = w2.keys().collect();
    assert!(unused.is_empty(), "next chunk left {unused:?}");
    let scale = read_f32("tiny_vae_scale.f32");
    let inv_std = &scale[4..];
    let std: Vec<f32> = inv_std.iter().map(|v| 1.0 / v).collect();
    let got = vae
        .decode(&read_f32("tiny_vae_z.f32"), &scale[..4], &std)
        .unwrap();
    let want = read_f32("tiny_vae_video.f32");
    let d = max_diff(&got, &want);
    eprintln!("VAE: max |Δ| = {d:.3e}");
    assert!(d < 1e-4, "{d:e}");
}

/// Each history path moves the result far past the parity tolerance, so the
/// rollout fixture exercises all of them.
#[test]
fn each_history_path_is_exercised() {
    let cfg = tiny_dit_config();
    let want = read_f32("tiny_dit_latents_s3.f32");
    let all_own = WanConfig {
        keep_tokens: 1000,
        ..cfg
    };
    let one_own = WanConfig {
        keep_tokens: 1,
        ..cfg
    };
    for (what, c) in [("every row own", all_own), ("one own row", one_own)] {
        let d = max_diff(&rollout(&c, 3), &want);
        eprintln!("{what}: max |Δ| = {d:.3e}");
        assert!(d > 1e-2, "{what}: {d:e}");
    }
    let flat = rollout_with(&cfg, 3, |w| {
        let (a, shape) = w.take("prev_block_alphas").unwrap();
        w.insert("prev_block_alphas", vec![0.0; a.len()], shape);
    });
    let d = max_diff(&flat, &want);
    eprintln!("alphas zeroed: max |Δ| = {d:.3e}");
    assert!(d > 1e-2, "alphas: {d:e}");
}

/// The reference's own expectations (`test_requested_frames_round_up_...`).
#[test]
fn requested_frames_round_up_to_complete_latent_blocks() {
    use rlx_lastkv::video::pipeline::latent_frame_count;
    for (frames, latent) in [(81, 21), (17, 6), (9, 3), (1, 3)] {
        assert_eq!(latent_frame_count(frames, 3).unwrap(), latent);
    }
    assert!(latent_frame_count(0, 3).is_err());
}

/// The release configuration, and the 826-tensor state dict it implies.
#[test]
fn published_parameter_layout() {
    let cfg = WanConfig::wan_1_3b();
    assert_eq!(cfg.tensor_names().len(), 826);
    let parsed = WanConfig::from_json(&serde_json::json!({
        "_class_name": "AKV2541ReuseKVCausalWanModel", "model_type": "t2v",
        "dim": 1536, "ffn_dim": 8960, "freq_dim": 256, "in_dim": 16, "out_dim": 16,
        "num_heads": 12, "num_layers": 30, "text_len": 512, "eps": 1e-6,
        "akv_mode": "reusekv", "v_gap": 95, "num_frame_per_block": 3,
        "force_first_local_kv_tokens": 1560
    }))
    .unwrap();
    assert_eq!(parsed, cfg);
    let sharekv = serde_json::json!({
        "_class_name": "AKV2541ReuseKVCausalWanModel", "dim": 16, "ffn_dim": 32,
        "freq_dim": 16, "in_dim": 2, "out_dim": 2, "num_heads": 2, "num_layers": 3,
        "text_len": 5, "akv_mode": "sharekv", "v_gap": 95, "num_frame_per_block": 3,
        "force_first_local_kv_tokens": 3
    });
    assert!(WanConfig::from_json(&sharekv).is_err());
}
