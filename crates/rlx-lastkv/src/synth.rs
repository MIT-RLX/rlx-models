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

//! A tiny LastKV config and deterministic synthetic weights for tests.
//!
//! The chunk is 4 tokens so a short prompt crosses several boundaries, the
//! config keeps the release's Llama-3 `rope_scaling`, and the blend/scale
//! parameters are far from their trivial values (σ(α) ≠ ½, scale ≠ 1) so a
//! test can tell whether they were applied.

use std::collections::HashMap;

use rlx_core::weight_map::WeightMap;

use crate::config::LastKvConfig;

/// `config.json` of the synthetic model.
pub const TINY_CONFIG: &str = r#"{
  "architectures": ["CustomRecurrentMarinAKV254ReuseKVForCausalLM"],
  "model_type": "custom_recurrent_marin_akv254_reusekv",
  "akv254_kv_mode": "reusekv",
  "hidden_size": 32,
  "intermediate_size": 48,
  "num_hidden_layers": 3,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 8,
  "vocab_size": 50,
  "max_position_embeddings": 64,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000,
  "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                   "high_freq_factor": 4.0, "original_max_position_embeddings": 16},
  "tie_word_embeddings": false,
  "attention_bias": false,
  "mlp_bias": false,
  "hidden_act": "silu",
  "chunk_size": 4,
  "v_gap": 95,
  "use_qk_norm": true,
  "use_nope": false,
  "deep_kv_rescale": true,
  "deep_rescale_mode": "v",
  "deep_scale_frozen": false
}"#;

/// The synthetic config.
pub fn tiny_config() -> LastKvConfig {
    LastKvConfig::from_hf_json(TINY_CONFIG).expect("synthetic config is valid")
}

/// Deterministic weights for `cfg`, keyed and shaped as the HF checkpoint.
pub fn synth_tensors(cfg: &LastKvConfig, seed: u64) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
    let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let (h, i, v) = (cfg.hidden(), cfg.base.intermediate_size, cfg.vocab());
    let (nh, nkv, hd) = (cfg.heads(), cfg.kv_heads(), cfg.head_dim());
    let mut out = HashMap::new();
    let mut put = |name: String, shape: Vec<usize>, f: &mut dyn FnMut() -> f32| {
        let n = shape.iter().product();
        out.insert(name, ((0..n).map(|_| f()).collect(), shape));
    };
    for name in cfg.tensor_names() {
        let mut uni = |s: f32| rng.uniform() * s;
        let (shape, kind): (Vec<usize>, u8) = if name == crate::config::EMBED_KEY {
            (vec![v, h], 0)
        } else if name == "lm_head.weight" {
            (vec![v, h], 1)
        } else if name.ends_with("norm.weight") {
            let w = if name.contains("q_norm") || name.contains("k_norm") {
                hd
            } else {
                h
            };
            (vec![w], 2)
        } else if name.ends_with("q_proj.weight") {
            (vec![nh * hd, h], 1)
        } else if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
            (vec![nkv * hd, h], 1)
        } else if name.ends_with("o_proj.weight") {
            (vec![h, nh * hd], 1)
        } else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
            (vec![i, h], 1)
        } else if name.ends_with("down_proj.weight") {
            (vec![h, i], 1)
        } else if name.ends_with("prev_chunk_alphas") {
            (vec![nkv], 3)
        } else if name.ends_with("deep_v_scale") {
            (vec![nkv], 4)
        } else {
            panic!("synth: unhandled tensor {name}");
        };
        let fan_in = *shape.last().unwrap() as f32;
        let mut f: Box<dyn FnMut() -> f32> = match kind {
            0 => Box::new(move || uni(1.0)),
            1 => Box::new(move || uni(1.7 / fan_in.sqrt())),
            2 => Box::new(move || 1.0 + uni(0.2)),
            // σ(α) spread over ~[0.12, 0.88].
            3 => Box::new(move || uni(2.0)),
            _ => Box::new(move || 0.6 + 0.5 * (uni(1.0) + 1.0)),
        };
        put(name, shape, &mut *f);
    }
    out
}

/// [`synth_tensors`] as a [`WeightMap`].
pub fn synth_weights(cfg: &LastKvConfig, seed: u64) -> WeightMap {
    WeightMap::from_tensors(synth_tensors(cfg, seed))
}

struct Lcg(u64);

impl Lcg {
    /// Uniform in `[-1, 1)`.
    fn uniform(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}
