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

// F32 synthetic llama32 graph on CUDA (skips when no driver).

mod compile_support;

#[cfg(feature = "cuda")]
mod cuda_tests {
    use rlx_models::weight_map::WeightMap;
    use rlx_models::{Llama32Config, build_llama32_graph_sized_last_logits};
    use rlx_runtime::Device;
    use std::collections::HashMap;

    fn tiny_cfg() -> Llama32Config {
        Llama32Config {
            embedding_scale: None,
            residual_scale: None,
            attention_scale: None,
            logit_scale: None,
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            hidden_act: "silu".into(),
            tie_word_embeddings: false,
            attention_bias: false,
            head_dim: None,
            rope_scaling: None,
            num_loops: 1,
            skip_loop_final_norm: false,
            rope_style: rlx_ir::RopeStyle::NeoX,
            gguf_arch: None,
            rope_dim: None,
            // Plain full-causal attention, no Gemma-style softcap.
            sliding_window: None,
            sliding_window_pattern: None,
            final_logit_softcap: None,
        }
    }

    fn ramp(n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|i| 0.001 + scale * (i as f32) * 0.01).collect()
    }

    fn synthetic_weights(cfg: &Llama32Config) -> WeightMap {
        let h = cfg.hidden_size;
        let q_dim = cfg.q_proj_dim();
        let kv_dim = cfg.kv_proj_dim();
        let int_dim = cfg.intermediate_size;
        let mut t: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        t.insert(
            "model.embed_tokens.weight".into(),
            (ramp(cfg.vocab_size * h, 0.001), vec![cfg.vocab_size, h]),
        );
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("model.layers.{i}");
            t.insert(
                format!("{lp}.input_layernorm.weight"),
                (vec![1.0; h], vec![h]),
            );
            t.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                (vec![1.0; h], vec![h]),
            );
            t.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                (ramp(q_dim * h, 0.01), vec![q_dim, h]),
            );
            t.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                (ramp(kv_dim * h, 0.01), vec![kv_dim, h]),
            );
            t.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                (ramp(kv_dim * h, 0.01), vec![kv_dim, h]),
            );
            t.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                (ramp(h * q_dim, 0.01), vec![h, q_dim]),
            );
            t.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                (ramp(int_dim * h, 0.01), vec![int_dim, h]),
            );
            t.insert(
                format!("{lp}.mlp.up_proj.weight"),
                (ramp(int_dim * h, 0.01), vec![int_dim, h]),
            );
            t.insert(
                format!("{lp}.mlp.down_proj.weight"),
                (ramp(h * int_dim, 0.01), vec![h, int_dim]),
            );
        }
        t.insert("model.norm.weight".into(), (vec![1.0; h], vec![h]));
        t.insert(
            "lm_head.weight".into(),
            (ramp(cfg.vocab_size * h, 0.001), vec![cfg.vocab_size, h]),
        );
        WeightMap::from_tensors(t)
    }

    /// Build and run the tiny graph on `device`, returning last-token logits.
    fn run(device: Device) -> Vec<f32> {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let (graph, params) =
            build_llama32_graph_sized_last_logits(&cfg, &mut wm, 1, 4, false).expect("build");
        let mut compiled =
            super::compile_support::compile_llama32_prefill(device, graph, params.clone());

        let ids = vec![1.0f32, 2.0, 3.0, 4.0];
        let outs = compiled.run(&[("input_ids", &ids)]);
        outs[0].clone()
    }

    /// The cuda result must equal CPU's, not merely be finite.
    ///
    /// This test used to assert only that the logits were finite, which is a
    /// bar that a lowering emitting almost all zeros still clears. Comparing
    /// against CPU is what actually exercises the backend.
    #[test]
    fn llama32_tiny_graph_matches_cpu_on_cuda() {
        if !rlx_runtime::is_available(Device::Cuda) {
            eprintln!("skip: CUDA not available");
            return;
        }
        let cpu = run(Device::Cpu);
        let dev = run(Device::Cuda);
        super::compile_support::assert_matches_cpu("cuda", &cpu, &dev, 0.002);
    }
}
