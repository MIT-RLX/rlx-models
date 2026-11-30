// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! The whole decode path (every layer, every cache) on another device matches
//! CPU token by token, teacher-forced so one near-tie cannot cascade:
//! `RLX_TEST_DEVICE=metal|mlx|gpu|vulkan|cuda|rocm`; skipped when unset.

mod common;
use common::TempDir;
use rlx_kimi_k3::loader::CheckpointLoader;
use rlx_kimi_k3::runner::{DecodeState, LayerCache, decode_forward_range};
use rlx_kimi_k3::source::CheckpointSource;
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_runtime::Device;

#[test]
fn decode_matches_cpu() {
    let Ok(name) = rlx_ir::env::var_result("RLX_TEST_DEVICE") else {
        eprintln!("RLX_TEST_DEVICE unset; skipping");
        return;
    };
    let dev = rlx_cli::parse_device(&name).unwrap();
    let dir = TempDir::new("rlx-kimi-devparity");
    let spec = SynthSpec {
        kda_heads: 6,
        mla_heads: 6,
        hidden: 64,
        ..SynthSpec::default()
    };
    write_synthetic_checkpoint(&dir, &spec).unwrap();
    let tc = CheckpointSource::open(&dir).unwrap().text_config().clone();
    let n = tc.num_hidden_layers;
    let run = |device: Device| {
        let mut ck = CheckpointLoader::open(&dir).unwrap();
        let cfg1 = tc.flow_config(1, 1);
        let mut state = DecodeState::zeros(&tc, &cfg1);
        let mut cache = LayerCache::from_env();
        let mut outs = Vec::new();
        for tok in [3u32, 17, 40, 8, 57, 39, 37, 15, 56, 17] {
            let h0 = ck
                .gather_embed(
                    "language_model.model.embed_tokens.weight",
                    &[tok],
                    cfg1.hidden,
                )
                .unwrap();
            let (h, _) = decode_forward_range(
                &mut ck,
                &tc,
                &cfg1,
                h0,
                Vec::new(),
                &mut state,
                0,
                n,
                &mut cache,
                device,
            )
            .unwrap();
            outs.push(h);
        }
        outs
    };
    let cpu = run(Device::Cpu);
    let other = run(dev);
    let mut worst_all = 0f32;
    for (step, (a, b)) in cpu.iter().zip(&other).enumerate() {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let m = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        eprintln!("{name} step {step}: max |Δ| = {d:.3e} (max |h| {m:.3})");
        worst_all = worst_all.max(d / m.max(1.0));
    }
    assert!(
        worst_all < 1e-3,
        "{name} decode differs from CPU by {worst_all:.3e} (relative)"
    );
}
