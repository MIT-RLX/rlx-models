// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! The packed-MXFP4 experts graph on another backend matches CPU over a decode
//! run: the rest of the model stays on CPU and only the experts graph moves
//! (`RLX_KIMI_EXPERTS_DEVICE`), so backends that cannot run the KDA trunk
//! (CoreML) are still checked. `RLX_TEST_EXPERTS_DEVICE=coreml|metal|…`;
//! skipped when unset.

mod common;
use common::TempDir;
use rlx_kimi_k3::loader::CheckpointLoader;
use rlx_kimi_k3::runner::{DecodeState, LayerCache, decode_forward_range};
use rlx_kimi_k3::source::CheckpointSource;
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_runtime::Device;

#[test]
fn packed_experts_match_cpu() {
    let Ok(dev) = rlx_ir::env::var_result("RLX_TEST_EXPERTS_DEVICE") else {
        eprintln!("RLX_TEST_EXPERTS_DEVICE unset; skipping");
        return;
    };
    rlx_ir::env::set("RLX_KIMI_PACKED_MOE", "1");
    let dir = TempDir::new("rlx-kimi-packed-dev");
    write_synthetic_checkpoint(&dir, &SynthSpec::default()).unwrap();
    let tc = CheckpointSource::open(&dir).unwrap().text_config().clone();
    let n = tc.num_hidden_layers;
    let run = |experts: &str| {
        rlx_ir::env::set("RLX_KIMI_EXPERTS_DEVICE", experts);
        let mut ck = CheckpointLoader::open(&dir).unwrap();
        let cfg1 = tc.flow_config(1, 1);
        let mut state = DecodeState::zeros(&tc, &cfg1);
        let mut cache = LayerCache::from_env();
        let mut outs = Vec::new();
        for tok in [5u32, 17, 3, 40, 22, 9] {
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
                Device::Cpu,
            )
            .unwrap();
            outs.push(h);
        }
        outs
    };
    let cpu = run("cpu");
    let other = run(&dev);
    for (step, (a, b)) in cpu.iter().zip(&other).enumerate() {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let m = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        eprintln!("{dev} step {step}: max |Δ| = {d:.3e} (max |h| {m:.3})");
        assert!(
            d <= 1e-3 * m.max(1.0),
            "{dev} step {step} differs by {d:.3e}"
        );
    }
}
