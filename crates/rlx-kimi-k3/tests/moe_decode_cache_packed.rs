// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! The MoE decode cache on the packed-MXFP4 experts path (GPU devices: cached
//! dense weights, router and packed experts graphs by padded bank size) is
//! bit-identical to decode without it. Forces the packed path
//! (`RLX_KIMI_PACKED_MOE=1`, this test's own process) so it runs on CPU too;
//! `RLX_TEST_DEVICE=metal|…` picks another backend.

mod common;
use common::TempDir;
use rlx_kimi_k3::loader::CheckpointLoader;
use rlx_kimi_k3::runner::{DecodeState, LayerCache, decode_forward_range};
use rlx_kimi_k3::source::CheckpointSource;
use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_runtime::Device;

fn device() -> Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .and_then(|d| rlx_cli::parse_device(&d).ok())
        .unwrap_or(Device::Cpu)
}

#[test]
fn cached_packed_moe_decode_is_bit_identical() {
    rlx_ir::env::set("RLX_KIMI_PACKED_MOE", "1");
    let dev = device();
    let dir = TempDir::new("rlx-kimi-moecache-packed");
    write_synthetic_checkpoint(&dir, &SynthSpec::default()).unwrap();
    let tc = CheckpointSource::open(&dir).unwrap().text_config().clone();
    let n = tc.num_hidden_layers;
    let run = |mut cache: LayerCache| {
        let mut ck = CheckpointLoader::open(&dir).unwrap();
        let cfg1 = tc.flow_config(1, 1);
        let mut state = DecodeState::zeros(&tc, &cfg1);
        let mut outs = Vec::new();
        for tok in [5u32, 17, 3, 40, 22, 9, 31, 12] {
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
                dev,
            )
            .unwrap();
            outs.push(h);
        }
        (outs, cache.moe_layers_cached())
    };
    let (plain, none) = run(LayerCache::disabled());
    let (cached, layers) = run(LayerCache::from_env());
    assert_eq!(none, 0);
    assert!(
        layers > 0,
        "the MoE decode cache was not used on the packed path"
    );
    for (step, (a, b)) in plain.iter().zip(&cached).enumerate() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a), bits(b), "hidden differs at step {step}");
    }
}
