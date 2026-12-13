// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
//
// Synthetic Qwen2.5-VL quick check via rlx-models facade.

use rlx_models::qwen25_vl::{
    MEDIA_MARKER, MultimodalPrompt, Qwen25VlRunnerBuilder, synth,
    vision::{MmProjWeights, Qwen25VlVisionEncoder},
};
use rlx_runtime::Device;

fn fake_tokenizer(text: &str) -> anyhow::Result<Vec<u32>> {
    Ok(text.bytes().map(|b| (b as u32 % 31 + 1).max(1)).collect())
}

fn run_case(device: Device) -> Vec<f32> {
    let mmcfg = synth::tiny_mmproj_cfg();
    let mmweights = MmProjWeights::synthetic(&mmcfg);
    let lmcfg = synth::tiny_lm_cfg();
    let lmweights = synth::synth_lm_weight_map(&lmcfg);

    let mut runner = Qwen25VlRunnerBuilder::default()
        .lm_config(lmcfg.clone())
        .inline_lm_weights(lmweights.clone())
        .inline_mmproj(mmcfg.clone(), mmweights.clone())
        .device(device)
        .max_seq(64)
        .build()
        .expect("vlm runner");

    assert!(runner.has_vision());

    let img_w = 4;
    let img_h = 4;
    let rgb: Vec<u8> = (0..(img_w * img_h * 3)).map(|i| (i % 251) as u8).collect();
    let mut enc =
        Qwen25VlVisionEncoder::from_parts(mmcfg, mmweights, img_w, img_h).expect("vision encoder");
    let vision = enc.encode_rgb(&rgb, img_w, img_h).expect("encode");

    let prompt = format!("before{MEDIA_MARKER}after");
    let mm = MultimodalPrompt {
        prompt: &prompt,
        vision: &vision,
    };
    let embed = lmweights
        .get("model.embed_tokens.weight")
        .map(|(d, _)| d.as_slice())
        .expect("embed");
    let prefill = mm
        .assemble(fake_tokenizer, embed, lmcfg.lm.hidden_size, 0)
        .expect("assemble");

    let logits = runner
        .prefill_from_assembled(prefill)
        .expect("hidden prefill");
    assert_eq!(logits.len(), lmcfg.lm.vocab_size);

    let step = runner.decode_step(3).expect("decode step");
    assert_eq!(step.len(), lmcfg.lm.vocab_size);
    logits.into_iter().chain(step).collect()
}

/// Every backend must agree with CPU, not merely produce finite logits.
///
/// Prefill and decode logits are concatenated, so a divergence in
/// either stage is caught.
#[test]
fn qwen25_vlm_hidden_prefill_and_decode_quick_check_matches_cpu_on_every_backend() {
    rlx_core::backend_matrix::assert_matches_cpu_on_all(
        "qwen2.5-VL prefill + decode",
        2e-3,
        run_case,
    );
}
