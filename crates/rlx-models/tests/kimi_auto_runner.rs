// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! `auto_runner` on a Kimi-K3 checkpoint directory (`model_type: kimi_k3`)
//! dispatches to `rlx_kimi_k3::serve::KimiRunner` and generates llama.cpp's
//! continuation on the synthetic checkpoint of the crate's parity fixture.

use rlx_kimi_k3::synth::{SynthSpec, write_synthetic_checkpoint};
use rlx_models::run::{AutoOptions, auto_runner_with};
use rlx_runtime::Device;

#[test]
fn auto_runner_serves_kimi_k3() {
    // Read at run time, not `include_str!`: the fixture belongs to rlx-kimi-k3,
    // and a published rlx-models ships no files outside its own crate root.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rlx-kimi-k3/tests/fixtures/llama_reference.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!(
            "skipping: no {} (outside a workspace checkout)",
            path.display()
        );
        return;
    };
    let fx: serde_json::Value = serde_json::from_str(&text).unwrap();
    let spec: SynthSpec = serde_json::from_value(fx["spec"].clone()).unwrap();
    let prompt: Vec<u32> = serde_json::from_value(fx["prompt"].clone()).unwrap();
    let want: Vec<u32> = serde_json::from_value(fx["tokens"].clone()).unwrap();

    let dir = std::env::temp_dir().join(format!("rlx-kimi-auto-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    write_synthetic_checkpoint(&dir, &spec).unwrap();
    let opts = AutoOptions {
        device: Some(Device::Cpu),
        ..AutoOptions::default()
    };
    let mut r = auto_runner_with(&dir, &opts).unwrap();
    assert_eq!(r.family(), "kimi-k3");
    let got = r.generate(&prompt, want.len(), &mut |_| true).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(got, want);
}
