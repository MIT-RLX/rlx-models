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

//! FP8 checkpoints (Ling 3.2 ships E4M3 linears with a 128 × 128 block scale
//! in `weight_scale_inv`): the non-expert load returns the weights with the
//! scale applied, and no scale tensors of their own. Read raw, every such
//! weight would be off by its block's scale — finite, plausible, wrong.

use rlx_core::weight_loader::WeightLoader;
use safetensors::{Dtype, tensor::TensorView};

#[test]
fn fp8_weights_load_scaled() {
    let dir = std::env::temp_dir().join(format!("rlx-ling-fp8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}"#,
    )
    .unwrap();
    // E4M3 0x38 = 1.0 and 0x40 = 2.0; the block scale is 0.5.
    let w: Vec<u8> = (0..2 * 128)
        .map(|i| if i < 128 { 0x38 } else { 0x40 })
        .collect();
    let scale = 0.5f32.to_le_bytes().to_vec();
    let norm: Vec<u8> = [3.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let views = vec![
        (
            "model.layers.0.attention.dense.weight".to_string(),
            TensorView::new(Dtype::F8_E4M3, vec![2, 128], &w).unwrap(),
        ),
        (
            "model.layers.0.attention.dense.weight_scale_inv".to_string(),
            TensorView::new(Dtype::F32, vec![1, 1], &scale).unwrap(),
        ),
        (
            "model.norm.weight".to_string(),
            TensorView::new(Dtype::F32, vec![4], &norm).unwrap(),
        ),
    ];
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();

    let (_, mut wm) = rlx_ling::streaming::load_without_experts(&dir).unwrap();
    let keys = wm.remaining_keys();
    assert!(!keys.iter().any(|k| k.ends_with("_scale_inv")), "{keys:?}");
    let (d, s) = wm.take("model.layers.0.attention.dense.weight").unwrap();
    assert_eq!(s, vec![2, 128]);
    assert!(
        d[..128].iter().all(|&v| v == 0.5) && d[128..].iter().all(|&v| v == 1.0),
        "{:?}",
        &d[..4]
    );
    assert_eq!(wm.take("model.norm.weight").unwrap().0, vec![3.0; 4]);
    let _ = std::fs::remove_dir_all(&dir);
}
