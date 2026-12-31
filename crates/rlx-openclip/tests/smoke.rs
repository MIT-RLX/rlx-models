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

//! Behaviour that needs no checkpoint.

use std::collections::HashMap;

use rlx_core::weight_map::WeightMap;
use rlx_openclip::{OpenClipVision, OpenClipVisionConfig, VisionOutputs, preprocess_rgb};

fn cfg() -> OpenClipVisionConfig {
    OpenClipVisionConfig {
        hidden_size: 16,
        intermediate_size: 24,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        image_size: 16,
        patch_size: 4,
        projection_dim: 6,
        ..OpenClipVisionConfig::vit_h_14()
    }
}

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }
}

fn weights(c: &OpenClipVisionConfig) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
    let (d, m) = (c.hidden_size, c.intermediate_size);
    let mut s: Vec<(String, Vec<usize>)> = vec![
        ("vision_model.embeddings.class_embedding".into(), vec![d]),
        (
            "vision_model.embeddings.patch_embedding.weight".into(),
            vec![d, 3, c.patch_size, c.patch_size],
        ),
        (
            "vision_model.embeddings.position_embedding.weight".into(),
            vec![c.seq_len(), d],
        ),
        ("visual_projection.weight".into(), vec![c.projection_dim, d]),
    ];
    let mut two = |k: String, w: Vec<usize>, b: usize| {
        s.push((format!("{k}.weight"), w));
        s.push((format!("{k}.bias"), vec![b]));
    };
    two("vision_model.pre_layrnorm".into(), vec![d], d);
    two("vision_model.post_layernorm".into(), vec![d], d);
    for i in 0..c.num_hidden_layers {
        let k = format!("vision_model.encoder.layers.{i}");
        for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            two(format!("{k}.self_attn.{p}"), vec![d, d], d);
        }
        two(format!("{k}.layer_norm1"), vec![d], d);
        two(format!("{k}.layer_norm2"), vec![d], d);
        two(format!("{k}.mlp.fc1"), vec![m, d], m);
        two(format!("{k}.mlp.fc2"), vec![d, m], d);
    }
    let mut r = Rng(7);
    s.into_iter()
        .map(|(k, s)| (k, (r.vec(s.iter().product()), s)))
        .collect()
}

fn near(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
}

/// Outputs keep their labels, whatever is requested and however images are batched.
#[test]
fn outputs_and_batches() {
    let c = cfg();
    let px = Rng(3).vec(5 * 3 * 16 * 16);
    let run = |batch: usize, layers: &[usize], proj: bool| {
        let b = OpenClipVision::builder().batch(batch).hidden_layers(layers);
        b.projection(proj)
            .build_from(c.clone(), &mut WeightMap::from_tensors(weights(&c)))
            .expect("build")
            .encode_pixels(&px)
            .expect("encode")
    };
    let all = run(1, &[0, 1, 2, 3], true);
    assert_eq!((all.n, all.image_embeds.len()), (5, 30));
    assert!(all.hidden.iter().all(|h| h.1.len() == 5 * 17 * 16));
    for (batch, layers, proj) in [
        (2, vec![3, 0], true),
        (8, vec![2, 1, 1], false),
        (3, vec![0], false),
        (5, vec![], true),
    ] {
        let y = run(batch, &layers, proj);
        assert_eq!(y.image_embeds.is_empty(), !proj);
        assert!(!proj || near(&y.image_embeds, &all.image_embeds));
        let mut want = layers.clone();
        want.sort_unstable();
        want.dedup();
        assert_eq!(y.hidden.iter().map(|h| h.0).collect::<Vec<_>>(), want);
        assert!(y.hidden.iter().all(|(l, h)| near(h, &all.hidden[*l].1)));
    }
    // pooled grid: mean of a 2 x 2 block of patch tokens
    let (side, g) = all.patch_grid(1, 2).expect("grid");
    assert_eq!((side, g.len()), (2, 5 * 4 * 16));
    let h = &all.hidden[1].1;
    let mean = |x: usize| [3, 4, 7, 8].iter().map(|t| h[t * 16 + x]).sum::<f32>() / 4.0;
    assert!(near(&g[16..32], &(0..16).map(mean).collect::<Vec<_>>()));
    assert!(all.patch_grid(1, 3).is_err());
}

#[test]
fn bad_checkpoints_and_requests() {
    let c = cfg();
    let build = |f: &dyn Fn(&mut HashMap<String, (Vec<f32>, Vec<usize>)>), layers: &[usize]| {
        let mut w = weights(&c);
        f(&mut w);
        OpenClipVision::builder()
            .hidden_layers(layers)
            .projection(layers.is_empty())
            .build_from(c.clone(), &mut WeightMap::from_tensors(w))
            .err()
            .map(|e| format!("{e:#}"))
            .unwrap_or_default()
    };
    assert_eq!(build(&|_| (), &[]), "");
    assert_eq!(build(&|_| (), &[1]), "");
    assert!(build(&|_| (), &[4]).contains("3 layers"));
    let extra = |w: &mut HashMap<_, _>| drop(w.insert("text.x".into(), (vec![0.0], vec![1])));
    assert!(build(&extra, &[]).contains("text.x"));
    let missing = |w: &mut HashMap<String, _>| drop(w.remove("visual_projection.weight"));
    assert!(build(&missing, &[]).contains("visual_projection"));
    let quick = OpenClipVisionConfig::default();
    assert!(
        quick.validate().is_err(),
        "quick_gelu is another activation"
    );
}

#[test]
fn output_order() {
    let o = |l: &[usize], projection| VisionOutputs {
        hidden_layers: l.to_vec(),
        projection,
    };
    assert_eq!(o(&[8, 2], true).order(), [None, Some(2), Some(8)]);
    assert_eq!(o(&[8, 2, 5], false).order(), [Some(8), Some(2), Some(5)]);
}

/// The long edge is truncated, not rounded: 3 x 2 at size 5 is 7 x 5, crop offset 1.
#[test]
fn preprocessing_shape() {
    let rgb = [10u8; 3 * 2 * 3];
    let y = preprocess_rgb(&rgb, 3, 2, 5).expect("rgb");
    assert_eq!(y.len(), 75);
    assert!(near(
        &y[..25],
        &[(10.0 / 255.0 - 0.481_454_66) / 0.268_629_54; 25]
    ));
    assert!(preprocess_rgb(&rgb, 3, 3, 5).is_err());
}
