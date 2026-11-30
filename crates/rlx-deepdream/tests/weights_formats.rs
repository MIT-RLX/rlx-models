// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! torchvision's `.pth` and the Hugging Face safetensors copy
//! (`lucid-dl/googlenet`, `IMAGENET1K_V1/model.safetensors`) are the same
//! network: bit-identical objective and gradient, from both the file and the
//! bytes path (the browser's).
//!
//! ```text
//! DEEPDREAM_WEIGHTS=$PWD/weights/vision/googlenet/googlenet-1378be20.pth \
//! DEEPDREAM_SAFETENSORS=$PWD/weights/vision/googlenet-hf/model.safetensors \
//! cargo test -p rlx-deepdream --release --test weights_formats
//! ```
//!
//! Skips (passes) without the two variables.

use rlx_deepdream::{Dreamer, GoogLeNet, Objective, Planar};
use rlx_ir::env;
use rlx_runtime::Device;

#[test]
fn pth_and_safetensors_give_the_same_network() {
    let (Ok(pth), Ok(st)) = (
        env::read("DEEPDREAM_WEIGHTS"),
        env::read("DEEPDREAM_SAFETENSORS"),
    ) else {
        eprintln!("skipping: set DEEPDREAM_WEIGHTS and DEEPDREAM_SAFETENSORS");
        return;
    };
    let (h, w) = (72, 96);
    let data = (0..3 * h * w)
        .map(|i| 0.5 + 0.4 * ((i as f32) * 0.37).sin())
        .collect();
    let img = Planar::new(3, h, w, data).unwrap();
    let objectives = Objective::parse_list("inception4c,inception5b:7").unwrap();
    let grad = |net: GoogLeNet| {
        Dreamer::new(net, objectives.clone(), Device::Cpu)
            .unwrap()
            .gradient(&img)
            .unwrap()
    };
    let reference = grad(GoogLeNet::open(&pth).unwrap());
    for net in [
        GoogLeNet::open(&st).unwrap(),
        GoogLeNet::from_bytes(std::fs::read(&st).unwrap()).unwrap(),
    ] {
        let (loss, g) = grad(net);
        assert_eq!(loss.to_bits(), reference.0.to_bits(), "objective");
        assert!(
            g.iter()
                .zip(&reference.1)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "gradient"
        );
    }
}
