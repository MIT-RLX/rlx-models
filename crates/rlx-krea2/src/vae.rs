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

//! The autoencoder of Qwen-Image, which is that of Wan 2.1 with other decoder weights.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;
use rlx_wan::weights::{Family, Store};
use rlx_wan::{VaeConfig, WanVae};
use rlx_z_image::config::read_json;

use crate::config::{PATCH, SCALE};
use crate::picture::{PIXELS, Planes};

/// An open autoencoder. Its latent pictures are in tokens, `[tokens, channels]`.
pub struct Vae {
    store: Store,
    cfg: VaeConfig,
    device: Device,
}

impl Vae {
    /// Open a directory with `config.json`, or a single file with the published autoencoder.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let store = Store::open(path, Family::Vae)?;
        let json = path.join("config.json");
        let cfg = if json.is_file() {
            VaeConfig::from_json(&read_json(&json)?)
        } else {
            VaeConfig::from_index(store.index())
        };
        let cfg = cfg.with_context(|| path.display().to_string())?;
        ensure!(
            cfg.spatial_stride() == SCALE,
            "{}: {} pixels per latent pixel, expected {SCALE}",
            path.display(),
            cfg.spatial_stride()
        );
        // Checks the tensors.
        WanVae::new(&store, cfg.clone(), device).with_context(|| path.display().to_string())?;
        Ok(Self { store, cfg, device })
    }

    /// Channels of a latent pixel.
    pub fn channels(&self) -> usize {
        self.cfg.z_dim
    }

    /// The picture of `tokens`, `size` high and wide in tokens.
    pub fn decode(&self, tokens: &[f32], size: [usize; 2]) -> Result<Planes> {
        let latents = to_latents(tokens, self.cfg.z_dim, size)?;
        let vae = WanVae::new(&self.store, self.cfg.clone(), self.device)?;
        let mut values = Vec::new();
        let [h, w] = size.map(|n| n * PATCH);
        vae.decode(&latents, 1, h, w, |pixels, _| {
            values.extend_from_slice(pixels);
            Ok(())
        })?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "the autoencoder returned numbers that are not finite"
        );
        Ok(Planes {
            size: size.map(|n| n * PIXELS),
            values,
        })
    }

    /// The tokens of a picture, and how many are above and next to each other.
    pub fn encode(&self, picture: &Planes) -> Result<(Vec<f32>, [usize; 2])> {
        let [h, w] = picture.size;
        ensure!(
            h.is_multiple_of(PIXELS) && w.is_multiple_of(PIXELS),
            "{w}x{h} pixels are not multiples of {PIXELS}"
        );
        let vae = WanVae::new(&self.store, self.cfg.clone(), self.device)?;
        let latents = vae.encode(&picture.values, 1, h, w)?;
        let size = [h / PIXELS, w / PIXELS];
        Ok((to_tokens(&latents, self.cfg.z_dim, size)?, size))
    }
}

/// Where each value of the tokens is in the latent picture `[channels, height, width]`.
fn places(channels: usize, [rows, cols]: [usize; 2]) -> impl Iterator<Item = usize> {
    let (h, w) = (rows * PATCH, cols * PATCH);
    (0..rows * cols).flat_map(move |t| {
        let (y, x) = (t / cols * PATCH, t % cols * PATCH);
        (0..channels * PATCH * PATCH).map(move |i| {
            let (c, inside) = (i / (PATCH * PATCH), i % (PATCH * PATCH));
            (c * h + y + inside / PATCH) * w + x + inside % PATCH
        })
    })
}

/// `[channels, height, width]` latent pixels in tokens, whose channels are outermost.
pub(crate) fn to_tokens(latents: &[f32], channels: usize, size: [usize; 2]) -> Result<Vec<f32>> {
    check(latents.len(), channels, size)?;
    Ok(places(channels, size).map(|at| latents[at]).collect())
}

fn to_latents(tokens: &[f32], channels: usize, size: [usize; 2]) -> Result<Vec<f32>> {
    check(tokens.len(), channels, size)?;
    let mut out = vec![0f32; tokens.len()];
    for (at, v) in places(channels, size).zip(tokens) {
        out[at] = *v;
    }
    Ok(out)
}

fn check(len: usize, channels: usize, [h, w]: [usize; 2]) -> Result<()> {
    ensure!(
        len > 0 && len == channels * h * w * PATCH * PATCH,
        "{len} latent values for {h}x{w} tokens of {channels} channels"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_and_back() {
        let latents: Vec<f32> = (0..2 * 4 * 6).map(|i| i as f32).collect();
        let tokens = to_tokens(&latents, 2, [2, 3]).unwrap();
        // The second token: its four pixels of one channel, then of the other.
        let want = [2.0, 3.0, 8.0, 9.0, 26.0, 27.0, 32.0, 33.0];
        assert_eq!(tokens[8..16], want);
        assert_eq!(to_latents(&tokens, 2, [2, 3]).unwrap(), latents);
        assert!(to_latents(&tokens, 2, [2, 2]).is_err());
    }
}
