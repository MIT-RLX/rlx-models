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

//! LoRA adapters of the transformer, which stay next to the weights they change.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_z_image::Checkpoint;
use rlx_z_image::graph::Builder;
use serde_json::Value;

/// The layer that takes the latent image. The control adapter replaces it with a wider one.
pub(crate) const EMBEDDER: &str = "video_embedder";

/// Largest safetensors header read, as in the safetensors crate.
const MAX_HEADER: u64 = 100_000_000;

/// The names of the published adapters to `{layer}.lora_A` and `{layer}.lora_B`.
fn rename(name: &str) -> String {
    for (from, to) in [
        (".lora_A.weight", ".lora_A"),
        (".lora_B.weight", ".lora_B"),
        (".lora_A.default.weight", ".lora_A"),
        (".lora_B.default.weight", ".lora_B"),
        (".lora_down.weight", ".lora_A"),
        (".lora_up.weight", ".lora_B"),
    ] {
        if let Some(layer) = name.strip_suffix(from) {
            return format!("{layer}{to}");
        }
    }
    name.to_string()
}

/// An open adapter.
pub struct Lora {
    ck: Checkpoint,
    label: String,
    strength: f32,
    /// Settings of the edit adapter, from the file's metadata.
    adapter: Value,
    /// Whether ai-toolkit wrote the file.
    toolkit: bool,
}

impl Lora {
    /// Open a `.safetensors` file. Its changes are multiplied by `strength`.
    pub fn open(path: &Path, strength: f32) -> Result<Self> {
        ensure!(strength.is_finite(), "a LoRA strength of {strength}");
        let label = path.display().to_string();
        let prefixes = ["diffusion_model.", "transformer.", "base_model.model."];
        let ck = Checkpoint::open(path, &prefixes, rename)?;
        let metadata = metadata(path).with_context(|| label.clone())?;
        let adapter = match metadata["adapter_config"].as_str() {
            Some(text) => serde_json::from_str(text)
                .with_context(|| format!("{label}: adapter_config is not JSON"))?,
            None => Value::Null,
        };
        let software = metadata["software"].as_str().unwrap_or("");
        Ok(Self {
            ck,
            adapter,
            toolkit: software.contains("ai-toolkit"),
            label,
            strength,
        })
    }

    /// Whether `loras` can edit pictures: an error if one was made for another way of showing them
    /// to the model, a remark if none says that it is for editing.
    pub(crate) fn editing(loras: &[Self]) -> Result<Option<&'static str>> {
        if let Some(l) = loras.iter().find(|l| l.toolkit) {
            bail!(
                "{}: made with ai-toolkit, whose edit LoRAs show the pictures to the text encoder \
                 too; that is not supported",
                l.label
            );
        }
        let known = loras.iter().any(|l| !l.adapter.is_null());
        Ok((!known).then_some("no LoRA says that it is for editing; the pictures may be ignored"))
    }

    /// Channels the latent image must have, when the adapter replaces the layer that takes it.
    pub(crate) fn inputs(&self) -> Result<Option<usize>> {
        let name = format!("{EMBEDDER}.weight");
        if !self.ck.has(&name) {
            return Ok(None);
        }
        let shape = self.ck.shape(&name)?;
        ensure!(
            shape.len() == 2,
            "{}: {name} has shape {shape:?}",
            self.label
        );
        Ok(Some(shape[1]))
    }

    /// The replaced layer that takes the latent image, applied to `x`.
    pub(crate) fn embedder(&self, b: &mut Builder, x: NodeId, rows: usize) -> Result<NodeId> {
        let cols = b.dims(x).pop().unwrap_or(0);
        let w = self
            .ck
            .floats(&format!("{EMBEDDER}.weight"), &[rows, cols])?;
        let w = b.values(transposed(&w, rows, cols), &[cols, rows]);
        let bias = self.ck.floats(&format!("{EMBEDDER}.bias"), &[rows])?;
        let bias = b.values(bias, &[rows]);
        let y = b.g.mm(x, w);
        Ok(b.g.add(y, bias))
    }

    /// What the adapter adds to the output `y` of `layer` for the input `x`.
    pub(crate) fn add(&self, b: &mut Builder, x: NodeId, y: NodeId, layer: &str) -> Result<NodeId> {
        let names = ["A", "B"].map(|m| format!("{layer}.lora_{m}"));
        if !self.ck.has(&names[0]) && !self.ck.has(&names[1]) {
            return Ok(y);
        }
        let side = |id| b.dims(id).pop().unwrap_or(0);
        let (cols, rows) = (side(x), side(y));
        let rank = self.ck.shape(&names[0])?.first().copied().unwrap_or(0);
        ensure!(rank > 0, "{}: {} is empty", self.label, names[0]);
        let down = self.ck.floats(&names[0], &[rank, cols])?;
        let mut up = self.ck.floats(&names[1], &[rows, rank])?;
        let scale = self.scale(layer, rank)? * self.strength;
        up.iter_mut().for_each(|v| *v *= scale);
        let down = b.values(transposed(&down, rank, cols), &[cols, rank]);
        let up = b.values(transposed(&up, rows, rank), &[rank, rows]);
        let h = b.g.mm(x, down);
        let h = b.g.mm(h, up);
        Ok(b.g.add(y, h))
    }

    /// Alpha over rank: of a tensor of the layer, of the metadata, or 1.
    fn scale(&self, layer: &str, rank: usize) -> Result<f32> {
        let name = format!("{layer}.alpha");
        let alpha = if self.ck.has(&name) {
            Some(f64::from(self.ck.floats(&name, &[1])?[0]))
        } else {
            self.adapter["modules"][layer]["alpha"].as_f64()
        };
        let Some(alpha) = alpha else {
            return Ok(1.0);
        };
        let scale = alpha / rank as f64;
        ensure!(
            scale.is_finite(),
            "{}: {layer} has an alpha of {alpha}",
            self.label
        );
        Ok(scale as f32)
    }

    /// An error if the adapter has tensors that were not used.
    pub(crate) fn all_used(&self) -> Result<()> {
        self.ck.unused(|_| None).map(drop)
    }
}

/// The metadata of a safetensors file.
fn metadata(path: &Path) -> Result<Value> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    ensure!(len <= MAX_HEADER, "not a safetensors file");
    let mut header = Vec::new();
    f.take(len).read_to_end(&mut header)?;
    let mut header: Value = serde_json::from_slice(&header).context("the header is not JSON")?;
    Ok(header["__metadata__"].take())
}

/// `[rows, cols]` to `[cols, rows]`.
fn transposed(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len());
    for c in 0..cols {
        out.extend((0..rows).map(|r| data[r * cols + c]));
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn loras_for_editing() {
        let dir = std::env::temp_dir().join(format!("rlx-moss-lora-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let open = |name: &str, metadata: Value| {
            let header = json!({
                "__metadata__": metadata,
                "a.lora_A.weight": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]},
            });
            let header = header.to_string();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header.as_bytes());
            file.extend([0; 4]);
            let path = dir.join(name).with_extension("safetensors");
            std::fs::write(&path, file).unwrap();
            Lora::open(&path, 1.0).unwrap()
        };
        let published = open("published", json!({"adapter_config": "{\"modules\": {}}"}));
        let plain = open("plain", json!({"format": "pt"}));
        let toolkit = open("toolkit", json!({"software": "{\"name\": \"ai-toolkit\"}"}));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            Lora::editing(std::slice::from_ref(&plain))
                .unwrap()
                .is_some()
        );
        assert_eq!(Lora::editing(&[plain, published]).unwrap(), None);
        let e = Lora::editing(&[toolkit]).unwrap_err().to_string();
        assert!(e.contains("ai-toolkit"), "{e}");
    }
}
