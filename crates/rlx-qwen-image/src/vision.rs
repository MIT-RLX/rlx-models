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

//! The vision tower of Qwen3-VL, which shows the text encoder the pictures to edit.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, RopeStyle};
use rlx_ir::{DType, NodeId, Shape};
use rlx_runtime::Device;
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::config::{Fields, read_json};
use rlx_z_image::graph::Builder;
use rlx_z_image::text_encoder::Pictures;
use serde_json::Value;

/// Colors the tower sees.
const COLORS: usize = 3;
/// Attention heads of every published tower, 1024 or 1152 wide.
const HEADS: usize = 16;
const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;
/// Pixels a picture must have; the published processor enlarges smaller ones.
pub const MIN_PIXELS: usize = 65_536;

/// `vision_config` of the text encoder's `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub depth: usize,
    pub dim: usize,
    pub mlp_dim: usize,
    pub n_heads: usize,
    pub out_dim: usize,
    pub patch: usize,
    /// Patches per token, in each direction.
    pub merge: usize,
    /// Side of the square table of learned positions.
    pub grid: usize,
    /// Layers whose output is also given to the text encoder.
    pub deepstack: Vec<usize>,
}

impl VisionConfig {
    /// From the `config.json` of Qwen3-VL.
    pub fn from_json(json: &Value) -> Result<Self> {
        let top = Fields(json);
        let f = Fields(
            top.get("vision_config")
                .context("config: no vision_config")?,
        );
        f.only("hidden_act", &Value::from("gelu_pytorch_tanh"))?;
        f.only("in_channels", &Value::from(COLORS))?;
        f.only("temporal_patch_size", &Value::from(2))?;
        let positions = f.usize("num_position_embeddings")?;
        let c = Self {
            depth: f.usize("depth")?,
            dim: f.usize("hidden_size")?,
            mlp_dim: f.usize("intermediate_size")?,
            n_heads: f.usize("num_heads")?,
            out_dim: f.usize("out_hidden_size")?,
            patch: f.usize("patch_size")?,
            merge: f.usize("spatial_merge_size")?,
            grid: positions.isqrt(),
            deepstack: f.list("deepstack_visual_indexes")?,
        };
        ensure!(
            c.grid * c.grid == positions,
            "config: {positions} positions are not a square"
        );
        c.validate()?;
        Ok(c)
    }

    /// The settings of a single file: the sizes its tensors show, and the published ones for the
    /// rest.
    fn infer(ck: &Checkpoint) -> Result<Self> {
        let size = |name: &str, axis: usize| -> Result<usize> {
            let s = ck.shape(name)?;
            let d = s.get(axis).copied();
            d.with_context(|| format!("{name} has shape {s:?}"))
        };
        let dim = size("pos_embed.weight", 1)?;
        let depth = ck.count("blocks");
        let taps = |i: &usize| ck.has(&format!("deepstack.{i}.norm.weight"));
        // Only a GGUF says after which layers; else the published towers do.
        let deepstack = match (ck.count("deepstack_merger_list"), depth) {
            (0, _) => (0..depth).filter(taps).collect(),
            (3, 24) => vec![5, 11, 17],
            (3, 27) => vec![8, 16, 24],
            (n, _) => bail!("{n} deepstack mergers after {depth} layers: config.json is needed"),
        };
        let c = Self {
            depth,
            dim,
            mlp_dim: size("blocks.0.mlp.linear_fc1.weight", 0)?,
            n_heads: HEADS,
            out_dim: size("merger.linear_fc2.weight", 0)?,
            patch: 16,
            merge: 2,
            grid: size("pos_embed.weight", 0)?.isqrt(),
            deepstack,
        };
        c.validate().context("not the vision tower of Qwen3-VL")?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.depth > 0
                && self.n_heads > 0
                && self.dim.is_multiple_of(4 * self.n_heads)
                && self.grid > 0,
            "config: {} layers of {} with {} heads",
            self.depth,
            self.dim,
            self.n_heads
        );
        ensure!(
            self.patch * self.merge == 32,
            "config: tokens of {} pixels, expected 32",
            self.patch * self.merge
        );
        ensure!(
            self.deepstack.is_sorted_by(|a, b| a < b)
                && self.deepstack.iter().all(|&i| i < self.depth),
            "config: deepstack_visual_indexes is {:?}",
            self.deepstack
        );
        Ok(())
    }
}

/// Tensor names of a GGUF ("mmproj") to those of transformers. The mergers after inner layers are
/// `deepstack.{layer}` here; transformers numbers them, see [`Vision::merger`].
fn rename(name: &str) -> String {
    let mut out = name.to_string();
    for (from, to) in [
        ("v.blk.", "blocks."),
        (".attn_qkv.", ".attn.qkv."),
        (".attn_out.", ".attn.proj."),
        (".ffn_up.", ".mlp.linear_fc1."),
        (".ffn_down.", ".mlp.linear_fc2."),
        (".ln1.", ".norm1."),
        (".ln2.", ".norm2."),
        ("v.deepstack.", "deepstack."),
        (".fc1.", ".linear_fc1."),
        (".fc2.", ".linear_fc2."),
        ("v.post_ln.", "merger.norm."),
        ("mm.0.", "merger.linear_fc1."),
        ("mm.2.", "merger.linear_fc2."),
        ("v.position_embd.", "pos_embed."),
        ("v.patch_embd.", "patch_embd."),
    ] {
        out = out.replace(from, to);
    }
    out
}

/// An open vision tower.
pub struct Vision {
    ck: Checkpoint,
    cfg: VisionConfig,
    device: Device,
}

impl Vision {
    /// Open the text encoder's directory, or the GGUF ("mmproj") that goes with a GGUF one.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let ck = Checkpoint::open(path, &["model.visual.", "visual."], rename)?;
        let json = path.join("config.json");
        let cfg = if json.is_file() {
            VisionConfig::from_json(&read_json(&json)?)
                .with_context(|| json.display().to_string())?
        } else {
            VisionConfig::infer(&ck)?
        };
        Ok(Self { ck, cfg, device })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// What the text encoder gets of pictures, each `[3, height, width]` in -1 to 1 with its
    /// `[height, width]`. `token` is the id that stands for them in the prompt.
    pub fn encode(&self, pictures: &[(Vec<f32>, [usize; 2])], token: u32) -> Result<Pictures> {
        let c = &self.cfg;
        let mut out = Pictures {
            embeds: Vec::new(),
            deepstack: vec![Vec::new(); c.deepstack.len()],
            token,
        };
        for (rgb, [height, width]) in pictures {
            let cell = c.patch * c.merge;
            ensure!(
                *height > 0
                    && *width > 0
                    && height.is_multiple_of(cell)
                    && width.is_multiple_of(cell)
                    && rgb.len() == COLORS * height * width,
                "{} pixel values for {width}x{height}",
                rgb.len()
            );
            let size = [height / c.patch, width / c.patch];
            let at = patches(size, c.merge);
            let (b, outputs) = self.build(at.len())?;
            let mut graph = b.compile(self.device, outputs).context("vision tower")?;
            let (cos, sin) = self.rope(&at);
            let results = graph.run(&[
                ("patches", &self.cut(rgb, [*height, *width], &at)),
                ("positions", &self.positions(&at, size)?),
                ("cos", &cos),
                ("sin", &sin),
            ]);
            let want = at.len() / (c.merge * c.merge) * c.out_dim;
            ensure!(
                results.len() == 1 + c.deepstack.len() && results.iter().all(|r| r.len() == want),
                "the vision tower returned {:?} values, expected {want} each",
                results.iter().map(Vec::len).collect::<Vec<_>>()
            );
            let all = std::iter::once(&mut out.embeds).chain(&mut out.deepstack);
            for (to, from) in all.zip(results) {
                to.extend(from);
            }
        }
        Ok(out)
    }

    /// The pixels of every patch, a color after the other.
    fn cut(&self, rgb: &[f32], [height, width]: [usize; 2], at: &[[usize; 2]]) -> Vec<f32> {
        let p = self.cfg.patch;
        let mut out = Vec::with_capacity(rgb.len());
        for &[row, col] in at {
            for color in 0..COLORS {
                for y in 0..p {
                    let start = (color * height + row * p + y) * width + col * p;
                    out.extend_from_slice(&rgb[start..start + p]);
                }
            }
        }
        out
    }

    /// The learned positions, a square table stretched over the picture.
    fn positions(&self, at: &[[usize; 2]], size: [usize; 2]) -> Result<Vec<f32>> {
        let (dim, side) = (self.cfg.dim, self.cfg.grid);
        let table = self.ck.floats("pos_embed.weight", &[side * side, dim])?;
        let taps = |i: usize, n: usize| {
            let x = (i * (side - 1)) as f32 / n.saturating_sub(1).max(1) as f32;
            let low = x.floor();
            let first = low as usize;
            [
                (first, 1.0 - (x - low)),
                ((first + 1).min(side - 1), x - low),
            ]
        };
        let mut out = vec![0f32; at.len() * dim];
        for (row, &[y, x]) in out.chunks_exact_mut(dim).zip(at) {
            for (r, wy) in taps(y, size[0]) {
                for (c, wx) in taps(x, size[1]) {
                    let from = &table[(r * side + c) * dim..][..dim];
                    let w = wy * wx;
                    row.iter_mut().zip(from).for_each(|(o, v)| *o += w * v);
                }
            }
        }
        Ok(out)
    }

    /// Cosines and sines, `[patches, head size / 2]`: rows, then columns.
    fn rope(&self, at: &[[usize; 2]]) -> (Vec<f32>, Vec<f32>) {
        let half = self.cfg.dim / self.cfg.n_heads / 2;
        let freqs: Vec<f32> = (0..half / 2)
            .map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f32 / half as f32))
            .collect();
        let angles = |p: usize| freqs.iter().map(move |f| f64::from(p as f32 * f));
        let all = || at.iter().flatten().flat_map(|&p| angles(p));
        (
            all().map(|a| a.cos() as f32).collect(),
            all().map(|a| a.sin() as f32).collect(),
        )
    }

    fn build(&self, n: usize) -> Result<(Builder<'_>, Vec<NodeId>)> {
        let c = &self.cfg;
        let (dim, head) = (c.dim, c.dim / c.n_heads);
        let mut b = Builder::new("qwen3_vl_vision", &self.ck);
        let x = b.input("patches", &[1, n, COLORS * c.patch * c.patch]);
        let positions = b.input("positions", &[1, n, dim]);
        let cos = b.input("cos", &[n, head / 2]);
        let sin = b.input("sin", &[n, head / 2]);
        let w = b.values(self.patch_weight()?, &[COLORS * c.patch * c.patch, dim]);
        let x = b.g.mm(x, w);
        let bias = if self.ck.has("patch_embd.bias") {
            "patch_embd.bias"
        } else {
            "patch_embed.proj.bias"
        };
        let bias = b.tensor(bias, &[dim])?;
        let x = b.g.add(x, bias);
        let mut x = b.g.add(x, positions);

        let mut taps = Vec::with_capacity(c.deepstack.len());
        for i in 0..c.depth {
            let name = format!("blocks.{i}");
            let h = norm(&mut b, x, &format!("{name}.norm1"))?;
            let h = b.linear(h, &format!("{name}.attn.qkv"), 3 * dim, true)?;
            let [q, k, v] = [0, 1, 2].map(|i| b.g.narrow_(h, 2, i * dim, dim));
            let [q, k] = [q, k].map(|x| b.g.rope_styled(x, cos, sin, head, RopeStyle::NeoX));
            let shape = Shape::new(&[1, n, dim], DType::F32);
            let h =
                b.g.attention_kind(q, k, v, c.n_heads, head, MaskKind::None, shape);
            let h = b.linear(h, &format!("{name}.attn.proj"), dim, true)?;
            x = b.g.add(x, h);
            let h = norm(&mut b, x, &format!("{name}.norm2"))?;
            let h = b.linear(h, &format!("{name}.mlp.linear_fc1"), c.mlp_dim, true)?;
            let h = b.g.gelu_approx(h);
            let h = b.linear(h, &format!("{name}.mlp.linear_fc2"), dim, true)?;
            x = b.g.add(x, h);
            if let Some(j) = c.deepstack.iter().position(|&d| d == i) {
                let key = match self.ck.has(&format!("deepstack.{i}.norm.weight")) {
                    true => format!("deepstack.{i}"),
                    false => format!("deepstack_merger_list.{j}"),
                };
                taps.push(self.merger(&mut b, x, &key, true)?);
            }
        }
        let mut outputs = vec![self.merger(&mut b, x, "merger", false)?];
        outputs.append(&mut taps);
        Ok((b, outputs))
    }

    /// Join the patches of a token. The norm is before that, or `after` it.
    fn merger(&self, b: &mut Builder, x: NodeId, key: &str, after: bool) -> Result<NodeId> {
        let c = &self.cfg;
        let n = b.dims(x)[1];
        let (count, wide) = (n / (c.merge * c.merge), c.dim * c.merge * c.merge);
        let x = if after {
            let x = b.reshape(x, &[1, count, wide]);
            norm(b, x, &format!("{key}.norm"))?
        } else {
            let x = norm(b, x, &format!("{key}.norm"))?;
            b.reshape(x, &[1, count, wide])
        };
        let x = b.linear(x, &format!("{key}.linear_fc1"), wide, true)?;
        let x = b.g.gelu(x);
        let x = b.linear(x, &format!("{key}.linear_fc2"), c.out_dim, true)?;
        Ok(b.own(x))
    }

    /// The patch embedding, `[pixels of a patch, dim]`. It is made for two frames, which are the
    /// same for a picture.
    fn patch_weight(&self) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (dim, p) = (c.dim, c.patch);
        let pixels = COLORS * p * p;
        let mut out = vec![0f32; pixels * dim];
        if self.ck.has("patch_embd.weight") {
            for name in ["patch_embd.weight", "patch_embd.weight.1"] {
                let w = self.ck.floats(name, &[dim, COLORS, p, p])?;
                for (d, w) in w.chunks_exact(pixels).enumerate() {
                    for (i, v) in w.iter().enumerate() {
                        out[i * dim + d] += v;
                    }
                }
            }
        } else {
            let w = self
                .ck
                .floats("patch_embed.proj.weight", &[dim, COLORS, 2, p, p])?;
            let plane = p * p;
            for (d, w) in w.chunks_exact(2 * pixels).enumerate() {
                for (i, v) in w.iter().enumerate() {
                    let (color, at) = (i / (2 * plane), i % plane);
                    out[(color * plane + at) * dim + d] += v;
                }
            }
        }
        Ok(out)
    }
}

fn norm(b: &mut Builder, x: NodeId, key: &str) -> Result<NodeId> {
    let d = *b.dims(x).last().context("a scalar")?;
    let scale = b.tensor(&format!("{key}.weight"), &[d])?;
    let shift = b.tensor(&format!("{key}.bias"), &[d])?;
    Ok(b.g.ln(x, scale, shift, EPS))
}

/// Row and column of every patch, token by token.
fn patches([h, w]: [usize; 2], merge: usize) -> Vec<[usize; 2]> {
    let mut out = Vec::with_capacity(h * w);
    for row in (0..h).step_by(merge) {
        for col in (0..w).step_by(merge) {
            for y in 0..merge {
                out.extend((0..merge).map(|x| [row + y, col + x]));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use serde_json::json;

    use super::*;

    /// A single file with the names of the published towers, whose values are zeros.
    #[test]
    fn single_files() {
        for (dim, depth, layers) in [(1024, 24, [5, 11, 17]), (1152, 27, [8, 16, 24])] {
            let mut tensors = vec![
                ("pos_embed.weight".to_string(), vec![2304, dim]),
                ("merger.linear_fc2.weight".to_string(), vec![2560, 4 * dim]),
            ];
            for i in 0..depth {
                let name = format!("blocks.{i}.mlp.linear_fc1.weight");
                tensors.push((name, vec![4 * dim, dim]));
            }
            for i in 0..3 {
                tensors.push((format!("deepstack_merger_list.{i}.norm.weight"), vec![dim]));
            }
            let (mut header, mut end) = (serde_json::Map::new(), 0);
            for (name, shape) in tensors {
                let start = end;
                end += 2 * shape.iter().product::<usize>();
                let info = json!({"dtype": "F16", "shape": shape, "data_offsets": [start, end]});
                header.insert(name, info);
            }
            let header = Value::Object(header).to_string();
            let path = std::env::temp_dir().join(format!("rlx-tower-{dim}-{}", std::process::id()));
            let path = path.with_extension("safetensors");
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(header.as_bytes()).unwrap();
            file.set_len((8 + header.len() + end) as u64).unwrap();
            let ck = Checkpoint::open(&path, &[], str::to_string);
            let c = ck.and_then(|ck| VisionConfig::infer(&ck));
            std::fs::remove_file(&path).unwrap();
            let c = c.unwrap();
            assert_eq!((c.dim, c.depth, c.n_heads), (dim, depth, 16));
            assert_eq!(c.deepstack, layers);
        }
    }

    #[test]
    fn patches_go_token_by_token() {
        let want = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
            [0, 2],
            [0, 3],
            [1, 2],
            [1, 3],
        ];
        assert_eq!(patches([2, 4], 2), want);
    }
}
