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

//! What the graphs of the transformer are built of.

use anyhow::Result;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{MaskKind, RopeStyle};
use rlx_ir::{DType, NodeId, Shape};
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::graph::{Builder, Mask};

use crate::lora::Lora;

/// Heads of an attention: queries, keys and values, and the size of one.
#[derive(Clone, Copy)]
pub(crate) struct Heads {
    pub count: usize,
    pub kv: usize,
    pub dim: usize,
}

/// A graph under construction, with LoRAs on its linear layers.
pub(crate) struct Net<'a> {
    pub b: Builder<'a>,
    ck: &'a Checkpoint,
    loras: &'a [Lora],
}

impl<'a> Net<'a> {
    pub fn new(name: &str, ck: &'a Checkpoint, loras: &'a [Lora]) -> Self {
        Self {
            b: Builder::new(name, ck),
            ck,
            loras,
        }
    }

    pub fn linear(&mut self, x: NodeId, layer: &str, rows: usize, bias: bool) -> Result<NodeId> {
        let b = &mut self.b;
        let mut y = b.linear(x, layer, rows, bias)?;
        let cols = b.dims(x).last().copied().unwrap_or(0);
        for lora in self.loras {
            if let Some(c) = lora.change(layer, rows, cols)? {
                let down = b.values(c.down, &[cols, c.rank]);
                let up = b.values(c.up, &[c.rank, rows]);
                let h = b.g.mm(x, down);
                let h = b.g.mm(h, up);
                y = b.g.add(y, h);
            }
            if let Some(v) = lora.bias(layer, rows)? {
                let v = b.values(v, &[rows]);
                y = b.g.add(y, v);
            }
        }
        Ok(y)
    }

    /// RMSNorm over the last axis. The scale is stored less one.
    pub fn norm(&mut self, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let b = &mut self.b;
        let d = b.dims(x).last().copied().unwrap_or(1);
        let mut w = self.ck.floats(name, &[d])?;
        w.iter_mut().for_each(|v| *v += 1.0);
        let w = b.values(w, &[d]);
        let zero = b.values(vec![0.0; d], &[d]);
        Ok(b.g.rms_norm(x, w, zero, eps))
    }

    /// Attention of the tokens `[batch, tokens, size]` to each other, with a gate on what comes
    /// out. `rope` holds the cosines and sines of the positions.
    pub fn attention(
        &mut self,
        x: NodeId,
        name: &str,
        heads: Heads,
        eps: f32,
        rope: Option<[NodeId; 2]>,
        mask: &Mask,
    ) -> Result<NodeId> {
        let Heads { count, kv, dim } = heads;
        let shape = self.b.dims(x);
        let mut qk = Vec::with_capacity(2);
        for (what, n) in [("q", count), ("k", kv)] {
            let y = self.linear(x, &format!("{name}.to_{what}"), n * dim, false)?;
            let y = self.b.reshape(y, &[shape[0], shape[1], n, dim]);
            let y = self.norm(y, &format!("{name}.norm_{what}.weight"), eps)?;
            // Rank 3: of rank 4 the ops cannot tell heads from tokens when there are as many.
            let y = self.b.reshape(y, &[shape[0], shape[1], n * dim]);
            qk.push(match rope {
                Some([cos, sin]) => self.b.g.rope_styled(y, cos, sin, dim, RopeStyle::GptJ),
                None => y,
            });
        }
        let v = self.linear(x, &format!("{name}.to_v"), kv * dim, false)?;
        let gate = self.linear(x, &format!("{name}.to_gate"), shape[2], false)?;
        let [k, v] = [qk[1], v].map(|x| self.repeat(x, heads));
        let g = &mut self.b.g;
        let out = Shape::new(&[shape[0], shape[1], count * dim], DType::F32);
        let y = match mask {
            Mask::All => g.attention_kind(qk[0], k, v, count, dim, MaskKind::None, out),
            Mask::Causal => g.attention_kind(qk[0], k, v, count, dim, MaskKind::Causal, out),
            Mask::Keys(m) => g.attention(qk[0], k, v, *m, count, dim, out),
        };
        let gate = g.sigmoid(gate);
        let y = g.mul(y, gate);
        self.linear(y, &format!("{name}.to_out.0"), shape[2], false)
    }

    /// Each key or value head as often as queries share it.
    fn repeat(&mut self, x: NodeId, Heads { count, kv, dim }: Heads) -> NodeId {
        if kv == count {
            return x;
        }
        let d = self.b.dims(x);
        let x = self.b.reshape(x, &[d[0], d[1], kv, 1, dim]);
        let x = self.b.expand(x, &[d[0], d[1], kv, count / kv, dim]);
        self.b.reshape(x, &[d[0], d[1], count * dim])
    }

    /// The feed-forward layers, `wide` inside.
    pub fn feed_forward(&mut self, x: NodeId, name: &str, wide: usize) -> Result<NodeId> {
        let dim = self.b.dims(x).last().copied().unwrap_or(0);
        let gate = self.linear(x, &format!("{name}.gate"), wide, false)?;
        let up = self.linear(x, &format!("{name}.up"), wide, false)?;
        let gate = self.b.g.silu(gate);
        let x = self.b.g.mul(gate, up);
        self.linear(x, &format!("{name}.down"), dim, false)
    }
}
