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

//! Compiled graphs by shape, and graphs that keep keys and values between runs.

use anyhow::{Context, Result, ensure};
use rlx_core::gpu_kv::device_supports_resident_kv_row_feed;
use rlx_runtime::{CompiledGraph, Device};

use crate::graph::{Size, cache_names};

/// Compiled shapes kept per kind of graph.
const MAX_GRAPHS: usize = 2;

/// Most rows of one run over whole windows; more are split.
const MAX_ROWS: usize = 8;

/// `n` steps rounded up to a size worth compiling for: at most 1/8 more, or 32.
pub(crate) fn bucket(n: usize, most: usize) -> usize {
    let step = (n.next_power_of_two() / 16).max(32);
    n.next_multiple_of(step).min(most.max(n))
}

/// Row ranges of the runs that cover `rows`, and the rows of the graph they use.
pub(crate) fn chunks(rows: usize) -> (usize, impl Iterator<Item = std::ops::Range<usize>>) {
    let n = rows.min(MAX_ROWS);
    let starts = (0..rows).step_by(n.max(1));
    (n, starts.map(move |a| a..(a + n).min(rows)))
}

pub(crate) fn finite(x: &[f32]) -> Result<()> {
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "the network returned a non-finite value"
    );
    Ok(())
}

/// Compiled graphs by shape, least recently used first.
#[derive(Default)]
pub(crate) struct Graphs(Vec<(Size, CompiledGraph)>);

impl Graphs {
    pub fn get(
        &mut self,
        size: Size,
        build: impl FnOnce(Size) -> Result<CompiledGraph>,
    ) -> Result<&mut CompiledGraph> {
        let entry = match self.0.iter().position(|(k, _)| *k == size) {
            Some(i) => self.0.remove(i),
            None => {
                let drop = (self.0.len() + 1).saturating_sub(MAX_GRAPHS);
                self.0.drain(..drop);
                (size, build(size)?)
            }
        };
        self.0.push(entry);
        let (_, graph) = self.0.last_mut().context("no graph")?;
        Ok(graph)
    }
}

/// A graph of one candle per row, whose keys and values stay for the next run. Its caches
/// are `[rows, steps, d]`, and its last outputs what this candle adds to them.
pub(crate) struct Cached {
    pub size: Size,
    graph: CompiledGraph,
    names: Vec<String>,
    d: usize,
    /// Outputs before the caches.
    heads: usize,
    /// The caches, where the device does not keep them in the graph.
    host: Option<Vec<Vec<f32>>>,
}

impl Cached {
    pub fn new(
        size: Size,
        graph: CompiledGraph,
        [layers, d, heads]: [usize; 3],
        device: Device,
        resident: bool,
    ) -> Self {
        let resident = resident && device_supports_resident_kv_row_feed(device);
        Self {
            size,
            graph,
            names: cache_names(layers),
            d,
            heads,
            host: (!resident).then(Vec::new),
        }
    }

    /// Start with `filled` rows of the given caches, one `[sources, stride, d]` per name.
    /// Row `r` of the graph continues source `r / copies`.
    pub fn fill(
        &mut self,
        caches: &[Vec<f32>],
        stride: usize,
        filled: usize,
        copies: usize,
    ) -> Result<()> {
        ensure!(caches.len() == self.names.len(), "caches of another model");
        let (d, Size { rows, steps }) = (self.d, self.size);
        ensure!(filled <= steps, "{filled} candles for {steps} places");
        if let Some(h) = &mut self.host {
            h.clear();
        }
        for (i, (name, from)) in self.names.iter().zip(caches).enumerate() {
            let mut to = vec![0f32; rows * steps * d];
            for (r, to) in to.chunks_exact_mut(steps * d).enumerate() {
                let at = r / copies * stride * d;
                to[..filled * d].copy_from_slice(&from[at..at + filled * d]);
            }
            match &mut self.host {
                Some(h) => h.push(to),
                None => ensure!(
                    self.graph.bind_gpu_handle(name, &to)
                        && self.graph.register_kv_row_feed(name, self.heads + i),
                    "the device did not take the cache {name}"
                ),
            }
        }
        Ok(())
    }

    /// Run after `past` cached candles and add this one to the caches. Returns the outputs
    /// before them.
    pub fn run(&mut self, inputs: &[(&str, &[f32])], past: usize) -> Result<Vec<Vec<f32>>> {
        let (d, Size { rows, steps }) = (self.d, self.size);
        ensure!(past <= steps, "{past} candles in {steps} places");
        let mut mask = vec![0f32; rows * (steps + 1)];
        for row in mask.chunks_exact_mut(steps + 1) {
            row[..past].fill(1.0);
            row[steps] = 1.0;
        }
        let mut all = inputs.to_vec();
        all.push(("mask", &mask));
        let out = if let Some(host) = &mut self.host {
            let names = self.names.iter().map(String::as_str);
            all.extend(names.zip(host.iter().map(Vec::as_slice)));
            let mut out = self.graph.run(&all);
            ensure!(out.len() == self.heads + host.len(), "outputs are missing");
            let new = out.split_off(self.heads);
            if past < steps {
                for (cache, new) in host.iter_mut().zip(&new) {
                    let rows = cache.chunks_exact_mut(steps * d);
                    for (row, new) in rows.zip(new.chunks_exact(d)) {
                        row[past * d..(past + 1) * d].copy_from_slice(new);
                    }
                }
            }
            out
        } else {
            let heads: Vec<usize> = (0..self.heads).collect();
            let out = self.graph.run_read_outputs(&all, Some(&heads));
            if past < steps {
                let fed = (0..rows).all(|r| self.graph.feed_kv_row(r, r * steps + past, d));
                ensure!(fed, "the device did not keep the cache");
            }
            out
        };
        ensure!(out.len() == self.heads, "the graph returned too little");
        out.iter().try_for_each(|o| finite(o))?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(bucket(1, 512), 32);
        assert_eq!(bucket(1, 16), 16);
        assert_eq!(bucket(400, 512), 416);
        assert_eq!(bucket(512, 512), 512);
        assert_eq!(bucket(2000, 2048), 2048);
        for n in 1..3000 {
            let b = bucket(n, usize::MAX);
            assert!(b >= n && b - n <= (n / 8).max(32), "{n} {b}");
        }
    }

    #[test]
    fn runs_cover_the_rows() {
        let (n, runs) = chunks(19);
        assert_eq!(n, 8);
        assert_eq!(runs.collect::<Vec<_>>(), [0..8, 8..16, 16..19]);
        assert_eq!(chunks(3).0, 3);
    }
}
