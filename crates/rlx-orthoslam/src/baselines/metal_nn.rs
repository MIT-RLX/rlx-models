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

//! Fused SIFT nearest neighbours on Metal: the similarity GEMM of two
//! 128-dimensional descriptor sets with the per-row top-2 and the
//! per-column best match folded into the same pass, so the `n x m`
//! similarity matrix never reaches memory. An `Op::Custom`
//! (`orthoslam.sift_nn`) with a raw-GPU kernel registered through RLX's
//! `MetalGpuKernel` seam.
//!
//! Two ops on `a [n, 128]`, `b [m, 128]` (`n`, `m` multiples of [`TILE`]):
//! `orthoslam.sift_nn_rows` packs the best and second-best column of each
//! row (`2 n`, f32-encoded indices) followed by the per-row-tile column
//! winners (`n / TILE * m * 2`); `orthoslam.sift_nn_cols` reduces those to the
//! best row of each column (`m`). Only the `2 n + m` indices are read back.
//! Ties go to the smaller index, as in colmap-rs's CPU matcher.

use std::sync::{Arc, OnceLock};

use rlx_ir::{DType, OpExtension, Shape, register_op};
use rlx_metal::op_registry::{MetalGpuDispatch, MetalGpuKernel, register_metal_gpu_kernel};

/// Rows and columns per tile; inputs are padded to multiples of it.
pub const TILE: usize = 32;
/// Descriptor length the kernel is specialized for.
pub const DIM: usize = 128;
pub const OP_ROWS: &str = "orthoslam.sift_nn_rows";
pub const OP_COLS: &str = "orthoslam.sift_nn_cols";

/// Length of the row op's output for `n` rows and `m` columns.
pub fn rows_len(n: usize, m: usize) -> usize {
    2 * n + (n / TILE) * m * 2
}

fn static_dim(s: &Shape) -> usize {
    match s.dim(0) {
        rlx_ir::Dim::Static(v) => v,
        rlx_ir::Dim::Dynamic(_) => 0,
    }
}

struct RowsIr;

impl OpExtension for RowsIr {
    fn name(&self) -> &str {
        OP_ROWS
    }
    fn num_inputs(&self) -> usize {
        2
    }
    fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
        let (n, m) = (static_dim(inputs[0]), static_dim(inputs[1]));
        Shape::new(&[rows_len(n, m)], DType::F32)
    }
}

/// Inputs: the row op's output, then `a` and `b` (for their sizes).
struct ColsIr;

impl OpExtension for ColsIr {
    fn name(&self) -> &str {
        OP_COLS
    }
    fn num_inputs(&self) -> usize {
        3
    }
    fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
        Shape::new(&[static_dim(inputs[2])], DType::F32)
    }
}

const SRC: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint D = 128u;
constant uint T = 32u;

// One threadgroup (4 simdgroups) per 32-row tile of A, sweeping B in 32-column
// tiles: each simdgroup multiplies a 16x16 quadrant with 8x8 simdgroup
// matrices, the tile goes to threadgroup memory, threads 0..31 keep their
// row's top-2 and threads 32..63 record each column's best row of the tile.
kernel void sift_nn_rows(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant uint& m      [[buffer(4)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float st[T * T];
    const uint r0 = tg * T;
    const uint qr = (sg / 2u) * 16u, qc = (sg % 2u) * 16u;
    device float* scratch = out + 2u * n;
    float s1 = -INFINITY, s2 = -INFINITY;
    uint j1 = 0u, j2 = 0u;
    for (uint c0 = 0u; c0 < m; c0 += T) {
        simdgroup_float8x8 acc[2][2];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < D; k += 8u) {
            simdgroup_float8x8 fa[2], fb[2];
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(fa[i], a + (r0 + qr + 8u * i) * D + k, D);
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(fb[j], b + (c0 + qc + 8u * j) * D + k, D, ulong2(0, 0), true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_store(acc[i][j], st + (qr + 8u * i) * T + qc + 8u * j, T);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < T) {
            for (uint c = 0u; c < T; ++c) {
                float v = st[tid * T + c];
                uint j = c0 + c;
                if (v > s1) { s2 = s1; j2 = j1; s1 = v; j1 = j; }
                else if (v > s2) { s2 = v; j2 = j; }
            }
        } else if (tid < 2u * T) {
            uint c = tid - T;
            float best = -INFINITY;
            uint bi = r0;
            for (uint r = 0u; r < T; ++r) {
                float v = st[r * T + c];
                if (v > best) { best = v; bi = r0 + r; }
            }
            uint s = (tg * m + c0 + c) * 2u;
            scratch[s] = best;
            scratch[s + 1u] = float(bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < T) {
        out[2u * (r0 + tid)] = float(j1);
        out[2u * (r0 + tid) + 1u] = float(j2);
    }
}

// The best row of each column over the row tiles, in tile order.
kernel void sift_nn_cols(
    device const float* rows [[buffer(0)]],
    device float* out        [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    constant uint& m         [[buffer(3)]],
    uint j [[thread_position_in_grid]])
{
    if (j >= m) return;
    device const float* scratch = rows + 2u * n;
    float best = -INFINITY;
    float bi = 0.0f;
    for (uint t = 0u; t < n / T; ++t) {
        uint s = (t * m + j) * 2u;
        if (scratch[s] > best) { best = scratch[s]; bi = scratch[s + 1u]; }
    }
    out[j] = bi;
}
"#;

type Pipeline = rlx_metal::mtl::ComputePipelineState;

fn pipelines() -> Result<&'static (Pipeline, Pipeline), String> {
    static P: OnceLock<Result<(Pipeline, Pipeline), String>> = OnceLock::new();
    P.get_or_init(|| {
        let dev = rlx_metal::device::metal_device().ok_or("no metal device")?;
        let lib = rlx_metal::pipeline_cache::load_or_compile_library(&dev.device, SRC);
        let make = |name: &str| -> Result<Pipeline, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("{name}: {e}"))?;
            dev.device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{name} pipeline: {e}"))
        };
        Ok((make("sift_nn_rows")?, make("sift_nn_cols")?))
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn bytes(v: &u32) -> *const std::ffi::c_void {
    v as *const u32 as *const std::ffi::c_void
}

fn size(w: u64) -> rlx_metal::mtl::MTLSize {
    rlx_metal::mtl::MTLSize {
        width: w,
        height: 1,
        depth: 1,
    }
}

#[derive(Debug)]
struct RowsMetal;

impl MetalGpuKernel for RowsMetal {
    fn name(&self) -> &str {
        OP_ROWS
    }

    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let (rows, _) = pipelines()?;
        let (a_off, _, a_shape) = &d.inputs[0];
        let (b_off, _, b_shape) = &d.inputs[1];
        let (n, m) = (static_dim(a_shape) as u32, static_dim(b_shape) as u32);
        d.encoder.set_compute_pipeline_state(rows);
        d.encoder.set_buffer(0, Some(d.arena), *a_off as u64);
        d.encoder.set_buffer(1, Some(d.arena), *b_off as u64);
        d.encoder.set_buffer(2, Some(d.arena), d.output.0 as u64);
        d.encoder.set_bytes(3, 4, bytes(&n));
        d.encoder.set_bytes(4, 4, bytes(&m));
        d.encoder
            .dispatch_thread_groups(size(n as u64 / TILE as u64), size(128));
        Ok(())
    }
}

#[derive(Debug)]
struct ColsMetal;

impl MetalGpuKernel for ColsMetal {
    fn name(&self) -> &str {
        OP_COLS
    }

    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let (_, cols) = pipelines()?;
        let (r_off, _, _) = &d.inputs[0];
        let (n, m) = (
            static_dim(&d.inputs[1].2) as u32,
            static_dim(&d.inputs[2].2) as u32,
        );
        // reads what the row pass wrote
        d.encoder.memory_barrier_buffers();
        d.encoder.set_compute_pipeline_state(cols);
        d.encoder.set_buffer(0, Some(d.arena), *r_off as u64);
        d.encoder.set_buffer(1, Some(d.arena), d.output.0 as u64);
        d.encoder.set_bytes(2, 4, bytes(&n));
        d.encoder.set_bytes(3, 4, bytes(&m));
        d.encoder
            .dispatch_thread_groups(size((m as u64).div_ceil(256)), size(256));
        Ok(())
    }
}

/// Registers both ops and their Metal kernels (once).
pub fn register() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        register_op(Arc::new(RowsIr));
        register_op(Arc::new(ColsIr));
        register_metal_gpu_kernel(Arc::new(RowsMetal));
        register_metal_gpu_kernel(Arc::new(ColsMetal));
    });
}
