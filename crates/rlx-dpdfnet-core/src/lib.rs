// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! DPDFNet in integers, for microcontrollers and FPGAs.
//!
//! `rlx-dpdfnet` runs the model as an rlx graph in f32. This crate is the embedded half:
//! `no_std`, no allocator on the inference path and no floating point at all, so a host
//! build, an MCU build and the FPGA datapath (which implements the same primitives) give
//! the same bits. One 10 ms frame of int16 PCM in, one frame of enhanced int16 PCM out,
//! [`LATENCY_FRAMES`] frames late.
//!
//! The arithmetic is the f32 network's (`rlx_dpdfnet::embedded::reference`), op for op:
//!
//! - weights int8 per output row; activations int16 with a power-of-two scale per tensor
//!   (calibrated on speech by the exporter); 32-bit accumulators (no dot product here is
//!   longer than 512 int16 × int8 terms, so none can overflow); requantization by a
//!   31-bit multiplier and a rounded shift ([`fixed::requant`]);
//! - sigmoid and tanh from one interpolated tanh table in Q15; GRU state in Q15;
//! - the STFT as a direct DFT on a cosine table, the spectrum in Q30 (int32), powers in
//!   Q60 (int64), decibels through an integer `log2`, the deep-filter normalization
//!   through an integer square root and one division per bin.
//!
//! The model file ([`model::Model`]) is one aligned little-endian blob read in place, written by
//! `rlx_dpdfnet::embedded::export`. Supported: the 16 kHz `baseline` and the 8 kHz
//! `dpdfnet2_8khz` (two dual-path RNN blocks per encoder stack).

#![no_std]

pub mod fixed;
pub mod model;
pub mod net;

/// Frames from an input frame to the output frame it becomes: one of STFT framing, two of
/// mask look-ahead, two for the deep filter's centre tap.
pub const LATENCY_FRAMES: usize = 5;

#[cfg(feature = "tally")]
extern crate std;

/// Work counters (host only, feature `tally`): what the FPGA engines would execute.
#[cfg(feature = "tally")]
pub mod tally {
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;
    use std::vec::Vec;

    /// Counts since the last [`take`] on this thread.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct Work {
        /// Row evaluations (`net::row`).
        pub rows: u64,
        /// Multiply-accumulates in them.
        pub macs: u64,
        /// Weight bytes they read.
        pub weight_bytes: u64,
        /// tanh / sigmoid evaluations.
        pub acts: u64,
    }

    std::thread_local! {
        static WORK: Cell<Work> = const { Cell::new(Work { rows: 0, macs: 0, weight_bytes: 0, acts: 0 }) };
        static BY_K: RefCell<BTreeMap<usize, u64>> = const { RefCell::new(BTreeMap::new()) };
    }

    pub(crate) fn row(k: usize, wide: bool) {
        WORK.with(|w| {
            let mut v = w.get();
            v.rows += 1;
            v.macs += k as u64;
            v.weight_bytes += k as u64 * if wide { 2 } else { 1 };
            w.set(v);
        });
        BY_K.with(|b| *b.borrow_mut().entry(k).or_default() += 1);
    }

    pub(crate) fn act() {
        WORK.with(|w| {
            let mut v = w.get();
            v.acts += 1;
            w.set(v);
        });
    }

    /// The counts so far, reset to zero.
    pub fn take() -> Work {
        WORK.with(|w| w.replace(Work::default()))
    }

    /// Rows evaluated per row length `k` since the last call, ascending `k`; reset.
    pub fn take_rows_by_k() -> Vec<(usize, u64)> {
        BY_K.with(|b| core::mem::take(&mut *b.borrow_mut()).into_iter().collect())
    }
}
