// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! The three DPDFNet layouts Ceva ships, from an export's `profile` metadata.
//!
//! | profile | models | rate | frame / hop | bins | ERB path | encoder strides | decoder ×| deep filter |
//! |---|---|---|---|---|---|---|---|---|
//! | `dpdfnet_16khz` | baseline, dpdfnet2/4/8 | 16 kHz | 320 / 160 | 161 | 32-band filterbank (power, dB) | 2, 2, 1 | 1, 2, 2 | 96 bins |
//! | `dpdfnet2_8khz` | dpdfnet2/8_8khz | 8 kHz | 160 / 80 | 81 | every bin (magnitude, dB), learned projection | 2, 2, 2 | 2, 2, 2 | 80 bins |
//! | `dpdfnet2_48khz_hr` | dpdfnet2/8_48khz_hr | 48 kHz | 960 / 480 | 481 | as 8 kHz | 3, 2, 2 | 2, 2, 3 | 96 bins |
//!
//! "Learned" ERB path: the encoder reads the first `bins − 1` per-bin features, a grouped
//! linear (`enc.erb_fc_emb`) maps its last feature map to the embedding, another
//! (`erb_dec.erb_fc_emb`) maps back, the decoder upsamples to `bins − 1` and the mask's last
//! bin is a reflection. The filterbank path is DeepFilterNet2's: 32 ERB bands in, the
//! encoder's last map flattened as the embedding, the mask spread back by `erb_inv_fb`.

use anyhow::{Result, bail};

/// Where the ERB branch's features come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErbPath {
    /// A 32-band ERB filterbank over the power spectrum (`erb_fb`, `erb_inv_fb`).
    Filterbank,
    /// Every bin's magnitude in dB, learned projections in and out.
    Learned,
}

/// One DPDFNet family's sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    /// STFT bins, `n_fft / 2 + 1`.
    pub freqs: usize,
    pub erb_path: ErbPath,
    /// ERB-branch features per frame: 32 bands, or every bin.
    pub erb_bins: usize,
    /// Of those, what the encoder's first conv reads: all 32 bands, or the first
    /// `freqs − 1` bins.
    pub enc_bins: usize,
    /// Bins the deep filter covers (from 0); the rest pass through masked.
    pub df_bins: usize,
    /// Frequency strides of `erb_conv1..3`.
    pub strides: [usize; 3],
    /// Upsampling of `convt3`, `convt2`, `convt1` (1: a plain depthwise + pointwise conv).
    pub up: [usize; 3],
}

impl Layout {
    pub const WIDEBAND: Self = Self {
        sample_rate: 16_000,
        n_fft: 320,
        hop: 160,
        freqs: 161,
        erb_path: ErbPath::Filterbank,
        erb_bins: 32,
        enc_bins: 32,
        df_bins: 96,
        strides: [2, 2, 1],
        up: [1, 2, 2],
    };
    pub const NARROWBAND: Self = Self {
        sample_rate: 8_000,
        n_fft: 160,
        hop: 80,
        freqs: 81,
        erb_path: ErbPath::Learned,
        erb_bins: 81,
        enc_bins: 80,
        df_bins: 80,
        strides: [2, 2, 2],
        up: [2, 2, 2],
    };
    pub const FULLBAND: Self = Self {
        sample_rate: 48_000,
        n_fft: 960,
        hop: 480,
        freqs: 481,
        erb_path: ErbPath::Learned,
        erb_bins: 481,
        enc_bins: 480,
        df_bins: 96,
        strides: [3, 2, 2],
        up: [2, 2, 3],
    };

    /// The layout an export's `profile` metadata names.
    pub fn from_profile(profile: &str) -> Result<Self> {
        Ok(match profile {
            "dpdfnet_16khz" => Self::WIDEBAND,
            "dpdfnet2_8khz" => Self::NARROWBAND,
            "dpdfnet2_48khz_hr" => Self::FULLBAND,
            _ => bail!(
                "profile `{profile}`: not a DPDFNet export (want dpdfnet_16khz, dpdfnet2_8khz \
                 or dpdfnet2_48khz_hr)"
            ),
        })
    }

    /// Bins at the ERB encoder's deepest map (and its DPRNN stack).
    pub fn e3_bins(&self) -> usize {
        self.enc_bins / self.strides.iter().product::<usize>()
    }

    /// Bins after the deep-filter encoder's strided conv (its DPRNN stack).
    pub fn c1_bins(&self) -> usize {
        self.df_bins / 2
    }

    /// The spectrum's input scale (the export's `wnorm`, 1 / n_fft); the output is scaled
    /// back by `n_fft`.
    pub fn wnorm(&self) -> f32 {
        1.0 / self.n_fft as f32
    }

    /// Samples from an input sample to the output sample it becomes: one hop of framing,
    /// two frames of mask look-ahead, two for the deep filter's centre tap.
    pub fn latency(&self) -> usize {
        5 * self.hop
    }

    /// Floats in Ceva's flat state for `dprnn` DPRNN blocks per stack (the export's
    /// `state_size`): the two running means, every ring buffer with its spare slot, the
    /// GRU states.
    pub fn export_state_size(&self, dprnn: usize) -> usize {
        let h = crate::weights::DPRNN_HIDDEN;
        self.erb_bins
            + self.df_bins
            + 3 * self.erb_bins
            + 3 * 2 * self.df_bins
            + dprnn * (self.e3_bins() + self.c1_bins()) * h
            + 5 * 256
            + 5 * 64 * self.df_bins
            + 3 * self.freqs * 2
            + 3 * 5 * self.df_bins * 2
            + 5 * self.freqs * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_sizes_match_every_export() {
        // `state_size` in each of Ceva's ONNX exports.
        for (l, dprnn, want) in [
            (Layout::WIDEBAND, 0, 38_256),
            (Layout::WIDEBAND, 2, 45_424),
            (Layout::WIDEBAND, 4, 52_592),
            (Layout::WIDEBAND, 8, 66_928),
            (Layout::NARROWBAND, 2, 37_860),
            (Layout::NARROWBAND, 8, 57_060),
            (Layout::FULLBAND, 2, 56_436),
            (Layout::FULLBAND, 8, 90_228),
        ] {
            assert_eq!(l.export_state_size(dprnn), want, "{l:?} × {dprnn}");
        }
    }
}
