// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! The model file: one 4-byte-aligned little-endian blob, read in place.
//!
//! ```text
//! header   magic "DPDF", version, layout (0 = 16 kHz filterbank, 1 = 8 kHz learned),
//!          DPRNN blocks per stack
//! tables   window [n_fft] i16 Q15 · cosine [n_fft] i16 Q15 (cos 2πm/N) · tanh [2049] i16 Q15
//!          · log2 mantissa [257] i32 Q16 · ERB filterbank [freqs × erb] i16 Q15 and its
//!          inverse [erb × freqs] i16 Q15 (filterbank layout only) · running-mean starts:
//!          ERB [erb] i32 dB Q16, spectral [df] i32 Q30
//! scales   [Q_LEN] i8, the element-wise ops' output scales (see `Q_*`)
//! matrices in the order `Model::parse` reads them; each `o, k, q, bits`, then `o·k`
//!          weights of `bits` (8 or 16; row per output), `o` biases (i32 for 8-bit
//!          weights, i64 as two words for 16-bit), `o` i32 multipliers, `o` u8 shifts
//! ```
//!
//! i8 / i16 / u8 arrays are padded to a whole word, so every record starts aligned.

use crate::fixed::{LOG2_LEN, TANH_LEN};

pub const MAGIC: u32 = u32::from_le_bytes(*b"DPDF");
pub const VERSION: u32 = 1;

/// Element-wise scales (`Model::q[...]`); the DPRNN blocks' follow at
/// `Q_DPRNN + 2·block` (after the intra half, after the inter half).
pub const Q_ERB_FEAT: usize = 0;
pub const Q_DF_FEAT: usize = 1;
pub const Q_COMB: usize = 2;
pub const Q_D3: usize = 3;
pub const Q_D2: usize = 4;
pub const Q_D1: usize = 5;
pub const Q_D0: usize = 6;
pub const Q_DFSUM: usize = 7;
pub const Q_COEF: usize = 8;
pub const Q_DPRNN: usize = 9;

/// Elements of the scale table for `dprnn` blocks per stack.
pub const fn q_len(dprnn: usize) -> usize {
    Q_DPRNN + 2 * 2 * dprnn
}

/// Why a blob was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    Version,
    Truncated,
    Unaligned,
    /// A record's size does not match the layout.
    Shape,
    Unsupported,
}

/// One supported layout's sizes (mirrors `rlx_dpdfnet::layout::Layout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub n_fft: usize,
    pub hop: usize,
    pub freqs: usize,
    pub erb_bins: usize,
    pub enc_bins: usize,
    pub df_bins: usize,
    pub strides: [usize; 3],
    pub up: [usize; 3],
    /// Per-bin ERB features with learned projections (the 8 kHz layout) rather than a
    /// 32-band filterbank.
    pub learned: bool,
    /// DPRNN blocks per encoder stack.
    pub dprnn: usize,
}

impl Dims {
    pub const WIDEBAND: Self = Self {
        n_fft: 320,
        hop: 160,
        freqs: 161,
        erb_bins: 32,
        enc_bins: 32,
        df_bins: 96,
        strides: [2, 2, 1],
        up: [1, 2, 2],
        learned: false,
        dprnn: 0,
    };
    pub const NARROWBAND: Self = Self {
        n_fft: 160,
        hop: 80,
        freqs: 81,
        erb_bins: 81,
        enc_bins: 80,
        df_bins: 80,
        strides: [2, 2, 2],
        up: [2, 2, 2],
        learned: true,
        dprnn: 2,
    };

    /// Bins after each ERB encoder stage: `[e0, e1, e2, e3]`.
    pub fn enc_f(&self) -> [usize; 4] {
        let f0 = self.enc_bins;
        let f1 = (f0 - 1) / self.strides[0] + 1;
        let f2 = (f1 - 1) / self.strides[1] + 1;
        let f3 = (f2 - 1) / self.strides[2] + 1;
        [f0, f1, f2, f3]
    }

    /// Bins of the deep-filter encoder's strided stage (`c1`).
    pub fn c1_bins(&self) -> usize {
        (self.df_bins - 1) / 2 + 1
    }
}

/// The largest sizes over the supported layouts (fixed-size buffers).
pub mod max {
    pub const N_FFT: usize = 320;
    pub const HOP: usize = 160;
    pub const FREQS: usize = 161;
    pub const ERB: usize = 81;
    pub const ENC: usize = 80;
    pub const DF: usize = 96;
    pub const C1: usize = 48;
    pub const BLOCKS: usize = 4;
    pub const BLOCK_BINS: usize = 40;
}

/// A matrix's weights: int8 (the large GRU matrices) or int16 (everything else).
#[derive(Debug, Clone, Copy)]
pub enum W<'a> {
    /// 32-bit accumulator, [`crate::fixed::requant`].
    I8(&'a [i8]),
    /// 64-bit accumulator, [`crate::fixed::requant_wide`].
    I16(&'a [i16]),
}

/// A quantized matrix: `o` rows of `k` weights. Row `r` computes
/// `requant(bias[r] + Σ w[r·k + i] · x[i], mul[r], shift[r])`, an int16 at scale `2^-q`.
#[derive(Debug, Clone, Copy)]
pub struct Mat<'a> {
    pub o: usize,
    pub k: usize,
    pub q: i8,
    pub w: W<'a>,
    /// One word per row (int8 weights), or two — low, high — per row (int16).
    pub bias: &'a [i32],
    pub mul: &'a [i32],
    pub shift: &'a [u8],
}

/// A GRU cell: input and hidden projections, both producing the gates `r, z, n` (rows
/// `0..H`, `H..2H`, `2H..3H`) at the same scale.
#[derive(Debug, Clone, Copy)]
pub struct Gru<'a> {
    pub ih: Mat<'a>,
    pub hh: Mat<'a>,
}

/// A dual-path block: a bidirectional GRU across the bins (forward, backward), `fc_intra`,
/// its LayerNorm's affine (one row per channel, `k = 1`); then a GRU cell across time per
/// bin, `fc_inter` and its LayerNorm's affine.
#[derive(Debug, Clone, Copy)]
pub struct Dprnn<'a> {
    pub intra: [Gru<'a>; 2],
    pub fc_intra: Mat<'a>,
    pub ln_intra: Mat<'a>,
    pub inter: Gru<'a>,
    pub fc_inter: Mat<'a>,
    pub ln_inter: Mat<'a>,
}

/// Every matrix, in file order.
#[derive(Debug, Clone, Copy)]
pub struct Mats<'a> {
    pub erb_conv0: Mat<'a>,
    /// `[depthwise, pointwise]` for `erb_conv1..3`.
    pub erb_conv: [[Mat<'a>; 2]; 3],
    pub df_conv0: Mat<'a>,
    pub df_conv1: [Mat<'a>; 2],
    pub df_fc_emb: Mat<'a>,
    /// `enc.erb_fc_emb` (learned layout only).
    pub erb_fc_emb: Option<Mat<'a>>,
    pub emb_in: Mat<'a>,
    pub emb_gru: Gru<'a>,
    pub emb_out: Mat<'a>,
    pub erb_dec_in: Mat<'a>,
    pub erb_dec_gru: [Gru<'a>; 2],
    pub erb_dec_out: Mat<'a>,
    /// `erb_dec.erb_fc_emb` (learned layout only).
    pub erb_dec_emb: Option<Mat<'a>>,
    /// Pathways `conv3p, conv2p, conv1p, conv0p` (per-channel, `k = 1`).
    pub pathway: [Mat<'a>; 4],
    /// Decoder stages `convt3, convt2, convt1`: up to three depthwise parts (one when the
    /// stage does not upsample), then the pointwise.
    pub up: [([Option<Mat<'a>>; 3], Mat<'a>); 3],
    pub conv0_out: Mat<'a>,
    pub df_dec_in: Mat<'a>,
    pub df_dec_gru: [Gru<'a>; 2],
    pub df_skip: Mat<'a>,
    pub df_out: Mat<'a>,
    pub convp1: Mat<'a>,
    pub convp2: Mat<'a>,
}

/// A parsed model, borrowing the blob.
#[derive(Debug, Clone)]
pub struct Model<'a> {
    pub dims: Dims,
    pub window: &'a [i16],
    pub cos: &'a [i16],
    pub tanh: &'a [i16],
    pub log2: &'a [i32],
    /// `[freqs][erb]` (filterbank layout; empty otherwise).
    pub erb_fb: &'a [i16],
    /// `[erb][freqs]` (filterbank layout; empty otherwise).
    pub erb_inv: &'a [i16],
    pub erb_norm_init: &'a [i32],
    pub spec_norm_init: &'a [i32],
    pub q: &'a [i8],
    pub mats: Mats<'a>,
    /// ERB block then deep-filter block per depth (`dims.dprnn` each), ERB stack first.
    pub dprnn: [Option<Dprnn<'a>>; max::BLOCKS],
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, bytes: usize) -> Result<&'a [u8], Error> {
        let padded = bytes.div_ceil(4) * 4;
        let s = self
            .b
            .get(self.pos..self.pos + bytes)
            .ok_or(Error::Truncated)?;
        if self.pos + padded > self.b.len() {
            return Err(Error::Truncated);
        }
        self.pos += padded;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i8s(&mut self, n: usize) -> Result<&'a [i8], Error> {
        let s = self.take(n)?;
        // SAFETY: i8 and u8 have the same layout.
        Ok(unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), n) })
    }
    fn u8s(&mut self, n: usize) -> Result<&'a [u8], Error> {
        self.take(n)
    }
    fn i16s(&mut self, n: usize) -> Result<&'a [i16], Error> {
        let s = self.take(2 * n)?;
        // SAFETY: the record starts on a word (checked at `parse`), so the cast is aligned;
        // the blob is little-endian, as every supported target.
        Ok(unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), n) })
    }
    fn i32s(&mut self, n: usize) -> Result<&'a [i32], Error> {
        let s = self.take(4 * n)?;
        // SAFETY: as `i16s`.
        Ok(unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), n) })
    }
    fn mat(&mut self, o: usize, k: usize) -> Result<Mat<'a>, Error> {
        let (ro, rk) = (self.u32()? as usize, self.u32()? as usize);
        if (ro, rk) != (o, k) {
            return Err(Error::Shape);
        }
        let q = self.u32()? as i32 as i8;
        let (w, bias) = match self.u32()? {
            8 => (W::I8(self.i8s(o * k)?), self.i32s(o)?),
            16 => (W::I16(self.i16s(o * k)?), self.i32s(2 * o)?),
            _ => return Err(Error::Unsupported),
        };
        Ok(Mat {
            o,
            k,
            q,
            w,
            bias,
            mul: self.i32s(o)?,
            shift: self.u8s(o)?,
        })
    }
    fn gru(&mut self, input: usize, h: usize) -> Result<Gru<'a>, Error> {
        Ok(Gru {
            ih: self.mat(3 * h, input)?,
            hh: self.mat(3 * h, h)?,
        })
    }
}

/// The GRU width of the five big cells.
pub const HIDDEN: usize = 256;
/// The DPRNN width.
pub const DPRNN_C: usize = 64;
/// Deep-filter taps.
pub const DF_ORDER: usize = 5;

impl<'a> Model<'a> {
    /// Read a blob (4-byte aligned).
    pub fn parse(b: &'a [u8]) -> Result<Self, Error> {
        if !(b.as_ptr() as usize).is_multiple_of(4) {
            return Err(Error::Unaligned);
        }
        let mut c = Cursor { b, pos: 0 };
        if c.u32()? != MAGIC {
            return Err(Error::BadMagic);
        }
        if c.u32()? != VERSION {
            return Err(Error::Version);
        }
        let mut dims = match c.u32()? {
            0 => Dims::WIDEBAND,
            1 => Dims::NARROWBAND,
            _ => return Err(Error::Unsupported),
        };
        dims.dprnn = c.u32()? as usize;
        if 2 * dims.dprnn > max::BLOCKS || (!dims.learned && dims.dprnn != 0) {
            return Err(Error::Unsupported);
        }
        let d = dims;
        let window = c.i16s(d.n_fft)?;
        let cos = c.i16s(d.n_fft)?;
        let tanh = c.i16s(TANH_LEN)?;
        let log2 = c.i32s(LOG2_LEN)?;
        let (erb_fb, erb_inv) = if d.learned {
            (&[][..], &[][..])
        } else {
            (c.i16s(d.freqs * d.erb_bins)?, c.i16s(d.erb_bins * d.freqs)?)
        };
        let erb_norm_init = c.i32s(d.erb_bins)?;
        let spec_norm_init = c.i32s(d.df_bins)?;
        let q = c.i8s(q_len(d.dprnn))?;

        let [f0, f1, f2, f3] = d.enc_f();
        let c1 = d.c1_bins();
        let h = HIDDEN;
        let erb_conv0 = c.mat(64, 9)?;
        let erb_conv = [
            [c.mat(64, 3)?, c.mat(64, 64)?],
            [c.mat(64, 3)?, c.mat(64, 64)?],
            [c.mat(64, 3)?, c.mat(64, 64)?],
        ];
        let mut dprnn: [Option<Dprnn<'a>>; max::BLOCKS] = [None; max::BLOCKS];
        let block = |c: &mut Cursor<'a>| -> Result<Dprnn<'a>, Error> {
            let ch = DPRNN_C;
            Ok(Dprnn {
                intra: [c.gru(ch, ch)?, c.gru(ch, ch)?],
                fc_intra: c.mat(ch, 2 * ch)?,
                ln_intra: c.mat(ch, 1)?,
                inter: c.gru(ch, ch)?,
                fc_inter: c.mat(ch, ch)?,
                ln_inter: c.mat(ch, 1)?,
            })
        };
        for slot in dprnn.iter_mut().take(d.dprnn) {
            *slot = Some(block(&mut c)?);
        }
        let df_conv0 = c.mat(64, 18)?;
        let df_conv1 = [c.mat(64, 3)?, c.mat(64, 64)?];
        for slot in dprnn.iter_mut().skip(d.dprnn).take(d.dprnn) {
            *slot = Some(block(&mut c)?);
        }
        // GroupedLinears as one matrix: rows `G · out`, row length `in` (the input slice
        // of the row's group).
        let df_fc_emb = c.mat(512, c1 * 64 / 32)?;
        let erb_fc_emb = if d.learned {
            Some(c.mat(512, f3 * 64 / 32)?)
        } else {
            None
        };
        let emb_w = if d.learned { 512 } else { f3 * 64 };
        let emb_in = c.mat(h, (emb_w + 512) / 16)?;
        let emb_gru = c.gru(h, h)?;
        let emb_out = c.mat(512, h / 16)?;
        let erb_dec_in = c.mat(h, 512 / 16)?;
        let erb_dec_gru = [c.gru(h, h)?, c.gru(h, h)?];
        let erb_dec_out = c.mat(512, h / 16)?;
        let erb_dec_emb = if d.learned {
            Some(c.mat(f3 * 64, 512 / 32)?)
        } else {
            None
        };
        let pathway = [c.mat(64, 1)?, c.mat(64, 1)?, c.mat(64, 1)?, c.mat(64, 1)?];
        let up_stage = |c: &mut Cursor<'a>, k: usize| -> Result<_, Error> {
            let mut parts = [None; 3];
            for p in parts.iter_mut().take(k) {
                *p = Some(c.mat(64, 3)?);
            }
            Ok((parts, c.mat(64, 64)?))
        };
        let up = [
            up_stage(&mut c, d.up[0])?,
            up_stage(&mut c, d.up[1])?,
            up_stage(&mut c, d.up[2])?,
        ];
        let conv0_out = c.mat(1, 64 * 3)?;
        let df_dec_in = c.mat(h, 512 / 8)?;
        let df_dec_gru = [c.gru(h, h)?, c.gru(h, h)?];
        let df_skip = c.mat(h, 512 / 16)?;
        let df_out = c.mat(d.df_bins * 2 * DF_ORDER, h / 16)?;
        let convp1 = c.mat(10, 32 * 5)?;
        let convp2 = c.mat(10, 10)?;
        let _ = (f0, f1, f2);
        if c.pos != b.len() {
            return Err(Error::Shape);
        }
        Ok(Self {
            dims,
            window,
            cos,
            tanh,
            log2,
            erb_fb,
            erb_inv,
            erb_norm_init,
            spec_norm_init,
            q,
            mats: Mats {
                erb_conv0,
                erb_conv,
                df_conv0,
                df_conv1,
                df_fc_emb,
                erb_fc_emb,
                emb_in,
                emb_gru,
                emb_out,
                erb_dec_in,
                erb_dec_gru,
                erb_dec_out,
                erb_dec_emb,
                pathway,
                up,
                conv0_out,
                df_dec_in,
                df_dec_gru,
                df_skip,
                df_out,
                convp1,
                convp2,
            },
            dprnn,
        })
    }
}
