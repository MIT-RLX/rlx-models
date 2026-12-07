// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! # rlx-dpdfnet
//!
//! [DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) causal speech enhancement (Ceva,
//! DeepFilterNet2 lineage) on RLX, in the form
//! [fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet) gives it: the upstream
//! export processes one 10 ms frame of one stream per call; here one graph call processes
//! `T` frames of `B` independent streams, so weights stay hot and GEMVs become GEMMs.
//!
//! - Weights come straight from Ceva's ONNX exports ([`Weights::load`]): the 16 kHz baseline
//!   and `dpdfnet2/4/8` (dual-path RNN blocks), the 8 kHz `dpdfnet2/8_8khz` and the 48 kHz
//!   `dpdfnet2/8_48khz_hr` ([`layout::Layout`]).
//! - [`DpdfNet::process_batch`] takes any set of live [`Stream`]s per call: each stream
//!   owns its state, so streams join and leave between calls without affecting each other.
//! - Output is the same for any chunking (10 ms frames one at a time or 100 ms at once).
//! - Each model runs at its own rate; the 16 kHz models also take 8 kHz input / output
//!   through a streaming half-band resampler.
//!
//! ```no_run
//! use rlx_dpdfnet::{DpdfNet, Device};
//! let mut net = DpdfNet::load("weights/audio/dpdfnet/baseline.onnx".as_ref(), Device::Cpu)?;
//! let mut s = net.stream();
//! let clean = net.process(&vec![0.0; 1600], &mut s, 16_000, 16_000)?; // 100 ms
//! # anyhow::Ok(())
//! ```

pub mod cli;
pub mod dsp;
pub mod embedded;
#[cfg(feature = "export")]
pub mod export;
pub mod graph;
pub mod layout;
pub mod weights;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, ensure};
use rlx_runtime::{CompiledGraph, Session};

pub use rlx_runtime::Device;
pub use weights::{Precision, Weights};

use dsp::{HalfBand, Normalizers, Stft};
use layout::{ErbPath, Layout};
use weights::Param;

/// The 16 kHz models' latency ([`Layout::latency`]): one hop of STFT framing plus
/// [`graph::LOOKAHEAD`] frames for the mask and as many for the deep filter's centre tap.
pub const LATENCY_16K: usize = 800;

/// One audio stream's state: STFT and overlap-add tails, feature normalizers, the
/// network's carried buffers and the resampler history (≈120 KB for the baseline).
#[derive(Debug, Clone)]
pub struct Stream {
    norm: Normalizers,
    stft_tail: Vec<f32>,
    ola_tail: Vec<f32>,
    net: Vec<Vec<f32>>,
    resampler: HalfBand,
}

/// The enhancer on one device. Graphs compile per `(streams, frames)` shape on first use.
pub struct DpdfNet {
    weights: Weights,
    params: Vec<(String, Vec<usize>, Param)>,
    net: graph::NetSpec,
    device: Device,
    compiled: HashMap<(usize, usize), CompiledGraph>,
    stft: Stft,
    /// Frames per graph call (default 10 = 100 ms). Longer input is cut into chunks of this
    /// many frames; the output does not depend on it.
    pub chunk_frames: usize,
}

impl DpdfNet {
    /// Read an export and run on `device` in f32.
    pub fn load(onnx: &Path, device: Device) -> Result<Self> {
        Self::load_with(onnx, device, Precision::F32)
    }

    /// Read an export and run on `device` at `precision`.
    pub fn load_with(onnx: &Path, device: Device, precision: Precision) -> Result<Self> {
        Ok(Self::with_precision(
            Weights::load(onnx)?,
            device,
            precision,
        ))
    }

    pub fn new(weights: Weights, device: Device) -> Self {
        Self::with_precision(weights, device, Precision::F32)
    }

    pub fn with_precision(weights: Weights, device: Device, precision: Precision) -> Self {
        let params = weights.graph_params(precision);
        let net = weights.net_spec(precision);
        let layout = weights.arch.layout;
        Self {
            weights,
            params,
            net,
            device,
            compiled: HashMap::new(),
            stft: Stft::new(layout.n_fft),
            chunk_frames: 10,
        }
    }

    pub fn precision(&self) -> Precision {
        self.net.precision
    }

    /// The checkpoint's architecture (layout and DPRNN depth).
    pub fn arch(&self) -> weights::Arch {
        self.weights.arch
    }

    /// The model's layout (rate, frame, bins).
    pub fn layout(&self) -> Layout {
        self.weights.arch.layout
    }

    /// The model's own sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.layout().sample_rate
    }

    /// Samples (at [`Self::sample_rate`]) from an input sample to the output sample it
    /// becomes; [`Self::enhance`] removes it.
    pub fn latency(&self) -> usize {
        self.layout().latency()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Rates `process` / `enhance` take: the model's own, and 8 kHz for the 16 kHz models.
    fn check_rate(&self, r: u32) -> Result<()> {
        let native = self.sample_rate();
        ensure!(
            r == native || (native == 16_000 && r == 8_000),
            "sample rate {r}: this model runs at {native} Hz{}",
            if native == 16_000 { " (or 8000)" } else { "" }
        );
        Ok(())
    }

    /// A fresh stream.
    pub fn stream(&self) -> Stream {
        let hop = self.layout().hop;
        Stream {
            norm: Normalizers {
                erb: self.weights.erb_norm_init.clone(),
                spec: self.weights.spec_norm_init.clone(),
            },
            stft_tail: vec![0.0; hop],
            ola_tail: vec![0.0; hop],
            net: graph::state_specs(1, &self.layout(), self.net.dprnn)
                .iter()
                .map(|(_, _, s)| vec![0.0; s.iter().product()])
                .collect(),
            resampler: HalfBand::new(),
        }
    }

    /// Enhance the next piece of one stream (a whole number of 10 ms frames at
    /// `sample_rate`, the model's own or 8000 for a 16 kHz model). Returns the same duration
    /// at `output_rate`.
    pub fn process(
        &mut self,
        pcm: &[f32],
        stream: &mut Stream,
        sample_rate: u32,
        output_rate: u32,
    ) -> Result<Vec<f32>> {
        let mut out = self.process_batch(&[pcm], &mut [stream], sample_rate, output_rate)?;
        Ok(out.pop().unwrap())
    }

    /// Enhance one piece of each of several streams in shared graph calls. All pieces have
    /// the same length (a whole number of 10 ms frames); `streams[i]` is advanced by
    /// `chunks[i]`.
    pub fn process_batch(
        &mut self,
        chunks: &[&[f32]],
        streams: &mut [&mut Stream],
        sample_rate: u32,
        output_rate: u32,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            chunks.len() == streams.len(),
            "{} chunks for {} streams",
            chunks.len(),
            streams.len()
        );
        ensure!(!chunks.is_empty(), "no streams");
        for r in [sample_rate, output_rate] {
            self.check_rate(r)?;
        }
        let (native, hop) = (self.sample_rate(), self.layout().hop);
        let n = chunks[0].len();
        ensure!(
            chunks.iter().all(|c| c.len() == n),
            "chunks differ in length"
        );
        let frame = (sample_rate / 100) as usize;
        ensure!(
            n.is_multiple_of(frame),
            "{n} samples at {sample_rate} Hz: not a whole number of 10 ms frames"
        );
        let pcm_native: Vec<Vec<f32>> = if sample_rate != native {
            chunks
                .iter()
                .zip(streams.iter_mut())
                .map(|(c, s)| s.resampler.upsample(c))
                .collect()
        } else {
            chunks.iter().map(|c| c.to_vec()).collect()
        };
        let frames = pcm_native[0].len() / hop;
        let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(frames * hop); chunks.len()];
        let mut pos = 0;
        while pos < frames {
            let t = self.chunk_frames.max(1).min(frames - pos);
            let piece: Vec<&[f32]> = pcm_native
                .iter()
                .map(|p| &p[pos * hop..(pos + t) * hop])
                .collect();
            for (o, y) in out.iter_mut().zip(self.step(&piece, streams, t)?) {
                o.extend_from_slice(&y);
            }
            pos += t;
        }
        if output_rate != native {
            for (o, s) in out.iter_mut().zip(streams.iter_mut()) {
                *o = s.resampler.downsample(o);
            }
        }
        Ok(out)
    }

    /// `t` frames of audio (at the model's rate) for each stream through features, network
    /// and synthesis.
    fn step(
        &mut self,
        pcm: &[&[f32]],
        streams: &mut [&mut Stream],
        t: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let b = pcm.len();
        let l = self.layout();
        let (hop, n_fft, freqs, erb_bins, df_bins) =
            (l.hop, l.n_fft, l.freqs, l.erb_bins, l.df_bins);
        let mut erb = vec![0f32; b * t * erb_bins];
        let mut df = vec![0f32; b * 2 * t * df_bins];
        let mut spec = vec![0f32; b * t * freqs * 2];
        let mut frame = vec![0f32; n_fft];
        let erb_fb =
            (l.erb_path == ErbPath::Filterbank).then(|| self.weights.get("erb_fb").data.as_slice());
        let wnorm = l.wnorm();
        for (i, s) in streams.iter_mut().enumerate() {
            for f in 0..t {
                frame[..hop].copy_from_slice(&s.stft_tail);
                frame[hop..].copy_from_slice(&pcm[i][f * hop..(f + 1) * hop]);
                s.stft_tail.copy_from_slice(&frame[hop..]);
                let sp = &mut spec[(i * t + f) * freqs * 2..(i * t + f + 1) * freqs * 2];
                self.stft.analyze(&frame, sp);
                for v in sp.iter_mut() {
                    *v *= wnorm;
                }
                let re0 = (i * 2 * t + f) * df_bins;
                let im0 = ((i * 2 + 1) * t + f) * df_bins;
                let (lo, hi) = df.split_at_mut(im0);
                dsp::frame_features(
                    &l,
                    sp,
                    erb_fb,
                    &mut s.norm,
                    &mut erb[(i * t + f) * erb_bins..(i * t + f + 1) * erb_bins],
                    &mut lo[re0..re0 + df_bins],
                    &mut hi[..df_bins],
                );
            }
        }

        let specs = graph::state_specs(b, &l, self.net.dprnn);
        let states: Vec<Vec<f32>> = (0..specs.len())
            .map(|k| {
                streams
                    .iter()
                    .flat_map(|s| s.net[k].iter().copied())
                    .collect()
            })
            .collect();
        let mut inputs: Vec<(&str, &[f32])> =
            vec![("erb_feat", &erb), ("df_feat", &df), ("spec", &spec)];
        for ((name, _, _), v) in specs.iter().zip(&states) {
            inputs.push((name.as_str(), v));
        }
        let g = self.compiled(b, t);
        let out = g.run(&inputs);
        ensure!(
            out.len() == 1 + specs.len(),
            "graph returned {} outputs",
            out.len()
        );
        for (k, v) in out[1..].iter().enumerate() {
            let per = v.len() / b;
            for (i, s) in streams.iter_mut().enumerate() {
                s.net[k].copy_from_slice(&v[i * per..(i + 1) * per]);
            }
        }

        let spec_e = &out[0];
        let mut pcm_out = Vec::with_capacity(b);
        for (i, s) in streams.iter_mut().enumerate() {
            let mut y = vec![0f32; (t + 1) * hop];
            y[..hop].copy_from_slice(&s.ola_tail);
            for f in 0..t {
                let sp = &spec_e[(i * t + f) * freqs * 2..(i * t + f + 1) * freqs * 2];
                self.stft
                    .synthesize_add(sp, &mut y[f * hop..f * hop + n_fft]);
            }
            s.ola_tail.copy_from_slice(&y[t * hop..]);
            y.truncate(t * hop);
            pcm_out.push(y);
        }
        Ok(pcm_out)
    }

    fn compiled(&mut self, b: usize, t: usize) -> &mut CompiledGraph {
        let (device, params, net) = (self.device, &self.params, &self.net);
        self.compiled.entry((b, t)).or_insert_with(|| {
            let mut c = Session::new(device).compile(graph::build_graph(b, t, net));
            for (name, _, v) in params {
                match v {
                    Param::F32(v) => c.set_param(name, v),
                    Param::I8(_) => {
                        let (bytes, dtype) = v.bytes();
                        c.set_param_typed(name, &bytes, dtype);
                    }
                }
            }
            c.finalize_params();
            c
        })
    }

    /// Enhance a whole recording (at the model's rate, or 8 kHz for a 16 kHz model) with the
    /// look-ahead removed: the output is time-aligned with the input and as long, at
    /// `output_rate`.
    pub fn enhance(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        output_rate: u32,
    ) -> Result<Vec<f32>> {
        self.check_rate(sample_rate)?;
        self.check_rate(output_rate)?;
        let native = self.sample_rate();
        let (hop, lat) = (self.layout().hop, self.latency());
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let mut s = self.stream();
        let x: Vec<f32> = if sample_rate != native {
            // Input sample k comes out of the half-band filter as 16 kHz sample 2k + 16.
            let mut p = audio.to_vec();
            p.resize(audio.len() + 8, 0.0);
            let up = s.resampler.upsample(&p);
            up[16..16 + 2 * audio.len()].to_vec()
        } else {
            audio.to_vec()
        };
        let n = x.len();
        // Reflect-pad: one hop in front primes the STFT, the tail covers the latency.
        let frames = (n + lat).div_ceil(hop);
        let padded: Vec<f32> = (0..hop + frames * hop)
            .map(|i| x[reflect(i as i64 - hop as i64, n)])
            .collect();
        s.stft_tail.copy_from_slice(&padded[..hop]);
        let y = self.process(&padded[hop..], &mut s, native, native)?;
        // Output sample j is padded sample j − (latency − hop), i.e. input sample
        // j − latency.
        let clean = y[lat..lat + n].to_vec();
        if output_rate == native {
            return Ok(clean);
        }
        // Decimated sample j is centred on input sample 2j − 15: one sample of zero in front
        // puts 16 kHz sample 2k at output 8 + k.
        let len = n.div_ceil(2);
        let mut p = vec![0f32; 2 * (len + 8)];
        p[1..1 + n].copy_from_slice(&clean);
        let dn = HalfBand::new().downsample(&p);
        Ok(dn[8..8 + len].to_vec())
    }
}

/// numpy `pad(mode="reflect")` index: mirror about both ends without repeating the edge.
#[cfg(all(test, feature = "export"))]
pub(crate) fn reflect_index(i: i64, n: usize) -> usize {
    reflect(i, n)
}

/// numpy `pad(mode="reflect")` index: mirror about both ends without repeating the edge.
fn reflect(i: i64, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as i64 - 1);
    let j = i.rem_euclid(period);
    (if j < n as i64 { j } else { period - j }) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_matches_numpy() {
        // numpy.pad(arange(4), (5, 5), mode="reflect")
        let want = [1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2];
        let got: Vec<usize> = (-5..9).map(|i| reflect(i, 4)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn carried_state_is_the_exports_minus_its_spare_ring_slots() {
        // Ceva's flat state keeps one more frame per ring buffer than the next call reads;
        // each DPRNN block carries its inter-chunk GRU's state, one per bin, as the export.
        for (l, dprnn) in [
            (Layout::WIDEBAND, 0),
            (Layout::WIDEBAND, 8),
            (Layout::NARROWBAND, 2),
            (Layout::FULLBAND, 8),
        ] {
            let (e, d, f) = (l.erb_bins, l.df_bins, l.freqs);
            let spare = e + 2 * d + 64 * d + f * 2 + d * 10 + f * 2;
            let norms = e + d;
            assert_eq!(
                graph::state_len(&l, dprnn) + norms + spare,
                l.export_state_size(dprnn),
                "{l:?} × {dprnn}"
            );
        }
        assert_eq!(Layout::WIDEBAND.latency(), LATENCY_16K);
    }
}
