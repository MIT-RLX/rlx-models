// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! The host side of the embedded builds (`rlx-dpdfnet-core`): the f32 per-frame
//! [`reference`](mod@reference) the integer core follows, and what is exported for it.

pub mod export;
pub mod reference;

use crate::Weights;
use crate::dsp::{self, Normalizers, Stft};
use crate::layout::ErbPath;

/// Per frame: the ERB features, the deep-filter features (re plane, im plane) and the scaled
/// spectrum, as `DpdfNet` makes them for one stream.
pub fn frames(w: &Weights, pcm: &[f32]) -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let l = w.arch.layout;
    let mut stft = Stft::new(l.n_fft);
    let mut norm = Normalizers {
        erb: w.erb_norm_init.clone(),
        spec: w.spec_norm_init.clone(),
    };
    let erb_fb = (l.erb_path == ErbPath::Filterbank).then(|| w.get("erb_fb").data.as_slice());
    let mut tail = vec![0f32; l.hop];
    let mut frame = vec![0f32; l.n_fft];
    pcm.chunks_exact(l.hop)
        .map(|hop| {
            frame[..l.hop].copy_from_slice(&tail);
            frame[l.hop..].copy_from_slice(hop);
            tail.copy_from_slice(hop);
            let mut sp = vec![0f32; l.freqs * 2];
            stft.analyze(&frame, &mut sp);
            sp.iter_mut().for_each(|v| *v *= l.wnorm());
            let mut erb = vec![0f32; l.erb_bins];
            let (mut re, mut im) = (vec![0f32; l.df_bins], vec![0f32; l.df_bins]);
            dsp::frame_features(&l, &sp, erb_fb, &mut norm, &mut erb, &mut re, &mut im);
            re.extend(im);
            (erb, re, sp)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::frames;
    use super::reference::Reference;
    use crate::graph::{build_graph, state_specs};
    use crate::{Precision, Weights};

    /// `x` rounded to int16 PCM and back.
    fn as_pcm16(x: &[f32]) -> Vec<f32> {
        x.iter()
            .map(|v| (v * 32768.0).round().clamp(-32768.0, 32767.0) / 32768.0)
            .collect()
    }

    fn fixture(model: &str) -> Option<(Weights, Vec<f32>)> {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../weights/audio/dpdfnet");
        let w = Weights::load(&dir.join(format!("{model}.onnx"))).ok()?;
        let x = std::fs::read(dir.join(format!("fixtures/{model}/input.f32")))
            .ok()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Some((w, x))
    }

    /// The reference step for step against the compiled one-frame graph.
    #[test]
    fn reference_is_the_graph() {
        for model in ["baseline", "dpdfnet2_8khz"] {
            let Some((w, x)) = fixture(model) else {
                eprintln!("skip {model}: no weights/fixture");
                continue;
            };
            let r = Reference::new(&w);
            let spec = w.net_spec(Precision::F32);
            let mut g = rlx_runtime::Session::new(rlx_runtime::Device::Cpu)
                .compile(build_graph(1, 1, &spec));
            for (name, _, p) in w.graph_params(Precision::F32) {
                g.set_param(&name, &p.to_f32());
            }
            let specs = state_specs(1, &spec.layout, spec.dprnn);
            let mut states: Vec<Vec<f32>> = specs
                .iter()
                .map(|(_, _, s)| vec![0f32; s.iter().product()])
                .collect();
            let mut rs = r.state();
            let (mut worst, mut peak) = (0f32, 0f32);
            for (erb, df, sp) in frames(&w, &x).into_iter().take(150) {
                let mut inputs: Vec<(&str, &[f32])> =
                    vec![("erb_feat", &erb), ("df_feat", &df), ("spec", &sp)];
                for ((n, _, _), v) in specs.iter().zip(&states) {
                    inputs.push((n.as_str(), v));
                }
                let mut out = g.run(&inputs);
                let want = out.remove(0);
                states = out;
                let got = r.step(&mut rs, &erb, &df, &sp, &mut |_, _| {});
                for (a, b) in got.iter().zip(&want) {
                    worst = worst.max((a - b).abs());
                    peak = peak.max(b.abs());
                }
            }
            eprintln!("{model}: reference vs graph max |Δ| {worst:.2e} (peak {peak:.3})");
            assert!(
                worst <= 1e-4 * peak.max(1e-3),
                "{model}: {worst} vs peak {peak}"
            );
        }
    }

    /// The integer core on int16 PCM against the f32 network streaming the same clip
    /// (one frame per call, the same latency).
    #[test]
    fn integer_core_tracks_f32() {
        for model in ["baseline", "dpdfnet2_8khz"] {
            let Some((w, x)) = fixture(model) else {
                eprintln!("skip {model}: no weights/fixture");
                continue;
            };
            // Both sides hear the same int16 PCM, as a device would.
            let x = as_pcm16(&x);
            let cal = super::export::calibrate(&w, &super::export::calibration_clips(&w, Some(&x)));
            let blob = super::export::export(&w, &cal).unwrap();
            let blob = super::export::aligned(&blob);
            let m = rlx_dpdfnet_core::model::Model::parse(&blob).unwrap();
            let mut st = Box::new(rlx_dpdfnet_core::net::State::new(&m));
            let hop = w.arch.layout.hop;
            let pcm: Vec<i16> = x
                .iter()
                .map(|v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
                .collect();
            let mut got = Vec::new();
            let mut out = vec![0i16; hop];
            for fr in pcm.chunks_exact(hop) {
                rlx_dpdfnet_core::net::step(&m, &mut st, fr, &mut out);
                got.extend(out.iter().map(|&v| f32::from(v) / 32768.0));
            }
            let mut net = crate::DpdfNet::new(w.clone(), rlx_runtime::Device::Cpu);
            net.chunk_frames = 1;
            let mut s = net.stream();
            let rate = net.sample_rate();
            let n = got.len();
            let want = net.process(&x[..n], &mut s, rate, rate).unwrap();
            let sig: f64 = want.iter().map(|&v| f64::from(v).powi(2)).sum();
            let err: f64 = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum();
            let snr = 10.0 * (sig / err.max(1e-30)).log10();
            eprintln!(
                "{model}: integer core vs f32 {snr:.1} dB SNR ({} kB model)",
                blob.len() / 1024
            );
            assert!(snr > 45.0, "{model}: {snr} dB");
        }
    }

    /// Per-tensor SNR of the integer core's intermediates against the reference's, run in
    /// lockstep on the same audio (diagnostic; prints the table).
    #[test]
    fn per_tensor_precision() {
        use std::collections::BTreeMap;
        for model in ["baseline", "dpdfnet2_8khz"] {
            let Some((w, x)) = fixture(model) else {
                continue;
            };
            let x = as_pcm16(&x);
            let cal = super::export::calibrate(&w, &super::export::calibration_clips(&w, Some(&x)));
            let blob = super::export::aligned(&super::export::export(&w, &cal).unwrap());
            let m = rlx_dpdfnet_core::model::Model::parse(&blob).unwrap();
            let mut st = Box::new(rlx_dpdfnet_core::net::State::new(&m));
            let r = Reference::new(&w);
            let mut rs = r.state();
            let hop = w.arch.layout.hop;
            // (signal, error) energy per name.
            let mut acc: BTreeMap<String, (f64, f64)> = BTreeMap::new();
            let mut out = vec![0i16; hop];
            for (fr, (erb, df, sp)) in x.chunks_exact(hop).zip(frames(&w, &x)) {
                let mut refs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                refs.insert("erb_feat".into(), erb.clone());
                refs.insert("df_feat".into(), df.clone());
                refs.insert("spec".into(), sp.clone());
                r.step(&mut rs, &erb, &df, &sp, &mut |n, v| {
                    refs.insert(n.to_string(), v.to_vec());
                });
                let pcm: Vec<i16> = fr
                    .iter()
                    .map(|v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
                    .collect();
                rlx_dpdfnet_core::net::step_with(&m, &mut st, &pcm, &mut out, &mut |n, t| {
                    let Some(want) = refs.get(n) else { return };
                    let got: Vec<f64> = match t {
                        rlx_dpdfnet_core::net::Tensor::I16(v, q) => {
                            v.iter().map(|&a| f64::from(a) * 2f64.powi(-q)).collect()
                        }
                        rlx_dpdfnet_core::net::Tensor::I32(v, q) => {
                            v.iter().map(|&a| f64::from(a) * 2f64.powi(-q)).collect()
                        }
                    };
                    let e = acc.entry(n.to_string()).or_insert((0.0, 0.0));
                    for (g, w) in got.iter().zip(want) {
                        e.0 += f64::from(*w).powi(2);
                        e.1 += (g - f64::from(*w)).powi(2);
                    }
                });
            }
            eprintln!("== {model}: integer vs reference, SNR per tensor");
            for (n, (sig, err)) in &acc {
                eprintln!("  {n:28} {:7.1} dB", 10.0 * (sig / err.max(1e-30)).log10());
            }
        }
    }
}
