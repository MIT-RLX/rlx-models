// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! Export the integer model `rlx-dpdfnet-core` runs, and the MCU firmware's vectors.
//!
//! ```text
//! cargo run -p rlx-dpdfnet --release --example embedded_export [-- baseline dpdfnet2_8khz]
//! ```
//!
//! For each model: calibrates on speech (the parity fixture and synthetic speech in noise),
//! writes `weights/audio/dpdfnet/<model>.rdpf` (which the firmware embeds), and for
//! `rlx-dpdfnet-mcu` writes `data/<model>/{pcm.bin, out.bin}` — 0.5 s of int16 PCM from the fixture and
//! the host core's int16 output for it, which the firmware must reproduce exactly. Prints
//! the integer core's SNR against the f32 network on the whole fixture.

use std::path::Path;

use anyhow::{Context, Result};
use rlx_dpdfnet::Weights;
use rlx_dpdfnet::embedded::export::{aligned, calibrate, calibration_clips, export};
use rlx_dpdfnet_core::model::Model;
use rlx_dpdfnet_core::net::{State, step};

const VECTOR_FRAMES: usize = 50;

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("weights/audio/dpdfnet");
    let mcu = root.join("crates/rlx-dpdfnet-mcu/data");
    let models: Vec<String> = match std::env::args().skip(1).collect::<Vec<_>>() {
        v if v.is_empty() => vec!["baseline".into(), "dpdfnet2_8khz".into()],
        v => v,
    };
    for model in &models {
        let w = Weights::load(&dir.join(format!("{model}.onnx")))
            .with_context(|| format!("{model}.onnx (just fetch-dpdfnet)"))?;
        let fixture: Vec<f32> = std::fs::read(dir.join(format!("fixtures/{model}/input.f32")))
            .with_context(|| format!("fixtures/{model} (just dpdfnet-fixtures)"))?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                (f32::from_le_bytes(*c) * 32768.0)
                    .round()
                    .clamp(-32768.0, 32767.0)
                    / 32768.0
            })
            .collect();
        let cal = calibrate(&w, &calibration_clips(&w, Some(&fixture)));
        let blob = export(&w, &cal)?;
        std::fs::write(dir.join(format!("{model}.rdpf")), &blob)?;

        // The core on the whole fixture, against the f32 network streaming it.
        let bytes = aligned(&blob);
        let m = Model::parse(&bytes).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let mut st = Box::new(State::new(&m));
        let hop = m.dims.hop;
        let pcm: Vec<i16> = fixture.iter().map(|v| (v * 32768.0) as i16).collect();
        let mut got = Vec::with_capacity(pcm.len());
        let mut out = vec![0i16; hop];
        for fr in pcm.chunks_exact(hop) {
            step(&m, &mut st, fr, &mut out);
            got.extend_from_slice(&out);
        }
        let mut net = rlx_dpdfnet::DpdfNet::new(w.clone(), rlx_dpdfnet::Device::Cpu);
        net.chunk_frames = 1;
        let mut s = net.stream();
        let rate = net.sample_rate();
        let want = net.process(&fixture[..got.len()], &mut s, rate, rate)?;
        let (mut sig, mut err) = (0f64, 0f64);
        for (&g, &w) in got.iter().zip(&want) {
            sig += f64::from(w).powi(2);
            err += (f64::from(g) / 32768.0 - f64::from(w)).powi(2);
        }
        println!(
            "{model}: {:.2} MB, integer core vs f32 {:.1} dB SNR over {:.1} s",
            blob.len() as f64 / 1e6,
            10.0 * (sig / err.max(1e-30)).log10(),
            got.len() as f64 / f64::from(rate)
        );

        // Firmware vectors: the first frames, from a fresh stream.
        let n = VECTOR_FRAMES * hop;
        let le = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let d = mcu.join(model);
        std::fs::create_dir_all(&d)?;
        std::fs::write(d.join("pcm.bin"), le(&pcm[..n]))?;
        std::fs::write(d.join("out.bin"), le(&got[..n]))?;
        println!("  wrote {}", d.display());
    }
    Ok(())
}
