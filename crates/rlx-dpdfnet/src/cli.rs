// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! `rlx-dpdfnet` command line:
//!
//! ```text
//! rlx-dpdfnet enhance IN.wav OUT.wav [--weights baseline.onnx] [--device cpu]
//!                                    [--output-sr 8000|16000] [--chunk-frames 10]
//!                                    [--precision f32|int8]
//! rlx-dpdfnet bench [--weights …] [--device cpu] [--streams 1,8] [--chunk-frames 1,4,10]
//!                   [--seconds 8] [--precision f32|int8]
//! rlx-dpdfnet export OUT.rlxp [--weights …] [--precision f32|int8]   (feature `export`)
//! ```

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::{Device, DpdfNet};

pub const DEFAULT_WEIGHTS: &str = "weights/audio/dpdfnet/baseline.onnx";

const USAGE: &str = "usage:
  rlx-dpdfnet enhance IN.wav OUT.wav [--weights baseline.onnx] [--device cpu]
                                     [--output-sr 8000|16000] [--chunk-frames 10]
                                     [--precision f32|int8]
  rlx-dpdfnet bench [--weights baseline.onnx] [--device cpu] [--streams 1,8]
                    [--chunk-frames 1,4,10] [--seconds 8] [--precision f32|int8]
  rlx-dpdfnet export OUT.rlxp [--weights baseline.onnx] [--precision f32|int8]";

struct Opts {
    pos: Vec<String>,
    weights: PathBuf,
    device: Device,
    output_sr: Option<u32>,
    chunk_frames: Vec<usize>,
    streams: Vec<usize>,
    seconds: f32,
    precision: crate::Precision,
}

fn list(s: &str) -> Result<Vec<usize>> {
    s.split(',')
        .map(|x| {
            x.trim()
                .parse()
                .with_context(|| format!("bad number `{x}`"))
        })
        .collect()
}

fn parse(args: &[String]) -> Result<Opts> {
    let mut o = Opts {
        pos: Vec::new(),
        weights: PathBuf::from(DEFAULT_WEIGHTS),
        device: Device::Cpu,
        output_sr: None,
        chunk_frames: vec![10],
        streams: vec![1, 8],
        seconds: 8.0,
        precision: crate::Precision::F32,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .with_context(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--weights" => o.weights = val()?.into(),
            "--device" => o.device = rlx_cli::parse_standard_device("rlx-dpdfnet", &val()?)?,
            "--output-sr" => o.output_sr = Some(val()?.parse()?),
            "--chunk-frames" => o.chunk_frames = list(&val()?)?,
            "--streams" => o.streams = list(&val()?)?,
            "--seconds" => o.seconds = val()?.parse()?,
            "--precision" => o.precision = val()?.parse()?,
            "-h" | "--help" => bail!("{USAGE}"),
            s if s.starts_with("--") => bail!("unknown option {s}\n{USAGE}"),
            _ => o.pos.push(a.clone()),
        }
    }
    Ok(o)
}

pub fn run(args: &[String]) -> Result<()> {
    let (cmd, rest) = args.split_first().with_context(|| USAGE.to_string())?;
    let o = parse(rest)?;
    match cmd.as_str() {
        "enhance" => enhance(&o),
        "bench" => bench(&o),
        "export" => export(&o),
        _ => bail!("unknown command `{cmd}`\n{USAGE}"),
    }
}

fn enhance(o: &Opts) -> Result<()> {
    let [input, output] = &o.pos[..] else {
        bail!("{USAGE}");
    };
    let (audio, sr) = rlx_core::asr_bench::read_wav_mono(Path::new(input))?;
    let out_sr = o.output_sr.unwrap_or(sr);
    // The model checks the rates: its own, or 8 kHz for a 16 kHz model.
    let mut net = DpdfNet::load_with(&o.weights, o.device, o.precision)?;
    net.chunk_frames = o.chunk_frames[0];
    let t0 = Instant::now();
    let clean = net.enhance(&audio, sr, out_sr)?;
    let dt = t0.elapsed().as_secs_f64();
    write_wav(Path::new(output), &clean, out_sr)?;
    let secs = audio.len() as f64 / f64::from(sr);
    eprintln!(
        "{output}: {secs:.2} s of audio in {dt:.3} s ({:.1}× real time, includes compile)",
        secs / dt
    );
    Ok(())
}

#[cfg(feature = "export")]
fn export(o: &Opts) -> Result<()> {
    let [out] = &o.pos[..] else {
        bail!("{USAGE}");
    };
    let opts = rlx_core::export::ExportOptions::default();
    let report = crate::export::export_with(&o.weights, Path::new(out), &opts, o.precision)?;
    let bytes = std::fs::metadata(out)?.len();
    eprintln!("{out}: {:.2} MB\n{report}", bytes as f64 / 1e6);
    Ok(())
}

#[cfg(not(feature = "export"))]
fn export(_: &Opts) -> Result<()> {
    bail!(
        "built without the `export` feature: cargo run -p rlx-dpdfnet --features export -- export …"
    )
}

/// Deterministic speech-like test signal: a gliding harmonic voice with pauses, plus noise.
pub fn synthetic_noisy_speech(seconds: f32, seed: u64) -> Vec<f32> {
    synthetic_noisy_speech_at(seconds, seed, 16_000)
}

/// [`synthetic_noisy_speech`] at `rate` Hz.
pub fn synthetic_noisy_speech_at(seconds: f32, seed: u64, rate: u32) -> Vec<f32> {
    let fs = rate as f32;
    let n = (seconds * fs) as usize;
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut noise = || {
        // Sum of uniforms ≈ normal, σ ≈ 0.04.
        let mut s = 0f32;
        for _ in 0..4 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
        }
        s * 0.04 * 1.732
    };
    let mut phase = 0f64;
    (0..n)
        .map(|i| {
            let t = i as f32 / fs;
            let tau = std::f32::consts::TAU;
            let on = if (tau * 0.6 * t).sin() > -0.1 {
                1.0
            } else {
                0.0
            };
            let env = on * (0.5 + 0.5 * (tau * 3.2 * t).sin().powi(2));
            let f0 = 140.0 + 25.0 * (tau * 1.1 * t).sin();
            phase += std::f64::consts::TAU * f64::from(f0) / f64::from(fs);
            let v: f32 = (1..10)
                .map(|k| (k as f64 * phase).sin() as f32 / k as f32)
                .sum();
            (v * 0.2 * env + noise()).clamp(-0.99, 0.99)
        })
        .collect()
}

fn bench(o: &Opts) -> Result<()> {
    let mut net = DpdfNet::load_with(&o.weights, o.device, o.precision)?;
    let rate = net.sample_rate();
    let audio = synthetic_noisy_speech_at(o.seconds, 42, rate);
    let secs = audio.len() as f64 / f64::from(rate);
    println!(
        "{:>7} {:>6} {:>10} {:>12}",
        "streams", "chunk", "x realtime", "ms/stream·s"
    );
    for &b in &o.streams {
        for &t in &o.chunk_frames {
            net.chunk_frames = t;
            let step = t * net.layout().hop;
            let n = audio.len() / step * step;
            let tracks: Vec<Vec<f32>> = (0..b)
                .map(|i| audio.iter().map(|x| x * (0.4 + 0.1 * i as f32)).collect())
                .collect();
            let run = |net: &mut DpdfNet| -> Result<f64> {
                let mut streams: Vec<_> = (0..b).map(|_| net.stream()).collect();
                let t0 = Instant::now();
                for pos in (0..n).step_by(step) {
                    let chunks: Vec<&[f32]> = tracks.iter().map(|x| &x[pos..pos + step]).collect();
                    let mut refs: Vec<&mut crate::Stream> = streams.iter_mut().collect();
                    net.process_batch(&chunks, &mut refs, rate, rate)?;
                }
                Ok(t0.elapsed().as_secs_f64())
            };
            run(&mut net)?; // compile + warm up
            let dt = run(&mut net)?;
            let audio_s = secs * b as f64;
            println!(
                "{b:>7} {:>4}ms {:>10.1} {:>12.3}",
                t * 10,
                audio_s / dt,
                dt * 1e3 / audio_s
            );
        }
    }
    Ok(())
}

/// 16-bit PCM mono WAV.
pub fn write_wav(path: &Path, x: &[f32], sr: u32) -> Result<()> {
    let data = (x.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&sr.to_le_bytes());
    b.extend_from_slice(&(sr * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for &v in x {
        b.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(path, b).with_context(|| format!("write {}", path.display()))
}
