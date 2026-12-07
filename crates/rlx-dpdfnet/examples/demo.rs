// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! DPDFNet end to end: what goes in, what comes out, how fast.
//!
//! ```text
//! cargo run -p rlx-dpdfnet --release --example demo -- \
//!     [--weights weights/audio/dpdfnet/baseline.onnx] [--wav noisy.wav] \
//!     [--device cpu|metal|mlx|gpu|cuda|rocm] [--out /tmp/dpdfnet-demo] [--seconds 10]
//! ```
//!
//! 1. **Model**: family, rate, frame, DPRNN blocks, latency, weight size per precision.
//! 2. **Input → output**: enhances the clip in f32 and INT8, writes `noisy.wav`,
//!    `enhanced-f32.wav`, `enhanced-int8.wav` to listen to, and measures the change on the
//!    quietest 20% of 10 ms frames (mostly noise) and the loudest 20% (mostly speech).
//! 3. **Streaming**: the same clip fed 10 ms at a time, as a live input would be: time
//!    per call against the 10 ms budget, and the check that it gives what one call over
//!    the whole clip does.
//! 4. **Bench**: many streams through shared calls, 100 ms pieces, × real time.
//!
//! The input is `--wav` (mono, the model's rate or 8 kHz for a 16 kHz model), else the
//! real noisy speech the parity fixtures hold (`fixtures/<model>/input.f32`), else
//! synthetic speech in noise. The noise figures are a rough guide, not a quality metric:
//! there is no clean reference to compare with.
//!
//! Backends other than the CPU need the matching feature (`--features metal`, …).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_dpdfnet::{DpdfNet, Precision, Weights};

struct Args {
    weights: PathBuf,
    wav: Option<PathBuf>,
    device: String,
    out: PathBuf,
    seconds: f32,
}

fn args() -> Result<Args> {
    let mut a = Args {
        weights: PathBuf::from(rlx_dpdfnet::cli::DEFAULT_WEIGHTS),
        wav: None,
        device: "cpu".into(),
        out: std::env::temp_dir().join("dpdfnet-demo"),
        seconds: 10.0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--weights" => a.weights = v()?.into(),
            "--wav" => a.wav = Some(v()?.into()),
            "--device" => a.device = v()?,
            "--out" => a.out = v()?.into(),
            "--seconds" => a.seconds = v()?.parse()?,
            "-h" | "--help" => {
                println!("see the doc comment at the top of examples/demo.rs");
                std::process::exit(0);
            }
            _ => bail!("unknown argument {k}"),
        }
    }
    Ok(a)
}

/// The clip to enhance and its rate.
fn input(a: &Args, model_rate: u32) -> Result<(Vec<f32>, u32, String)> {
    if let Some(wav) = &a.wav {
        let (x, sr) = rlx_core::asr_bench::read_wav_mono(wav)?;
        return Ok((x, sr, wav.display().to_string()));
    }
    let stem = a.weights.file_stem().unwrap_or_default().to_string_lossy();
    let fixture = a
        .weights
        .with_file_name("fixtures")
        .join(&*stem)
        .join("input.f32");
    if let Ok(bytes) = std::fs::read(&fixture) {
        let x = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        return Ok((
            x,
            model_rate,
            format!("{} (real noisy speech)", fixture.display()),
        ));
    }
    let x = rlx_dpdfnet::cli::synthetic_noisy_speech_at(a.seconds, 7, model_rate);
    Ok((x, model_rate, "synthetic speech in noise".into()))
}

fn db(power: f64) -> f64 {
    10.0 * power.max(1e-20).log10()
}

fn rms_db(x: &[f32]) -> f64 {
    db(x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len().max(1) as f64)
}

/// Mean power of `x`'s `frame`-sample frames at the given indices.
fn frames_power(x: &[f32], frame: usize, idx: &[usize]) -> f64 {
    let p: f64 = idx
        .iter()
        .map(|&i| {
            x[i * frame..(i + 1) * frame]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / frame as f64
        })
        .sum();
    p / idx.len().max(1) as f64
}

/// SNR of `got` against `want` in dB.
fn snr(want: &[f32], got: &[f32]) -> f64 {
    let s: f64 = want.iter().map(|&v| f64::from(v).powi(2)).sum();
    let e: f64 = want
        .iter()
        .zip(got)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    db(s / e.max(1e-30))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() -> Result<()> {
    let a = args()?;
    let device = rlx_cli::parse_standard_device("dpdfnet-demo", &a.device)?;
    let weights = Weights::load(&a.weights)
        .with_context(|| format!("{} (just fetch-dpdfnet)", a.weights.display()))?;
    let model = a.weights.file_stem().unwrap_or_default().to_string_lossy();
    std::fs::create_dir_all(&a.out)?;

    // ── 1. Model ────────────────────────────────────────────────────────────────
    let mut nets: Vec<(Precision, DpdfNet)> = [Precision::F32, Precision::Int8]
        .into_iter()
        .map(|p| (p, DpdfNet::with_precision(weights.clone(), device, p)))
        .collect();
    let net = &nets[0].1;
    let (sr, hop, layout) = (net.sample_rate(), net.layout().hop, net.layout());
    println!("== {model} on {device:?}");
    println!(
        "  {} Hz, {} ms frames ({hop}-sample hop, {}-point FFT, {} bins), {} DPRNN blocks per stack",
        sr,
        hop * 1000 / sr as usize,
        layout.n_fft,
        layout.freqs,
        net.arch().dprnn
    );
    println!(
        "  latency {} samples = {:.0} ms (one frame of STFT, two of look-ahead for the mask, two for the deep filter)",
        net.latency(),
        net.latency() as f64 * 1000.0 / f64::from(sr)
    );
    for p in [Precision::F32, Precision::Int8] {
        let (mut bytes, mut count) = (0usize, 0usize);
        for (_, shape, v) in weights.graph_params(p) {
            bytes += v.bytes().0.len();
            count += shape.iter().product::<usize>();
        }
        println!(
            "  {p:?} weights: {:.2} M values, {:.2} MB",
            count as f64 / 1e6,
            bytes as f64 / 1e6
        );
    }

    // ── 2. Input → output ───────────────────────────────────────────────────────
    let (mut x, in_sr, source) = input(&a, sr)?;
    x.truncate((a.seconds * in_sr as f32) as usize);
    let secs = x.len() as f64 / f64::from(in_sr);
    println!("\n== input: {source}");
    println!(
        "  {secs:.2} s at {in_sr} Hz, peak {:.3}, level {:.1} dBFS",
        x.iter().fold(0f32, |m, v| m.max(v.abs())),
        rms_db(&x)
    );
    rlx_dpdfnet::cli::write_wav(&a.out.join("noisy.wav"), &x, in_sr)?;

    let mut outs = Vec::new();
    for (p, net) in &mut nets {
        let t0 = Instant::now();
        let y = net.enhance(&x, in_sr, sr)?;
        let cold = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let y2 = net.enhance(&x, in_sr, sr)?;
        let warm = t0.elapsed().as_secs_f64();
        assert_eq!(y, y2, "two runs of one clip differ");
        let name = format!("enhanced-{}.wav", format!("{p:?}").to_lowercase());
        rlx_dpdfnet::cli::write_wav(&a.out.join(&name), &y, sr)?;
        println!(
            "  {p:?}: {:.2} s → {name}, {cold:.3} s first call (compiles), {warm:.3} s after ({:.0}× real time)",
            y.len() as f64 / f64::from(sr),
            secs / warm
        );
        outs.push((*p, y));
    }

    // Frames by input level, at the model's rate (an 8 kHz clip into a 16 kHz model is
    // upsampled the way the model does it; `enhance` keeps the output time-aligned).
    let x_m = if in_sr == sr {
        x.clone()
    } else {
        rlx_dpdfnet::dsp::HalfBand::new().upsample(&x)
    };
    let n_frames = x_m.len() / hop;
    let mut order: Vec<usize> = (0..n_frames).collect();
    order.sort_by(|&i, &j| {
        frames_power(&x_m, hop, &[i])
            .partial_cmp(&frames_power(&x_m, hop, &[j]))
            .unwrap()
    });
    let fifth = (n_frames / 5).max(1);
    let (quiet, loud) = (&order[..fifth], &order[n_frames - fifth..]);
    println!("\n== what the model did (quietest / loudest 20% of 10 ms frames of the input)");
    println!(
        "  input:         quiet frames {:6.1} dBFS, loud frames {:6.1} dBFS",
        db(frames_power(&x_m, hop, quiet)),
        db(frames_power(&x_m, hop, loud))
    );
    for (p, y) in &outs {
        let (q_in, l_in) = (
            frames_power(&x_m, hop, quiet),
            frames_power(&x_m, hop, loud),
        );
        let (q_out, l_out) = (frames_power(y, hop, quiet), frames_power(y, hop, loud));
        println!(
            "  {:<5} output:  quiet frames {:6.1} dBFS ({:+.1} dB), loud frames {:6.1} dBFS ({:+.1} dB)",
            format!("{p:?}"),
            db(q_out),
            db(q_out) - db(q_in),
            db(l_out),
            db(l_out) - db(l_in)
        );
    }
    println!(
        "  INT8 vs f32 output: {:.1} dB SNR (per-row activation rounding; see the README's INT8 section)",
        snr(&outs[0].1, &outs[1].1)
    );

    // ── 3. Streaming, 10 ms at a time ───────────────────────────────────────────
    println!(
        "\n== streaming: one {} ms frame per call",
        hop * 1000 / sr as usize
    );
    let frame_in = hop * in_sr as usize / sr as usize;
    for (p, net) in &mut nets {
        let whole_clip = x.len() / frame_in * frame_in;
        // The same stream fed in one call: the reference the 10 ms calls must match.
        net.chunk_frames = whole_clip / frame_in;
        let mut s = net.stream();
        let once = net.process(&x[..whole_clip], &mut s, in_sr, sr)?;
        net.chunk_frames = 1;
        let mut s = net.stream();
        let mut y = Vec::with_capacity(x.len());
        let mut times = Vec::new();
        for piece in x[..whole_clip].chunks_exact(frame_in) {
            let t0 = Instant::now();
            y.extend(net.process(piece, &mut s, in_sr, sr)?);
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let same = y
            .iter()
            .zip(&once)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let budget = hop as f64 * 1e6 / f64::from(sr);
        println!(
            "  {:<5} per call: median {:.0} µs, p99 {:.0} µs, max {:.0} µs of a {:.0} µs budget; \
             10 ms calls vs one call max |Δ| {same:.1e}",
            format!("{p:?}"),
            percentile(&times, 0.5),
            percentile(&times, 0.99),
            times[times.len() - 1],
            budget
        );
    }
    println!(
        "  (a stream's output lags its input by the latency above; `enhance` pads the clip and \
         removes it. INT8 can differ by ~1e-4 here: one frame per call sums in another order, \
         and an ulp can tip an activation to the next int8 level)"
    );
    if device == rlx_dpdfnet::Device::Cuda && rlx_ir::env::var("RLX_CUDA_NO_TF32").is_none() {
        println!(
            "  (CUDA runs f32 matmuls as TF32 by default, so the two can differ by ~1e-4; \
             RLX_CUDA_NO_TF32=1 makes them agree exactly)"
        );
    }

    // ── 4. Bench: many streams through shared calls ─────────────────────────────
    let piece_frames = 10;
    let piece = piece_frames * hop;
    let bench_len = (2.0 * f64::from(sr)) as usize / piece * piece;
    let audio: Vec<f32> = x_m.iter().copied().cycle().take(bench_len).collect();
    println!(
        "\n== bench: {} ms pieces, {:.1} s per stream (warm; includes STFT, features, overlap-add)",
        piece * 1000 / sr as usize,
        bench_len as f64 / f64::from(sr)
    );
    println!("  precision  streams   × real time per stream   × real time total   ms per stream·s");
    for (p, net) in &mut nets {
        net.chunk_frames = piece_frames;
        for b in [1usize, 4, 16] {
            let mut streams: Vec<_> = (0..b).map(|_| net.stream()).collect();
            // Warm the (b, t) graph before timing.
            {
                let chunks: Vec<&[f32]> = (0..b).map(|_| &audio[..piece]).collect();
                let mut refs: Vec<_> = streams.iter_mut().collect();
                net.process_batch(&chunks, &mut refs, sr, sr)?;
            }
            let t0 = Instant::now();
            for at in (0..bench_len).step_by(piece) {
                let chunks: Vec<&[f32]> = (0..b).map(|_| &audio[at..at + piece]).collect();
                let mut refs: Vec<_> = streams.iter_mut().collect();
                net.process_batch(&chunks, &mut refs, sr, sr)?;
            }
            let dt = t0.elapsed().as_secs_f64();
            let rt = bench_len as f64 / f64::from(sr) / dt;
            println!(
                "  {:<9}  {b:>7}   {:>22.1}   {:>17.1}   {:>15.2}",
                format!("{p:?}"),
                rt,
                rt * b as f64,
                1000.0 / (rt * b as f64)
            );
        }
    }
    println!("\nwrote {}", a.out.display());
    Ok(())
}
