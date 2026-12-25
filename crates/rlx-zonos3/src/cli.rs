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

//! Command line.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::AssetSource;

use crate::voice::Speaker;
use crate::{Level, Options, SpeakerMode, Zonos3};

const USAGE: &str = "\
rlx-zonos3 --model DIR (--text TEXT | --lines FILE | --list-voices) [options]

  --model DIR           folder with a pair of GGUF files, or the transformers package
  --text TEXT           what to say
  --lines FILE          say each line of a file, into NAME-000.wav, NAME-001.wav, ...; the seed
                        counts up; a blank line is counted but not said
  --voice NAME          a voice from --list-voices (default: Savannah)
  --clip FILE           speak like the speaker of a WAV file, through the speaker encoder
  --no-voice            let the model make up a voice
  --out FILE            write a WAV file (default: zonos3.wav)
  --weights FILE        the language model's file in DIR (default: the Q8_0 GGUF file, then
                        any other, then model.safetensors)
  --device NAME         cpu (default), or a GPU backend this build has
  --language CODE       en_us (default), en_gb, de, fr_fr, ...
  --raw                 do not spell out numbers and symbols
  --mode NAME           use a voice's recording (reference) or its embedding (embedding)
  --condition NAME=X    loudness in LUFS, fmax in Hz or speaking_rate in bytes a second;
                        NAME=#N asks for the bucket N
  --cfg X               amplify the speaker's influence (default 1, off)
  --seed N              seed of the sampling (default 0)
  --temperature X  --topk N  --top-p X  --min-p X
                        sampling
  --max-seconds X       stop after this much speech
  --list-voices         print the voices";

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut text, mut voice, mut weights) = (None, None, None, None);
    let (mut out, mut device) = ("zonos3.wav".to_string(), "cpu".to_string());
    let (mut clip, mut lines, mut nobody, mut list) = (None, None, false, false);
    // Applied to the model's own settings once it is loaded.
    let mut settings = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .cloned()
                .with_context(|| format!("{arg} needs a value"))
        };
        match arg.as_str() {
            "--model" => model = Some(value()?),
            "--text" => text = Some(value()?),
            "--lines" => lines = Some(value()?),
            "--voice" => voice = Some(value()?),
            "--clip" => clip = Some(value()?),
            "--no-voice" => nobody = true,
            "--out" => out = value()?,
            "--weights" => weights = Some(value()?),
            "--device" => device = value()?,
            "--raw" => settings.push((arg.as_str(), String::new())),
            "--language" | "--mode" | "--condition" | "--cfg" | "--seed" | "--temperature"
            | "--topk" | "--top-p" | "--min-p" | "--max-seconds" => {
                settings.push((arg.as_str(), value()?));
            }
            "--list-voices" => list = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}\n\n{USAGE}"),
        }
    }
    let Some(model) = model else {
        bail!("--model is missing\n\n{USAGE}");
    };
    // One file a line, numbered.
    let numbered = lines.is_some();
    let texts: Vec<String> = match (text, lines) {
        (Some(text), None) => vec![text],
        (None, Some(path)) => {
            let all = std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?;
            let lines = all.lines().map(str::to_string).collect::<Vec<_>>();
            ensure!(
                lines.iter().any(|l| !l.trim().is_empty()),
                "{path} has no text"
            );
            lines
        }
        (None, None) if list => Vec::new(),
        (None, None) => bail!("--text is missing\n\n{USAGE}"),
        _ => bail!("--text and --lines exclude each other"),
    };
    if [voice.is_some(), clip.is_some(), nobody]
        .iter()
        .filter(|&&x| x)
        .count()
        > 1
    {
        bail!("--voice, --clip and --no-voice exclude each other");
    }
    let files = AssetSource::from_path(&model);
    let device = rlx_cli::parse_standard_device("zonos3", &device)?;
    let start = Instant::now();
    let mut tts = match weights {
        Some(w) => Zonos3::from_source_with(&files, &w, device)?,
        None => Zonos3::from_source(&files, device)?,
    };
    eprintln!("loaded in {:.2} s", start.elapsed().as_secs_f32());
    if list {
        let about = crate::voice::describe(&files);
        for name in tts.voices() {
            let line = about.iter().find(|a| a.0 == name);
            println!("{name:12} {}", line.map_or("", |a| &a.1));
        }
        return Ok(());
    }

    let mut opts = tts.options();
    for (arg, value) in &settings {
        let number = || value.parse::<f32>().with_context(|| arg.to_string());
        let count = || value.parse::<usize>().with_context(|| arg.to_string());
        match *arg {
            "--raw" => opts.normalize = false,
            "--language" => opts.language = value.clone(),
            "--mode" => {
                opts.mode = Some(match value.as_str() {
                    "reference" => SpeakerMode::Reference,
                    "embedding" => SpeakerMode::Embedding,
                    _ => bail!("--mode is reference or embedding"),
                });
            }
            "--condition" => {
                let (name, x) = value.split_once('=').context("--condition is NAME=X")?;
                let level = match x.strip_prefix('#') {
                    Some(bucket) => Level::Bucket(bucket.parse().context("--condition")?),
                    None => Level::Value(x.parse().context("--condition")?),
                };
                opts.conditions.push((name.to_string(), level));
            }
            "--cfg" => opts.cfg_scale = number()?,
            "--seed" => opts.seed = value.parse().context("--seed")?,
            "--temperature" => opts.sampling.temperature = number()?,
            "--topk" => opts.sampling.topk = count()?,
            "--top-p" => opts.sampling.top_p = number()?,
            "--min-p" => opts.sampling.min_p = number()?,
            _ => {
                let rate = tts.sample_rate() as f32 / tts.config().codec.hop as f32;
                opts.max_frames = Some((number()? * rate).ceil() as usize);
            }
        }
    }
    let speaker = match clip {
        Some(path) => {
            let (rate, channels) = read_wav(Path::new(&path))?;
            let channels: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
            Some(Speaker::Embedding(tts.embed_speaker(&channels, rate)?))
        }
        None => nobody.then_some(Speaker::Nobody),
    };

    for (i, text) in texts.iter().enumerate() {
        if numbered && text.trim().is_empty() {
            continue;
        }
        let path = match numbered {
            true => format!("{}-{i:03}.wav", out.trim_end_matches(".wav")),
            false => out.clone(),
        };
        let mut opts = opts.clone();
        opts.seed = opts.seed.wrapping_add(i as u64);
        let (audio, said) = say(&mut tts, text, speaker.as_ref(), voice.as_deref(), &opts);
        // Speech that broke off is kept.
        if said.is_ok() || !audio.is_empty() {
            write_wav(Path::new(&path), &audio, tts.sample_rate())?;
            println!("{path}");
        }
        said?;
    }
    Ok(())
}

/// Speak and report how long it took. The audio is what there was until an error.
fn say(
    tts: &mut Zonos3,
    text: &str,
    speaker: Option<&Speaker>,
    voice: Option<&str>,
    opts: &Options,
) -> (Vec<f32>, Result<()>) {
    let start = Instant::now();
    let mut first = None;
    let mut audio = Vec::new();
    let mut on_block = |block: &[f32]| {
        first.get_or_insert_with(|| start.elapsed());
        audio.extend_from_slice(block);
        true
    };
    let said = match speaker {
        Some(speaker) => tts.speak_as(text, speaker, opts, &mut on_block),
        None => tts.speak_streaming_with(text, voice, opts, &mut on_block),
    };
    let (took, length) = (
        start.elapsed().as_secs_f32(),
        audio.len() as f32 / tts.sample_rate() as f32,
    );
    eprintln!(
        "{length:.2} s of audio in {took:.2} s ({:.1}x real time), first block after {:.0} ms",
        length / took,
        first.unwrap_or_default().as_secs_f32() * 1e3
    );
    (audio, said)
}

/// Read the channels of a PCM or float WAV file.
fn read_wav(path: &Path) -> Result<(u32, Vec<Vec<f32>>)> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mut rest = (bytes.strip_prefix(b"RIFF"))
        .and_then(|b| b.get(4..)?.strip_prefix(b"WAVE"))
        .context("not a WAV file")?;
    let mut format = None;
    while rest.len() >= 8 {
        let (head, body) = rest.split_at(8);
        let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let chunk = &body[..len.min(body.len())];
        if &head[..4] == b"fmt " && chunk.len() >= 16 {
            let half = |at: usize| u16::from_le_bytes([chunk[at], chunk[at + 1]]);
            // An extensible format has the real one further on.
            let kind = match half(0) {
                0xfffe if chunk.len() >= 26 => half(24),
                kind => kind,
            };
            let rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            format = Some((kind, half(2) as usize, rate, half(14) as usize));
        }
        if &head[..4] == b"data" {
            let (kind, channels, rate, bits) = format.context("a WAV file without a format")?;
            ensure!(channels > 0, "a WAV file without channels");
            let sample = |b: &[u8]| match (kind, b) {
                (1, [a, b]) => f32::from(i16::from_le_bytes([*a, *b])) / 32768.0,
                (1, [a, b, c]) => i32::from_le_bytes([0, *a, *b, *c]) as f32 / 2147483648.0,
                (1, [a, b, c, d]) => i32::from_le_bytes([*a, *b, *c, *d]) as f32 / 2147483648.0,
                (_, [a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]),
                _ => 0.0,
            };
            if !matches!((kind, bits), (1, 16 | 24 | 32) | (3, 32)) {
                bail!("a WAV file of format {kind} with {bits} bits is not supported");
            }
            let wide = bits / 8;
            let samples: Vec<f32> = chunk.chunks_exact(wide).map(sample).collect();
            let channel = |c: usize| {
                let frames = samples.chunks_exact(channels);
                frames.map(|f| f[c]).collect()
            };
            return Ok((rate, (0..channels).map(channel).collect()));
        }
        rest = &body[(len + len % 2).min(body.len())..];
    }
    bail!("a WAV file without samples")
}

/// Write mono 16-bit PCM.
fn write_wav(path: &Path, audio: &[f32], rate: u32) -> Result<()> {
    let bytes = 2 * audio.len() as u32;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    // PCM, one channel.
    out.extend([1, 0, 1, 0]);
    out.extend(rate.to_le_bytes());
    out.extend((2 * rate).to_le_bytes());
    out.extend([2, 0, 16, 0]);
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    for x in audio {
        out.extend(((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&out))
        .with_context(|| format!("write {}", path.display()))
}
