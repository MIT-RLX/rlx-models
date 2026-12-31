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

//! Earlybird, a predictive streaming recogniser of English
//! ([sahilmahendrakar/Earlybird-29M](https://huggingface.co/sahilmahendrakar/Earlybird-29M)):
//! 29M parameters in 17 MB, fine-tuned from Moonshine streaming tiny to write the word
//! being spoken in full, with a probability per word and a guess of the next two.
//!
//! ```text
//! 16 kHz PCM ─► 5 ms frames, normalised (host) ─► linear, 2 causal convs (50 Hz)
//!     ─► 6 layers of windowed attention ─► decoder with cross-attention, greedy
//! ```
//!
//! [`Earlybird::push`] takes live audio. Every 80 ms the encoder recomputes the few
//! frames the new audio can change, and the decoder checks the words that may still
//! change and what it guessed would follow.

#[cfg(not(target_family = "wasm"))]
pub mod cli;
mod config;
mod decoder;
mod encoder;
mod graph;
mod tokenizer;
mod weights;

use anyhow::{Result, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

pub use config::Config;
use decoder::{Decoder, Hypothesis, ROWS};
use encoder::{Encoder, EncoderState};
use tokenizer::Tokenizer;
use weights::Checkpoint;

pub const SAMPLE_RATE: usize = 16_000;
/// Samples between two updates (80 ms).
pub const STEP: usize = 1280;

/// Encoder frames per step, live and for whole recordings.
const LIVE_FRAMES: usize = 4;
const BULK_FRAMES: usize = 64;
/// Nothing is decoded before this much audio.
const MIN_SAMPLES: usize = SAMPLE_RATE * 24 / 100;
/// Tokens allowed per second of audio, and on top of that.
const TOKENS_PER_SECOND: f64 = 6.5;
const SPARE_TOKENS: usize = 4;
/// From this length on the model starts afresh at the next pause ...
const LONG: usize = 30 * SAMPLE_RATE;
/// (sooner in a stream whose words settle: the longer the transcript, the likelier a
/// late change of mind that settled words make worse)
const LONG_SETTLING: usize = 15 * SAMPLE_RATE;
/// ... and here without one: the model has positions for 81 s.
const LONGEST: usize = 75 * SAMPLE_RATE;
/// A pause: this many steps in a row under a tenth of the loudest step.
const PAUSE_STEPS: usize = 4;
const PAUSE_LEVEL: f32 = 0.1;

/// Default for [`Earlybird::set_fix_after`].
pub const FIX_AFTER: f32 = 6.0;
/// With words that settle, tokens unchanged for this long are checked again in turns,
/// one pass of the decoder every second update, and the rest at every update.
const FRESH: usize = SAMPLE_RATE;
/// Default for [`Earlybird::set_guess_words`].
pub const GUESS_WORDS: usize = 2;

/// A word and the probability the model gives it (the product over its tokens).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub confidence: f32,
    /// Later audio no longer changes it.
    pub fixed: bool,
}

/// The model with one live stream.
pub struct Earlybird {
    ck: Checkpoint,
    tokenizer: Tokenizer,
    cfg: Config,
    device: Device,
    live: Encoder,
    /// Compiled by the first [`Self::transcribe`].
    bulk: Option<Encoder>,
    decoder: Decoder,
    fix_after: Option<usize>,
    guess: usize,
    stream: Option<Stream>,
    shown: Vec<Word>,
    guessed: Vec<Word>,
}

/// Audio since the last fresh start, and the words before it.
struct Stream {
    /// Samples short of a step.
    rest: Vec<f32>,
    segment: Segment,
    before: Vec<Word>,
    before_text: String,
}

struct Segment {
    encoder: EncoderState,
    samples: usize,
    /// Encoder frames there are, silence frames included.
    frames: usize,
    hyp: Hypothesis,
    /// Per token of `hyp`, the samples heard when it last changed.
    since: Vec<usize>,
    /// Leading tokens that are settled, and where the checking in turns continues.
    fixed: usize,
    turn: usize,
    /// Whether the last update did some of that; the next one then does not.
    checked: bool,
    pause: Pause,
}

/// Where a long recording may be cut.
#[derive(Clone, Default)]
struct Pause {
    samples: usize,
    loudest: f32,
    quiet: usize,
}

impl Pause {
    /// Whether to cut after `step`, with at least `long` samples.
    fn after(&mut self, step: &[f32], long: usize) -> bool {
        self.samples += step.len();
        let level = (step.iter().map(|x| x * x).sum::<f32>() / step.len().max(1) as f32).sqrt();
        self.loudest = self.loudest.max(level);
        if level < PAUSE_LEVEL * self.loudest {
            self.quiet += 1;
        } else {
            self.quiet = 0;
        }
        self.samples >= LONGEST || (self.samples >= long && self.quiet >= PAUSE_STEPS)
    }
}

impl Segment {
    fn new(encoder: &Encoder) -> Self {
        Self {
            encoder: encoder.state(),
            samples: 0,
            frames: 0,
            hyp: Hypothesis::default(),
            since: Vec::new(),
            fixed: 0,
            turn: 0,
            checked: false,
            pause: Pause::default(),
        }
    }

    /// Tokens the transcript may have by now; `None` while it is too early to decode.
    fn budget(&self) -> Option<usize> {
        (self.samples >= MIN_SAMPLES && self.frames > 0).then(|| {
            (self.samples as f64 / SAMPLE_RATE as f64 * TOKENS_PER_SECOND) as usize + SPARE_TOKENS
        })
    }

    fn hear(
        &mut self,
        ck: &Checkpoint,
        encoder: &mut Encoder,
        decoder: &mut Decoder,
        pcm: &[f32],
    ) -> Result<()> {
        self.samples += pcm.len();
        let step = encoder.run(ck, &mut self.encoder, pcm)?;
        self.frames = step.total;
        decoder.hear(&step)
    }
}

impl Earlybird {
    /// From `config.json`, `tokenizer.json` and `earlybird.safetensors` (or a float
    /// `model.safetensors` of the same architecture).
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        rlx_core::validate_browser_capable_device("earlybird", device)?;
        let cfg = Config::from_json(&files.read_to_string("config.json")?)?;
        let tokenizer = Tokenizer::from_json(&files.read_to_string("tokenizer.json")?, cfg.vocab)?;
        let ck = Checkpoint::open(files, &cfg)?;
        Ok(Self {
            live: Encoder::new(&ck, &cfg, LIVE_FRAMES, device)?,
            bulk: None,
            decoder: Decoder::new(&ck, &cfg, device)?,
            ck,
            tokenizer,
            cfg,
            device,
            fix_after: Some(samples(FIX_AFTER)),
            guess: GUESS_WORDS,
            stream: None,
            shown: Vec::new(),
            guessed: Vec::new(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Seconds of audio a word of a live transcript has to go unchanged to be settled;
    /// settled words are kept as they are, and words unchanged for a second are checked
    /// again in turns. `None`: words never settle before the end and every update checks
    /// all of them, as in the reference's `earlybird.py`, at a cost that grows with the
    /// transcript.
    pub fn set_fix_after(&mut self, seconds: Option<f32>) {
        self.fix_after = seconds.map(samples);
    }

    /// How many words to guess beyond what was said, 0 for none.
    pub fn set_guess_words(&mut self, words: usize) {
        self.guess = words;
    }

    /// A whole recording, 16 kHz mono. Refused while a stream is in progress.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        ensure!(
            self.stream.is_none(),
            "earlybird: a stream is in progress, finish it first"
        );
        let pcm = &pcm.iter().map(|&v| finite(v)).collect::<Vec<_>>()[..];
        let mut texts = Vec::new();
        self.shown.clear();
        self.guessed.clear();
        let (mut from, mut pause) = (0, Pause::default());
        let mut at = 0;
        while at < pcm.len() {
            let end = (at + STEP).min(pcm.len());
            let cut = pause.after(&pcm[at..end], LONG);
            at = end;
            if cut || at == pcm.len() {
                let hyp = self.whole(&pcm[from..at])?;
                let text = self.tokenizer.decode(&hyp.tokens);
                if !text.trim().is_empty() {
                    texts.push(text.trim().to_string());
                }
                self.shown
                    .extend(words(&self.tokenizer, &hyp.tokens, &hyp.probs, usize::MAX));
                (from, pause) = (at, Pause::default());
            }
        }
        Ok(texts.join(" "))
    }

    fn whole(&mut self, pcm: &[f32]) -> Result<Hypothesis> {
        let encoder = match &mut self.bulk {
            Some(e) => e,
            None => {
                let e = Encoder::new(&self.ck, &self.cfg, BULK_FRAMES, self.device)?;
                self.bulk.insert(e)
            }
        };
        self.decoder.likely = false;
        let mut s = Segment::new(encoder);
        for chunk in pcm.chunks(encoder.samples()) {
            if chunk.len() < self.cfg.frame_len {
                s.samples += chunk.len();
                continue;
            }
            s.hear(&self.ck, encoder, &mut self.decoder, chunk)?;
        }
        if let Some(max) = s.budget() {
            let tok = &self.tokenizer;
            self.decoder
                .decode(&self.ck, &mut s.hyp, 0, s.frames, max, 0, |t| {
                    tok.starts_word(t)
                })?;
        }
        Ok(s.hyp)
    }

    /// The next piece of a live stream, of any length: the text that no longer changes
    /// and the rest so far, which follows it directly (a space in between is part of the
    /// rest). The text is updated for every whole 80 ms received, once per call.
    pub fn push(&mut self, pcm: &[f32]) -> Result<(String, String)> {
        let mut stream = self.take_stream();
        let result = self.advance(&mut stream, pcm);
        let text = self.show(&stream);
        self.stream = Some(stream);
        result?;
        Ok(text)
    }

    fn take_stream(&mut self) -> Stream {
        self.stream.take().unwrap_or_else(|| Stream {
            rest: Vec::new(),
            segment: Segment::new(&self.live),
            before: Vec::new(),
            before_text: String::new(),
        })
    }

    fn advance(&mut self, stream: &mut Stream, pcm: &[f32]) -> Result<()> {
        stream.rest.extend(pcm.iter().map(|&v| finite(v)));
        let long = if self.fix_after.is_some() {
            LONG_SETTLING
        } else {
            LONG
        };
        let ready = stream.rest.len() / STEP * STEP;
        let audio: Vec<f32> = stream.rest.drain(..ready).collect();
        let last = (ready / STEP).saturating_sub(1);
        for (i, step) in audio.chunks_exact(STEP).enumerate() {
            let s = &mut stream.segment;
            s.hear(&self.ck, &mut self.live, &mut self.decoder, step)?;
            let cut = s.pause.after(step, long);
            if cut || i == last {
                self.update(s, cut)?;
            }
            if cut {
                self.close(stream);
            }
        }
        Ok(())
    }

    /// Decode what the segment's audio says now; `end`: for the last time.
    fn update(&mut self, s: &mut Segment, end: bool) -> Result<()> {
        let Some(max) = s.budget() else {
            return Ok(());
        };
        let tok = &self.tokenizer;
        let before = s.hyp.tokens.clone();
        self.decoder.likely = self.fix_after.is_some() && !end;
        let mut from = s.fixed;
        if end {
            for at in (0..s.fixed).step_by(ROWS) {
                self.decoder
                    .check(&self.ck, &mut s.hyp, s.fixed, s.frames, at..s.fixed)?;
            }
        } else if self.fix_after.is_some() {
            let old = |t: &&usize| **t + FRESH <= s.samples;
            let fresh = s.since.iter().take_while(old).count().max(s.fixed);
            if s.turn >= fresh {
                s.turn = 0;
            }
            // A short transcript fits into one pass as a whole.
            let short = s.fixed == 0 && s.hyp.tokens.len() + s.hyp.guess.len() < ROWS;
            if fresh > 0 && !short && s.checked {
                s.checked = false;
                from = fresh;
            } else if fresh > 0 && !short {
                s.checked = true;
                let rows = s.turn..fresh;
                let wrong = self
                    .decoder
                    .check(&self.ck, &mut s.hyp, s.fixed, s.frames, rows)?;
                s.turn += ROWS;
                from = wrong.unwrap_or(fresh);
            }
        }
        let guess = if end { 0 } else { self.guess };
        self.decoder
            .decode(&self.ck, &mut s.hyp, from, s.frames, max, guess, |t| {
                tok.starts_word(t)
            })?;
        let tokens = &s.hyp.tokens;
        let same = before
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count();
        s.since.truncate(same);
        s.since.resize(tokens.len(), s.samples);
        if let Some(wait) = self.fix_after {
            let old = s
                .since
                .iter()
                .take_while(|t| s.samples - **t >= wait)
                .count();
            // Whole words only, and never the last one.
            let settled = (0..tokens.len())
                .rev()
                .find(|&i| i <= old && tok.starts_word(tokens[i]));
            s.fixed = s.fixed.max(settled.unwrap_or(0));
        }
        Ok(())
    }

    /// Settle the segment's text and start a fresh one.
    fn close(&mut self, stream: &mut Stream) {
        let s = std::mem::replace(&mut stream.segment, Segment::new(&self.live));
        let text = self.tokenizer.decode(&s.hyp.tokens);
        if !text.trim().is_empty() {
            if !stream.before_text.is_empty() {
                stream.before_text.push(' ');
            }
            stream.before_text.push_str(text.trim());
        }
        let all = words(&self.tokenizer, &s.hyp.tokens, &s.hyp.probs, usize::MAX);
        stream.before.extend(all);
    }

    /// Fill `words` and `guess`; the text in its two parts.
    fn show(&mut self, stream: &Stream) -> (String, String) {
        let (h, settled) = (&stream.segment.hyp, stream.segment.fixed);
        let tok = &self.tokenizer;
        self.shown.clone_from(&stream.before);
        self.shown.extend(words(tok, &h.tokens, &h.probs, settled));
        self.guessed = words(tok, &h.guess, &h.guess_probs, 0);
        let text = |ids: &[u32], first: bool| {
            let t = tok.decode(ids);
            let t = if first { t.trim_start() } else { &t };
            let gap = first && !t.is_empty() && !stream.before_text.is_empty();
            if gap { format!(" {t}") } else { t.to_string() }
        };
        let mut fixed = stream.before_text.clone();
        fixed.push_str(&text(&h.tokens[..settled], true));
        let rest = text(&h.tokens[settled..], settled == 0);
        (fixed, rest.trim_end().to_string())
    }

    /// End the stream: its final text. The next [`Self::push`] starts another.
    pub fn finish(&mut self) -> Result<String> {
        let mut stream = self.take_stream();
        let rest = std::mem::take(&mut stream.rest);
        if !rest.is_empty() {
            let s = &mut stream.segment;
            if rest.len() < self.cfg.frame_len {
                s.samples += rest.len();
            } else {
                s.hear(&self.ck, &mut self.live, &mut self.decoder, &rest)?;
            }
        }
        if !rest.is_empty() || self.fix_after.is_some() {
            self.update(&mut stream.segment, true)?;
        }
        self.close(&mut stream);
        self.show(&stream);
        Ok(stream.before_text)
    }

    /// The words of the last [`Self::push`], [`Self::finish`] or [`Self::transcribe`],
    /// the one still being spoken included.
    pub fn words(&self) -> &[Word] {
        &self.shown
    }

    /// The words expected after those, as of the last [`Self::push`].
    pub fn guess(&self) -> &[Word] {
        &self.guessed
    }
}

/// One NaN or infinite sample would spread to everything heard after it.
fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn samples(seconds: f32) -> usize {
    (seconds.max(0.0) * SAMPLE_RATE as f32) as usize
}

/// Tokens grouped into words; those that begin before token `fixed` are marked so.
fn words(tok: &Tokenizer, ids: &[u32], probs: &[f32], fixed: usize) -> Vec<Word> {
    let mut out = Vec::new();
    let mut from = 0;
    for i in 1..=ids.len() {
        if i < ids.len() && !tok.starts_word(ids[i]) {
            continue;
        }
        let text = tok.decode(&ids[from..i]);
        if !text.trim().is_empty() {
            let p: f64 = probs[from..i].iter().map(|p| f64::from(*p)).product();
            out.push(Word {
                text: text.trim().to_string(),
                confidence: p as f32,
                fixed: from < fixed,
            });
        }
        from = i;
    }
    out
}

#[cfg(test)]
mod tests;
