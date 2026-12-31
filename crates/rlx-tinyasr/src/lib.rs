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

//! TinyASR on RLX: speech recognition for 75 languages in packs of about 30 MB, for browsers
//! and phones.
//!
//! Port of [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
//! (runtime: github.com/dkaraush/tinyasr), GPL-3.0. A pack holds one to several languages:
//!
//! ```text
//!  16 kHz PCM ─► 80 log-mel bins ─► 3 convolutions + ConvNeXt (50 Hz)
//!      ─► Zapformer, or Zipformer2 in the older packs ─► 25 Hz
//!      ─► transducer: decoder over the last tokens (+ LSTM) ─► joiner ─► tokens (+ durations)
//!      ─► words with punctuation, capitals and times
//! ```
//!
//! A finished recording gets the full-context encoder and beam search, sentence by sentence. A
//! live stream decodes the open sentence again with full context as it grows. Before the first
//! of these passes, and after it if the device is fast enough for both ([`Pace`]), a chunked
//! pass gives the newest words.

mod fbank;
mod model;
mod net;
mod onnx;
mod pack;
mod recording;
mod session;
mod text;
mod vad;

#[cfg(not(target_family = "wasm"))]
pub mod cli;

use anyhow::{Result, bail, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use model::Model;
use pack::Pack;
use recording::Transcription;
use session::Session;
use vad::Vad;

/// Samples a second.
pub const SAMPLE_RATE: usize = 16_000;
/// Beam width of the full-context pass.
pub const DEFAULT_BEAM: usize = 4;
/// A clock in seconds.
pub type Clock = std::sync::Arc<dyn Fn() -> f64 + Send + Sync>;

/// How often a live stream decodes its open sentence again: a slow device does less often.
/// Where that takes more than 0.45 of the audio's length, the chunked pass for the newest words
/// stops for the rest of the stream, as it does with the default.
#[derive(Clone)]
pub struct Pace {
    /// Measures what a re-decode needs.
    pub clock: Option<Clock>,
    /// Without a clock, a re-decode is taken to need this part of its audio's length, so that
    /// results repeat.
    pub rtf: f32,
    /// Half as many re-decodes, greedy within a sentence, and one end-of-turn check a pause.
    pub low_cpu: bool,
}

impl Default for Pace {
    /// To save CPU, taking a re-decode to need half of real time. The authors' own default is
    /// 0.1 without `low_cpu`, for kernels several times faster than RLX's.
    fn default() -> Pace {
        Pace {
            clock: None,
            rtf: 0.5,
            low_cpu: true,
        }
    }
}

/// A recognised word with its times in seconds from the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
    /// Written without a space before it (a Chinese character, a Khmer syllable).
    pub join: bool,
}

/// What a live stream reports, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Final words, after all earlier ones.
    Commit(Vec<Word>),
    /// The words that are not final yet, in place of the last `Partial`: `open` from the
    /// full-context pass, `tail` after them from the streaming pass.
    Partial { open: Vec<Word>, tail: Vec<Word> },
    /// The end-of-turn head at a pause: the time and P(the speaker has finished).
    Eou { at: f32, p: f32 },
}

/// Words as text.
pub fn join(words: &[Word]) -> String {
    let mut s = String::new();
    push_words(&mut s, words);
    s
}

fn push_words(s: &mut String, words: &[Word]) {
    for w in words {
        if !w.join && !s.is_empty() {
            s.push(' ');
        }
        s.push_str(&w.text);
    }
}

pub(crate) struct Models {
    asr: Model,
    vad: Vad,
}

impl Models {
    /// The full-context tokens of `x`.
    fn full(&mut self, x: &[f32], lang: usize, beam: usize) -> Result<Vec<model::Token>> {
        match self.asr.encode(x, lang)? {
            Some(e) => self.asr.search(&e, lang, beam),
            None => Ok(vec![]),
        }
    }

    /// P(the speaker has finished) at the end of `turn`; none without the head or for a turn
    /// too short to decode.
    fn eou(&mut self, turn: &[f32], lang: usize) -> Result<Option<f32>> {
        if !self.asr.has_head() {
            return Ok(None);
        }
        match self.asr.encode(turn, lang)? {
            Some(e) => self.asr.finished(&e, lang),
            None => Ok(None),
        }
    }
}

/// A live stream.
struct Live {
    session: Session,
    fixed: Vec<Word>,
    tentative: Vec<Word>,
}

/// The recogniser: a language pack and Silero VAD.
pub struct TinyAsr {
    models: Models,
    lang: usize,
    beam: usize,
    pace: Pace,
    live: Option<Live>,
}

impl TinyAsr {
    /// Opens a pack (`*.tzf.gz` or `*.tzf`) or a float32 checkpoint (`config.json`,
    /// `tokens.json`, `model.safetensors`), with `silero_vad.onnx.gz` (or `.onnx`) beside it.
    /// Without the latter everything counts as speech: sentences then end only where the model
    /// writes a mark or after 20 s. A file `language.txt` names the language to start with,
    /// else it is the pack's first.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        rlx_core::validate_browser_capable_device("tinyasr", device)?;
        let asr = Model::new(Pack::open(files)?, device)?;
        let vad = Vad::open(files, &asr.target())?;
        let mut t = TinyAsr::new(asr, vad);
        if files.exists("language.txt") {
            t.set_language(files.read_to_string("language.txt")?.trim())?;
        }
        Ok(t)
    }

    fn new(asr: Model, vad: Vad) -> TinyAsr {
        TinyAsr {
            models: Models { asr, vad },
            lang: 0,
            beam: DEFAULT_BEAM,
            pace: Pace::default(),
            live: None,
        }
    }

    /// The pack's languages, by code.
    pub fn languages(&self) -> Vec<&str> {
        self.models
            .asr
            .langs
            .iter()
            .map(|l| l.code.as_str())
            .collect()
    }

    /// The language it recognises; the models take exactly one at a time.
    pub fn language(&self) -> &str {
        &self.models.asr.langs[self.lang].code
    }

    /// Recognise in `code`, one of [`Self::languages`] (any case, `_` or `-`) or a plain code
    /// whose first variant is taken (`uz` for `uz-Latn`).
    pub fn set_language(&mut self, code: &str) -> Result<()> {
        ensure!(self.live.is_none(), "tinyasr: finish the stream first");
        let plain = |s: &str| s.to_lowercase().replace('_', "-");
        let want = plain(code.trim());
        let langs = self.languages();
        let exact = langs.iter().position(|c| plain(c) == want);
        let k = exact.or_else(|| {
            langs
                .iter()
                .position(|c| plain(c).split('-').next() == Some(&want))
        });
        match k {
            Some(k) => {
                self.lang = k;
                Ok(())
            }
            None => bail!(
                "tinyasr: this pack has no language {code:?}, only {}",
                langs.join(", ")
            ),
        }
    }

    /// Beam width of the full-context pass (1: greedy, the fastest).
    pub fn set_beam(&mut self, beam: usize) {
        self.beam = beam.max(1);
    }

    /// How the streams from the next one on spend their time.
    pub fn set_pace(&mut self, pace: Pace) {
        self.pace = pace;
    }

    /// Whether Silero VAD was with the files.
    pub fn has_vad(&self) -> bool {
        self.models.vad.listens()
    }

    /// The text of a whole recording, 16 kHz mono. A stream in progress is not touched.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        Ok(join(&self.transcribe_words(pcm)?))
    }

    /// The words of a whole recording with their times.
    pub fn transcribe_words(&mut self, pcm: &[f32]) -> Result<Vec<Word>> {
        let mut t = Transcription::new(&self.models, self.lang, self.beam);
        t.push(pcm);
        t.finish();
        let mut out = Vec::new();
        while let Some(piece) = t.next(&mut self.models)? {
            out.extend(piece);
        }
        Ok(out)
    }

    /// The next audio of a live stream, any length: (text that stays, the current guess at what
    /// follows).
    pub fn push(&mut self, pcm: &[f32]) -> Result<(String, String)> {
        self.push_events(pcm)?;
        Ok(self.live_text())
    }

    /// [`Self::push`], reporting what changed.
    pub fn push_events(&mut self, pcm: &[f32]) -> Result<Vec<Event>> {
        if self.live.is_none() {
            let pace = self.pace.clone();
            let session = Session::new(&mut self.models, self.lang, self.beam, pace)?;
            self.live = Some(Live {
                session,
                fixed: vec![],
                tentative: vec![],
            });
        }
        let live = self.live.as_mut().expect("just made");
        let events = live.session.push(&mut self.models, pcm)?;
        live.take(&events);
        Ok(events)
    }

    fn live_text(&self) -> (String, String) {
        let Some(l) = &self.live else {
            return Default::default();
        };
        let mut rest = join(&l.tentative);
        if !l.fixed.is_empty() && l.tentative.first().is_some_and(|w| !w.join) {
            rest.insert(0, ' ');
        }
        (join(&l.fixed), rest)
    }

    /// Ends the stream: its whole text. The next [`Self::push`] starts another.
    pub fn finish(&mut self) -> Result<String> {
        Ok(join(&self.finish_words()?))
    }

    /// [`Self::finish`], with the words' times.
    pub fn finish_words(&mut self) -> Result<Vec<Word>> {
        Ok(self.finish_events()?.0)
    }

    /// [`Self::finish_words`], and what changed since the last push.
    pub fn finish_events(&mut self) -> Result<(Vec<Word>, Vec<Event>)> {
        let Some(mut live) = self.live.take() else {
            return Ok(Default::default());
        };
        let events = live.session.finish(&mut self.models)?;
        live.take(&events);
        Ok((live.fixed, events))
    }
}

impl Live {
    fn take(&mut self, events: &[Event]) {
        for e in events {
            match e {
                Event::Commit(w) => {
                    self.fixed.extend(w.iter().cloned());
                    self.tentative.clear();
                }
                Event::Partial { open, tail } => {
                    self.tentative = open.iter().chain(tail).cloned().collect();
                }
                Event::Eou { .. } => {}
            }
        }
    }
}
