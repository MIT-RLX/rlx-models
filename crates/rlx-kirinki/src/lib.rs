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

//! Kirinki-110M English dictation: speech recognition with punctuation and clean-up on RLX.
//!
//! Three steps, as published by Feanor Labs: a FastConformer with a transducer writes what was
//! said, a small ELECTRA tagger takes out fillers and corrected phrases, and rules write numbers,
//! times and amounts in digits.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! use rlx_kirinki::{Device, Kirinki, Style};
//! use rlx_core::AssetSource;
//!
//! let mut asr = Kirinki::from_source(&AssetSource::from_path("kirinki"), Device::Cpu)?;
//! let pcm = vec![0.0; 16_000]; // 16 kHz mono
//! println!("{}", asr.transcribe(&pcm)?);
//! asr.set_style(Style::Raw)?; // word for word
//! println!("{}", asr.transcribe(&pcm)?);
//! # Ok(())
//! # }
//! ```

mod asr;
mod edit;
mod graph;
mod itn;
mod live;
mod mel;
mod onnx;
mod re;
#[cfg(test)]
mod tests;
mod weights;

#[cfg(not(target_family = "wasm"))]
pub mod cli;

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
pub use rlx_runtime::Device;

pub use crate::itn::format_numbers;
pub use crate::weights::Weights;

use crate::asr::{Encoded, Model, Token};
use crate::edit::Tagger;
use crate::graph::Target;
use crate::live::{Ear, Live};

/// Samples a second.
pub const SAMPLE_RATE: usize = 16_000;

/// How the text is finished.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Style {
    /// As recognised, with every "um" and every "seven, no, eight".
    Raw,
    /// As recognised, numbers in digits.
    Numbers,
    /// Without fillers and corrected phrases, numbers in digits.
    #[default]
    Clean,
}

/// Which weights to use and how.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// One kind of files; else the first that is there, in the order of [`Weights`].
    pub weights: Option<Weights>,
    /// Round matrices to int8 for the graphs: smaller and faster than f32.
    pub int8: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            weights: None,
            int8: true,
        }
    }
}

/// A recognised word, its times in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
}

pub struct Kirinki {
    all: Parts,
    weights: Weights,
    live: Option<Live>,
    pace: f32,
}

/// The networks and what they are asked for.
struct Parts {
    asr: Model,
    pieces: Vec<String>,
    tagger: Option<Tagger>,
    style: Style,
}

impl Ear for Parts {
    fn hear(&mut self, pcm: &[f32]) -> Result<Vec<Word>> {
        let e = self.asr.encode(pcm)?;
        Ok(words(&self.pieces, &self.asr.search(&e)?))
    }

    fn cleans(&self) -> bool {
        self.style == Style::Clean
    }

    fn finish(&mut self, text: &str) -> Result<String> {
        Ok(match (self.style, &mut self.tagger) {
            (Style::Raw, _) => text.to_string(),
            (Style::Clean, Some(t)) => format_numbers(&t.edit(text)?),
            _ => format_numbers(text),
        })
    }
}

fn join(words: &[Word]) -> String {
    let w: Vec<&str> = words.iter().map(|w| &w.text[..]).collect();
    w.join(" ")
}

/// Pieces to words.
fn words(pieces: &[String], tokens: &[Token]) -> Vec<Word> {
    let time = |f: usize| (f * asr::FRAME) as f32 / SAMPLE_RATE as f32;
    let mut out: Vec<Word> = vec![];
    for t in tokens {
        let p = &pieces[t.id];
        let (first, p) = match p.strip_prefix('▁') {
            Some(p) => (true, p),
            None => (false, &p[..]),
        };
        match out.last_mut() {
            Some(w) if !first => {
                w.text += p;
                w.end = time(t.end);
            }
            _ => out.push(Word {
                text: p.to_string(),
                start: time(t.frame),
                end: time(t.end),
            }),
        }
    }
    out.retain(|w| !w.text.is_empty());
    out
}

impl Kirinki {
    /// Reads the published files (see the README) from a directory or from memory.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        Kirinki::with_options(files, device, Options::default())
    }

    pub fn with_options(files: &AssetSource, device: Device, options: Options) -> Result<Self> {
        rlx_core::validate_browser_capable_device("kirinki", device)?;
        let kind = weights::recognizer(files, options.weights)?;
        let (t, pieces) = weights::open_recognizer(files, kind, options.int8, asr::MAX_FRAMES)?;
        let asr = Model::load(t, pieces.len(), Target::new(device))
            .with_context(|| format!("kirinki: the recognizer ({kind:?})"))?;
        let tagger = match weights::tagger(files, kind)? {
            Some(k) => {
                let t = weights::open_tagger(files, k, options.int8)?;
                let t = Tagger::load(t, files, Target::new(device));
                Some(t.with_context(|| format!("kirinki: the tagger ({k:?})"))?)
            }
            None => None,
        };
        let style = match tagger {
            Some(_) => Style::Clean,
            None => Style::Numbers,
        };
        let all = Parts {
            asr,
            pieces,
            tagger,
            style,
        };
        Ok(Kirinki {
            all,
            weights: kind,
            live: None,
            pace: live::PACE,
        })
    }

    /// The recognizer's files.
    pub fn weights(&self) -> Weights {
        self.weights
    }

    pub fn style(&self) -> Style {
        self.all.style
    }

    /// How text is finished from now on. The default is [`Style::Clean`], without the tagger's
    /// files [`Style::Numbers`].
    pub fn set_style(&mut self, style: Style) -> Result<()> {
        ensure!(
            style != Style::Clean || self.all.tagger.is_some(),
            "kirinki: clean-up needs the KirinkiEdit files"
        );
        self.all.style = style;
        self.live.iter_mut().for_each(Live::restyle);
        Ok(())
    }

    /// Clean-up on ([`Style::Clean`]) or off ([`Style::Raw`]).
    pub fn set_clean(&mut self, on: bool) -> Result<()> {
        self.set_style(if on { Style::Clean } else { Style::Raw })
    }

    /// How sure the tagger must be to delete a word, 0 to 1 (published: 0.65).
    pub fn set_threshold(&mut self, p: f64) -> Result<()> {
        ensure!((0.0..=1.0).contains(&p), "kirinki: a probability of {p}");
        if let Some(t) = &mut self.all.tagger {
            t.threshold = p;
        }
        self.live.iter_mut().for_each(Live::restyle);
        Ok(())
    }

    /// How often a live stream listens again, for the streams that begin after this: after new
    /// audio of this part of what the network then computes, at least 0.48 s. A device that needs
    /// 0.1 s for a second of audio spends at pace 0.4 about a quarter of its time. The default is
    /// 0.125, in a browser 0.6.
    pub fn set_pace(&mut self, part: f32) -> Result<()> {
        ensure!((0.01..=1.0).contains(&part), "kirinki: a pace of {part}");
        self.pace = part;
        Ok(())
    }

    /// A whole recording, 16 kHz mono.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        let raw = self.transcribe_raw(pcm)?;
        self.finish_text(&raw)
    }

    /// The words as they were said, whatever the style.
    pub fn transcribe_raw(&mut self, pcm: &[f32]) -> Result<String> {
        Ok(join(&self.transcribe_words(pcm)?))
    }

    /// The words as they were said, with times.
    pub fn transcribe_words(&mut self, pcm: &[f32]) -> Result<Vec<Word>> {
        self.windows(pcm, Model::search)
    }

    /// The words of the CTC head, which only the `.nemo` checkpoint has. It has no part in the
    /// default text.
    pub fn transcribe_ctc(&mut self, pcm: &[f32]) -> Result<Vec<Word>> {
        self.windows(pcm, Model::ctc_search)
    }

    /// Any text finished in the current style.
    pub fn finish_text(&mut self, raw: &str) -> Result<String> {
        self.all.finish(raw)
    }

    /// Up to 15 s at once. A longer recording is cut between two words, where the gap is widest,
    /// and each part heard with 1.2 s of what is before it.
    fn windows(
        &mut self,
        pcm: &[f32],
        search: impl Fn(&mut Model, &Encoded) -> Result<Vec<Token>>,
    ) -> Result<Vec<Word>> {
        check(pcm)?;
        let Parts { asr, pieces, .. } = &mut self.all;
        live::recording(pcm, |x| {
            let e = asr.encode(x)?;
            Ok(words(pieces, &search(asr, &e)?))
        })
    }

    /// The next piece of a live stream: (settled text, tentative rest). The settled text is all
    /// of the stream's and only grows; the rest begins with a space if one belongs there.
    pub fn push(&mut self, pcm: &[f32]) -> Result<(String, String)> {
        check(pcm)?;
        let live = self.live.get_or_insert_with(|| Live::new(self.pace));
        live.push(&mut self.all, pcm)?;
        Ok(live.text())
    }

    /// The live stream's words so far as they were said.
    pub fn live_raw(&self) -> String {
        self.live.as_ref().map_or(String::new(), Live::raw)
    }

    /// End the stream: its final text. The next [`Self::push`] begins another. After an error the
    /// stream is still there: call this again, or [`Self::reset`] to give it up.
    pub fn finish(&mut self) -> Result<String> {
        if let Some(live) = &mut self.live {
            live.finish(&mut self.all)?;
        }
        Ok(self.live.take().map_or(String::new(), Live::into_text))
    }

    /// Drops the live stream and its text.
    pub fn reset(&mut self) {
        self.live = None;
    }
}

fn check(pcm: &[f32]) -> Result<()> {
    let bad = pcm.iter().position(|x| !(x.abs() <= 1e6));
    ensure!(
        bad.is_none(),
        "kirinki: sample {} is not a usable number",
        bad.unwrap_or(0)
    );
    Ok(())
}
