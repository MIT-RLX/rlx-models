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

//! miskal on RLX: English (and Turkish) speech recognition in 5.9 MB, for browsers and phones.
//!
//! Port of [freyavoiceai/miskal](https://github.com/freyavoiceai/miskal) (Apache-2.0, Copyright
//! Freya, Inc.), whose network, containers and search this follows:
//!
//! ```text
//!  16 kHz PCM ─► 80 log-mel bins ─► 3 convolutions (12.5 Hz) ─► block
//!      ─► 8 times the same 2 blocks, each told what the CTC head hears so far ─► block
//!      ─► transducer that sees the last 2 tokens (+ language model) ─► beam search
//!      ─► every proposal scored again over all alignments ─► lowercase words
//! ```
//!
//! Weights are ternary, 3-bit and 4-bit integers, entropy-coded in the file and kept in 2 and 4
//! bits in memory. The model hears whole utterances: a live stream decodes its open part again
//! as it grows and settles it at pauses.

mod config;
mod container;
mod ints;
mod mel;
mod model;
mod net;
mod search;
mod stream;
#[cfg(test)]
mod tests;
mod text;
mod zstd;

#[cfg(not(target_family = "wasm"))]
pub mod cli;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use model::{Ints, Model};
use search::power;
use stream::Stream;
use text::Pieces;

/// Samples a second.
pub const SAMPLE_RATE: usize = 16_000;

/// How text is found.
#[derive(Clone, Debug, PartialEq)]
pub struct Decoding {
    /// Hypotheses kept; 1 is greedy, which reads the sound once and uses none of the weights
    /// below but `blank_bias`.
    pub beam: usize,
    /// Turns of the encoder's loop: 2 to 8 in training.
    pub loops: usize,
    /// Added to the score of writing nothing.
    pub blank_bias: f32,
    /// Weight of the CTC head where proposals are scored again.
    pub ctc_weight: f32,
    /// Weight of the language model beside the recogniser, if there is one.
    pub lm_weight: f32,
    /// Added for every token.
    pub bonus: f32,
    /// The sound is read once for each, with that many zeros before it.
    pub offsets: Vec<usize>,
}

impl Decoding {
    /// The authors' settings, but for a single reading of the sound.
    fn preset(english: bool, lm: bool) -> Decoding {
        let (blank_bias, ctc_weight) = if english { (-0.5, 0.5) } else { (0.0, 0.2) };
        let (lm_weight, bonus) = match english && lm {
            true => (0.3, 1.0),
            false => (0.0, 0.0),
        };
        Decoding {
            beam: 8,
            loops: 8,
            blank_bias,
            ctc_weight,
            lm_weight,
            bonus,
            offsets: vec![0],
        }
    }

    /// The same in three readings, as for the authors' scores: up to three times the work.
    pub fn thorough(mut self) -> Decoding {
        self.offsets = vec![0, 427, 853];
        self
    }

    /// The same without search, in a single reading.
    pub fn greedy(mut self) -> Decoding {
        self.beam = 1;
        // the bias is for the search
        self.blank_bias = 0.0;
        self.offsets = vec![0];
        self
    }
}

/// The recogniser.
pub struct Miskal {
    model: Model,
    pieces: Pieces,
    decoding: Decoding,
    live: Decoding,
    stream: Option<Stream>,
}

/// The one file `config.json` names under `key`, or the first with one of the endings.
fn find(
    files: &AssetSource,
    config: &serde_json::Value,
    key: &str,
    endings: &[&str],
) -> Result<Option<String>> {
    if let Some(n) = config[key].as_str()
        && files.exists(n)
    {
        return Ok(Some(n.to_string()));
    }
    let mut names = files.names()?;
    names.sort();
    let first = |e: &&str| names.iter().find(|n| n.ends_with(*e)).cloned();
    Ok(endings.iter().find_map(first))
}

impl Miskal {
    /// Opens `config.json` and what it names: the weights (`*.fry` or `*.lct2`), the
    /// SentencePiece model (`*.model`) and, if it is there, the language model (`*.tlm`).
    /// Files are found by their endings if `config.json` is missing or names others. If it does
    /// not give the language, a `*.tlm` or a weight file named `*-en*` means English.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        rlx_core::validate_browser_capable_device("miskal", device)?;
        Self::open(files, device, Ints::best(device))
    }

    fn open(files: &AssetSource, device: Device, ints: Ints) -> Result<Self> {
        let config: serde_json::Value = match files.exists("config.json") {
            true => serde_json::from_str(&files.read_to_string("config.json")?)
                .context("miskal: config.json")?,
            false => serde_json::Value::Null,
        };
        if let Some(t) = config["model_type"].as_str() {
            ensure!(t == "miskal", "miskal: config.json is for {t}");
        }
        let name = find(files, &config, "model", &[".fry", ".lct2"])?;
        let name = name.context("miskal: no weights (*.fry or *.lct2)")?;
        let lm = find(files, &config, "optional_language_model", &[".tlm"])?;
        let lm = lm.map(|n| files.read(&n)).transpose()?;
        let model = Model::new(&files.read(&name)?, lm.as_deref(), device, ints)
            .with_context(|| format!("miskal: {name}"))?;
        let spm = find(files, &config, "tokenizer", &[".model"])?;
        let spm = spm.context("miskal: no SentencePiece model (*.model)")?;
        let pieces = Pieces::parse(&files.read(&spm)?).with_context(|| format!("miskal: {spm}"))?;
        ensure!(
            pieces.len() == model.cfg.vocab,
            "miskal: {spm} has {} pieces, the recogniser {}",
            pieces.len(),
            model.cfg.vocab
        );
        let english = match config["language"].as_str() {
            Some(l) => l == "en",
            // of the published models only the English one has its language model beside it
            None => lm.is_some() || name.contains("-en"),
        };
        let decoding = Decoding::preset(english, lm.is_some());
        Ok(Miskal {
            live: decoding.clone(),
            model,
            pieces,
            decoding,
            stream: None,
        })
    }

    /// Whether a language model was with the files.
    pub fn has_language_model(&self) -> bool {
        self.model.lms[model::OUTER].is_some()
    }

    /// How recordings are decoded.
    pub fn decoding(&self) -> &Decoding {
        &self.decoding
    }

    pub fn set_decoding(&mut self, d: Decoding) {
        self.decoding = d;
    }

    /// How live streams decode what settles.
    pub fn live_decoding(&self) -> &Decoding {
        &self.live
    }

    pub fn set_live_decoding(&mut self, d: Decoding) {
        self.live = d;
    }

    /// The text of a whole recording, 16 kHz mono; none for one without speech. More than 40 s
    /// are cut where it is quietest. A stream in progress is not touched.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        check(pcm)?;
        hear(&mut self.model, &self.pieces, pcm, &self.decoding)
    }

    /// The next audio of a live stream, any length: (text that stays, the current guess at what
    /// follows).
    pub fn push(&mut self, pcm: &[f32]) -> Result<(String, String)> {
        check(pcm)?;
        let s = self.stream.get_or_insert_with(Stream::new);
        let (model, pieces, live) = (&mut self.model, &self.pieces, &self.live);
        let mut guess = live.clone().greedy();
        guess.loops = guess.loops.min(4);
        s.push(pcm, |x, last| {
            hear(model, pieces, x, if last { live } else { &guess })
        })?;
        Ok(s.text())
    }

    /// Ends the stream: its whole text. The next [`Self::push`] starts another, also after an
    /// error, when what the last push returned is all there is.
    pub fn finish(&mut self) -> Result<String> {
        let Some(s) = self.stream.take() else {
            return Ok(String::new());
        };
        s.finish(|x| hear(&mut self.model, &self.pieces, x, &self.live))
    }
}

fn check(pcm: &[f32]) -> Result<()> {
    if let Some(i) = pcm.iter().position(|x| !x.is_finite()) {
        bail!("miskal: sample {i} is {}", pcm[i]);
    }
    Ok(())
}

fn append(text: &mut String, more: &str) {
    if !text.is_empty() && !more.is_empty() {
        text.push(' ');
    }
    text.push_str(more);
}

/// The middle of the quietest 100 ms between two samples.
fn quietest(x: &[f32], from: usize, to: usize) -> usize {
    let n = SAMPLE_RATE / 10;
    let mut best = (f64::INFINITY, from);
    for (i, f) in x[from..to].chunks_exact(n).enumerate() {
        let p = power(f);
        if p < best.0 {
            best = (p, from + i * n + n / 2);
        }
    }
    best.1
}

/// The text of a sound, cut where it is quietest after at most 40 s, or less if the model's
/// frames are shorter than the published ones.
fn hear(m: &mut Model, pieces: &Pieces, pcm: &[f32], d: &Decoding) -> Result<String> {
    let ahead = d.offsets.iter().copied().max().unwrap_or(0);
    let most = m.longest().saturating_sub(ahead);
    let most = most.clamp(1, 40 * SAMPLE_RATE);
    let mut text = String::new();
    let mut from = 0;
    while from < pcm.len() {
        let mut to = pcm.len();
        if to - from > most {
            to = quietest(pcm, from + (5 * most).div_ceil(8), from + most);
        }
        append(&mut text, &hear_part(m, pieces, &pcm[from..to], d)?);
        from = to;
    }
    Ok(text)
}

fn hear_part(m: &mut Model, pieces: &Pieces, pcm: &[f32], d: &Decoding) -> Result<String> {
    let ids = match audible(pcm) {
        Some(gain) if gain != 1.0 => {
            let x: Vec<f32> = pcm.iter().map(|x| x * gain).collect();
            search::decode(m, &x, d)?.0
        }
        Some(_) => search::decode(m, pcm, d)?.0,
        None => vec![],
    };
    Ok(pieces.decode(&ids))
}

/// What to multiply a sound with before decoding: 1, or 32 for speech below -65 dBFS. None if
/// it is as quiet without at least two louder moments, and so not speech.
fn audible(x: &[f32]) -> Option<f32> {
    let p = power(x);
    if p > 0.0 && 10.0 * p.log10() >= -65.0 {
        return Some(1.0);
    }
    let frames = x.chunks_exact(SAMPLE_RATE / 50);
    let loud = frames.filter(|f| power(f) >= 4.0 * p).count();
    (p >= 1e-9 && loud >= 2).then_some(32.0)
}
