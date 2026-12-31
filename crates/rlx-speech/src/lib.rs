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

//! One interface over the small speech models: [`Recognizer`] (16 kHz mono in, text
//! out, whole or as it is spoken) and [`Synthesizer`] (text in, samples out, whole or
//! block by block). A model is opened by name from its files, read from a directory
//! or held in memory as a page or an app has them. Each model is a cargo feature.
//! `rlx-speech-web` (browsers) and `rlx-speech-ffi` (iOS, Android) are built on this.

use anyhow::{Result, bail};
use rlx_core::AssetSource;
use rlx_runtime::Device;

/// Samples a second every recognizer takes.
pub const ASR_SAMPLE_RATE: u32 = 16_000;

/// What a recognizer has heard so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Transcript {
    /// Text that later audio no longer changes.
    pub fixed: String,
    /// The current guess at what follows it. It goes directly after `fixed`: a space
    /// between the two is part of it.
    pub tentative: String,
}

/// Speech to text.
pub trait Recognizer {
    /// A whole recording, 16 kHz mono in -1..1. Leaves a stream in progress alone
    /// or refuses while there is one.
    fn transcribe(&mut self, pcm: &[f32]) -> Result<String>;
    /// The next piece of a live stream, of any length.
    fn push(&mut self, pcm: &[f32]) -> Result<Transcript>;
    /// End the stream: its final text. The next `push` starts another, also after an error.
    fn finish(&mut self) -> Result<String>;
}

/// Text to speech.
pub trait Synthesizer {
    fn sample_rate(&self) -> u32;
    /// Names `speak` takes; the first is the default.
    fn voices(&self) -> Vec<String>;
    /// `text` as mono samples, handed to `on_block` as they are made. `on_block`
    /// returns whether to go on.
    fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()>;
    fn speak(&mut self, text: &str, voice: Option<&str>) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.speak_streaming(text, voice, &mut |b| {
            out.extend_from_slice(b);
            true
        })?;
        Ok(out)
    }
}

#[allow(unused_macros)] // a build may have only one kind
macro_rules! recognizer {
    ($feature:literal, $ty:ty $(, $reset:ident)?) => {
        #[cfg(feature = $feature)]
        impl Recognizer for $ty {
            fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
                <$ty>::transcribe(self, pcm)
            }
            fn push(&mut self, pcm: &[f32]) -> Result<Transcript> {
                let (fixed, tentative) = <$ty>::push(self, pcm)?;
                Ok(Transcript { fixed, tentative })
            }
            fn finish(&mut self) -> Result<String> {
                let text = <$ty>::finish(self);
                // Where a failed finish would keep the stream, end it: the next push starts another.
                $(if text.is_err() {
                    <$ty>::$reset(self);
                })?
                text
            }
        }
    };
}
#[allow(unused_macros)]
macro_rules! synthesizer {
    ($feature:literal, $ty:ty) => {
        #[cfg(feature = $feature)]
        impl Synthesizer for $ty {
            fn sample_rate(&self) -> u32 {
                <$ty>::sample_rate(self)
            }
            fn voices(&self) -> Vec<String> {
                <$ty>::voices(self)
            }
            fn speak_streaming(
                &mut self,
                text: &str,
                voice: Option<&str>,
                on_block: &mut dyn FnMut(&[f32]) -> bool,
            ) -> Result<()> {
                <$ty>::speak_streaming(self, text, voice, on_block)
            }
        }
    };
}
recognizer!("tinyasr", rlx_tinyasr::TinyAsr);
recognizer!("earlybird", rlx_earlybird::Earlybird);
recognizer!("kirinki", rlx_kirinki::Kirinki, reset);
recognizer!("miskal", rlx_miskal::Miskal);
synthesizer!("phonon", rlx_phonon::Phonon);
synthesizer!("tiny-voca", rlx_tiny_voca::TinyVoca);
synthesizer!("paradee", rlx_paradee::Paradee);
synthesizer!("chibi-tts", rlx_chibi_tts::ChibiTts);
synthesizer!("caramel", rlx_caramel::Caramel);
synthesizer!("zonos3", rlx_zonos3::Zonos3);

/// The recognizers in this build.
pub const RECOGNIZERS: &[&str] = &[
    #[cfg(feature = "tinyasr")]
    "tinyasr",
    #[cfg(feature = "earlybird")]
    "earlybird",
    #[cfg(feature = "kirinki")]
    "kirinki",
    #[cfg(feature = "miskal")]
    "miskal",
];

/// The synthesizers in this build.
pub const SYNTHESIZERS: &[&str] = &[
    #[cfg(feature = "phonon")]
    "phonon",
    #[cfg(feature = "tiny-voca")]
    "tiny-voca",
    #[cfg(feature = "paradee")]
    "paradee",
    #[cfg(feature = "chibi-tts")]
    "chibi-tts",
    #[cfg(feature = "caramel")]
    "caramel",
    #[cfg(feature = "zonos3")]
    "zonos3",
];

/// Open the recognizer `model`, one of [`RECOGNIZERS`], from its files.
pub fn recognizer(model: &str, files: &AssetSource, device: Device) -> Result<Box<dyn Recognizer>> {
    let _ = (files, device);
    match model {
        #[cfg(feature = "tinyasr")]
        "tinyasr" => Ok(Box::new(rlx_tinyasr::TinyAsr::from_source(files, device)?)),
        #[cfg(feature = "earlybird")]
        "earlybird" => Ok(Box::new(rlx_earlybird::Earlybird::from_source(
            files, device,
        )?)),
        #[cfg(feature = "kirinki")]
        "kirinki" => Ok(Box::new(rlx_kirinki::Kirinki::from_source(files, device)?)),
        #[cfg(feature = "miskal")]
        "miskal" => Ok(Box::new(rlx_miskal::Miskal::from_source(files, device)?)),
        _ => bail!("no recognizer {model:?} in this build, which has {RECOGNIZERS:?}"),
    }
}

/// Open the synthesizer `model`, one of [`SYNTHESIZERS`], from its files.
pub fn synthesizer(
    model: &str,
    files: &AssetSource,
    device: Device,
) -> Result<Box<dyn Synthesizer>> {
    let _ = (files, device);
    match model {
        #[cfg(feature = "phonon")]
        "phonon" => Ok(Box::new(rlx_phonon::Phonon::from_source(files, device)?)),
        #[cfg(feature = "tiny-voca")]
        "tiny-voca" => Ok(Box::new(rlx_tiny_voca::TinyVoca::from_source(
            files, device,
        )?)),
        #[cfg(feature = "paradee")]
        "paradee" => Ok(Box::new(rlx_paradee::Paradee::from_source(files, device)?)),
        #[cfg(feature = "chibi-tts")]
        "chibi-tts" => Ok(Box::new(rlx_chibi_tts::ChibiTts::from_source(
            files, device,
        )?)),
        #[cfg(feature = "caramel")]
        "caramel" => Ok(Box::new(rlx_caramel::Caramel::from_source(files, device)?)),
        #[cfg(feature = "zonos3")]
        "zonos3" => Ok(Box::new(rlx_zonos3::Zonos3::from_source(files, device)?)),
        _ => bail!("no synthesizer {model:?} in this build, which has {SYNTHESIZERS:?}"),
    }
}
