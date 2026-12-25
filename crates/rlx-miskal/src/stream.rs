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

//! Live streams: where the open sound is cut, and when it is decoded.
//!
//! The model needs whole utterances, so the open part of a stream is decoded in a quick way each
//! time it has grown by half, and once more with the full search when a pause or its length ends
//! it. Where cuts are depends on the sound alone, not on the sizes of the pieces it comes in.

use anyhow::Result;

use crate::search::power;
use crate::{SAMPLE_RATE, append, quietest};

/// Samples loudness is measured over.
const FRAME: usize = SAMPLE_RATE / 50;
/// Quiet frames that end an utterance, and how many of them stay with it.
const PAUSE: usize = 35;
const TAIL: usize = 20;
/// Frames kept of what comes before speech.
const LEAD: usize = 25;
/// Loud frames in a row that make speech, not a click.
const SPEECH: usize = 3;
/// The longest open part: it is cut in its second half.
const LONGEST: usize = 20 * SAMPLE_RATE;
/// Decibels a loud frame is above the background, and where loudness starts.
const ABOVE: f64 = 9.0;
const LOUD: f64 = -60.0;
/// A background below this makes no difference, but would take longer to rise from.
const FAINT: f64 = LOUD - ABOVE;
/// Decibels a frame by which a louder background is learnt.
const RISE: f64 = 0.02;

pub(crate) struct Stream {
    settled: String,
    tentative: String,
    open: Vec<f32>,
    /// Whether there was speech in the open part.
    speech: bool,
    /// Whether sound was dropped or settled already.
    past: bool,
    /// Samples of the open part looked at, and at its last decoding.
    seen: usize,
    decoded: usize,
    background: Option<f64>,
    /// Frames in a row that were loud, or quiet.
    loud: usize,
    quiet: usize,
}

impl Stream {
    pub fn new() -> Stream {
        Stream {
            settled: String::new(),
            tentative: String::new(),
            open: vec![],
            speech: false,
            past: false,
            seen: 0,
            decoded: 0,
            background: None,
            loud: 0,
            quiet: 0,
        }
    }

    /// The settled text, and the tentative one with the space before it.
    pub fn text(&self) -> (String, String) {
        let mut rest = self.tentative.clone();
        if !rest.is_empty() && !self.settled.is_empty() {
            rest.insert(0, ' ');
        }
        (self.settled.clone(), rest)
    }

    /// `hear` decodes a sound; true if its text will settle. After an error the sound it could
    /// not decode is gone, and the stream has the rest.
    pub fn push(
        &mut self,
        pcm: &[f32],
        mut hear: impl FnMut(&[f32], bool) -> Result<String>,
    ) -> Result<()> {
        let mut result = Ok(());
        // in pieces, so that a long push needs no more memory than a short one
        for x in pcm.chunks(SAMPLE_RATE) {
            self.open.extend(x);
            while self.seen + FRAME <= self.open.len() {
                self.listen();
                if self.quiet == PAUSE && self.speech {
                    let at = self.seen - (PAUSE - TAIL) * FRAME;
                    result = result.and(self.settle(at, &mut hear));
                } else if self.seen >= LONGEST {
                    let at = quietest(&self.open, LONGEST / 2, LONGEST);
                    result = result.and(self.settle(at, &mut hear));
                } else if !self.speech && self.loud == 0 && self.seen > 2 * LEAD * FRAME {
                    self.drop(self.seen - LEAD * FRAME);
                }
            }
        }
        result?;
        let new = self.open.len() - self.decoded;
        if self.speech && new >= SAMPLE_RATE.max(self.decoded / 2) {
            self.decoded = self.open.len();
            self.tentative = hear(&self.open, false)?;
        }
        Ok(())
    }

    /// Looks at the next frame.
    fn listen(&mut self) {
        let p = power(&self.open[self.seen..][..FRAME]);
        self.seen += FRAME;
        let db = 10.0 * p.max(1e-12).log10();
        // zeros are a gap in the recording and say nothing about the room
        if p > 0.0 {
            let floor = self.background.map_or(db, |b| db.min(b + RISE));
            self.background = Some(floor.max(FAINT));
        }
        if db > self.background.unwrap_or(FAINT) + ABOVE {
            self.loud += 1;
            self.quiet = 0;
            self.speech |= self.loud >= SPEECH;
        } else {
            self.loud = 0;
            self.quiet += 1;
        }
    }

    fn drop(&mut self, n: usize) {
        self.open.drain(..n);
        self.seen -= n;
        self.decoded = 0;
        self.past = true;
    }

    fn settle(
        &mut self,
        n: usize,
        hear: &mut impl FnMut(&[f32], bool) -> Result<String>,
    ) -> Result<()> {
        // gone whether decoding works or not: the next push goes on after it
        let x = self.open[..n].to_vec();
        self.drop(n);
        // the pause may have begun before the cut
        self.speech = self.quiet * FRAME < self.seen;
        self.tentative.clear();
        append(&mut self.settled, &hear(&x, true)?);
        Ok(())
    }

    pub fn finish(mut self, hear: impl FnOnce(&[f32]) -> Result<String>) -> Result<String> {
        // too short a stream to tell its background from speech is decoded anyway
        if !self.open.is_empty() && (self.speech || !self.past) {
            append(&mut self.settled, &hear(&self.open)?);
        }
        Ok(self.settled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pushes a sound in pieces; each text is the length of what was decoded, in tenths of a
    /// second. Returns the settled text and the most samples kept.
    fn run(x: &[f32], piece: usize) -> (String, usize, usize) {
        let mut s = Stream::new();
        let (mut most, mut guesses) = (0, 0);
        for p in x.chunks(piece) {
            s.push(p, |x, last| {
                guesses += usize::from(!last);
                Ok(format!("{}", x.len() * 10 / SAMPLE_RATE))
            })
            .unwrap();
            most = most.max(s.open.capacity());
        }
        let text = s.finish(|x| Ok(format!("{}", x.len() * 10 / SAMPLE_RATE)));
        (text.unwrap(), most, guesses)
    }

    #[test]
    fn a_pause_may_begin_just_before_the_longest_part_ends() {
        for i in 0..60 {
            let speech = 18.6 + 0.01 * i as f32;
            let x = sound(&[(0.5, 0.0), (speech, -0.3), (3.0, 0.0)]);
            let (text, ..) = run(&x, 1600);
            assert_eq!(text.split(' ').count(), 1, "{speech}: {text}");
        }
    }

    #[test]
    fn zeros_do_not_hide_pauses() {
        let mut parts = vec![(1.0, -0.006)];
        for _ in 0..5 {
            parts.extend([(2.0, -0.3), (2.0, -0.006)]);
        }
        let mut x = sound(&parts);
        let (text, ..) = run(&x, 1600);
        assert_eq!(text.split(' ').count(), 5, "{text}");
        // a microphone that starts late, and one that fails for a moment
        x[..FRAME].fill(0.0);
        x[8 * SAMPLE_RATE..][..FRAME].fill(0.0);
        assert_eq!(run(&x, 1600).0, text);
    }

    #[test]
    fn an_error_loses_one_utterance() {
        let x = sound(&[
            (2.0, 0.3),
            (1.0, 0.0),
            (2.0, 0.3),
            (1.0, 0.0),
            (2.0, 0.3),
            (1.0, 0.0),
        ]);
        let mut s = Stream::new();
        let mut failed = false;
        let r = s.push(&x, |_, last| {
            anyhow::ensure!(!last || std::mem::replace(&mut failed, true), "no");
            Ok("yes".into())
        });
        assert!(r.is_err());
        assert_eq!(s.text().0, "yes yes");
        // nor is silence taken for speech after one
        s.push(&x[..3 * SAMPLE_RATE], |_, _| anyhow::bail!("no"))
            .unwrap_err();
        s.push(&vec![1e-4; 5 * SAMPLE_RATE], |_, _| panic!("no speech"))
            .unwrap();
        assert!(s.open.len() <= 2 * LEAD * FRAME);
    }

    /// Seconds of a sound with syllables, or of noise at a level.
    fn sound(parts: &[(f32, f32)]) -> Vec<f32> {
        let mut seed = 1u32;
        let mut x = vec![];
        for &(secs, level) in parts {
            for i in 0..(secs * SAMPLE_RATE as f32) as usize {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / (1 << 23) as f32 - 1.0;
                let voice = (i as f32 * 0.0012).sin().max(0.0) * level;
                x.push(noise * if level < 0.0 { -level } else { 0.001 + voice });
            }
        }
        x
    }

    #[test]
    fn settles_at_pauses_however_it_is_pushed() {
        let x = [(2.0, 0.0), (3.0, 0.3), (1.0, 0.0), (2.0, 0.3), (1.5, 0.0)];
        let x = sound(&x);
        let (text, _, guesses) = run(&x, 1600);
        let n = text.split(' ').count();
        assert_eq!(n, 2, "{text}");
        assert!(guesses >= 3);
        for piece in [77, 5000, x.len()] {
            assert_eq!(run(&x, piece).0, text);
        }
    }

    #[test]
    fn keeps_little_in_silence_noise_and_endless_speech() {
        for (level, secs, cuts) in [(0.0, 60.0, 0), (-0.2, 60.0, 0), (0.3, 90.0, 4)] {
            let (text, most, _) = run(&sound(&[(secs, level)]), 1600);
            let n = text.split_whitespace().count();
            assert!(n >= cuts && (cuts > 0 || n == 0), "{level}: {text}");
            assert!(most <= 2 * (LONGEST + SAMPLE_RATE), "{level}: {most}");
        }
    }

    #[test]
    fn short_streams_are_decoded_and_errors_do_not_stick() {
        assert_eq!(run(&[0.1; 4000], 4000).0, "2");
        assert_eq!(run(&[], 1).0, "");
        let mut s = Stream::new();
        let x = sound(&[(2.0, 0.3), (1.0, 0.0)]);
        assert!(s.push(&x, |_, _| anyhow::bail!("no")).is_err());
        s.push(&x, |_, _| Ok("yes".into())).unwrap();
        assert_eq!(s.text().0, "yes");
    }
}
