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

//! Live recognition with an offline model.
//!
//! The open audio, at most 15 s, is recognised again as it grows. Where the recogniser hears
//! nothing for a while after a word, everything before is settled and its audio dropped. Speech
//! without a pause is cut between two words when the window is full; a little audio before the
//! cut stays as context. All decisions fall on frames of 80 ms, so the text does not depend on
//! how the audio is cut into pushes.
//!
//! Clean-up needs what follows: "at seven. Actually, eight." Settled words are therefore held
//! until the next words show that they correct nothing, or for 2 s of silence.

use anyhow::{Result, ensure};

use crate::asr::{FRAME, MAX_FRAMES, STEP, bucket};
use crate::edit::{CHUNK, ends, may_repair, split};
use crate::mel::{HOP, WINDOW};
use crate::{Word, join};

/// Frames of the open audio at most: a window, without the frame its last sample begins.
const FULL: usize = WINDOW / FRAME;
/// Frames without a word that settle what is before them: after a sentence and after any word.
const PAUSE: usize = 8;
const LONG_PAUSE: usize = 20;
/// Frames without a word that settle the held words too.
const REST: usize = 25;
/// Frames before a cut that the recogniser hears again.
const CONTEXT: usize = 15;
/// Frames at the end of a full window whose words are not trusted yet, and the first place to
/// cut it.
const EDGE: usize = 18;
const EARLY: usize = 75;
/// Frames without any word that are kept.
const EMPTY: usize = 20;
/// Default of [`Live::pace`].
pub(crate) const PACE: f32 = if cfg!(target_family = "wasm") {
    0.6
} else {
    0.125
};
/// Frames to wait after audio without words that gets no louder.
const IDLE: usize = 25;
/// Below this loudness (-70 dB) nothing is said: no need to listen again.
const SILENCE: f32 = 3e-4;
/// A frame this much softer than the loudest is a pause worth a look.
const SOFT: f32 = 0.06;

pub(crate) struct Live {
    /// New audio to wait for before listening again, as a part of the audio the network then
    /// computes.
    pace: f32,
    /// Samples that make no whole frame yet.
    rest: Vec<f32>,
    /// The open audio in whole frames, and how loud each is.
    audio: Vec<f32>,
    loud: Vec<f32>,
    /// Frames dropped before the open audio.
    base: usize,
    /// Words before this are settled already.
    seam: Seam,
    /// Words of the open audio, as last recognised.
    open: Vec<Word>,
    /// Frames of the open audio at that time, whether more than silence came since, and how loud
    /// the audio was if it held no word.
    heard: usize,
    dirty: bool,
    level: f32,
    /// Times in a row that no word was heard.
    empty: usize,
    /// Where the last word ended.
    last: usize,
    /// Settled words not cleaned yet.
    held: Vec<String>,
    settled: String,
    raw: String,
    /// The tentative text, and of which words it was made.
    shown: String,
    shown_of: String,
}

fn say(to: &mut String, text: &str) {
    if !to.is_empty() && !text.is_empty() {
        to.push(' ');
    }
    to.push_str(text);
}

fn frame(seconds: f32) -> usize {
    (seconds * 16000.0 / FRAME as f32).round() as usize
}

/// Which words of a window are not from before it: those that begin at frame `from` or later.
/// After a cut between words the next window may time them a frame or two differently.
#[derive(Default)]
struct Seam {
    from: usize,
    /// The words on both sides of the cut, and the last frame where the one before it may begin.
    last: String,
    next: String,
    late: usize,
}

impl Seam {
    fn at(from: usize) -> Seam {
        Seam {
            from,
            ..Seam::default()
        }
    }

    fn drop_old(&self, words: &mut Vec<Word>) {
        words.retain(|w| frame(w.start) >= self.from);
        // the word before the cut once more, timed late
        let again = words.first().is_some_and(|w| {
            let text = bare(&w.text);
            frame(w.start) <= self.late && text == self.last && text != self.next
        });
        if again {
            words.remove(0);
        }
    }
}

/// A word without its marks and capitals.
fn bare(w: &str) -> String {
    w.trim_end_matches([',', '.', '?', '!']).to_lowercase()
}

/// Where to cut the audio from frame `start` to `end`, most of a window long, and how many of its
/// words are before that: the widest gap between two words, the last of equals.
fn cut(words: &[Word], start: usize, end: usize) -> (usize, usize, Seam) {
    let (from, to) = (start + EARLY, end - EDGE);
    let mut found: Option<(usize, usize, usize)> = None;
    for (i, w) in words.windows(2).enumerate() {
        let (a, b) = (frame(w[0].end), frame(w[1].start));
        let at = (a.min(b) + b).div_ceil(2);
        let gap = b.saturating_sub(a);
        if (from..=to).contains(&at) && found.is_none_or(|(g, ..)| gap >= g) {
            found = Some((gap, i + 1, at));
        }
    }
    let (n, at) = match found {
        Some((_, n, at)) => (n, at),
        None => (words.iter().take_while(|w| frame(w.start) < to).count(), to),
    };
    let mut seam = Seam::at(at);
    if let Some(last) = n.checked_sub(1).map(|i| &words[i]) {
        seam.last = bare(&last.text);
        seam.late = at + 2;
        if let Some(next) = words.get(n) {
            seam.next = bare(&next.text);
            // up to two frames early, but not nearer to the word before
            let (a, b) = (frame(last.start), frame(next.start));
            seam.from = at.min(b.saturating_sub(2).max((a + b).div_ceil(2)));
        }
    }
    (n, at, seam)
}

/// The words of a recording of any length, window by window. `hear` recognises one.
pub(crate) fn recording(
    pcm: &[f32],
    mut hear: impl FnMut(&[f32]) -> Result<Vec<Word>>,
) -> Result<Vec<Word>> {
    let mut out = vec![];
    let (mut base, mut seam) = (0, Seam::default());
    loop {
        let start = base * FRAME;
        let end = (start + WINDOW).min(pcm.len());
        if end - start < 2 * HOP {
            return Ok(out);
        }
        let mut words = hear(&pcm[start..end])?;
        shift(&mut words, base);
        seam.drop_old(&mut words);
        if end == pcm.len() {
            out.extend(words);
            return Ok(out);
        }
        let (n, at, next) = cut(&words, base, base + FULL);
        out.extend(words.drain(..n));
        (base, seam) = (at - CONTEXT, next);
    }
}

/// Times from the start of a window to those of the whole.
fn shift(words: &mut [Word], base: usize) {
    let from = (base * FRAME) as f32 / 16000.0;
    for w in words {
        w.start += from;
        w.end += from;
    }
}

/// What a stream is recognised with.
pub(crate) trait Ear {
    /// The words of at most a window of audio, timed from its start.
    fn hear(&mut self, pcm: &[f32]) -> Result<Vec<Word>>;
    /// Whether finished text depends on what follows it.
    fn cleans(&self) -> bool;
    fn finish(&mut self, text: &str) -> Result<String>;
}

impl Live {
    pub fn new(pace: f32) -> Live {
        Live {
            pace,
            rest: vec![],
            audio: vec![],
            loud: vec![],
            base: 0,
            seam: Seam::default(),
            open: vec![],
            heard: 0,
            dirty: false,
            level: 0.0,
            empty: 0,
            last: 0,
            held: vec![],
            settled: String::new(),
            raw: String::new(),
            shown: String::new(),
            shown_of: String::new(),
        }
    }

    fn now(&self) -> usize {
        self.base + self.loud.len()
    }

    /// The style changed: the tentative text is made anew.
    pub fn restyle(&mut self) {
        self.shown_of.clear();
    }

    /// Samples kept.
    #[cfg(test)]
    pub fn kept(&self) -> usize {
        self.audio.len() + self.rest.len()
    }

    /// Takes the samples in. After an error everything heard is still there and the next call
    /// goes on.
    pub fn push(&mut self, m: &mut impl Ear, pcm: &[f32]) -> Result<()> {
        self.rest.extend_from_slice(pcm);
        self.take(m)?;
        self.show(m)
    }

    /// Goes through the whole frames of `rest`.
    fn take(&mut self, m: &mut impl Ear) -> Result<()> {
        let mut used = 0;
        // an error may have left a full window
        let mut result = self.fit(m);
        while result.is_ok() && self.rest.len() - used >= FRAME {
            let f = &self.rest[used..used + FRAME];
            self.loud
                .push((f.iter().map(|x| x * x).sum::<f32>() / FRAME as f32).sqrt());
            self.audio.extend_from_slice(f);
            used += FRAME;
            result = self.step(m);
        }
        self.rest.drain(..used);
        result
    }

    /// The end of the audio: everything is settled. After an error it can be called again.
    pub fn finish(&mut self, m: &mut impl Ear) -> Result<()> {
        // there are whole frames left after an error
        self.take(m)?;
        if self.dirty || !self.rest.is_empty() {
            let len = self.audio.len();
            self.audio.extend_from_slice(&self.rest);
            let heard = self.listen(m);
            self.audio.truncate(len);
            heard?;
        }
        let mut held = self.held.clone();
        held.extend(self.open.iter().map(|w| w.text.clone()));
        let text = m.finish(&held.join(" "))?;
        say(&mut self.raw, &join(&self.open));
        say(&mut self.settled, &text);
        self.open.clear();
        self.held.clear();
        Ok(())
    }

    /// Settled text, the tentative text after it with the space that parts them.
    pub fn text(&self) -> (String, String) {
        let gap = !self.settled.is_empty() && !self.shown.is_empty();
        let rest = format!("{}{}", if gap { " " } else { "" }, self.shown);
        (self.settled.clone(), rest)
    }

    pub fn into_text(self) -> String {
        self.settled
    }

    /// All words so far as they were recognised.
    pub fn raw(&self) -> String {
        let mut s = self.raw.clone();
        say(&mut s, &join(&self.open));
        s
    }

    /// Words held.
    #[cfg(test)]
    pub fn held(&self) -> usize {
        self.held.len()
    }

    fn step(&mut self, m: &mut impl Ear) -> Result<()> {
        let n = self.loud.len();
        self.dirty |= self.loud[n - 1] > SILENCE;
        let top = self.loud.iter().fold(0f32, |a, &b| a.max(b));
        let soft = self
            .loud
            .iter()
            .rev()
            .take_while(|&&l| l < SOFT * top)
            .count();
        let same = self.loud[self.heard.min(n)..]
            .iter()
            .all(|&l| l <= 2.0 * self.level);
        let step = if self.empty >= 2 && same {
            IDLE
        } else {
            // listening takes longer the more there is
            6.max((bucket(n) as f32 * self.pace) as usize)
        };
        // softness after words can wait until they are settled
        let done = n - self.heard <= soft && !self.open.is_empty();
        let due = !done && (n >= self.heard + step || soft == PAUSE);
        // but what is soft beside a loud word may still be speech: nothing is settled unheard
        if self.dirty && (due || n >= FULL || (done && self.pause(soft))) {
            self.listen(m)?;
        }
        if !self.dirty {
            let quiet = self.quiet();
            if self.pause(soft) {
                let at = self.last + quiet / 2;
                self.settle(m, self.open.len(), at, Seam::at(at))?;
            } else if self.open.is_empty() && n > 2 * EMPTY {
                self.forget(self.now() - EMPTY);
            }
            if quiet >= REST {
                self.release(m, self.held.len())?;
            }
        }
        self.fit(m)
    }

    /// Frames since the last word, which may end a frame after the audio.
    fn quiet(&self) -> usize {
        self.now().saturating_sub(self.last)
    }

    /// Whether the open words can be settled, with `soft` soft frames at the end.
    fn pause(&self, soft: usize) -> bool {
        let quiet = self.quiet();
        // the recognizer may time the words of a short beginning too early: a short pause must be
        // a soft one too
        self.open.last().is_some_and(|w| {
            quiet >= LONG_PAUSE || (quiet >= PAUSE && ends(&w.text) && soft + 2 >= PAUSE)
        })
    }

    /// Recognises the open audio.
    fn listen(&mut self, m: &mut impl Ear) -> Result<()> {
        // a sound shorter than the window of a mel frame says nothing
        if self.audio.len() < 2 * HOP {
            return Ok(());
        }
        let x = &self.audio[..self.audio.len().min(WINDOW)];
        let mut words = m.hear(x)?;
        shift(&mut words, self.base);
        self.seam.drop_old(&mut words);
        self.open = words;
        if let Some(w) = self.open.last() {
            self.last = frame(w.end);
        }
        self.heard = self.loud.len();
        self.dirty = false;
        self.level = self.loud.iter().fold(0f32, |a, &b| a.max(b));
        self.empty = if self.open.is_empty() {
            self.empty + 1
        } else {
            0
        };
        Ok(())
    }

    /// The first `n` open words are final; the audio before frame `at` is done with.
    fn settle(&mut self, m: &mut impl Ear, n: usize, at: usize, seam: Seam) -> Result<()> {
        let done = join(&self.open[..n]);
        if m.cleans() {
            let next: Vec<&str> = split(&done);
            let mut all = self.held.clone();
            all.extend(next.iter().map(|w| w.to_string()));
            // what was held is safe if these words do not correct it
            if self.held.last().is_some_and(|w| ends(w)) && !may_repair(&next) {
                self.release(m, self.held.len())?;
                all = next.iter().map(|w| w.to_string()).collect();
            }
            self.held = all;
        } else {
            // from before the style changed
            self.release(m, self.held.len())?;
            let text = m.finish(&done)?;
            say(&mut self.settled, &text);
        }
        say(&mut self.raw, &done);
        self.open.drain(..n);
        self.seam = seam;
        self.forget(at);
        // a tagger sees no more at once
        while self.held.len() > CHUNK {
            let end = self.held[..CHUNK].iter().rposition(|w| ends(w));
            self.release(m, end.map_or(CHUNK, |i| i + 1))?;
        }
        Ok(())
    }

    /// The first `n` held words are cleaned and final.
    fn release(&mut self, m: &mut impl Ear, n: usize) -> Result<()> {
        if n > 0 {
            let text = m.finish(&self.held[..n].join(" "))?;
            say(&mut self.settled, &text);
            self.held.drain(..n);
        }
        Ok(())
    }

    /// Drops the audio before frame `at`.
    fn forget(&mut self, at: usize) {
        let n = at.saturating_sub(self.base).min(self.loud.len());
        self.audio.drain(..n * FRAME);
        self.loud.drain(..n);
        self.base += n;
        self.heard = self.heard.saturating_sub(n);
    }

    /// Cuts a full window.
    fn fit(&mut self, m: &mut impl Ear) -> Result<()> {
        if self.loud.len() < FULL {
            return Ok(());
        }
        if self.dirty {
            self.listen(m)?;
        }
        let (n, at, seam) = cut(&self.open, self.base, self.now());
        self.settle(m, n, at - CONTEXT, seam)?;
        ensure!(self.loud.len() < FULL, "the window did not move");
        Ok(())
    }

    /// Makes the tentative text.
    fn show(&mut self, m: &mut impl Ear) -> Result<()> {
        let mut words = self.held.join(" ");
        say(&mut words, &join(&self.open));
        if words != self.shown_of {
            self.shown = m.finish(&words)?;
            self.shown_of = words;
        }
        Ok(())
    }
}

const _: () = assert!(FULL <= MAX_FRAMES && FRAME == STEP * HOP);
