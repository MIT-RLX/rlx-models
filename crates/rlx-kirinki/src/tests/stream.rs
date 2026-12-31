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

//! The live stream alone. A word is 240 ms of one loudness that says which word it is, so a
//! word that is cut, lost or said twice shows.

use super::*;
use crate::asr::FRAME;
use crate::live::{Ear, Live};

const WORD: usize = 3;

struct Reader {
    list: Vec<String>,
    cleans: bool,
    calls: usize,
    /// Calls until one fails.
    fail: Option<usize>,
    /// Whether to finish a text fails.
    mute: bool,
    /// What is louder than this is a word.
    floor: f32,
    /// Frames that the words of all windows but the first are timed late.
    late: isize,
}

impl Ear for Reader {
    fn hear(&mut self, pcm: &[f32]) -> Result<Vec<Word>> {
        self.calls += 1;
        if let Some(n) = &mut self.fail {
            if *n == 0 {
                self.fail = None;
                bail!("not now");
            }
            *n -= 1;
        }
        let mut out: Vec<Word> = vec![];
        let mut last = (None, 0);
        for (i, f) in pcm.chunks_exact(FRAME).enumerate() {
            let k = (f[0] >= self.floor)
                .then(|| ((f[0] - self.floor) / self.floor * 100.0).round() as usize);
            if last.0 != k {
                last = (k, 0);
            }
            last.1 += 1;
            let late = if self.calls > 1 { self.late } else { 0 };
            let time = |i: usize| (i.saturating_add_signed(late) * FRAME) as f32 / 16000.0;
            if let Some(k) = k {
                if last.1 == 1 {
                    let (start, end) = (time(i), time(i + 1));
                    out.push(Word {
                        text: "cut".into(),
                        start,
                        end,
                    });
                }
                let w = out.last_mut().unwrap();
                // as the network's, an end may lie after the audio
                w.end = time(i + 2);
                if last.1 == WORD {
                    w.text = self.list[k].clone();
                }
            }
        }
        Ok(out)
    }

    fn cleans(&self) -> bool {
        self.cleans
    }

    /// "x Actually, y" becomes "y".
    fn finish(&mut self, text: &str) -> Result<String> {
        if self.mute {
            bail!("not now");
        }
        let w: Vec<&str> = text.split(' ').collect();
        let mut out: Vec<&str> = vec![];
        for w in w {
            if self.cleans && w == "Actually," {
                out.pop();
            } else {
                out.push(w);
            }
        }
        Ok(out.join(" "))
    }
}

/// The words with `gap` quiet frames after each, more after those with a mark.
fn speech(list: &[&str], gap: usize, pause: usize) -> Vec<f32> {
    let mut x = vec![];
    for (i, w) in list.iter().enumerate() {
        x.extend(vec![0.1 + i as f32 * 0.001; WORD * FRAME]);
        x.extend(vec![0.001; if edit::ends(w) { pause } else { gap } * FRAME]);
    }
    x
}

fn reader(list: &[&str], cleans: bool) -> Reader {
    Reader {
        list: list.iter().map(|w| w.to_string()).collect(),
        cleans,
        calls: 0,
        fail: None,
        mute: false,
        floor: 0.1,
        late: 0,
    }
}

/// Every push's answer and the final text.
fn run(r: &mut Reader, x: &[f32], piece: usize) -> (Vec<(String, String)>, String) {
    let mut s = Live::new(0.125);
    let mut all: Vec<(String, String)> = vec![];
    for c in x.chunks(piece) {
        s.push(r, c).unwrap();
        assert!(s.kept() <= mel::WINDOW + FRAME, "{} samples kept", s.kept());
        let (fixed, rest) = s.text();
        let before = all.last().map_or("", |t| &t.0);
        assert!(fixed.starts_with(before), "{before:?} became {fixed:?}");
        assert_eq!(rest.starts_with(' '), !fixed.is_empty() && !rest.is_empty());
        assert_eq!(format!("{fixed}{rest}").trim(), format!("{fixed}{rest}"));
        all.push((fixed, rest));
    }
    s.finish(r).unwrap();
    assert!(s.raw().split(' ').all(|w| w != "cut") || x.is_empty());
    (all, s.into_text())
}

#[test]
fn sentences_settle_at_pauses() {
    let list = [
        "One", "two", "three.", "Four", "five", "six?", "Seven", "eight.",
    ];
    let x = speech(&list, 1, 12);
    let (all, end) = run(&mut reader(&list, false), &x, 1600);
    assert_eq!(end, list.join(" "));
    let fixed: Vec<&str> = all.iter().map(|a| &a.0[..]).collect();
    assert!(fixed.contains(&"One two three."), "{fixed:?}");
    assert_eq!(fixed.last(), Some(&&end[..]));
    // words show while the sentence goes on
    assert!(
        all.iter()
            .any(|a| a.0.is_empty() && a.1.starts_with("One two"))
    );
    // the text does not depend on the pieces
    for piece in [100, 5000, x.len()] {
        assert_eq!(
            run(&mut reader(&list, false), &x, piece).0.last(),
            all.last()
        );
    }
}

#[test]
fn speech_without_a_pause() {
    let words: Vec<String> = (0..400).map(|i| format!("w{i}")).collect();
    let list: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    for (gap, cleans) in [(0, false), (1, true)] {
        // 96 and 128 s
        let mut r = reader(&list, cleans);
        let (all, end) = run(&mut r, &speech(&list, gap, 0), 3200);
        assert_eq!(end, list.join(" "));
        let last = &all.last().unwrap().0;
        let settled = last.split(' ').count();
        assert!(settled > 200, "only {settled} words settled");
    }
}

#[test]
fn long_recordings_are_cut_between_words() {
    let words: Vec<String> = (0..400).map(|i| format!("w{i}")).collect();
    let list: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    for gap in [0, 1] {
        let mut r = reader(&list, false);
        let x = speech(&list, gap, 0);
        for n in [x.len(), 188 * FRAME, 189 * FRAME, 240_000, 240_001] {
            let mut second = None;
            let got = live::recording(&x[..n], |part| {
                if part.as_ptr() != x.as_ptr() {
                    second = second.or(Some(n - part.len()));
                }
                r.hear(part)
            });
            let got = got.unwrap();
            if n == 189 * FRAME {
                // the last gap 1.44 s before the end is at frame 168; 1.2 s before it are heard
                assert_eq!(second, Some((168 - 15) * FRAME));
            }
            let whole = n / FRAME / (WORD + gap);
            assert_eq!(join(&got[..whole]), list[..whole].join(" "), "{n}");
            assert!(got.len() <= whole + 1);
            let late = (whole - 1) * (WORD + gap) * FRAME;
            assert!((got[whole - 1].start - late as f32 / 16000.0).abs() < 1e-3);
        }
    }
}

#[test]
fn corrections_reach_back_over_a_pause() {
    let list = [
        "Meet",
        "at",
        "seven.",
        "Actually,",
        "eight.",
        "Then",
        "home.",
    ];
    let x = speech(&list, 0, 12);
    let (all, end) = run(&mut reader(&list, true), &x, 1280);
    assert_eq!(end, "Meet at eight. Then home.");
    assert!(all.iter().all(|a| !a.0.contains("seven")), "{all:?}");
    // tentative at first, taken back when the correction comes
    assert!(all.iter().any(|a| a.1.contains("seven.")));
    // the next sentence settles what it does not correct
    assert!(
        all.iter()
            .any(|a| a.0 == "Meet at eight." && a.1 == " Then home.")
    );
    // two seconds of silence settle everything; one does not
    for (quiet, want) in [(12, ""), (30, "Meet at seven.")] {
        let mut x = speech(&list[..3], 0, 0);
        x.extend(vec![0.0; quiet * FRAME]);
        let (all, _) = run(&mut reader(&list, true), &x, 1280);
        assert_eq!(all.last().unwrap().0, want);
    }
}

#[test]
fn silence_and_noise_cost_little() {
    for (level, most) in [(0.0, 0), (0.02, 160)] {
        let mut r = reader(&["Hello."], true);
        let mut s = Live::new(0.125);
        for _ in 0..300 {
            s.push(&mut r, &vec![level; 16_000]).unwrap();
            assert!(s.kept() < 5 * 16_000, "{}", s.kept());
        }
        assert!(r.calls <= most, "listened {} times in 5 minutes", r.calls);
        // and a word after all that is heard at once
        s.push(&mut r, &speech(&["Hello."], 0, 8)).unwrap();
        assert_eq!(s.text().1, "Hello.");
        s.finish(&mut r).unwrap();
        assert_eq!(s.into_text(), "Hello.");
    }
}

#[test]
fn an_error_loses_nothing() {
    let list = ["One", "two", "three.", "Four", "five."];
    let x = speech(&list, 0, 12);
    for n in 0..6 {
        let mut r = reader(&list, true);
        r.fail = Some(n);
        let mut s = Live::new(0.125);
        let mut errors = 0;
        for c in x.chunks(20_000) {
            errors += usize::from(s.push(&mut r, c).is_err());
        }
        assert_eq!(errors, 1, "call {n}");
        s.finish(&mut r).unwrap();
        assert_eq!(s.into_text(), "One two three. Four five.");
    }
}

#[test]
fn quiet_speech_after_a_loud_word() {
    let words: Vec<String> = (0..60).map(|i| format!("w{i}")).collect();
    let list: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    for (first, gap) in [("Bang.", 0), ("Bang.", 2), ("Bang", 0), ("Bang", 2)] {
        let mut list = list.clone();
        list[0] = first;
        let mut x: Vec<f32> = speech(&list, gap, 0).iter().map(|v| v * 0.1).collect();
        // the reader looks at the first sample of a frame only
        for f in x[..WORD * FRAME].chunks_mut(FRAME) {
            f[1..].fill(0.3);
        }
        let mut r = reader(&list, false);
        r.floor = 0.01;
        let (_, end) = run(&mut r, &x, 1600);
        assert_eq!(end, list.join(" "), "{first} {gap}");
    }
}

#[test]
fn a_new_style_keeps_the_order() {
    let list = ["Meet", "at", "seven.", "Then", "home.", "Bye."];
    let x = speech(&list, 0, 12);
    let mut r = reader(&list, true);
    let mut s = Live::new(0.125);
    let (a, b) = x.split_at((3 * WORD + 12) * FRAME);
    s.push(&mut r, a).unwrap();
    assert_eq!(s.text(), ("".into(), "Meet at seven.".into()));
    r.cleans = false;
    s.push(&mut r, b).unwrap();
    assert_eq!(s.text(), (list.join(" "), "".into()));
}

#[test]
fn words_timed_differently_after_a_cut() {
    let words: Vec<String> = (0..200).map(|i| format!("w{i}")).collect();
    let list: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    for (gap, late) in [
        (0, -1),
        (1, -1),
        (1, -2),
        (2, -1),
        (3, -1),
        (0, 2),
        (0, 3),
        (1, 3),
    ] {
        let x = speech(&list, gap, 0);
        let mut r = reader(&list, false);
        r.late = late;
        let got = live::recording(&x, |part| r.hear(part)).unwrap();
        assert_eq!(join(&got), list.join(" "), "gap {gap}, {late} late");
    }
}

#[test]
fn a_long_push_that_fails_loses_nothing() {
    let words: Vec<String> = (0..200).map(|i| format!("w{i}")).collect();
    let list: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    let x = speech(&list, 1, 0);
    let mut r = reader(&list, false);
    r.fail = Some(0);
    let mut s = Live::new(0.125);
    assert!(s.push(&mut r, &x).is_err());
    s.finish(&mut r).unwrap();
    assert_eq!(s.into_text(), list.join(" "));

    // nor do many failures while the window is full
    let mut s = Live::new(1.0);
    for c in x.chunks(FRAME) {
        if s.kept() >= 185 * FRAME && s.kept() < 240 * FRAME {
            r.fail = Some(0);
        }
        let _ = s.push(&mut r, c);
    }
    r.fail = None;
    s.finish(&mut r).unwrap();
    assert_eq!(s.into_text(), list.join(" "));
}

#[test]
fn a_failed_clean_up_repeats_nothing() {
    let words: Vec<String> = (0..200).map(|i| format!("w{i}")).collect();
    let list: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    let mut r = reader(&list, true);
    let mut s = Live::new(0.125);
    let mut errors = 0;
    for c in speech(&list, 0, 0).chunks(FRAME) {
        // the push that fills the window, when it leaves more words than the tagger takes
        r.mute = errors == 0 && s.held() > 60 && s.kept() == mel::WINDOW / FRAME * FRAME - FRAME;
        errors += usize::from(s.push(&mut r, c).is_err());
    }
    assert_eq!(errors, 1);
    s.finish(&mut r).unwrap();
    assert_eq!(s.raw(), list.join(" "));
    assert_eq!(s.into_text(), list.join(" "));
}

#[test]
fn a_filler_before_a_correction() {
    for filler in ["Um,", "Uh."] {
        let list = ["Meet", "at", "seven.", filler, "Actually,", "eight."];
        let x = speech(&list, 0, 12);
        let (all, _) = run(&mut reader(&list, true), &x, 1280);
        // the tagger gets it all at once
        assert!(all.iter().all(|a| a.0.is_empty()), "{all:?}");
    }
}
