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

//! Text to phonemes: a front end for each language, loaded on first use.

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use crate::config::Language;
use crate::english::{self, English};
use crate::pattern::{is_space, rx};
use crate::speller::Speller;

/// Files of Paradee's own spelling to phonemes.
const SPELLER: [&str; 2] = ["g2p.json", "g2p.onnx"];
/// Folders the files may be in.
const FOLDERS: [&str; 2] = ["", "g2p/"];

pub struct Front {
    files: AssetSource,
    device: Device,
    speller: Option<Speller>,
    american: Option<English>,
    british: Option<English>,
}

/// The name a file has in `files`, compressed or not.
fn located(files: &AssetSource, name: &str) -> Option<String> {
    let names = FOLDERS
        .iter()
        .flat_map(|folder| ["", ".gz"].map(|end| format!("{folder}{name}{end}")));
    names.into_iter().find(|name| files.exists(name))
}

/// Reads a file, decompressed.
fn read(files: &AssetSource, name: &str) -> Result<Vec<u8>> {
    let found = located(files, name).with_context(|| format!("no file {name}"))?;
    let bytes = files.read(&found)?;
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Ok(bytes.to_vec());
    }
    let mut out = vec![];
    std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(&bytes[..]), &mut out)
        .with_context(|| format!("decompressing {found}"))?;
    Ok(out)
}

impl Front {
    pub fn new(files: &AssetSource, device: Device) -> Self {
        Self {
            files: files.clone(),
            device,
            speller: None,
            american: None,
            british: None,
        }
    }

    /// The files a language needs that are not there.
    pub fn missing(&self, language: Language) -> Vec<&'static str> {
        let has = |name: &str| located(&self.files, name).is_some();
        let mut out: Vec<&str> = SPELLER.into_iter().filter(|name| !has(name)).collect();
        if language.is_english() {
            out.extend(english::missing(language, has));
        }
        out
    }

    /// Load what `language` needs.
    pub fn prepare(&mut self, language: Language) -> Result<()> {
        let missing = self.missing(language);
        ensure!(
            missing.is_empty(),
            "reading text in {} needs the files {}, here or in g2p/; phonemes can be spoken without them",
            language.code(),
            missing.join(", ")
        );
        let (files, device) = (&self.files, self.device);
        if self.speller.is_none() {
            let [json, onnx] = SPELLER;
            self.speller = Some(Speller::new(
                &read(files, json)?,
                &read(files, onnx)?,
                device,
            )?);
        }
        let english = match language {
            Language::American => &mut self.american,
            Language::British => &mut self.british,
            _ => return Ok(()),
        };
        if english.is_none() {
            *english = Some(English::new(language, |name| read(files, name), device)?);
        }
        Ok(())
    }

    /// Phonemes of one sentence.
    pub fn phonemes(&mut self, sentence: &str, language: Language) -> Result<String> {
        self.prepare(language)?;
        let english = match language {
            Language::American => &mut self.american,
            Language::British => &mut self.british,
            _ => &mut None,
        };
        let speller = self.speller.as_mut().context("the speller is not loaded")?;
        match english {
            Some(english) => english.phonemes(sentence, Some(speller)),
            None => linked(sentence, |text| speller.sentence(text, language)),
        }
    }
}

/// Hindi, French or Spanish with `[word](/phonemes/)` in it; the rest of the text is read by
/// `say`.
fn linked(text: &str, mut say: impl FnMut(&str) -> Result<String>) -> Result<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut add = |part: &[char], out: &mut String| -> Result<()> {
        if part.first().is_some_and(|&c| is_space(c)) && !out.is_empty() {
            out.push(' ');
        }
        let said = say(&part.iter().collect::<String>())?;
        out.push_str(&said);
        if !said.is_empty() && part.last().is_some_and(|&c| is_space(c)) {
            out.push(' ');
        }
        Ok(())
    };
    let mut from = 0;
    for link in rx!(r"\[[^\]]+\]\(/([^\)/]*)/\)").all(&chars) {
        add(&chars[from..link.start()], &mut out)?;
        out.push_str(&link.get(1));
        from = link.end();
    }
    add(&chars[from..], &mut out)?;
    Ok(out.trim_end().into())
}

/// Sentences of a text: a break after . ! ? … and a space, after a danda, and at a new line.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut before = None;
    let mut chars = text.trim_matches(is_space).chars().peekable();
    while let Some(c) = chars.next() {
        let after_stop = matches!(before, Some('.' | '!' | '?' | '…')) && is_space(c);
        if after_stop || c == '\n' {
            // the spaces after a sentence belong to none
            while after_stop && chars.next_if(|&c| is_space(c)).is_some() {}
            out.push(String::new());
            before = None;
            continue;
        }
        if let Some(last) = out.last_mut() {
            last.push(c);
        }
        before = Some(c);
        if matches!(c, '।' | '॥') {
            while chars.next_if(|&c| is_space(c)).is_some() {}
            out.push(String::new());
        }
    }
    out.retain(|s| !s.chars().all(is_space));
    out
}

/// Phonemes in pieces of at most `most`, cut at the last space that fits.
pub fn chunks(phonemes: &str, most: usize) -> Vec<String> {
    let mut rest: Vec<char> = phonemes.chars().collect();
    let mut out = vec![];
    while rest.len() > most {
        let cut = rest[..most].iter().rposition(|&c| c == ' ');
        let cut = cut.filter(|&at| at > 0).unwrap_or(most);
        out.push(rest[..cut].iter().collect());
        let next = rest[cut..].iter().position(|&c| !is_space(c));
        rest.drain(..next.map_or(rest.len(), |n| cut + n));
    }
    if !rest.is_empty() {
        out.push(rest.into_iter().collect());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_cut_into_sentences() {
        let got = sentences(" One. Two?  Three… 3.5 is\nfour।पाँच॥ छह ");
        assert_eq!(
            got,
            ["One.", "Two?", "Three…", "3.5 is", "four।", "पाँच॥", "छह"]
        );
        assert!(sentences(" \n ").is_empty());
    }

    #[test]
    fn long_phonemes_are_cut_at_spaces() {
        assert_eq!(chunks("ab cd ef", 6), ["ab cd", "ef"]);
        assert_eq!(chunks("abcdefgh", 3), ["abc", "def", "gh"]);
        assert_eq!(chunks("ab", 3), ["ab"]);
        assert!(chunks("", 3).is_empty());
    }

    #[test]
    fn links_give_phonemes() {
        let say = |text: &str| Ok(text.trim().to_uppercase());
        let got = linked("un [mot](/mo/), deux [x](/iks/)", say).unwrap();
        assert_eq!(got, "UN mo, DEUX iks");
    }
}
