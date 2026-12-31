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

//! Conversations about text, pictures and videos.

use std::cell::Cell;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;

use crate::config::{Limits, VisionConfig, read_json};
use crate::preprocess::{self, Patches, Video};
use crate::prompt::{Answer, Message, Part, Prompt, Setting, Slot};
use crate::sample::{Sampler, Sampling};
use crate::text::{BLOCK, Text};
use crate::vision::Vision;

/// The files of a model.
#[derive(Clone, Debug, Default)]
pub struct Files {
    /// A repository in the published layout, or the GGUF file of the language model.
    pub model: PathBuf,
    /// The encoder: a repository or an mmproj GGUF file. If not given, that of `model` when it is
    /// a repository.
    pub vision: Option<PathBuf>,
    /// `tokenizer.json`, if not that of `model`.
    pub tokenizer: Option<PathBuf>,
    /// The chat template, if not that of `model`.
    pub template: Option<PathBuf>,
}

/// How to answer.
#[derive(Clone, Debug)]
pub struct Options {
    pub setting: Setting,
    pub sampling: Sampling,
    pub max_new_tokens: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            setting: Setting::default(),
            sampling: Sampling::default(),
            max_new_tokens: 2048,
        }
    }
}

/// What a place of the prompt holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Token(u32),
    /// Token `at` of the picture or moment with this hash.
    Patch {
        of: u64,
        at: usize,
    },
}

/// Tokens and seconds of the last answer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub prompt: usize,
    /// Tokens of the prompt that were still known from the call before.
    pub known: usize,
    pub answer: usize,
    pub vision_seconds: f64,
    pub prompt_seconds: f64,
    pub answer_seconds: f64,
}

/// A model to talk to.
pub struct Chat {
    prompt: Prompt,
    text: Text,
    vision: Option<(PathBuf, VisionConfig)>,
    limits: Option<Limits>,
    device: Device,
    seen: Vec<Seen>,
    usage: Usage,
}

fn digest(patches: &Patches) -> u64 {
    let mut h = DefaultHasher::new();
    (patches.height, patches.width, patches.video).hash(&mut h);
    patches.data.iter().for_each(|v| v.to_bits().hash(&mut h));
    h.finish()
}

impl Chat {
    /// Open the files. The weights are loaded with the first message.
    pub fn open(files: &Files, device: Device) -> Result<Self> {
        let prompt = Prompt::open(
            &files.model,
            files.tokenizer.as_deref(),
            files.template.as_deref(),
        )?;
        let text = Text::open(&files.model, device)?;
        let of_model = files.model.is_dir().then(|| files.model.clone());
        let mut limits = None;
        let vision = match files.vision.clone().or(of_model) {
            None => None,
            Some(path) => {
                let encoder = Vision::open(&path, device)?;
                let config = encoder.config().clone();
                ensure!(
                    config.out == text.config().hidden,
                    "the encoder is for a language model of width {}, this one has {}",
                    config.out,
                    text.config().hidden
                );
                let file = path.join("processor_config.json");
                limits = Some(if file.is_file() {
                    Limits::from_json(&read_json(&file)?, &config)?
                } else {
                    Limits::for_model(&config)
                });
                Some((path, config))
            }
        };
        Ok(Self {
            prompt,
            text,
            vision,
            limits,
            device,
            seen: Vec::new(),
            usage: Usage::default(),
        })
    }

    /// How pictures and videos are cut; `None` without an encoder.
    pub fn limits_mut(&mut self) -> Option<&mut Limits> {
        self.limits.as_mut()
    }

    /// The video whose frames are the picture files `paths`. Only the frames the model sees are
    /// read, so set the limits before.
    pub fn read_video(&self, paths: &[PathBuf], fps: Option<f64>) -> Result<Video> {
        let vision = self.vision.as_ref().zip(self.limits.as_ref());
        let ((_, config), limits) = vision.context("a video needs the encoder")?;
        preprocess::read_video(paths, fps, config, limits)
    }

    pub fn prompt(&self) -> &Prompt {
        &self.prompt
    }

    /// Of the last call of [`Self::answer`].
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// The tensors of the language model's file that were not used, each with the reason.
    pub fn unused(&self) -> Result<Vec<String>> {
        self.text.unused()
    }

    /// Answer the last of `messages`. New text goes to `show` with its recipient (`self` for
    /// reasoning, `user` for the answer, else the name of a function); the model stops when
    /// `show` returns false.
    pub fn answer(
        &mut self,
        messages: &[Message],
        options: &Options,
        show: &mut dyn FnMut(&str, &str) -> bool,
    ) -> Result<Answer> {
        self.usage = Usage::default();
        ensure!(options.max_new_tokens > 0, "an answer of 0 tokens");
        let mut sampler = Sampler::new(options.sampling)?;
        let (places, media) = self.places(messages, &options.setting)?;
        self.usage.prompt = places.len();
        let most = self.text.config().max_positions;
        ensure!(
            places.len() < most,
            "the prompt has {} tokens, the model takes {most}",
            places.len()
        );

        // Read on from the call before if this prompt begins with all that was read.
        let known = self.seen.len();
        if known != self.text.len() || known >= places.len() || places[..known] != self.seen[..] {
            self.text.clear();
            self.seen.clear();
        }
        let known = self.seen.len();
        self.usage.known = known;
        let result = self.run(&places[known..], &media, options, &mut sampler, show);
        if result.is_err() {
            self.text.clear();
            self.seen.clear();
        }
        result
    }

    /// The places of the prompt, and the patches they refer to by hash.
    fn places(
        &self,
        messages: &[Message],
        setting: &Setting,
    ) -> Result<(Vec<Seen>, Vec<(u64, Patches)>)> {
        let parts = || messages.iter().flat_map(|m| &m.parts);
        let any = parts().any(|p| !matches!(p, Part::Text(_)));
        let mut pictures = Vec::new();
        let mut videos = Vec::new();
        let mut times = Vec::new();
        if any {
            let (_, config) = self.vision.as_ref().context(
                "a picture or video needs the encoder: a repository or an mmproj GGUF file",
            )?;
            let limits = self.limits.as_ref().context("no limits")?;
            for part in parts() {
                match part {
                    Part::Text(_) => {}
                    Part::Picture(p) => {
                        pictures.push(preprocess::picture(p, config, limits.image_tokens)?);
                    }
                    Part::Video(v) => {
                        let moments = preprocess::video(v, config, limits)?;
                        times.push(moments.iter().map(|m| m.seconds).collect());
                        videos.push(moments);
                    }
                }
            }
        }
        let text = self.prompt.render(messages, setting)?;
        let slots = self.prompt.slots(&text, pictures.len(), &times)?;
        let mut media: Vec<(u64, Patches)> = Vec::new();
        let mut places = Vec::new();
        let mut pictures: Vec<Option<Patches>> = pictures.into_iter().map(Some).collect();
        let mut videos: Vec<Vec<Option<Patches>>> = videos
            .into_iter()
            .map(|v| v.into_iter().map(|m| Some(m.patches)).collect())
            .collect();
        for slot in slots {
            let patches = match slot {
                Slot::Token(id) => {
                    places.push(Seen::Token(id));
                    continue;
                }
                Slot::Picture(i) => pictures[i].take(),
                Slot::Moment { video, moment } => videos[video][moment].take(),
            };
            let patches = patches.context("a picture was used twice")?;
            let (_, config) = self.vision.as_ref().context("no encoder")?;
            let of = digest(&patches);
            places.extend((0..tokens(config, &patches)).map(|at| Seen::Patch { of, at }));
            media.push((of, patches));
        }
        Ok((places, media))
    }

    fn run(
        &mut self,
        new: &[Seen],
        media: &[(u64, Patches)],
        options: &Options,
        sampler: &mut Sampler,
        show: &mut dyn FnMut(&str, &str) -> bool,
    ) -> Result<Answer> {
        let hidden = self.text.config().hidden;
        // The encoder and the language model are not in memory at the same time during the first
        // call: the weights of one go before those of the other come.
        let start = std::time::Instant::now();
        let mut encoded: Vec<(u64, Vec<f32>)> = Vec::new();
        let mut encoder = None;
        for place in new {
            let Seen::Patch { of, .. } = *place else {
                continue;
            };
            if encoded.iter().any(|(k, _)| *k == of) {
                continue;
            }
            let (_, patches) = media.iter().find(|(k, _)| *k == of).context("no patches")?;
            let encoder = match &mut encoder {
                Some(e) => e,
                None => {
                    let (path, _) = self.vision.as_ref().context("no encoder")?;
                    encoder.insert(Vision::open(path, self.device)?)
                }
            };
            encoded.push((of, encoder.encode(patches)?));
        }
        drop(encoder);
        self.usage.vision_seconds = start.elapsed().as_secs_f64();

        let start = std::time::Instant::now();
        let mut logits = Vec::new();
        for block in new.chunks(BLOCK) {
            let token = |s: &Seen| match s {
                Seen::Token(id) => *id,
                Seen::Patch { .. } => 0,
            };
            let mut x = self
                .text
                .embed(&block.iter().map(token).collect::<Vec<_>>())?;
            for (row, place) in x.chunks_exact_mut(hidden).zip(block) {
                if let Seen::Patch { of, at } = place {
                    let (_, rows) = encoded.iter().find(|(k, _)| k == of).context("no rows")?;
                    row.copy_from_slice(&rows[at * hidden..][..hidden]);
                }
            }
            logits = self.text.read(&x)?;
            self.seen.extend_from_slice(block);
        }
        self.usage.prompt_seconds = start.elapsed().as_secs_f64();

        let start = std::time::Instant::now();
        let mut reader = self.prompt.reader();
        let go = Cell::new(true);
        let mut show = |to: &str, text: &str| go.set(go.get() & show(to, text));
        let room = self.text.config().max_positions - self.text.len();
        for i in 0..options.max_new_tokens.min(room) {
            let id = sampler.next(&logits);
            self.usage.answer = i + 1;
            if reader.push(id, &mut show)? {
                break;
            }
            // The last token is not read: nothing would use what follows it.
            if !go.get() || i + 1 == options.max_new_tokens.min(room) {
                break;
            }
            logits = self.text.read(&self.text.embed(&[id])?)?;
            self.seen.push(Seen::Token(id));
        }
        let answer = reader.finish(&mut show)?;
        self.usage.answer_seconds = start.elapsed().as_secs_f64();
        Ok(answer)
    }
}

fn tokens(config: &VisionConfig, patches: &Patches) -> usize {
    let pool = if patches.video { config.video_pool } else { 1 };
    let side = crate::config::MERGE * pool;
    patches.height * patches.width / (side * side)
}
