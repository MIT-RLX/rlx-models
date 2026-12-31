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

//! ZONOS3-Mini multilingual text-to-speech (sparse mixture of experts) on RLX.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! let files = rlx_core::AssetSource::from_path("ZONOS3-Mini-GGUF");
//! let mut tts = rlx_zonos3::Zonos3::from_source(&files, rlx_runtime::Device::Cpu)?;
//! tts.speak_streaming("It costs $5.50.", Some("Imogen"), &mut |block| {
//!     println!("{} samples", block.len());
//!     true
//! })?;
//! # Ok(())
//! # }
//! ```

pub mod checkpoint;
#[cfg(not(target_family = "wasm"))]
pub mod cli;
pub mod codec;
pub mod config;
pub mod dsp;
mod graph;
pub mod lm;
pub mod sample;
pub mod speaker;
pub mod textnorm;
pub mod tokenizer;
pub mod voice;
pub mod weights;

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use checkpoint::Checkpoint;
use codec::Decoder;
use config::Config;
use lm::{Cache, Lm};
use sample::{Rng, Sampling};
use tokenizer::Tokenizer;
use voice::{Speaker, Voice};

/// Code frames in a run of the codec, and so in an audio block once speech is under way: 4/15 s.
const CODEC_FRAMES: usize = 4;

/// What of a voice goes before the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerMode {
    /// The codes of its recording. The most faithful, at 150 to 380 more prompt rows.
    Reference,
    /// The speaker embedding, a single row.
    Embedding,
}

/// A property of the recording to ask for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Level {
    /// A value in the condition's unit: LUFS, hertz, or UTF-8 bytes a second.
    Value(f32),
    /// One of the model's buckets.
    Bucket(usize),
}

/// How to read a text. [`Zonos3::options`] has the release's.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// One of [`Zonos3::languages`]. It selects the text normalization; the model itself hears
    /// the language from the text.
    pub language: String,
    /// Spell out numbers, dates, prices and symbols first, in English.
    pub normalize: bool,
    pub sampling: Sampling,
    pub seed: u64,
    /// What to use of a voice. Without one, the recording if the files have it, and in wasm32 the
    /// embedding, which starts much sooner.
    pub mode: Option<SpeakerMode>,
    /// Other than one, the speaker's influence is amplified, at twice the work.
    pub cfg_scale: f32,
    /// Values for `loudness`, `fmax` and `speaking_rate`.
    pub conditions: Vec<(String, Level)>,
    /// Rows of silence the speech starts from.
    pub silence_frames: usize,
    /// Decode the end of the recording before the speech, for the codec to start warm. Only has
    /// an effect with at most four rows of silence.
    pub decode_context: bool,
    /// Stop after this many frames of speech, 15 a second.
    pub max_frames: Option<usize>,
    /// How far below the codec's level to stay.
    pub headroom_db: f32,
}

/// A loaded model.
pub struct Zonos3 {
    cfg: Config,
    files: AssetSource,
    weights: Option<String>,
    device: Device,
    tokenizer: Tokenizer,
    lm: Lm,
    decoder: Decoder,
    voices: Vec<Voice>,
    /// The last voice's recording, already read by the language model.
    primed: Option<(String, Cache)>,
    /// The codes of the last speech.
    codes: Vec<i32>,
}

/// The rows a request adds to the voice's, and what they start from.
struct Prompt {
    cache: Cache,
    rows: Vec<f32>,
}

impl Zonos3 {
    /// Load the model in `files`: either a GGUF pair, the Q8_0 one if there are several, or the
    /// transformers package.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        Self::load(files, None, device)
    }

    /// Load with the language model in the file `weights`.
    pub fn from_source_with(files: &AssetSource, weights: &str, device: Device) -> Result<Self> {
        Self::load(files, Some(weights), device)
    }

    fn load(files: &AssetSource, weights: Option<&str>, device: Device) -> Result<Self> {
        let checkpoint = Checkpoint::open(files, weights)?;
        let w = checkpoint.weights()?;
        let cfg = &checkpoint.config;
        let decoder = Decoder::new(&cfg.codec, &w, CODEC_FRAMES, device).context("codec")?;
        let lm = Lm::new(&cfg.lm, &w, device).context("language model")?;
        let voices = voice::list(files, &w, cfg.lm.n_codebooks, cfg.lm.dim)?;
        w.check_all_used()?;
        Ok(Self {
            lm,
            decoder,
            voices,
            tokenizer: checkpoint.tokenizer.clone(),
            cfg: cfg.clone(),
            files: files.clone(),
            weights: weights.map(str::to_string),
            device,
            primed: None,
            codes: Vec::new(),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate as u32
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Voice names, the default first.
    pub fn voices(&self) -> Vec<String> {
        self.voices.iter().map(|v| v.name.clone()).collect()
    }

    /// The codes of [`Options::language`].
    pub fn languages(&self) -> Vec<String> {
        let all = self.cfg.generation.languages.iter();
        all.map(|l| l.0.clone()).collect()
    }

    /// The release's settings.
    pub fn options(&self) -> Options {
        let g = &self.cfg.generation;
        Options {
            language: "en_us".to_string(),
            normalize: true,
            sampling: Sampling {
                temperature: g.temperature,
                topk: g.topk,
                top_p: g.top_p,
                min_p: g.min_p,
                repetition_penalty: g.repetition_penalty,
                repetition_window: g.repetition_window,
                repetition_codebooks: g.repetition_codebooks,
            },
            seed: 0,
            mode: None,
            cfg_scale: 1.0,
            conditions: Vec::new(),
            silence_frames: g.silence_prefill_frames,
            decode_context: false,
            max_frames: None,
            headroom_db: g.headroom_db,
        }
    }

    /// Read `text`, handing out audio in blocks as it is made. `on_block` returns false to stop.
    ///
    /// Speech that reaches the end of the model's context is an error after its last block.
    pub fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        self.speak_streaming_with(text, voice, &self.options(), on_block)
    }

    /// Read `text` and return all of the audio.
    pub fn speak(&mut self, text: &str, voice: Option<&str>, opts: &Options) -> Result<Vec<f32>> {
        let mut audio = Vec::new();
        self.speak_streaming_with(text, voice, opts, &mut |block| {
            audio.extend_from_slice(block);
            true
        })?;
        Ok(audio)
    }

    /// [`Self::speak_streaming`] with options.
    pub fn speak_streaming_with(
        &mut self,
        text: &str,
        voice: Option<&str>,
        opts: &Options,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        // A request that cannot be read is refused before the voice is.
        let suffix = self.suffix(text, opts, false)?;
        let i = match voice {
            None => 0,
            Some(name) => (self.voices.iter())
                .position(|v| v.name.eq_ignore_ascii_case(name.trim()))
                .ok_or_else(|| anyhow!("no voice {name:?}, there are {:?}", self.voices()))?,
        };
        let voice = (self.voices.get(i)).context("the model has no voices file")?;
        let has_recording = voice.codes.is_some() || voice.rows.is_some();
        // Reading a recording takes too long in a page.
        let has_recording =
            has_recording && !(cfg!(target_arch = "wasm32") && voice.embedding.is_some());
        let mode = opts.mode.unwrap_or(match has_recording {
            true => SpeakerMode::Reference,
            false => SpeakerMode::Embedding,
        });
        let mut context = Vec::new();
        let start = if mode == SpeakerMode::Embedding {
            let embedding = (voice.embedding.as_deref()).with_context(|| {
                format!("the files have no speaker embedding of {}", voice.name)
            })?;
            Prompt {
                rows: self.lm.speaker(embedding)?,
                cache: self.lm.new_cache(),
            }
        } else {
            context = voice.codes.clone().unwrap_or_default();
            Prompt {
                cache: self.prime(i)?,
                rows: Vec::new(),
            }
        };
        self.generate(start, suffix, text, &context, opts, on_block)
    }

    /// Read `text` as a speaker that is not among the voices.
    pub fn speak_as(
        &mut self,
        text: &str,
        speaker: &Speaker,
        opts: &Options,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        let suffix = self.suffix(text, opts, false)?;
        let mut cache = self.lm.new_cache();
        let (rows, context) = match speaker {
            Speaker::Nobody => (Vec::new(), &[][..]),
            Speaker::Embedding(e) => (self.lm.speaker(e)?, &[][..]),
            Speaker::Codes(codes) => {
                let rows = self.recording(codes)?;
                self.lm.feed(&mut cache, &rows)?;
                (Vec::new(), &codes[..])
            }
        };
        self.generate(
            Prompt { cache, rows },
            suffix,
            text,
            context,
            opts,
            on_block,
        )
    }

    /// The speaker encoder's embedding of a clip, for [`Speaker::Embedding`]. `channels` have the
    /// same length; at most a minute is used.
    ///
    /// The encoder is built for the clip's length and dropped again.
    pub fn embed_speaker(&self, channels: &[&[f32]], sample_rate: u32) -> Result<Vec<f32>> {
        let checkpoint = Checkpoint::open(&self.files, self.weights.as_deref())?;
        let w = checkpoint.weights()?;
        speaker::embed(&self.cfg.speaker, &w, channels, sample_rate, self.device)
    }

    /// The codec frames of the last speech, `[frames, codebooks]`, with the silence before it.
    pub fn last_codes(&self) -> &[i32] {
        &self.codes
    }

    /// The text as it will be read.
    pub fn normalize(&self, text: &str, opts: &Options) -> Result<String> {
        let code = opts.language.trim().to_lowercase().replace('-', "_");
        let grammar = (self.cfg.generation.languages.iter())
            .find(|l| l.0 == code)
            .with_context(|| {
                format!(
                    "no language {:?}, there are {}",
                    opts.language,
                    self.languages().join(", ")
                )
            })?;
        if text.contains(['\u{e000}', '\u{e001}']) {
            bail!("the model has no phoneme tokens: remove the U+E000 and U+E001 groups");
        }
        let text = textnorm::collapse_line_breaks(text);
        Ok(match grammar.1.as_deref() {
            Some("en") if opts.normalize => {
                textnorm::english(&text, &self.cfg.generation.markup_tags)
            }
            _ => text,
        })
    }

    /// The prompt rows of a recording's codes, each codebook a row later than the one before.
    fn recording(&self, codes: &[i32]) -> Result<Vec<f32>> {
        let (lm, n) = (&self.cfg.lm, self.cfg.lm.n_codebooks);
        if codes.is_empty() || !codes.len().is_multiple_of(n) {
            bail!("a recording is frames of {n} codes");
        }
        if (codes.iter()).any(|&c| c < 0 || c as usize >= lm.codebook_size) {
            bail!("a recording's codes are below {}", lm.codebook_size);
        }
        let codes = self.read_part(codes);
        self.lm.embed(&self.delayed(codes, codes.len() / n + n - 1))
    }

    /// The part of a recording's codes that the language model reads.
    fn read_part<'c>(&self, codes: &'c [i32]) -> &'c [i32] {
        let lm = &self.cfg.lm;
        &codes[..codes.len().min(lm.reference_max_frames * lm.n_codebooks)]
    }

    /// The first `rows` rows of delayed codes, without text.
    fn delayed(&self, codes: &[i32], rows: usize) -> Vec<i32> {
        let (lm, n) = (&self.cfg.lm, self.cfg.lm.n_codebooks);
        let mut out = Vec::with_capacity(rows * (n + 1));
        for row in 0..rows {
            out.extend((0..n).map(|book| {
                let frame = row.checked_sub(book);
                let code = frame.and_then(|f| codes.get(f * n + book));
                code.copied().unwrap_or(lm.audio_pad_id as i32)
            }));
            out.push(lm.text_vocab as i32);
        }
        out
    }

    /// The prompt rows after the speaker: conditions, text and silence. With `unknown` the
    /// conditions say nothing.
    fn suffix(&self, text: &str, opts: &Options, unknown: bool) -> Result<Vec<f32>> {
        opts.sampling.check()?;
        if !(opts.cfg_scale >= 0.0 && opts.cfg_scale.is_finite()) {
            bail!("the guidance scale is {}", opts.cfg_scale);
        }
        if !opts.headroom_db.is_finite() {
            bail!("the headroom is {} dB", opts.headroom_db);
        }
        if opts.max_frames == Some(0) {
            bail!("no frames are asked for");
        }
        let (lm, g) = (&self.cfg.lm, &self.cfg.generation);
        if opts.silence_frames > g.silence_prefill_max_frames {
            bail!("at most {} rows of silence", g.silence_prefill_max_frames);
        }
        for (name, _) in &opts.conditions {
            if !lm.conditions.iter().any(|c| c.name == *name) {
                let all: Vec<&str> = lm.conditions.iter().map(|c| &c.name[..]).collect();
                bail!("no condition {name:?}, there are {}", all.join(", "));
            }
        }
        let text = self.normalize(text, opts)?;
        if text.trim().is_empty() {
            bail!("the text is empty");
        }

        let mut out = Vec::new();
        for (i, c) in lm.conditions.iter().enumerate() {
            let asked = opts
                .conditions
                .iter()
                .rev()
                .find(|(name, _)| *name == c.name);
            let bucket = match asked.map(|a| a.1) {
                _ if unknown => c.buckets,
                None => c.buckets,
                Some(Level::Bucket(b)) if b <= c.buckets => b,
                Some(Level::Value(x)) if x.is_finite() && !c.edges.is_empty() => {
                    c.edges.partition_point(|e| *e <= x)
                }
                Some(level) => bail!("{} cannot be {level:?}", c.name),
            };
            out.extend(self.lm.condition(i, bucket)?);
        }
        let n = lm.n_codebooks;
        let mut ids = Vec::new();
        for id in self.tokenizer.encode(&text) {
            ids.extend(std::iter::repeat_n(lm.audio_pad_id as i32, n));
            ids.push(id as i32);
        }
        let silence = g.silence_frame.repeat(opts.silence_frames);
        ids.extend(self.delayed(&silence, opts.silence_frames));
        if ids.len() / (n + 1) >= lm.max_seqlen {
            bail!("the text is longer than the model's {} rows", lm.max_seqlen);
        }
        out.extend(self.lm.embed(&ids)?);
        Ok(out)
    }

    /// The cache after the recording of voice `i`.
    fn prime(&mut self, i: usize) -> Result<Cache> {
        let voice = &self.voices[i];
        if let Some((name, cache)) = &self.primed
            && *name == voice.name
        {
            return Ok(cache.clone());
        }
        let rows = match (&voice.codes, &voice.rows) {
            (Some(codes), _) => self.recording(codes)?,
            (None, Some(table)) => {
                let d = self.cfg.lm.dim;
                let mut rows = vec![0.0; table.rows() * d];
                for (i, row) in rows.chunks_exact_mut(d).enumerate() {
                    table.add_row(i, row)?;
                }
                rows
            }
            (None, None) => bail!("the files have no recording of {}", voice.name),
        };
        let name = voice.name.clone();
        let mut cache = self.lm.new_cache();
        self.lm.feed(&mut cache, &rows)?;
        self.primed = Some((name, cache.clone()));
        Ok(cache)
    }

    /// Generate the speech after a prompt. `context` are the recording's codes, if known.
    fn generate(
        &mut self,
        mut prompt: Prompt,
        suffix: Vec<f32>,
        text: &str,
        context: &[i32],
        opts: &Options,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        prompt.rows.extend(suffix);
        let most = self.cfg.lm.max_seqlen;
        let asked = prompt.cache.position + prompt.rows.len() / self.cfg.lm.dim;
        if asked >= most {
            bail!("the prompt has {asked} rows and the model {most}, which leaves none for speech");
        }
        let hidden = self.lm.feed(&mut prompt.cache, &prompt.rows)?;
        let mut branches = vec![(prompt.cache, hidden)];
        // Guidance compares with the same request by nobody in particular.
        if opts.cfg_scale != 1.0 {
            let mut cache = self.lm.new_cache();
            let rows = self.suffix(text, opts, true)?;
            let hidden = self.lm.feed(&mut cache, &rows)?;
            branches.push((cache, hidden));
        }

        let mut out = Output::new(self, opts, context, on_block)?;
        let lm = &self.cfg.lm;
        let (n, eoa) = (lm.n_codebooks, lm.eoa_id as i32);
        let longest = branches.iter().map(|b| b.0.position).max().unwrap_or(0);
        let room = lm.max_seqlen.saturating_sub(longest);
        // The last codebook of a frame comes `n - 1` rows after the first.
        let wanted = opts.max_frames.map(|m| m.saturating_add(n - 1));
        let budget = wanted.map_or(room, |w| w.min(room));
        let mut cut = false;
        let mut rng = Rng::new(opts.seed);
        let mut rows: Vec<Vec<i32>> = Vec::new();
        let mut left = None;
        for made in 0..budget {
            let mut logits = self.lm.logits(&branches[0].1)?;
            if let Some((_, hidden)) = branches.get(1) {
                let twin = self.lm.logits(hidden)?;
                for (x, t) in logits.iter_mut().zip(twin) {
                    *x = t + opts.cfg_scale * (*x - t);
                }
            }
            let mut row = opts.sampling.draw(&logits, &rows, n, &mut rng);
            if opts.silence_frames == 0 && made < n - 1 {
                // Nothing goes before the first frame, so the later codebooks are not due yet.
                row[made + 1..].fill(lm.audio_pad_id as i32);
            }
            // The end is said in one codebook after the other, over as many rows.
            if left.is_none() && row.contains(&eoa) {
                left = Some(n + 1);
            }
            left = left.map(|l| l - 1);
            let last = left == Some(0) || made + 1 == budget;
            let on = out.push(&mut self.decoder, &row, last)?;
            if !on || last {
                cut = on && left != Some(0) && wanted.is_none_or(|w| w > room);
                break;
            }
            let mut ids = row.clone();
            ids.push(lm.text_vocab as i32);
            rows.push(row);
            let x = self.lm.embed(&ids)?;
            for (cache, hidden) in &mut branches {
                *hidden = self.lm.feed(cache, &x)?;
            }
        }
        self.codes = out.codes;
        if cut {
            bail!("the speech was cut off: the model's {most} rows are used up");
        }
        Ok(())
    }
}

/// Generated rows on their way to audio blocks.
struct Output<'f> {
    codebooks: usize,
    eoa: i32,
    /// Delayed rows, the silence before the speech included.
    rows: Vec<Vec<i32>>,
    /// Frames of silence before the speech.
    silence: usize,
    /// Frames of `rows` decoded, or skipped as too early.
    decoded: usize,
    /// Where the speech ends, once known.
    end: Option<usize>,
    /// Decoded samples still to drop.
    drop: usize,
    /// Frames to wait for before the next block.
    wait: usize,
    /// The frames decoded.
    codes: Vec<i32>,
    headroom_db: f32,
    limit_dbfs: f32,
    on_block: &'f mut dyn FnMut(&[f32]) -> bool,
}

impl<'f> Output<'f> {
    fn new(
        tts: &mut Zonos3,
        opts: &Options,
        context: &[i32],
        on_block: &'f mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<Self> {
        let (g, n) = (&tts.cfg.generation, tts.cfg.lm.n_codebooks);
        let context = tts.read_part(context);
        let silence = opts.silence_frames;
        let delayed = tts.delayed(&g.silence_frame.repeat(silence), silence);
        let decoded = silence - silence.min(g.overlap_frames);
        tts.decoder.reset();
        let mut drop = (silence - decoded) * tts.cfg.codec.hop;
        if opts.decode_context && decoded == 0 && !context.is_empty() {
            let frames = context.len() / n;
            let from = frames - frames.min(g.decode_context_frames);
            let ready = tts.decoder.push(&context[from * n..])?;
            drop += (frames - from) * tts.cfg.codec.hop;
            drop -= ready.len();
        }
        Ok(Self {
            codebooks: n,
            eoa: tts.cfg.lm.eoa_id as i32,
            rows: delayed
                .chunks_exact(n + 1)
                .map(|r| r[..n].to_vec())
                .collect(),
            silence,
            decoded,
            end: None,
            drop,
            wait: 1,
            codes: Vec::new(),
            headroom_db: opts.headroom_db,
            limit_dbfs: g.output_limit_dbfs,
            on_block,
        })
    }

    /// Add a generated row and hand out what it completes. Returns false when nobody listens.
    fn push(&mut self, decoder: &mut Decoder, row: &[i32], last: bool) -> Result<bool> {
        if let Some(book) = row.iter().rposition(|&c| c == self.eoa) {
            let end = self.rows.len().saturating_sub(book);
            self.end = Some(self.end.map_or(end, |e| e.min(end)));
        }
        self.rows.push(row.to_vec());
        // A frame is there with its last codebook, `codebooks - 1` rows on.
        let whole = (self.rows.len() + 1).saturating_sub(self.codebooks);
        let until = self.end.map_or(whole, |e| e.min(whole));
        if until <= self.silence {
            return Ok(true);
        }
        // The first block as soon as it can be, then more at a time, up to what a run takes.
        let ready = until - self.decoded;
        let mut audio = Vec::new();
        if ready >= self.wait || last && ready > 0 {
            let mut codes = Vec::with_capacity(ready * self.codebooks);
            for frame in self.decoded..until {
                codes.extend((0..self.codebooks).map(|b| self.rows[frame + b][b]));
            }
            audio = decoder.push(&codes)?;
            self.codes.extend(codes);
            self.decoded = until;
            self.wait = (2 * self.wait).min(decoder.frames());
        }
        if last {
            audio.extend(decoder.finish());
        }
        let skip = self.drop.min(audio.len());
        self.drop -= skip;
        let audio = &mut audio[skip..];
        if audio.is_empty() {
            return Ok(true);
        }
        dsp::output_stage(audio, self.headroom_db, self.limit_dbfs);
        Ok((self.on_block)(audio))
    }
}
