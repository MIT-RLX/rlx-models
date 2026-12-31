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

//! Speech recognition and synthesis in a page, with `wasm-bindgen`, over
//! [`rlx_speech`]. The page fetches a model's files and hands them over:
//!
//! ```js
//! const files = new Files();
//! for (const name of names) files.add(name, new Uint8Array(await (await fetch(base + name)).arrayBuffer()));
//! const asr = new Recognizer("earlybird", files);
//! console.log(asr.transcribe(pcm16k));
//! ```
//!
//! Calls block, so use them from a Web Worker.

use std::collections::HashMap;

use rlx_core::AssetSource;
use rlx_runtime::Device;
use wasm_bindgen::prelude::*;

/// Runs when the module loads: route Rust panics to `console.error`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

/// Set an `RLX_*` setting; do so before building the model it affects.
#[wasm_bindgen]
pub fn set_setting(key: &str, value: &str) {
    rlx_ir::env::set(key, value);
}

/// Names [`Recognizer`] takes in this build.
#[wasm_bindgen]
pub fn recognizers() -> Vec<String> {
    rlx_speech::RECOGNIZERS
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// Names [`Synthesizer`] takes in this build.
#[wasm_bindgen]
pub fn synthesizers() -> Vec<String> {
    rlx_speech::SYNTHESIZERS
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn device(backend: Option<&str>) -> Result<Device, JsError> {
    match backend.unwrap_or("cpu") {
        "cpu" => Ok(Device::Cpu),
        "webgl" if cfg!(feature = "webgl") => Ok(Device::OpenGl),
        other => Err(JsError::new(&format!(
            "backend {other:?} is not in this build: \"cpu\", or \"webgl\" with that feature"
        ))),
    }
}

fn js_err(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

/// A model's files, by name, as the page fetched them.
#[wasm_bindgen]
#[derive(Default)]
pub struct Files {
    map: HashMap<String, Vec<u8>>,
}

#[wasm_bindgen]
impl Files {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Files {
        Files::default()
    }

    /// Add one file under its name in the checkpoint.
    pub fn add(&mut self, name: &str, bytes: Vec<u8>) {
        self.map.insert(name.to_string(), bytes);
    }

    /// Total bytes held.
    #[wasm_bindgen(getter)]
    pub fn size(&self) -> usize {
        self.map.values().map(Vec::len).sum()
    }
}

impl Files {
    fn take_source(&mut self) -> AssetSource {
        AssetSource::memory(std::mem::take(&mut self.map))
    }
}

/// Speech to text: 16 kHz mono `Float32Array` in.
#[wasm_bindgen]
pub struct Recognizer {
    model: Box<dyn rlx_speech::Recognizer>,
}

#[wasm_bindgen]
impl Recognizer {
    /// Consumes `files`. `backend`: `"cpu"` (default) or `"webgl"`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        model: &str,
        files: &mut Files,
        backend: Option<String>,
    ) -> Result<Recognizer, JsError> {
        let device = device(backend.as_deref())?;
        let model = rlx_speech::recognizer(model, &files.take_source(), device).map_err(js_err)?;
        Ok(Recognizer { model })
    }

    /// The text of a whole recording.
    pub fn transcribe(&mut self, pcm: Vec<f32>) -> Result<String, JsError> {
        self.model.transcribe(&pcm).map_err(js_err)
    }

    /// The next piece of live audio, of any length. Returns `[fixed, tentative]`:
    /// the text that will not change any more and the current guess, to be put directly after it.
    pub fn push(&mut self, pcm: Vec<f32>) -> Result<Vec<String>, JsError> {
        let t = self.model.push(&pcm).map_err(js_err)?;
        Ok(vec![t.fixed, t.tentative])
    }

    /// End the live audio: its final text.
    pub fn finish(&mut self) -> Result<String, JsError> {
        self.model.finish().map_err(js_err)
    }
}

/// Text to speech: mono `Float32Array` out.
#[wasm_bindgen]
pub struct Synthesizer {
    model: Box<dyn rlx_speech::Synthesizer>,
}

#[wasm_bindgen]
impl Synthesizer {
    /// Consumes `files`. `backend`: `"cpu"` (default) or `"webgl"`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        model: &str,
        files: &mut Files,
        backend: Option<String>,
    ) -> Result<Synthesizer, JsError> {
        let device = device(backend.as_deref())?;
        let model = rlx_speech::synthesizer(model, &files.take_source(), device).map_err(js_err)?;
        Ok(Synthesizer { model })
    }

    #[wasm_bindgen(getter)]
    pub fn sample_rate(&self) -> u32 {
        self.model.sample_rate()
    }

    /// Voice names; the first is the default.
    pub fn voices(&self) -> Vec<String> {
        self.model.voices()
    }

    /// `text` as samples.
    pub fn speak(&mut self, text: &str, voice: Option<String>) -> Result<Vec<f32>, JsError> {
        self.model.speak(text, voice.as_deref()).map_err(js_err)
    }

    /// `on_block(Float32Array)` for each block as soon as it is made. Return
    /// `false` from it to stop.
    pub fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<String>,
        on_block: &js_sys::Function,
    ) -> Result<(), JsError> {
        let mut failed = None;
        let mut sink = |block: &[f32]| match on_block
            .call1(&JsValue::NULL, &js_sys::Float32Array::from(block))
        {
            Ok(v) => v.as_bool() != Some(false),
            Err(e) => {
                failed = Some(e);
                false
            }
        };
        self.model
            .speak_streaming(text, voice.as_deref(), &mut sink)
            .map_err(js_err)?;
        match failed {
            Some(e) => Err(JsError::new(&format!("on_block: {e:?}"))),
            None => Ok(()),
        }
    }
}
