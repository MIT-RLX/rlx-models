// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! DeepDream in the browser: [`rlx_deepdream`] compiled to wasm32.
//!
//! [`Session`] is the whole state of one page — the network, the compiled
//! graphs (kept while the layers stay the same), and the dream in progress —
//! in plain Rust, so `examples/selftest_native.rs` runs exactly what the page
//! runs. [`DeepDream`] wraps it for JavaScript: the page calls `start` with
//! canvas RGBA pixels, then `step_async` once per gradient step and draws
//! `frame()` between steps, so the image visibly grows octave by octave.
//!
//! Backends: `"cpu"` everywhere, `"webgpu"` with the `webgpu` feature after
//! `await init_webgpu()`. On WebGPU results come back asynchronously, which
//! is why stepping is a Promise on every backend.

use anyhow::{Context, Result, ensure};
use rlx_deepdream::{Backbone, DreamConfig, DreamRun, Dreamer, Objective, Planar};
use rlx_runtime::Device;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;

/// What the page can set, as the JSON object `start` takes. Missing keys
/// keep these defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// Objectives; empty = the model's default.
    pub layers: String,
    pub octaves: usize,
    pub octave_scale: f32,
    pub steps: usize,
    /// Step in 0-255 pixel units, after normalizing by `mean|g|`.
    pub step: f32,
    pub jitter: usize,
    pub tile: usize,
    pub seed: u64,
    /// The input is scaled down so its long side is at most this.
    pub max_size: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            layers: String::new(),
            octaves: 4,
            octave_scale: 1.4,
            steps: 10,
            step: 3.0,
            jitter: 32,
            tile: 384,
            seed: 0xd1ea,
            max_size: 512,
        }
    }
}

impl Options {
    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text).context("options are not JSON")?;
        let d = Self::default();
        let num = |k: &str, def: f64| v.get(k).and_then(Value::as_f64).unwrap_or(def);
        Ok(Self {
            layers: v
                .get("layers")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or(d.layers),
            octaves: num("octaves", d.octaves as f64) as usize,
            octave_scale: num("octaveScale", d.octave_scale as f64) as f32,
            steps: num("steps", d.steps as f64) as usize,
            step: num("step", d.step as f64) as f32,
            jitter: num("jitter", d.jitter as f64) as usize,
            tile: num("tile", d.tile as f64) as usize,
            seed: num("seed", d.seed as f64) as u64,
            max_size: num("maxSize", d.max_size as f64) as usize,
        })
    }

    fn config(&self) -> DreamConfig {
        DreamConfig {
            octaves: self.octaves,
            octave_scale: self.octave_scale,
            steps: self.steps,
            step_size: self.step / 255.0,
            jitter: self.jitter,
            tile: self.tile,
            seed: self.seed,
        }
    }
}

/// RGBA bytes (canvas `ImageData`) → CHW `[0, 1]`; alpha is dropped.
pub fn rgba_to_planar(rgba: &[u8], width: usize, height: usize) -> Result<Planar> {
    ensure!(
        rgba.len() == 4 * width * height,
        "{} bytes for a {width}x{height} RGBA image",
        rgba.len()
    );
    let n = width * height;
    let mut data = vec![0.0; 3 * n];
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        for c in 0..3 {
            data[c * n + i] = px[c] as f32 / 255.0;
        }
    }
    Planar::new(3, height, width, data)
}

/// CHW → opaque RGBA bytes, clamped to `[0, 1]`.
pub fn planar_to_rgba(img: &Planar) -> Vec<u8> {
    let n = img.height * img.width;
    let mut out = vec![255u8; 4 * n];
    for i in 0..n {
        for c in 0..3 {
            out[4 * i + c] = (img.data[c * n + i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

/// A deterministic RGBA test card (smooth colour waves): the self-test's
/// input, identical natively and in the browser.
pub fn test_card(width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * width * height);
    for y in 0..height {
        for x in 0..width {
            let (fx, fy) = (x as f32, y as f32);
            for c in 0..3 {
                let k = c as f32 + 1.0;
                let v = 0.5
                    + 0.3
                        * (0.05 * k * fx + 0.07 * fy + k).sin()
                        * (0.04 * fy - 0.03 * k * fx).cos();
                out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            out.push(255);
        }
    }
    out
}

/// The network, the compiled graphs for the current layers, and the dream
/// in progress.
pub struct Session {
    net: Rc<dyn Backbone>,
    device: Device,
    /// The layers spec the dreamer was built for; its graph cache survives
    /// restarts while they stay the same.
    dreamer: Option<(String, Dreamer)>,
    run: Option<DreamRun>,
    tile: usize,
}

impl Session {
    /// Any supported checkpoint, whole, plus the optional HF JSON files.
    pub fn new(
        weights: Vec<u8>,
        config: Option<&str>,
        preprocessor: Option<&str>,
        device: Device,
    ) -> Result<Self> {
        Ok(Self::with_net(
            rlx_deepdream::load_bytes(weights, config, preprocessor)?,
            device,
        ))
    }

    pub fn with_net(net: Rc<dyn Backbone>, device: Device) -> Self {
        Self {
            net,
            device,
            dreamer: None,
            run: None,
            tile: 0,
        }
    }

    /// Begin a dream on an RGBA image.
    pub fn start(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        opts: &Options,
    ) -> Result<()> {
        let mut img = rgba_to_planar(rgba, width, height)?;
        let long = width.max(height);
        if opts.max_size > 0 && long > opts.max_size {
            let f = opts.max_size as f32 / long as f32;
            img = img.resize(
                ((height as f32 * f).round() as usize).max(16),
                ((width as f32 * f).round() as usize).max(16),
            );
        }
        let layers = if opts.layers.trim().is_empty() {
            self.net.default_objective()
        } else {
            opts.layers.clone()
        };
        self.dreamer_for(&layers)?;
        self.run = Some(DreamRun::new(&img, &opts.config())?);
        self.tile = opts.tile;
        Ok(())
    }

    /// The dreamer for `layers`, rebuilt only when they change (its compiled
    /// graphs are kept otherwise).
    fn dreamer_for(&mut self, layers: &str) -> Result<&mut Dreamer> {
        if self.dreamer.as_ref().map(|(l, _)| l.as_str()) != Some(layers) {
            let objectives = Objective::parse_list(layers)?;
            for o in &objectives {
                if let Some(c) = o.channel {
                    let n = self.net.channels(&o.layer)?;
                    ensure!(c < n, "{} has channels 0–{}", o.layer, n - 1);
                }
            }
            let dreamer = Dreamer::shared(self.net.clone(), objectives, self.device)?;
            self.dreamer = Some((layers.to_string(), dreamer));
        }
        Ok(&mut self.dreamer.as_mut().expect("set above").1)
    }

    /// `[objective, ∂objective/∂image…]` (CHW) for an RGBA image, untiled —
    /// what the self-test compares between the browser and native.
    pub fn gradient(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        layers: &str,
    ) -> Result<Vec<f32>> {
        let img = rgba_to_planar(rgba, width, height)?;
        let (objective, g) = self.dreamer_for(layers)?.gradient(&img)?;
        Ok(std::iter::once(objective).chain(g).collect())
    }

    /// [`Self::gradient`] on any backend, WebGPU included.
    pub async fn gradient_async(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        layers: &str,
    ) -> Result<Vec<f32>> {
        let img = rgba_to_planar(rgba, width, height)?;
        let dreamer = self.dreamer_for(layers)?;
        #[cfg(target_family = "wasm")]
        let (objective, g) = dreamer.gradient_async(&img).await?;
        #[cfg(not(target_family = "wasm"))]
        let (objective, g) = dreamer.gradient(&img)?;
        Ok(std::iter::once(objective).chain(g).collect())
    }

    fn parts(&mut self) -> Result<(&mut Dreamer, &mut DreamRun)> {
        let run = self.run.as_mut().context("call start() first")?;
        let (_, dreamer) = self.dreamer.as_mut().context("call start() first")?;
        Ok((dreamer, run))
    }

    /// One gradient step (synchronous: CPU, or native backends).
    pub fn step(&mut self) -> Result<Value> {
        let tile = self.tile;
        let (dreamer, run) = self.parts()?;
        let x = run.input().context("the dream is finished")?;
        let (objective, g) = dreamer.tiled_gradient(x, tile)?;
        let info = run.apply(objective, &g)?;
        Ok(step_json(run, info))
    }

    /// One gradient step on any backend, WebGPU included.
    pub async fn step_async(&mut self) -> Result<Value> {
        let tile = self.tile;
        let (dreamer, run) = self.parts()?;
        let x = run.input().context("the dream is finished")?;
        #[cfg(target_family = "wasm")]
        let (objective, g) = dreamer.tiled_gradient_async(x, tile).await?;
        #[cfg(not(target_family = "wasm"))]
        let (objective, g) = dreamer.tiled_gradient(x, tile)?;
        let info = run.apply(objective, &g)?;
        Ok(step_json(run, info))
    }

    /// The image so far, at the current octave's size.
    pub fn frame(&self) -> Option<Planar> {
        self.run.as_ref().map(DreamRun::current)
    }

    pub fn channels(&self, layer: &str) -> Result<usize> {
        self.net.channels(layer)
    }

    /// `{family, layers: [{name, channels}], default}` as JSON.
    pub fn describe(&self) -> Result<Value> {
        let layers = self
            .net
            .layers()
            .into_iter()
            .map(|l| Ok(json!({ "name": l, "channels": self.net.channels(&l)? })))
            .collect::<Result<Vec<_>>>()?;
        Ok(json!({
            "family": self.net.family(),
            "layers": layers,
            "default": self.net.default_objective(),
            "multiple": self.net.multiple(),
        }))
    }
}

fn step_json(run: &DreamRun, s: rlx_deepdream::StepInfo) -> Value {
    let (done_steps, total) = run.progress();
    json!({
        "octave": s.octave,
        "octaves": s.octaves,
        "step": s.step,
        "width": s.width,
        "height": s.height,
        "objective": s.objective,
        "progress": done_steps,
        "total": total,
        "done": run.is_done(),
    })
}

// ── JavaScript bindings ─────────────────────────────────────────────────────

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

/// Set up WebGPU; resolves to whether it worked. Await before
/// `new DeepDream(bytes, "webgpu")`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init_webgpu() -> bool {
    // A browser can expose `navigator.gpu` but grant no adapter; wgpu's
    // future would then never settle. Ask first.
    use js_sys::{Function, Promise, Reflect};
    let get = |o: &JsValue, k: &str| Reflect::get(o, &JsValue::from_str(k)).ok();
    let Some(gpu) = get(&js_sys::global(), "navigator")
        .and_then(|n| get(&n, "gpu"))
        .filter(|g| !g.is_undefined() && !g.is_null())
    else {
        return false;
    };
    let Some(request) = get(&gpu, "requestAdapter").and_then(|f| f.dyn_into::<Function>().ok())
    else {
        return false;
    };
    let Ok(promise) = request.call0(&gpu).and_then(|p| p.dyn_into::<Promise>()) else {
        return false;
    };
    match wasm_bindgen_futures::JsFuture::from(promise).await {
        Ok(a) if !a.is_null() && !a.is_undefined() => rlx_runtime::init_webgpu().await,
        _ => false,
    }
}

/// Size of this module's linear memory in bytes: the wasm heap — weights,
/// compiled graphs, activations. It only grows (wasm cannot return pages),
/// so it reads as the high-water mark.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = wasmMemoryBytes)]
pub fn wasm_memory_bytes() -> f64 {
    wasm_bindgen::memory()
        .dyn_into::<js_sys::WebAssembly::Memory>()
        .map(|m| {
            m.buffer()
                .dyn_into::<js_sys::ArrayBuffer>()
                .map_or(0.0, |b| b.byte_length() as f64)
        })
        .unwrap_or(0.0)
}

/// [`test_card`] for JavaScript.
#[wasm_bindgen(js_name = testCard)]
pub fn test_card_js(width: usize, height: usize) -> Vec<u8> {
    test_card(width, height)
}

fn js_err(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

/// A [`Session`] for JavaScript.
#[wasm_bindgen]
pub struct DeepDream {
    session: Rc<RefCell<Session>>,
}

#[wasm_bindgen]
impl DeepDream {
    /// `weights`: a checkpoint's bytes — GoogLeNet, DINOv2, DINOv3, SigLIP /
    /// SigLIP 2, CLIP vision or ViT, as `.safetensors` or a torch file.
    /// Safetensors is read out of the array one tensor at a time, so the file
    /// never enters the wasm heap whole; a torch file is copied in.
    /// `config` / `preprocessor`: the checkpoint's `config.json` /
    /// `preprocessor_config.json` text (needed for a ViT's head count and
    /// pixel statistics; GoogLeNet takes none). `backend`: `"cpu"` (default)
    /// or `"webgpu"`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        weights: js_sys::Uint8Array,
        backend: Option<String>,
        config: Option<String>,
        preprocessor: Option<String>,
    ) -> Result<DeepDream, JsError> {
        let device = match backend.as_deref().unwrap_or("cpu") {
            "cpu" => Device::Cpu,
            "webgpu" | "gpu" if cfg!(feature = "webgpu") => Device::Gpu,
            "webgpu" | "gpu" => return Err(JsError::new("this build has no WebGPU")),
            other => return Err(JsError::new(&format!("unknown backend {other:?}"))),
        };
        let range = |offset: u64, len: usize| -> Result<Vec<u8>> {
            let end = offset + len as u64;
            ensure!(
                end <= weights.length() as u64,
                "range past the end of the weights"
            );
            Ok(weights.subarray(offset as u32, end as u32).to_vec())
        };
        let head = range(0, 9.min(weights.length() as usize)).map_err(js_err)?;
        let net = if head.len() == 9 && head[8] == b'{' {
            let mut st = rlx_deepdream::source::RangeSafetensors::new(range).map_err(js_err)?;
            rlx_deepdream::load_from(&mut st, config.as_deref(), preprocessor.as_deref())
        } else {
            rlx_deepdream::load_bytes(weights.to_vec(), config.as_deref(), preprocessor.as_deref())
        }
        .map_err(js_err)?;
        let session = Session::with_net(net, device);
        Ok(Self {
            session: Rc::new(RefCell::new(session)),
        })
    }

    /// Begin a dream on canvas RGBA pixels; `options` is a JSON object
    /// (`layers`, `octaves`, `octaveScale`, `steps`, `step`, `jitter`,
    /// `tile`, `seed`, `maxSize`).
    pub fn start(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        options: &str,
    ) -> Result<(), JsError> {
        let opts = Options::from_json(options).map_err(js_err)?;
        self.session
            .try_borrow_mut()
            .map_err(|_| JsError::new("a step is in flight"))?
            .start(rgba, width, height, &opts)
            .map_err(js_err)
    }

    /// One gradient step; resolves to a JSON string (`octave`, `step`,
    /// `objective`, `progress`, `total`, `done`, …).
    #[wasm_bindgen(js_name = stepAsync)]
    #[allow(clippy::await_holding_refcell_ref)]
    pub fn step_async(&self) -> js_sys::Promise {
        let session = self.session.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let mut s = session
                .try_borrow_mut()
                .map_err(|_| JsValue::from_str("a step is already in flight"))?;
            let info = s
                .step_async()
                .await
                .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
            Ok(JsValue::from_str(&info.to_string()))
        })
    }

    /// `[objective, ∂objective/∂image…]` (CHW) for RGBA pixels, as a
    /// Promise of a `Float32Array`.
    #[wasm_bindgen(js_name = gradientAsync)]
    #[allow(clippy::await_holding_refcell_ref)]
    pub fn gradient_async(
        &self,
        rgba: Vec<u8>,
        width: usize,
        height: usize,
        layers: String,
    ) -> js_sys::Promise {
        let session = self.session.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let mut s = session
                .try_borrow_mut()
                .map_err(|_| JsValue::from_str("a step is already in flight"))?;
            let out = s
                .gradient_async(&rgba, width, height, &layers)
                .await
                .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
            Ok(js_sys::Float32Array::from(out.as_slice()).into())
        })
    }

    /// The current image as RGBA bytes; size from `frameWidth`/`frameHeight`.
    pub fn frame(&self) -> Vec<u8> {
        self.session
            .borrow()
            .frame()
            .map(|p| planar_to_rgba(&p))
            .unwrap_or_default()
    }

    #[wasm_bindgen(js_name = frameWidth)]
    pub fn frame_width(&self) -> usize {
        self.session.borrow().frame().map_or(0, |p| p.width)
    }

    #[wasm_bindgen(js_name = frameHeight)]
    pub fn frame_height(&self) -> usize {
        self.session.borrow().frame().map_or(0, |p| p.height)
    }

    /// Channel count of a layer (for `layer:channel` objectives).
    pub fn channels(&self, layer: &str) -> Result<usize, JsError> {
        self.session.borrow().channels(layer).map_err(js_err)
    }

    /// The loaded model as JSON: `{family, layers: [{name, channels}],
    /// default, multiple}`.
    pub fn describe(&self) -> Result<String, JsError> {
        Ok(self
            .session
            .borrow()
            .describe()
            .map_err(js_err)?
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_parse_with_defaults() {
        let o = Options::from_json(r#"{"layers":"inception4d:97","steps":20,"step":1.5}"#).unwrap();
        assert_eq!(o.layers, "inception4d:97");
        assert_eq!((o.steps, o.step), (20, 1.5));
        assert_eq!(o.octaves, Options::default().octaves);
        assert!(Options::from_json("nope").is_err());
    }

    #[test]
    fn rgba_round_trips() {
        let card = test_card(7, 5);
        let p = rgba_to_planar(&card, 7, 5).unwrap();
        assert_eq!(planar_to_rgba(&p), card);
    }
}
