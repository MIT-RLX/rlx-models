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

//! C ABI over [`rlx_speech`] for iOS and Android apps, declared in
//! `include/rlx_speech.h`: open a recognizer or a synthesizer from a directory of
//! model files, transcribe 16 kHz audio (whole or live), speak text.
//!
//! A call that fails returns NULL or `false` and leaves a message for
//! [`rlx_speech_last_error`]. Strings handed out are freed with
//! [`rlx_speech_free_string`]. A handle may move between threads, but only one may
//! use it at a time. Calls block: keep them off the main thread.

#[cfg(target_os = "android")]
mod android;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_speech::{Recognizer, Synthesizer};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn c_string(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap_or_default()
}

/// `f`'s value; an error or a panic becomes the last error of this thread.
fn run<T>(f: impl FnOnce() -> Result<T>) -> Option<T> {
    let message = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(v)) => return Some(v),
        Ok(Err(e)) => format!("{e:#}"),
        Err(p) => {
            let what = p.downcast_ref::<String>().map(String::as_str);
            let what = what.or_else(|| p.downcast_ref::<&str>().copied());
            format!("internal error: {}", what.unwrap_or("panic"))
        }
    };
    LAST_ERROR.with(|c| *c.borrow_mut() = c_string(&message));
    None
}

/// # Safety
/// `p` is NULL or a NUL-terminated string that outlives `'a`.
unsafe fn text<'a>(p: *const c_char, what: &str) -> Result<Option<&'a str>> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: the caller's contract.
    let s = unsafe { CStr::from_ptr(p) };
    Ok(Some(
        s.to_str().with_context(|| format!("{what} is not UTF-8"))?,
    ))
}

/// # Safety
/// `pcm` points at `n` floats, or `n` is 0.
unsafe fn samples<'a>(pcm: *const f32, n: usize) -> Result<&'a [f32]> {
    if n == 0 {
        return Ok(&[]);
    }
    ensure!(!pcm.is_null(), "pcm is NULL");
    // SAFETY: the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts(pcm, n) })
}

fn device(name: Option<&str>) -> Result<Device> {
    let d = match name.unwrap_or("cpu") {
        "cpu" => Device::Cpu,
        "metal" => Device::Metal,
        "coreml" => Device::Ane,
        "vulkan" => Device::Vulkan,
        other => bail!("unknown device {other:?}: cpu, metal, coreml or vulkan"),
    };
    ensure!(
        rlx_runtime::is_available(d),
        "device {:?} is not in this build or not on this machine",
        name.unwrap_or("cpu")
    );
    Ok(d)
}

/// # Safety
/// The strings are NULL or NUL-terminated.
unsafe fn open<T>(
    model: *const c_char,
    dir: *const c_char,
    on: *const c_char,
    f: impl FnOnce(&str, &AssetSource, Device) -> Result<T>,
) -> *mut T {
    run(|| {
        // SAFETY: the caller's contract.
        let (model, dir, on) = unsafe {
            (
                text(model, "model")?,
                text(dir, "dir")?,
                text(on, "device")?,
            )
        };
        let model = model.context("model is NULL")?;
        let files = AssetSource::from_path(Path::new(dir.context("dir is NULL")?));
        Ok(Box::into_raw(Box::new(f(model, &files, device(on)?)?)))
    })
    .unwrap_or(std::ptr::null_mut())
}

/// The message of the last failed call on this thread, "" if none. Valid until the
/// next failing call on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn rlx_speech_last_error() -> *const c_char {
    LAST_ERROR.with(|c| c.borrow().as_ptr())
}

/// Free a string this library handed out.
///
/// # Safety
/// `s` is NULL or such a string, not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_speech_free_string(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: it came from `CString::into_raw`.
        drop(unsafe { CString::from_raw(s) });
    }
}

/// A loaded recognizer.
pub struct RlxAsr(Box<dyn Recognizer>);

/// Open recognizer `model` ("tinyasr", "earlybird", "kirinki", "miskal") from the files in `dir` on
/// `device` ("cpu", "metal", "coreml", "vulkan"; NULL is "cpu"). NULL on failure.
///
/// # Safety
/// The strings are NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_asr_open(
    model: *const c_char,
    dir: *const c_char,
    device: *const c_char,
) -> *mut RlxAsr {
    // SAFETY: forwarded caller contract.
    unsafe {
        open(model, dir, device, |m, f, d| {
            Ok(RlxAsr(rlx_speech::recognizer(m, f, d)?))
        })
    }
}

/// # Safety
/// `m` is NULL or from [`rlx_asr_open`], not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_asr_close(m: *mut RlxAsr) {
    if !m.is_null() {
        // SAFETY: it came from `Box::into_raw`.
        let m = unsafe { Box::from_raw(m) };
        run(|| {
            drop(m);
            Ok(())
        });
    }
}

/// The text of a whole recording of `n` samples, 16 kHz mono. NULL on failure.
///
/// # Safety
/// `m` is a live handle; `pcm` points at `n` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_asr_transcribe(
    m: *mut RlxAsr,
    pcm: *const f32,
    n: usize,
) -> *mut c_char {
    run(|| {
        // SAFETY: the caller's contract.
        let (m, pcm) = unsafe { (m.as_mut().context("handle is NULL")?, samples(pcm, n)?) };
        Ok(c_string(&m.0.transcribe(pcm)?).into_raw())
    })
    .unwrap_or(std::ptr::null_mut())
}

/// The next `n` samples of live audio. `*fixed` becomes the text that will not change
/// any more, `*tentative` the current guess after it. On failure neither is written.
///
/// # Safety
/// `m` is a live handle; `pcm` points at `n` floats; `fixed` and `tentative` are
/// writable or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_asr_push(
    m: *mut RlxAsr,
    pcm: *const f32,
    n: usize,
    fixed: *mut *mut c_char,
    tentative: *mut *mut c_char,
) -> bool {
    run(|| {
        // SAFETY: the caller's contract.
        let (m, pcm) = unsafe { (m.as_mut().context("handle is NULL")?, samples(pcm, n)?) };
        let t = m.0.push(pcm)?;
        for (to, s) in [(fixed, &t.fixed), (tentative, &t.tentative)] {
            if !to.is_null() {
                // SAFETY: not NULL, so writable.
                unsafe { *to = c_string(s).into_raw() };
            }
        }
        Ok(())
    })
    .is_some()
}

/// End the live audio: its final text, or NULL on failure.
///
/// # Safety
/// `m` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_asr_finish(m: *mut RlxAsr) -> *mut c_char {
    run(|| {
        // SAFETY: the caller's contract.
        let m = unsafe { m.as_mut() }.context("handle is NULL")?;
        Ok(c_string(&m.0.finish()?).into_raw())
    })
    .unwrap_or(std::ptr::null_mut())
}

/// A loaded synthesizer.
pub struct RlxTts {
    model: Box<dyn Synthesizer>,
    voices: Vec<CString>,
}

/// Open synthesizer `model` ("phonon", "tiny-voca", "paradee", "chibi-tts"); otherwise as
/// [`rlx_asr_open`].
///
/// # Safety
/// The strings are NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_tts_open(
    model: *const c_char,
    dir: *const c_char,
    device: *const c_char,
) -> *mut RlxTts {
    // SAFETY: forwarded caller contract.
    unsafe {
        open(model, dir, device, |m, f, d| {
            let model = rlx_speech::synthesizer(m, f, d)?;
            let voices = model.voices().iter().map(|v| c_string(v)).collect();
            Ok(RlxTts { model, voices })
        })
    }
}

/// # Safety
/// `m` is NULL or from [`rlx_tts_open`], not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_tts_close(m: *mut RlxTts) {
    if !m.is_null() {
        // SAFETY: it came from `Box::into_raw`.
        let m = unsafe { Box::from_raw(m) };
        run(|| {
            drop(m);
            Ok(())
        });
    }
}

/// Samples a second of the audio; 0 for NULL.
///
/// # Safety
/// `m` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_tts_sample_rate(m: *const RlxTts) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { m.as_ref() }.map_or(0, |m| m.model.sample_rate())
}

/// How many voices there are; 0 for NULL.
///
/// # Safety
/// `m` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_tts_voice_count(m: *const RlxTts) -> usize {
    // SAFETY: the caller's contract.
    unsafe { m.as_ref() }.map_or(0, |m| m.voices.len())
}

/// The name of voice `i` (0 is the default), valid while the handle lives; do not free
/// it. NULL past the last one.
///
/// # Safety
/// `m` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_tts_voice(m: *const RlxTts, i: usize) -> *const c_char {
    // SAFETY: the caller's contract.
    unsafe { m.as_ref() }
        .and_then(|m| m.voices.get(i))
        .map_or(std::ptr::null(), |v| v.as_ptr())
}

/// Receives `n` samples, valid during the call, and the `user` pointer. Return
/// `false` to stop.
pub type RlxTtsBlock =
    Option<unsafe extern "C" fn(pcm: *const f32, n: usize, user: *mut c_void) -> bool>;

/// Speak `text` in `voice` (NULL is the default), calling `on_block` on this thread
/// with each block of samples as soon as it is made.
///
/// # Safety
/// `m` is a live handle, the strings are NULL or NUL-terminated, and `on_block` may be
/// called with `user`. It must not use `m`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlx_tts_speak(
    m: *mut RlxTts,
    text_: *const c_char,
    voice: *const c_char,
    on_block: RlxTtsBlock,
    user: *mut c_void,
) -> bool {
    run(|| {
        // SAFETY: the caller's contract.
        let (m, words, voice) =
            unsafe { (m.as_mut(), text(text_, "text")?, text(voice, "voice")?) };
        let m = m.context("handle is NULL")?;
        let on_block = on_block.context("on_block is NULL")?;
        m.model
            .speak_streaming(words.context("text is NULL")?, voice, &mut |b| {
                // SAFETY: `b` is live for the call; `user` is the caller's.
                unsafe { on_block(b.as_ptr(), b.len(), user) }
            })
    })
    .is_some()
}
