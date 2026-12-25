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

//! The native half of `android/src/main/kotlin/org/rlx/speech/RlxSpeech.kt`. A failure
//! is thrown as a `RuntimeException`. Handles are boxes passed as `jlong`; the Kotlin
//! side serialises their use and never passes one it has closed.

use anyhow::{Context, Result, anyhow, ensure};
use jni::JNIEnv;
use jni::objects::{JClass, JFloatArray, JObject, JObjectArray, JString, JValue};
use jni::sys::{jfloatArray, jint, jlong, jobjectArray, jstring};
use rlx_core::AssetSource;
use rlx_speech::{Recognizer, Synthesizer};

type Asr = Box<dyn Recognizer>;
type Tts = Box<dyn Synthesizer>;

/// `f`'s value, or `or` with a Java exception pending.
fn guard<'l, T>(env: &mut JNIEnv<'l>, or: T, f: impl FnOnce(&mut JNIEnv<'l>) -> Result<T>) -> T {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(env)));
    let message = match r {
        Ok(Ok(v)) => return v,
        Ok(Err(e)) => format!("{e:#}"),
        Err(_) => "internal error in rlx-speech".to_string(),
    };
    // An exception the callback threw stays the one that is reported.
    if !env.exception_check().unwrap_or(true) {
        let _ = env.throw_new("java/lang/RuntimeException", message);
    }
    or
}

fn string(env: &mut JNIEnv, s: &JString) -> Result<Option<String>> {
    if s.is_null() {
        return Ok(None);
    }
    Ok(Some(env.get_string(s)?.into()))
}

fn floats(env: &mut JNIEnv, a: &JFloatArray) -> Result<Vec<f32>> {
    ensure!(!a.is_null(), "pcm is null");
    let mut v = vec![0.0; env.get_array_length(a)? as usize];
    env.get_float_array_region(a, 0, &mut v)?;
    Ok(v)
}

fn strings<'l>(env: &mut JNIEnv<'l>, v: &[String]) -> Result<JObjectArray<'l>> {
    let a = env.new_object_array(v.len() as jint, "java/lang/String", JObject::null())?;
    for (i, s) in v.iter().enumerate() {
        let s = env.new_string(s)?;
        env.set_object_array_element(&a, i as jint, &s)?;
        env.delete_local_ref(s)?;
    }
    Ok(a)
}

/// # Safety
/// `h` is 0 or a live handle of a `T`, used by no other thread.
unsafe fn handle<'a, T>(h: jlong) -> Result<&'a mut T> {
    // SAFETY: the caller's contract.
    unsafe { (h as *mut T).as_mut() }.ok_or_else(|| anyhow!("the model is closed"))
}

fn open<T>(
    env: &mut JNIEnv,
    [model, dir, device]: [&JString; 3],
    f: impl FnOnce(&str, &AssetSource, rlx_runtime::Device) -> Result<T>,
) -> Result<jlong> {
    let model = string(env, model)?.context("model is null")?;
    let dir = string(env, dir)?.context("dir is null")?;
    let device = super::device(string(env, device)?.as_deref())?;
    let m = f(&model, &AssetSource::from_path(dir), device)?;
    Ok(Box::into_raw(Box::new(m)) as jlong)
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_asrOpen<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    model: JString<'l>,
    dir: JString<'l>,
    device: JString<'l>,
) -> jlong {
    guard(&mut env, 0, |env| {
        open::<Asr>(env, [&model, &dir, &device], rlx_speech::recognizer)
    })
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_asrClose<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) {
    guard(&mut env, (), |_| {
        if h != 0 {
            // SAFETY: Kotlin passes a handle from `asrOpen` once.
            drop(unsafe { Box::from_raw(h as *mut Asr) });
        }
        Ok(())
    });
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_asrTranscribe<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    pcm: JFloatArray<'l>,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let pcm = floats(env, &pcm)?;
        // SAFETY: a live handle from `asrOpen` (module contract).
        let text = unsafe { handle::<Asr>(h)? }.transcribe(&pcm)?;
        Ok(env.new_string(text)?.into_raw())
    })
}

/// `[fixed, tentative]`.
#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_asrPush<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    pcm: JFloatArray<'l>,
) -> jobjectArray {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let pcm = floats(env, &pcm)?;
        // SAFETY: a live handle from `asrOpen` (module contract).
        let t = unsafe { handle::<Asr>(h)? }.push(&pcm)?;
        Ok(strings(env, &[t.fixed, t.tentative])?.into_raw())
    })
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_asrFinish<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        // SAFETY: a live handle from `asrOpen` (module contract).
        let text = unsafe { handle::<Asr>(h)? }.finish()?;
        Ok(env.new_string(text)?.into_raw())
    })
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_ttsOpen<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    model: JString<'l>,
    dir: JString<'l>,
    device: JString<'l>,
) -> jlong {
    guard(&mut env, 0, |env| {
        open::<Tts>(env, [&model, &dir, &device], rlx_speech::synthesizer)
    })
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_ttsClose<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) {
    guard(&mut env, (), |_| {
        if h != 0 {
            // SAFETY: Kotlin passes a handle from `ttsOpen` once.
            drop(unsafe { Box::from_raw(h as *mut Tts) });
        }
        Ok(())
    });
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_ttsSampleRate<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) -> jint {
    // SAFETY: a live handle from `ttsOpen` (module contract).
    guard(&mut env, 0, |_| {
        Ok(unsafe { handle::<Tts>(h)? }.sample_rate() as jint)
    })
}

#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_ttsVoices<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) -> jobjectArray {
    guard(&mut env, std::ptr::null_mut(), |env| {
        // SAFETY: a live handle from `ttsOpen` (module contract).
        let voices = unsafe { handle::<Tts>(h)? }.voices();
        Ok(strings(env, &voices)?.into_raw())
    })
}

/// `sink` is a `Native.Sink`: `boolean block(float[])`.
#[unsafe(no_mangle)]
extern "system" fn Java_org_rlx_speech_Native_ttsSpeak<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    text: JString<'l>,
    voice: JString<'l>,
    sink: JObject<'l>,
) {
    guard(&mut env, (), |env| {
        let text = string(env, &text)?.context("text is null")?;
        let voice = string(env, &voice)?;
        let mut failed = None;
        let mut on_block = |b: &[f32]| {
            let mut call = || -> jni::errors::Result<bool> {
                let a: jfloatArray = {
                    let a = env.new_float_array(b.len() as jint)?;
                    env.set_float_array_region(&a, 0, b)?;
                    a.into_raw()
                };
                // SAFETY: the local reference made above, deleted below.
                let a = unsafe { JObject::from_raw(a) };
                let more = env.call_method(&sink, "block", "([F)Z", &[JValue::Object(&a)])?;
                env.delete_local_ref(a)?;
                more.z()
            };
            call().unwrap_or_else(|e| {
                failed = Some(e);
                false
            })
        };
        // SAFETY: a live handle from `ttsOpen` (module contract).
        unsafe { handle::<Tts>(h)? }.speak_streaming(&text, voice.as_deref(), &mut on_block)?;
        failed.map_or(Ok(()), |e| Err(e.into()))
    });
}
