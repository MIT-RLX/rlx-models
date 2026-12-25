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

//! The C functions' handling of bad input; `examples/speech.c` runs real models.

use std::ffi::{CStr, c_char};
use std::ptr::{null, null_mut};

use rlx_speech_ffi::*;

fn last_error() -> String {
    // SAFETY: always a NUL-terminated string.
    unsafe { CStr::from_ptr(rlx_speech_last_error()) }
        .to_str()
        .unwrap()
        .to_string()
}

#[test]
fn bad_input_fails_with_a_message() {
    // SAFETY: NULL handles and pointers are allowed, and the strings are literals.
    unsafe {
        assert!(rlx_asr_open(null(), c"/nowhere".as_ptr(), null()).is_null());
        assert_eq!(last_error(), "model is NULL");
        assert!(rlx_asr_open(c"no-such".as_ptr(), c"/nowhere".as_ptr(), null()).is_null());
        assert!(last_error().contains("no-such"), "{}", last_error());
        assert!(rlx_tts_open(c"no-such".as_ptr(), null(), null()).is_null());
        assert_eq!(last_error(), "dir is NULL");
        let (model, dir) = (c"no-such".as_ptr(), c"/nowhere".as_ptr());
        assert!(rlx_tts_open(model, dir, c"abacus".as_ptr()).is_null());
        assert!(last_error().contains("abacus"), "{}", last_error());
        assert!(rlx_tts_open(b"\xff\0".as_ptr().cast(), dir, null()).is_null());
        assert!(last_error().contains("UTF-8"), "{}", last_error());

        let pcm = [0f32; 4];
        assert!(rlx_asr_transcribe(null_mut(), pcm.as_ptr(), 4).is_null());
        assert_eq!(last_error(), "handle is NULL");
        let (mut a, mut b): (*mut c_char, *mut c_char) = (null_mut(), null_mut());
        assert!(!rlx_asr_push(null_mut(), pcm.as_ptr(), 4, &mut a, &mut b));
        assert!(a.is_null() && b.is_null());
        assert!(rlx_asr_finish(null_mut()).is_null());
        assert!(!rlx_tts_speak(null_mut(), dir, null(), None, null_mut()));
        assert_eq!(rlx_tts_sample_rate(null()), 0);
        assert_eq!(rlx_tts_voice_count(null()), 0);
        assert!(rlx_tts_voice(null(), 0).is_null());
        rlx_asr_close(null_mut());
        rlx_tts_close(null_mut());
        rlx_speech_free_string(null_mut());
    }
}

/// Every function the header declares exists, and the other way round.
#[test]
fn header_and_library_agree() {
    let header = include_str!("../include/rlx_speech.h");
    let source = include_str!("../src/lib.rs");
    let mut declared: Vec<&str> = header
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| {
            ["rlx_speech_", "rlx_asr_", "rlx_tts_"]
                .iter()
                .any(|p| w.starts_with(p))
        })
        .collect();
    declared.sort_unstable();
    declared.dedup();
    let mut defined: Vec<&str> = source
        .split("extern \"C\" fn ")
        .skip(1)
        .filter_map(|s| s.split('(').next())
        .filter(|s| s.starts_with("rlx_"))
        .collect();
    defined.sort_unstable();
    assert_eq!(declared, defined);
}
