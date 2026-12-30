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

//! Opening a GGUF file does not read its tensors into memory. This file has one test because the
//! peak is that of the process.
#![cfg(target_os = "linux")]

use rlx_muse_glimmer::{Prompt, Text, Vision};
use rlx_runtime::Device;

mod common;
use common::*;

/// Most memory the process has had, in MB.
fn peak() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let kb = line.unwrap().trim().trim_end_matches(" kB");
    kb.parse::<u64>().unwrap() / 1024
}

#[test]
fn opening_reads_the_header() {
    let dir = Dir::repository("memory", 1);
    let grown = |name: &str| {
        let path = dir.0.join(name);
        std::fs::write(&path, bytes(name).1).unwrap();
        // Zeros at the end that take no room on the disk.
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(400 << 20).unwrap();
        path
    };
    let (text, mmproj) = (grown("15.text.gguf"), grown("15.mmproj.gguf"));
    let template = dir.0.join("chat_template.jinja");
    let before = peak();
    let check = |what: &str| {
        let more = peak() - before;
        assert!(more < 100, "{what}: {more} MB for a small model");
    };
    Prompt::open(&text, Some(&dir.0), Some(&template)).unwrap();
    check("vocabulary");
    Text::open(&text, Device::Cpu).unwrap();
    check("language model");
    Vision::open(&mmproj, Device::Cpu).unwrap();
    check("encoder");
}
