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

//! The command line, on a tiny random model.

mod common;

use std::path::PathBuf;

use common::{FIXTURES, Reference};
use rlx_zonos3::cli;

/// A folder with the model that is gone after the test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("rlx-zonos3-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).expect("a folder");
        for (name, bytes) in Reference::new(FIXTURES[1].1).package() {
            std::fs::write(path.join(name), bytes).expect("a file");
        }
        Self(path)
    }

    /// Speak the lines of `text` and return the names of the WAV files that are there then.
    fn say_lines(&self, text: &str) -> anyhow::Result<Vec<String>> {
        let path = |name: &str| self.0.join(name).display().to_string();
        std::fs::write(path("lines.txt"), text).expect("a file");
        let (model, lines, out) = (path(""), path("lines.txt"), path("take.wav"));
        let args = [
            "--model",
            &model,
            "--lines",
            &lines,
            "--out",
            &out,
            "--max-seconds",
            "0.005",
        ];
        cli::run(&args.map(str::to_string))?;
        let mut names: Vec<String> = (std::fs::read_dir(&self.0).expect("the folder"))
            .map(|f| f.expect("a file").file_name().display().to_string())
            .filter(|n| n.ends_with(".wav"))
            .collect();
        names.sort();
        Ok(names)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn blank_lines_are_passed_over() {
    let folder = Folder::new("blank");
    let names = folder.say_lines("First.\n\n \t\nSecond.\n");
    assert_eq!(names.expect("speech"), ["take-000.wav", "take-003.wav"]);
    assert!(folder.say_lines("\n \n").is_err());
}

#[test]
fn a_single_line_has_a_number_too() {
    let names = Folder::new("single").say_lines("Only one.\n");
    assert_eq!(names.expect("speech"), ["take-000.wav"]);
}
