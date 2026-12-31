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

//! The embedded Silero gives the official ONNX model's probabilities.
//! `silero_jfk_16k.txt` is from `scripts/export_silero_onnx_weights.py
//! --reference` (onnx's reference evaluator).

use rlx_vad::segments::{SegmentParams, speech_segments_silero};
use rlx_vad::silero::{SileroConfig, SileroSession, SileroWeights};

fn jfk() -> Vec<f32> {
    let wav =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/harness/jfk_16k.wav");
    let (sr, pcm) = rlx_vad::load_wav_mono_f32(&wav).expect("wav");
    assert_eq!(sr, rlx_vad::SAMPLE_RATE_16K);
    pcm
}

fn session() -> SileroSession {
    SileroSession::new(SileroWeights::embedded(), SileroConfig::default())
}

#[test]
fn probabilities_are_the_official_models() {
    let want: Vec<f32> = include_str!("silero_jfk_16k.txt")
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    let mut s = session();
    let got: Vec<f32> = jfk()
        .chunks_exact(s.frame_samples())
        .map(|c| s.predict_frame(c).unwrap())
        .collect();
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(&want)
        .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(worst < 1e-3, "off by {worst}");
}

#[test]
fn silence_around_speech_is_no_speech() {
    let speech = jfk();
    let quiet = 2 * rlx_vad::SAMPLE_RATE_16K as usize;
    let mut pcm = vec![0.0f32; quiet];
    pcm.extend(&speech);
    pcm.extend(vec![0.0f32; quiet]);
    let segs = speech_segments_silero(&mut session(), &pcm, &SegmentParams::silero()).unwrap();
    let (first, last) = (segs.first().unwrap().start, segs.last().unwrap().end);
    let slack = rlx_vad::SAMPLE_RATE_16K as usize / 2;
    assert!(first + slack >= quiet, "speech from {first}");
    assert!(last <= quiet + speech.len() + slack, "speech until {last}");
}

#[test]
fn weights_of_another_rate_are_refused() {
    let cfg = SileroConfig {
        sample_rate: rlx_vad::SampleRate::Hz8000,
    };
    let mut s = SileroSession::new(SileroWeights::embedded(), cfg);
    let frame = vec![0.0; s.frame_samples()];
    assert!(s.predict_frame(&frame).is_err());
}
