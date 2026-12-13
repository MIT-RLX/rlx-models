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

//! CodeAudio without any published document: encode synthetic signals, decode
//! them, and check the decoder refuses what the reference refuses.

use rlx_qwen_svg::{EncodeOptions, encode_svg, read_audio_parameters, synthesize};

fn chord(rate: u32, seconds: f64) -> Vec<f32> {
    let n = (rate as f64 * seconds) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / rate as f64;
            let env = (std::f64::consts::PI * t / seconds).sin();
            let s: f64 = [220.0, 330.0, 440.0]
                .iter()
                .map(|f| (2.0 * std::f64::consts::PI * f * t).sin())
                .sum();
            (0.2 * env * s) as f32
        })
        .collect()
}

fn snr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    let (mut sig, mut err) = (0.0, 0.0);
    for (&r, &d) in reference.iter().zip(decoded) {
        sig += (r as f64).powi(2);
        err += (r as f64 - d as f64).powi(2);
    }
    10.0 * (sig / err).log10()
}

/// A small valid document, edited by the rejection cases below.
fn minimal() -> String {
    let edges = rlx_qwen_svg::codeaudio::band_edges(16000, 512);
    let bands: String = edges
        .windows(2)
        .map(|w| {
            format!(
                r#"<band lo="{}" hi="{}" knots="0s:-100 0.064s:-100"/>"#,
                w[0], w[1]
            )
        })
        .collect();
    format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg"><g><audio xmlns="urn:audio-mdct" profile="mdct-r16000-h512-q9-legacybg" rate="16000" samples="1024" duration="0.064s" noiseGain="0.5" peak="0.99"><g id="mdct-main"><g at="0s" gainDb="-20"><cosine at="0.032s" gainOffsetDb="0" bins="21:6 44:9 66:6"/></g></g><g id="stochastic-background">{bands}</g></audio></g></svg>"#
    )
}

#[test]
fn tonal_signal_round_trips() {
    let x = chord(16000, 1.0);
    let opts = EncodeOptions {
        background: false,
        ..Default::default()
    };
    let svg = encode_svg(&x, 16000, &opts).unwrap();
    let audio = synthesize(&svg).unwrap();
    assert_eq!(audio.samples.len(), x.len());
    let snr = snr_db(&x, &audio.samples);
    assert!(snr > 15.0, "SNR {snr:.1} dB");
}

#[test]
fn every_profile_rate_and_hop_round_trips() {
    for (rate, hop) in [
        (16000, 128),
        (16000, 512),
        (16000, 1024),
        (24000, 576),
        (24000, 1536),
    ] {
        let x = chord(rate, 0.5);
        let opts = EncodeOptions {
            hop,
            max_bins: 48,
            ..Default::default()
        };
        let svg = encode_svg(&x, rate, &opts).unwrap();
        let p = read_audio_parameters(&svg).unwrap();
        assert_eq!((p.rate, p.hop, p.length), (rate, hop, x.len()));
        let snr = snr_db(&x, &synthesize(&svg).unwrap().samples);
        assert!(snr > 8.0, "rate {rate} hop {hop}: SNR {snr:.1} dB");
    }
}

#[test]
fn background_fills_dropped_energy() {
    // White-ish noise: few kept bins, most energy in the background bands.
    let mut s = 1u32;
    let x: Vec<f32> = (0..16000)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
        })
        .collect();
    let energy = |v: &[f32]| v.iter().map(|&a| (a as f64).powi(2)).sum::<f64>();
    let opts = EncodeOptions {
        max_bins: 4,
        ..Default::default()
    };
    let with = synthesize(&encode_svg(&x, 16000, &opts).unwrap()).unwrap();
    let without = EncodeOptions {
        background: false,
        ..opts
    };
    let dry = synthesize(&encode_svg(&x, 16000, &without).unwrap()).unwrap();
    let ratio = energy(&with.samples) / energy(&x);
    assert!(
        (0.5..2.0).contains(&ratio),
        "background energy ratio {ratio:.2}"
    );
    assert!(energy(&dry.samples) < 0.2 * energy(&x));
}

#[test]
fn minimal_document_decodes() {
    let audio = synthesize(&minimal()).unwrap();
    assert_eq!(audio.samples.len(), 1024);
    assert!(audio.samples.iter().any(|&s| s != 0.0));
    let p = read_audio_parameters(&minimal()).unwrap();
    assert_eq!(p.gains[1], -20);
    assert_eq!(p.bins[512 + 44], 9);
}

#[test]
fn decoder_refuses_what_the_reference_refuses() {
    let doc = minimal();
    let cases: &[(&str, &str, &str)] = &[
        (
            "off-grid timestamp",
            r#"cosine at="0.032s""#,
            r#"cosine at="0.033s""#,
        ),
        ("coefficient past 9", "44:9", "44:10"),
        ("overlapping runs", "21:6 44:9", "21:6 21:9"),
        ("run crosses hop/16", "21:6 44:9", "31:6,6 44:9"),
        ("empty bins", r#"bins="21:6 44:9 66:6""#, r#"bins="""#),
        ("double space", "21:6 44:9", "21:6  44:9"),
        ("leading zero", "21:6", "021:6"),
        ("unsupported hop", "h512", "h500"),
        ("rate outside profile", r#"rate="16000""#, r#"rate="24000""#),
        (
            "duration mismatch",
            r#"duration="0.064s""#,
            r#"duration="0.07s""#,
        ),
        ("peak not 0 / 0.99", r#"peak="0.99""#, r#"peak="0.9""#),
        (
            "noise gain out of range",
            r#"noiseGain="0.5""#,
            r#"noiseGain="3""#,
        ),
        (
            "segment off 16-frame grid",
            r#"<g at="0s" gainDb"#,
            r#"<g at="0.032s" gainDb"#,
        ),
        ("gain out of range", r#"gainDb="-20""#, r#"gainDb="61""#),
        ("band edge", r#"lo="0" hi="10""#, r#"lo="0" hi="11""#),
        ("knots short of the end", "0.064s:-100", "0.032s:-100"),
        ("layer id", "mdct-main", "main"),
        ("doctype", "<svg ", "<!DOCTYPE svg><svg "),
        (
            "not an SVG root",
            r#"xmlns="http://www.w3.org/2000/svg""#,
            r#"xmlns="urn:other""#,
        ),
    ];
    for (what, from, to) in cases {
        assert!(
            doc.contains(from),
            "{what}: pattern {from:?} not in the document"
        );
        let bad = doc.replacen(from, to, 1);
        assert!(read_audio_parameters(&bad).is_err(), "{what}: accepted");
    }
    let two_tracks = doc.replacen(
        "</g></svg>",
        &format!(
            "{}</g></svg>",
            &doc[doc.find("<audio").unwrap()..doc.find("</audio>").unwrap() + 8]
        ),
        1,
    );
    assert!(read_audio_parameters(&two_tracks).is_err());
}

#[test]
fn peak_limit_scales_the_whole_track() {
    let doc = minimal().replace(r#"gainDb="-20""#, r#"gainDb="20""#);
    let limited = synthesize(&doc).unwrap();
    let free = synthesize(&doc.replace(r#"peak="0.99""#, r#"peak="0""#)).unwrap();
    let peak = |v: &[f32]| v.iter().fold(0f32, |m, s| m.max(s.abs()));
    assert!(peak(&free.samples) > 0.99);
    assert!((peak(&limited.samples) - 0.99).abs() < 1e-6);
}

#[test]
fn scene_carries_its_track_as_metadata() {
    let x = chord(16000, 0.5);
    let track = encode_svg(&x, 16000, &EncodeOptions::default()).unwrap();
    let scene = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="#4a7"/><metadata id="av-export-audio"><![CDATA[{track}]]></metadata></svg>"##
    );
    // The scene itself has no track element; the player decodes the CDATA.
    assert!(read_audio_parameters(&scene).is_err());
    let audio = rlx_qwen_svg::codeaudio::synthesize_file(&scene).unwrap();
    assert_eq!(audio.samples, synthesize(&track).unwrap().samples);
}

#[test]
fn accepts_what_a_browser_dom_hands_the_reference() {
    let doc = minimal();
    let reference = synthesize(&doc).unwrap().samples;
    // Each reads, through the DOM, exactly as the minimal document does.
    for (what, from, to) in [
        ("newline between runs", "21:6 44:9", "21:6\n44:9"),
        ("CRLF between runs", "21:6 44:9", "21:6\r\n44:9"),
        ("tab between runs", "21:6 44:9", "21:6\t44:9"),
        ("hex noise gain", r#"noiseGain="0.5""#, r#"noiseGain="0x0""#),
    ] {
        let edited = doc.replacen(from, to, 1);
        let audio = synthesize(&edited).unwrap_or_else(|e| panic!("{what}: {e}"));
        if what != "hex noise gain" {
            assert_eq!(audio.samples, reference, "{what}");
        }
    }
    // A character reference is not normalized: `&#10;` stays a newline.
    assert!(synthesize(&doc.replacen("21:6 44:9", "21:6&#10;44:9", 1)).is_err());
    // The reference's text guard sees declarations outside CDATA and comments.
    let pi = doc.replacen("<svg ", "<?note <!DOCTYPE?><svg ", 1);
    assert!(synthesize(&pi).is_err());
    let commented = doc.replacen("<svg ", "<!-- <!DOCTYPE --><svg ", 1);
    assert!(synthesize(&commented).is_ok());
}
