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

//! CodeAudio: the `<audio xmlns="urn:audio-mdct">` track of a Qwen-SVG
//! document, read and synthesized exactly as the JavaScript decoder that
//! Qwen-SVG embeds in its documents does.
//!
//! ```text
//! <audio xmlns="urn:audio-mdct" profile="mdct-r16000-h512-q9-legacybg"
//!        rate="16000" samples="70400" duration="4.4s" noiseGain="0.5" peak="0.99">
//!   <g id="mdct-main">
//!     <g at="0s" gainDb="-32">                      16-frame segment, base gain
//!       <cosine at="0.032s" gainOffsetDb="3" bins="18:-7 37:-8,-6"/>
//!     </g> …
//!   </g>
//!   <g id="stochastic-background">
//!     <band lo="0" hi="5" knots="0s:-100 1.2s:-64 … 4.416s:-100"/>   × 11
//!   </g>
//! </audio>
//! ```
//!
//! Frame `t` is an MDCT frame of `2·hop` samples starting at mix sample
//! `t·hop`; the output drops the first hop. A coefficient `q ∈ −9…9` at frame
//! gain `g` dB weighs its windowed cosine by `sgn(q)·10^(g/20)·(|q|/9)²`. Bins
//! left at zero are filled with uniform noise scaled by their band's envelope
//! (dB, linear between knots), from one xorshift32 stream seeded 73421 that
//! walks frames, then bands, then bins. The mix is accumulated in f32, and
//! the whole output is scaled down when its peak exceeds `peak`.
//!
//! Every validation rule of the reference is kept, so a document this module
//! accepts plays in a browser and one it refuses would not.

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::fdlibm;
use crate::xml::{self, Element};

pub const SVG_NS: &str = "http://www.w3.org/2000/svg";
pub const AUDIO_NS: &str = "urn:audio-mdct";
/// Hops the `q9-legacybg` profiles allow.
pub const HOPS: [usize; 10] = [128, 192, 256, 384, 512, 576, 768, 1024, 1152, 1536];
/// Background band edges in Hz; the last edge is Nyquist.
pub const BAND_EDGES_HZ: [f64; 11] = [
    0.0, 150.0, 300.0, 500.0, 800.0, 1200.0, 1800.0, 2500.0, 3500.0, 4700.0, 6200.0,
];
/// Main-component frames per `<g at gainDb>` segment.
pub const SEGMENT_FRAMES: usize = 16;
/// Longest run of consecutive coefficients in one `bins` chunk.
pub const MAX_RUN: usize = 16;
/// Envelope level at or below which a band is silent.
pub const SILENT_DB: f64 = -100.0;
/// Seed of the noise stream.
pub const NOISE_SEED: u32 = 73421;
/// Longest document the reference accepts (UTF-16 code units).
pub const MAX_SOURCE_LEN: usize = 2_000_000;

/// Everything synthesis needs: a decoded `<audio>` track.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioParams {
    pub rate: u32,
    /// Output samples (`samples=`).
    pub length: usize,
    pub hop: usize,
    /// `ceil(length / hop) + 1`.
    pub frame_count: usize,
    /// `frame_count × hop` quantized coefficients, frame-major.
    pub bins: Vec<i8>,
    /// Gain in dB per frame (0 where no `<cosine>` row sits).
    pub gains: Vec<i32>,
    /// Band edges in bins (`BAND_EDGES_HZ.len() + 1` entries).
    pub edges: Vec<usize>,
    /// Background level in dB, per band per frame.
    pub noise: Vec<Vec<f64>>,
    pub noise_gain: f64,
    /// 0 (off) or 0.99.
    pub peak_limit: f64,
}

/// Synthesized track.
#[derive(Debug, Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub rate: u32,
}

impl Audio {
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / self.rate as f64
    }
}

/// Bin edges of the background bands for a profile.
pub fn band_edges(rate: u32, hop: usize) -> Vec<usize> {
    BAND_EDGES_HZ
        .iter()
        .copied()
        .chain(std::iter::once(rate as f64 / 2.0))
        .map(|hz| {
            let bin = (hz * 2.0 * hop as f64 / rate as f64 - 0.5).ceil();
            bin.clamp(0.0, hop as f64) as usize
        })
        .collect()
}

/// `^-?(?:0|[1-9]\d*)$` within `[min, max]`.
fn integer(value: Option<&str>, min: i64, max: i64) -> Result<i64> {
    let v = value.ok_or_else(|| anyhow!("AudioSVG integer parameter missing"))?;
    let digits = v.strip_prefix('-').unwrap_or(v);
    let canonical = !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'));
    let n: Option<i64> = if canonical && digits.len() <= 16 {
        v.parse().ok()
    } else {
        None
    };
    match n {
        Some(n) if (min..=max).contains(&n) => Ok(n),
        _ => bail!("AudioSVG integer parameter out of range: {v:?}"),
    }
}

/// JavaScript `Number(text)`: decimal literals, `0x` / `0o` / `0b`
/// integers, and empty text as 0.
fn js_number(text: &str) -> f64 {
    let t = text.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
    if t.is_empty() {
        return 0.0;
    }
    for (prefix, radix) in [
        ("0x", 16),
        ("0X", 16),
        ("0o", 8),
        ("0O", 8),
        ("0b", 2),
        ("0B", 2),
    ] {
        if let Some(digits) = t.strip_prefix(prefix) {
            return if !digits.is_empty() && digits.chars().all(|c| c.is_digit(radix)) {
                digits.chars().fold(0.0, |v, c| {
                    v * radix as f64 + c.to_digit(radix).unwrap() as f64
                })
            } else {
                f64::NAN
            };
        }
    }
    if matches!(t, "Infinity" | "+Infinity" | "-Infinity") {
        return if t.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let numeric = t
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'+' | b'e' | b'E'));
    if numeric {
        t.parse().unwrap_or(f64::NAN)
    } else {
        f64::NAN
    }
}

/// `^(?:0|[1-9]\d*)(?:\.\d{max_frac})?s$` → (whole, fraction digits).
fn seconds_parts(value: &str, max_frac: Option<usize>) -> Option<(&str, &str)> {
    let body = value.strip_suffix('s')?;
    let (whole, frac) = match body.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (body, None),
    };
    let whole_ok = !whole.is_empty()
        && whole.bytes().all(|b| b.is_ascii_digit())
        && (whole == "0" || !whole.starts_with('0'));
    let frac_ok = match frac {
        None => true,
        Some(f) => {
            !f.is_empty()
                && f.bytes().all(|b| b.is_ascii_digit())
                && max_frac.is_none_or(|m| f.len() <= m)
        }
    };
    (whole_ok && frac_ok).then_some((whole, frac.unwrap_or("")))
}

/// Frame index of a timestamp, which must sit exactly on the hop grid.
fn frame_of(value: Option<&str>, rate: u32, hop: usize, frame_count: usize) -> Result<usize> {
    let value = value.unwrap_or("");
    let (whole, frac) = seconds_parts(value, Some(7))
        .ok_or_else(|| anyhow!("Invalid AudioSVG timestamp {value:?}"))?;
    let divisor = 10u128.pow(frac.len() as u32);
    let whole: u128 = whole
        .parse()
        .map_err(|_| anyhow!("Invalid AudioSVG timestamp {value:?}"))?;
    let frac: u128 = if frac.is_empty() { 0 } else { frac.parse()? };
    let numerator = whole
        .checked_mul(divisor)
        .and_then(|w| w.checked_add(frac))
        .and_then(|n| n.checked_mul(rate as u128))
        .ok_or_else(|| anyhow!("AudioSVG timestamp {value:?} outside its hop grid"))?;
    let step = divisor * hop as u128;
    let frame = numerator / step;
    if !numerator.is_multiple_of(step) || frame >= frame_count as u128 {
        bail!("AudioSVG timestamp {value:?} outside its hop grid");
    }
    Ok(frame as usize)
}

/// The single CodeAudio track of a Qwen-SVG document.
pub fn audio_element(root: &Element) -> Result<&Element> {
    if !root.is(SVG_NS, "svg") {
        bail!("Malformed SVG: the root is not an SVG <svg> element");
    }
    let mut tracks = Vec::new();
    root.descendants(AUDIO_NS, "audio", &mut tracks);
    match tracks.as_slice() {
        [one] => Ok(one),
        _ => bail!("Expected a single AudioSVG track, found {}", tracks.len()),
    }
}

/// Id of the `<metadata>` in which a scene (visuals + sound) carries its
/// audio as a separate SVG document, as CDATA.
pub const SCENE_AUDIO_ID: &str = "av-export-audio";

/// The document holding a file's CodeAudio track: the text of
/// `#av-export-audio` in a scene, the file itself otherwise — the choice the
/// scene player makes before it decodes.
pub fn track_document(source: &str) -> Result<String> {
    let root = xml::parse(source).context("Malformed SVG")?;
    Ok(match root.by_id(SCENE_AUDIO_ID) {
        Some(meta) => meta.text.clone(),
        None => source.to_string(),
    })
}

/// [`synthesize`] on [`track_document`]: plays a standalone track or a scene.
pub fn synthesize_file(source: &str) -> Result<Audio> {
    synthesize(&track_document(source)?)
}

/// Parse a document and read its track.
pub fn read_audio_parameters(source: &str) -> Result<AudioParams> {
    if source.encode_utf16().count() > MAX_SOURCE_LEN {
        bail!("Invalid SVG source: longer than {MAX_SOURCE_LEN} characters");
    }
    if declares_entities(source) {
        bail!("SVG external declarations are unavailable");
    }
    let root = xml::parse(source).context("Malformed SVG")?;
    if has_parser_error(&root) {
        bail!("Malformed SVG: the document carries a <parsererror>");
    }
    params_from_track(audio_element(&root)?)
}

/// The reference's guard before it parses: with CDATA sections and comments
/// cut out (each up to its first terminator, an unterminated one left in
/// place), any `<!DOCTYPE` or `<!ENTITY`, in any case, refuses the document.
fn declares_entities(source: &str) -> bool {
    let mut markup = String::with_capacity(source.len());
    let mut rest = source;
    loop {
        let cdata = rest.find("<![CDATA[");
        let comment = rest.find("<!--");
        let (at, open, close) = match (cdata, comment) {
            (Some(c), Some(m)) if m < c => (m, "<!--", "-->"),
            (Some(c), _) => (c, "<![CDATA[", "]]>"),
            (None, Some(m)) => (m, "<!--", "-->"),
            (None, None) => break,
        };
        match rest[at + open.len()..].find(close) {
            Some(end) => {
                markup.push_str(&rest[..at]);
                rest = &rest[at + open.len() + end + close.len()..];
            }
            None => {
                // No match here: the scan resumes one character on.
                let step = at + rest[at..].chars().next().map_or(1, char::len_utf8);
                markup.push_str(&rest[..step]);
                rest = &rest[step..];
            }
        }
    }
    markup.push_str(rest);
    let lower = markup.to_ascii_lowercase();
    lower.contains("<!doctype") || lower.contains("<!entity")
}

/// `doc.querySelector("parsererror")`: an element of that name anywhere.
fn has_parser_error(e: &Element) -> bool {
    e.local_name == "parsererror" || e.children.iter().any(has_parser_error)
}

/// Read an `<audio>` element.
pub fn params_from_track(track: &Element) -> Result<AudioParams> {
    let rate = integer(track.attr("rate"), 16000, 24000)? as u32;
    let length = integer(track.attr("samples"), 1, 1_440_000)? as usize;
    let seconds = track.attr("duration").unwrap_or("");
    let profile = track.attr("profile").unwrap_or("");
    let hop: Option<usize> = ["16000", "24000"].iter().find_map(|r| {
        let digits = profile
            .strip_prefix(&format!("mdct-r{r}-h"))?
            .strip_suffix("-q9-legacybg")?;
        (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
            .then(|| digits.parse().ok())?
    });
    let noise_gain = track.attr("noiseGain").map(js_number);
    let peak_limit = track.attr("peak").map(js_number);
    let duration_ok = seconds_parts(seconds, None).is_some()
        && (seconds[..seconds.len() - 1]
            .parse::<f64>()
            .unwrap_or(f64::NAN)
            * rate as f64
            - length as f64)
            .abs()
            <= 0.002;
    let hop = match hop {
        Some(h)
            if (rate == 16000 || rate == 24000)
                && HOPS.contains(&h)
                && profile.starts_with(&format!("mdct-r{rate}-"))
                && duration_ok
                && noise_gain.is_some_and(|g| g.is_finite() && (0.0..=2.0).contains(&g))
                && peak_limit.is_some_and(|p| p == 0.0 || p == 0.99) =>
        {
            h
        }
        _ => bail!("Unsupported AudioSVG profile {profile:?} (rate {rate}, duration {seconds:?})"),
    };
    let (noise_gain, peak_limit) = (noise_gain.unwrap(), peak_limit.unwrap());

    let frame_count = length.div_ceil(hop) + 1;
    let mut bins = vec![0i8; frame_count * hop];
    let mut gains = vec![0i32; frame_count];
    let layer = |node: Option<&Element>, id: &str| {
        node.is_some_and(|n| n.is(AUDIO_NS, "g") && n.attr("id") == Some(id))
    };
    if track.children.len() != 2
        || !layer(track.children.first(), "mdct-main")
        || !layer(track.children.get(1), "stochastic-background")
    {
        bail!("Invalid AudioSVG layers");
    }
    let (main, background) = (&track.children[0], &track.children[1]);
    let frame = |v: Option<&str>| frame_of(v, rate, hop, frame_count);

    let bin_edges = [hop / 16, hop / 4, hop / 2, hop];
    let mut prior_start: i64 = -1;
    let mut prior_frame: i64 = -1;
    for segment in &main.children {
        let start = frame(segment.attr("at"))?;
        let base = integer(segment.attr("gainDb"), -200, 60)?;
        if !segment.is(AUDIO_NS, "g")
            || !start.is_multiple_of(SEGMENT_FRAMES)
            || start as i64 <= prior_start
        {
            bail!("Invalid AudioSVG segment at {:?}", segment.attr("at"));
        }
        prior_start = start as i64;
        for row in &segment.children {
            let t = frame(row.attr("at"))?;
            let gain = base + integer(row.attr("gainOffsetDb"), -260, 260)?;
            if !row.is(AUDIO_NS, "cosine")
                || t < start
                || t >= start + SEGMENT_FRAMES
                || t as i64 <= prior_frame
                || !(-200..=60).contains(&gain)
            {
                bail!("Invalid AudioSVG cosine row at {:?}", row.attr("at"));
            }
            prior_frame = t as i64;
            gains[t] = gain as i32;
            let mut next_bin = 0usize;
            for chunk in row.attr("bins").unwrap_or("").split(' ') {
                let (index, encoded) = chunk
                    .split_once(':')
                    .filter(|(i, e)| {
                        !i.is_empty()
                            && i.bytes().all(|b| b.is_ascii_digit())
                            && e.split(',').all(|v| {
                                let d = v.strip_prefix('-').unwrap_or(v);
                                !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
                            })
                    })
                    .ok_or_else(|| anyhow!("Invalid AudioSVG bin run {chunk:?}"))?;
                let first = integer(Some(index), next_bin as i64, hop as i64 - 1)? as usize;
                let values: Vec<&str> = encoded.split(',').collect();
                next_bin = first + values.len();
                let limit = bin_edges
                    .iter()
                    .copied()
                    .find(|&e| e > first)
                    .unwrap_or(hop);
                if values.len() > MAX_RUN || next_bin > limit {
                    bail!("Invalid AudioSVG bin span {chunk:?}");
                }
                for (offset, v) in values.iter().enumerate() {
                    bins[t * hop + first + offset] = integer(Some(v), -9, 9)? as i8;
                }
            }
        }
    }

    let edges = band_edges(rate, hop);
    if background.children.len() != edges.len() - 1 {
        bail!("AudioSVG band count differs from its profile");
    }
    let mut noise = Vec::with_capacity(edges.len() - 1);
    for (index, band) in background.children.iter().enumerate() {
        if !band.is(AUDIO_NS, "band")
            || integer(band.attr("lo"), 0, hop as i64)? as usize != edges[index]
            || integer(band.attr("hi"), 0, hop as i64)? as usize != edges[index + 1]
        {
            bail!("Invalid AudioSVG band {index}");
        }
        let knots = band
            .attr("knots")
            .unwrap_or("")
            .split(' ')
            .map(|pair| {
                let mut parts = pair.split(':');
                let (at, gain) = (parts.next(), parts.next());
                if parts.next().is_some() {
                    bail!("Invalid AudioSVG band knot {pair:?}");
                }
                Ok((frame(at)?, integer(gain, -120, 10)? as f64))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            knots[0].0 == 0
                && knots.last().unwrap().0 == frame_count - 1
                && knots.windows(2).all(|w| w[1].0 > w[0].0),
            "AudioSVG band knots do not span the track"
        );
        let mut k = 0;
        let envelope = (0..frame_count)
            .map(|t| {
                while k + 2 < knots.len() && t > knots[k + 1].0 {
                    k += 1;
                }
                let (start, low) = knots[k];
                let (end, high) = knots[k + 1];
                low + (high - low) * (t - start) as f64 / (end - start) as f64
            })
            .collect();
        noise.push(envelope);
    }
    Ok(AudioParams {
        rate,
        length,
        hop,
        frame_count,
        bins,
        gains,
        edges,
        noise,
        noise_gain,
        peak_limit,
    })
}

/// `xorshift32` (13, 17, 5): the background noise stream.
#[derive(Debug, Clone)]
pub struct NoiseStream(pub u32);

impl NoiseStream {
    /// Next value, uniform in `[−1, 1)`.
    pub fn next_uniform(&mut self) -> f64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.0 = s;
        s as f64 / 2_147_483_648.0 - 1.0
    }
}

/// Windowed cosine of bin `k` over one `2·hop` frame, by the reference's
/// Chebyshev recurrence (not `cos` per tap: the rounding differs).
pub fn basis(window: &[f64], hop: usize, k: usize) -> Vec<f64> {
    let omega = std::f64::consts::PI * (k as f64 + 0.5) / hop as f64;
    let step = 2.0 * fdlibm::cos(omega);
    let half = hop as f64 / 2.0;
    let mut current = fdlibm::cos(omega * (0.5 + half));
    let mut next = fdlibm::cos(omega * (1.5 + half));
    window
        .iter()
        .map(|&tap| {
            let value = current * tap;
            let later = step * next - current;
            current = next;
            next = later;
            value
        })
        .collect()
}

/// Sine window of `2·hop` taps.
pub fn sine_window(hop: usize) -> Vec<f64> {
    let width = 2 * hop;
    (0..width)
        .map(|j| fdlibm::sin(std::f64::consts::PI * (j as f64 + 0.5) / width as f64))
        .collect()
}

/// Synthesize a track.
pub fn render(p: &AudioParams) -> Result<Audio> {
    let (hop, width) = (p.hop, 2 * p.hop);
    let window = sine_window(hop);
    // Bases on first use: a track touches a fraction of its bins, and the full
    // table at hop 1536 is 38 MB.
    let mut bases: Vec<Option<Vec<f64>>> = vec![None; hop];
    let mut mix = vec![0f32; p.length + 3 * hop];
    let mut amplitudes = vec![0f64; hop];
    let mut noise = NoiseStream(NOISE_SEED);
    let sqrt3 = 3f64.sqrt();
    for t in 0..p.frame_count {
        let offset = t * hop;
        let scale = fdlibm::pow10(p.gains[t] as f64 / 20.0);
        let row = &p.bins[offset..offset + hop];
        for (a, &q) in amplitudes.iter_mut().zip(row) {
            let m = q.unsigned_abs() as f64 / 9.0;
            *a = (q.signum() as f64) * scale * (m * m);
        }
        for (b, envelope) in p.noise.iter().enumerate() {
            let gain = envelope[t];
            let amplitude = if gain <= SILENT_DB {
                0.0
            } else {
                p.noise_gain * fdlibm::pow10(gain / 20.0) * sqrt3
            };
            for k in p.edges[b]..p.edges[b + 1] {
                if row[k] != 0 {
                    continue;
                }
                amplitudes[k] = amplitude * noise.next_uniform();
            }
        }
        for (k, &amplitude) in amplitudes.iter().enumerate() {
            if amplitude == 0.0 {
                continue;
            }
            let basis = bases[k].get_or_insert_with(|| basis(&window, hop, k));
            for (m, &b) in mix[offset..offset + width].iter_mut().zip(basis.iter()) {
                *m = (*m as f64 + amplitude * b) as f32;
            }
        }
    }
    let mut samples = mix[hop..hop + p.length].to_vec();
    let peak = samples.iter().fold(0f64, |m, &s| m.max((s as f64).abs()));
    if samples.iter().any(|s| !s.is_finite()) {
        bail!("AudioSVG synthesis produced invalid samples");
    }
    if p.peak_limit != 0.0 && peak > p.peak_limit {
        let k = p.peak_limit / peak;
        for s in &mut samples {
            *s = (*s as f64 * k) as f32;
        }
    }
    Ok(Audio {
        samples,
        rate: p.rate,
    })
}

/// Parse and synthesize the track of a document.
pub fn synthesize(source: &str) -> Result<Audio> {
    render(&read_audio_parameters(source)?)
}

/// Frame `t` as the decimal timestamp the grid needs (`0s`, `0.032s`, …).
/// `None` when `hop / rate` has no terminating decimal of ≤ 7 digits.
pub fn timestamp(t: usize, hop: usize, rate: u32) -> Option<String> {
    let scaled = t as u128 * hop as u128 * 10_000_000;
    if !scaled.is_multiple_of(rate as u128) {
        return None;
    }
    let units = scaled / rate as u128;
    let (whole, frac) = (units / 10_000_000, units % 10_000_000);
    if frac == 0 {
        return Some(format!("{whole}s"));
    }
    let digits = format!("{frac:07}");
    Some(format!("{whole}.{}s", digits.trim_end_matches('0')))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_edges_at_16k() {
        assert_eq!(
            band_edges(16000, 512),
            [0, 10, 19, 32, 51, 77, 115, 160, 224, 301, 397, 512]
        );
        // The last two bands of a published hop-1024 document.
        assert_eq!(band_edges(16000, 1024)[9..], [602, 794, 1024]);
    }

    #[test]
    fn timestamps_round_trip() {
        for t in [0, 1, 15, 16, 137] {
            let s = timestamp(t, 512, 16000).unwrap();
            assert_eq!(frame_of(Some(&s), 16000, 512, 1000).unwrap(), t);
        }
        assert_eq!(timestamp(30, 512, 16000).unwrap(), "0.96s");
        assert!(timestamp(1, 512, 24000).is_none());
        assert_eq!(timestamp(1, 576, 24000).unwrap(), "0.024s");
        assert!(frame_of(Some("0.033s"), 16000, 512, 1000).is_err());
        assert!(frame_of(Some("00.032s"), 16000, 512, 1000).is_err());
        assert!(frame_of(Some(".032s"), 16000, 512, 1000).is_err());
    }

    #[test]
    fn integers_follow_the_reference_grammar() {
        assert_eq!(integer(Some("-0"), -9, 9).unwrap(), 0);
        assert!(integer(Some("07"), -9, 9).is_err());
        assert!(integer(Some("+7"), -9, 9).is_err());
        assert!(integer(Some("10"), -9, 9).is_err());
        assert!(integer(None, -9, 9).is_err());
    }

    #[test]
    fn noise_stream_first_values() {
        // xorshift32 from 73421, by hand: the reference keeps the state in
        // an int32 but reads it unsigned, so the bits are the same.
        let mut s = 73421u32;
        let mut n = NoiseStream(73421);
        for _ in 0..1000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            assert_eq!(n.next_uniform(), s as f64 / 2_147_483_648.0 - 1.0);
        }
        let v = n.next_uniform();
        assert!((-1.0..1.0).contains(&v));
    }

    #[test]
    fn recurrence_matches_direct_cosine() {
        let hop = 256;
        let w = sine_window(hop);
        for k in [0, 17, 255] {
            let b = basis(&w, hop, k);
            for (r, &v) in b.iter().enumerate() {
                let direct = w[r]
                    * (std::f64::consts::PI / hop as f64
                        * (r as f64 + 0.5 + hop as f64 / 2.0)
                        * (k as f64 + 0.5))
                        .cos();
                assert!((v - direct).abs() < 1e-9, "k {k} r {r}");
            }
        }
    }
}
