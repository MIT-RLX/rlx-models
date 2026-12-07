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

//! Raw DJI sensor inputs (`dji.py`): the Onboard SDK ROS1 bag (IMU and GPS
//! altitude topics), a timestamped IMU CSV, the relative altitude of a video's
//! subtitle track, and the calibrated sensor stream built from them.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

use crate::scene::SensorStream;

pub const IMU_TOPIC: &str = "/dji_osdk_ros/imu";
pub const ALTITUDE_TOPIC: &str = "/dji_osdk_ros/gps_position";

// ------------------------------------------------------------------ ROS1 bag

/// One message of a ROS1 bag: topic, message type, receive time (ns) and
/// its serialized bytes.
#[derive(Debug, Clone)]
pub struct BagMessage {
    pub topic: String,
    pub msg_type: String,
    pub time_ns: i64,
    pub data: Vec<u8>,
}

fn header_fields(h: &[u8]) -> Result<HashMap<String, Vec<u8>>> {
    let mut out = HashMap::new();
    let mut p = 0;
    while p + 4 <= h.len() {
        let n = u32::from_le_bytes(h[p..p + 4].try_into()?) as usize;
        p += 4;
        ensure!(p + n <= h.len(), "truncated bag record header");
        let f = &h[p..p + n];
        let eq = f
            .iter()
            .position(|b| *b == b'=')
            .ok_or_else(|| anyhow!("bag header field without '='"))?;
        out.insert(
            String::from_utf8_lossy(&f[..eq]).into_owned(),
            f[eq + 1..].to_vec(),
        );
        p += n;
    }
    Ok(out)
}

fn u32_field(f: &HashMap<String, Vec<u8>>, k: &str) -> Result<u32> {
    let v = f.get(k).ok_or_else(|| anyhow!("bag record without {k}"))?;
    Ok(u32::from_le_bytes(v[..4].try_into()?))
}

/// Records `(header fields, data)` of a byte stream.
fn records(buf: &[u8]) -> Result<Vec<(HashMap<String, Vec<u8>>, &[u8])>> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 4 <= buf.len() {
        let hl = u32::from_le_bytes(buf[p..p + 4].try_into()?) as usize;
        p += 4;
        ensure!(p + hl + 4 <= buf.len(), "truncated bag record");
        let header = header_fields(&buf[p..p + hl])?;
        p += hl;
        let dl = u32::from_le_bytes(buf[p..p + 4].try_into()?) as usize;
        p += 4;
        ensure!(p + dl <= buf.len(), "truncated bag record data");
        out.push((header, &buf[p..p + dl]));
        p += dl;
    }
    Ok(out)
}

/// Every message of the given topics in a ROS1 (v2.0) bag, by receive time.
pub fn read_bag_messages(path: &Path, topics: &[&str]) -> Result<Vec<BagMessage>> {
    let buf = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let magic = b"#ROSBAG V2.0\n";
    ensure!(
        buf.starts_with(magic),
        "{}: not a ROS1 v2.0 bag",
        path.display()
    );
    let mut conns: HashMap<u32, (String, String)> = HashMap::new();
    let mut raw: Vec<(u32, i64, Vec<u8>)> = Vec::new();
    let visit = |recs: Vec<(HashMap<String, Vec<u8>>, &[u8])>,
                 conns: &mut HashMap<u32, (String, String)>,
                 raw: &mut Vec<(u32, i64, Vec<u8>)>|
     -> Result<Vec<Vec<u8>>> {
        let mut chunks = Vec::new();
        for (h, data) in recs {
            match h.get("op").map(|v| v[0]) {
                Some(0x07) => {
                    let conn = u32_field(&h, "conn")?;
                    let ch = header_fields(data)?;
                    let topic = String::from_utf8_lossy(
                        h.get("topic").or(ch.get("topic")).map_or(&[][..], |v| v),
                    )
                    .into_owned();
                    let ty =
                        String::from_utf8_lossy(ch.get("type").map_or(&[][..], |v| v)).into_owned();
                    conns.insert(conn, (topic, ty));
                }
                Some(0x02) => {
                    let conn = u32_field(&h, "conn")?;
                    let t = h
                        .get("time")
                        .ok_or_else(|| anyhow!("message without time"))?;
                    let sec = u32::from_le_bytes(t[..4].try_into()?) as i64;
                    let nsec = u32::from_le_bytes(t[4..8].try_into()?) as i64;
                    raw.push((conn, sec * 1_000_000_000 + nsec, data.to_vec()));
                }
                Some(0x05) => {
                    let comp =
                        String::from_utf8_lossy(h.get("compression").map_or(&b"none"[..], |v| v))
                            .into_owned();
                    let size = u32_field(&h, "size")? as usize;
                    let mut out = Vec::with_capacity(size);
                    match comp.as_str() {
                        "none" => out.extend_from_slice(data),
                        "bz2" => {
                            bzip2::read::BzDecoder::new(data).read_to_end(&mut out)?;
                        }
                        "lz4" => {
                            lz4_flex::frame::FrameDecoder::new(data).read_to_end(&mut out)?;
                        }
                        other => bail!("unsupported bag chunk compression {other}"),
                    }
                    chunks.push(out);
                }
                _ => {}
            }
        }
        Ok(chunks)
    };
    let top = records(&buf[magic.len()..])?;
    let chunks = visit(top, &mut conns, &mut raw)?;
    for c in &chunks {
        visit(records(c)?, &mut conns, &mut raw)?;
    }
    let mut out: Vec<BagMessage> = raw
        .into_iter()
        .filter_map(|(conn, t, data)| {
            let (topic, ty) = conns.get(&conn)?;
            topics.contains(&topic.as_str()).then(|| BagMessage {
                topic: topic.clone(),
                msg_type: ty.clone(),
                time_ns: t,
                data,
            })
        })
        .collect();
    out.sort_by_key(|m| m.time_ns);
    Ok(out)
}

/// ROS1 little-endian deserializer.
struct Cursor<'a>(&'a [u8], usize);

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        ensure!(self.1 + n <= self.0.len(), "truncated ROS message");
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f64s(&mut self, n: usize) -> Result<Vec<f64>> {
        (0..n).map(|_| self.f64()).collect()
    }
    /// `std_msgs/Header`: the stamp in ns.
    fn header(&mut self) -> Result<i64> {
        let _seq = self.u32()?;
        let sec = self.u32()? as i64;
        let nsec = self.u32()? as i64;
        let n = self.u32()? as usize;
        self.take(n)?;
        Ok(sec * 1_000_000_000 + nsec)
    }
}

/// IMU `(t, gx, gy, gz, ax, ay, az)` and altitude `(t, h)` of a DJI bag
/// (`read_bag`): header stamps where set, duplicate IMU stamps dropped.
#[allow(clippy::type_complexity)]
pub fn read_bag(
    path: &Path,
    imu_topic: &str,
    altitude_topic: &str,
) -> Result<(Vec<f64>, Vec<[f64; 6]>, Vec<(f64, f64)>)> {
    let msgs = read_bag_messages(path, &[imu_topic, altitude_topic])?;
    ensure!(
        msgs.iter().any(|m| m.topic == imu_topic),
        "DJI bag has no IMU topic {imu_topic}"
    );
    let mut imu: BTreeMap<i64, [f64; 6]> = BTreeMap::new();
    let mut alt = Vec::new();
    for m in &msgs {
        let mut c = Cursor(&m.data, 0);
        let ty = m.msg_type.as_str();
        let has_header = matches!(ty, "sensor_msgs/Imu" | "sensor_msgs/NavSatFix");
        let mut t = m.time_ns;
        if has_header {
            let h = c.header()?;
            if h > 0 {
                t = h;
            }
        }
        if m.topic == imu_topic {
            ensure!(ty == "sensor_msgs/Imu", "IMU topic carries {ty}");
            c.f64s(4 + 9)?; // orientation and its covariance
            let w = c.f64s(3)?;
            c.f64s(9)?;
            let a = c.f64s(3)?;
            // first message of a repeated stamp wins (numpy.unique)
            imu.entry(t).or_insert([w[0], w[1], w[2], a[0], a[1], a[2]]);
        } else {
            let h = match ty {
                "sensor_msgs/NavSatFix" => {
                    c.take(1 + 2)?; // status, service
                    c.f64s(2)?; // latitude, longitude
                    c.f64()?
                }
                "std_msgs/Float64" => c.f64()?,
                "std_msgs/Float32" => f32::from_le_bytes(c.take(4)?.try_into()?) as f64,
                other => bail!("altitude topic carries {other}"),
            };
            if h.is_finite() {
                alt.push((t as f64 * 1e-9, h));
            }
        }
    }
    ensure!(
        imu.len() >= 3,
        "DJI bag contains fewer than three IMU measurements"
    );
    Ok((
        imu.keys().map(|t| *t as f64 * 1e-9).collect(),
        imu.values().copied().collect(),
        alt,
    ))
}

// ------------------------------------------------------------------ CSV and subtitles

/// `time,gx,gy,gz,ax,ay,az` columns of a CSV with a header row (`read_csv_imu`).
pub fn read_csv_imu(path: &Path) -> Result<(Vec<f64>, Vec<[f64; 6]>)> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<String> = lines
        .next()
        .ok_or_else(|| anyhow!("empty IMU CSV"))?
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let col = |k: &str| {
        head.iter()
            .position(|h| h == k)
            .ok_or_else(|| anyhow!("IMU CSV without {k}"))
    };
    let idx = [
        col("time")?,
        col("gx")?,
        col("gy")?,
        col("gz")?,
        col("ax")?,
        col("ay")?,
        col("az")?,
    ];
    let (mut t, mut v) = (Vec::new(), Vec::new());
    for l in lines {
        let f: Vec<&str> = l.split(',').map(str::trim).collect();
        let g = |i: usize| -> Result<f64> {
            Ok(f.get(i)
                .ok_or_else(|| anyhow!("short IMU CSV row"))?
                .parse()?)
        };
        t.push(g(idx[0])?);
        v.push([
            g(idx[1])?,
            g(idx[2])?,
            g(idx[3])?,
            g(idx[4])?,
            g(idx[5])?,
            g(idx[6])?,
        ]);
    }
    Ok((t, v))
}

/// `frame,time` columns of a camera-times CSV.
pub fn read_camera_times(path: &Path) -> Result<(Vec<i64>, Vec<f64>)> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<String> = lines
        .next()
        .ok_or_else(|| anyhow!("empty camera-times CSV"))?
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let fi = head
        .iter()
        .position(|h| h == "frame")
        .ok_or_else(|| anyhow!("camera times without frame"))?;
    let ti = head
        .iter()
        .position(|h| h == "time")
        .ok_or_else(|| anyhow!("camera times without time"))?;
    let (mut f, mut t) = (Vec::new(), Vec::new());
    for l in lines {
        let c: Vec<&str> = l.split(',').map(str::trim).collect();
        f.push(c[fi].parse::<f64>()? as i64);
        t.push(c[ti].parse()?);
    }
    Ok((f, t))
}

fn parse_timecode(s: &str) -> Option<f64> {
    let s = s.trim();
    let (hms, ms) = s.split_once([',', '.'])?;
    let mut p = hms.split(':');
    let (h, m, sec) = (
        p.next()?.parse::<f64>().ok()?,
        p.next()?.parse::<f64>().ok()?,
        p.next()?.parse::<f64>().ok()?,
    );
    Some(h * 3600.0 + m * 60.0 + sec + ms.trim().get(..3)?.parse::<f64>().ok()? / 1000.0)
}

fn relative_altitude(caption: &str) -> Option<f64> {
    let lower = caption.to_lowercase();
    for key in ["rel_alt", "relative_altitude"] {
        let mut from = 0;
        while let Some(i) = lower[from..].find(key) {
            let start = from + i;
            from = start + key.len();
            if start > 0
                && (lower.as_bytes()[start - 1].is_ascii_alphanumeric()
                    || lower.as_bytes()[start - 1] == b'_')
            {
                continue;
            }
            let rest = lower[from..].trim_start();
            let Some(rest) = rest.strip_prefix([':', '=']) else {
                continue;
            };
            let num: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '+' | '-'))
                .collect();
            if let Ok(v) = num.parse() {
                return Some(v);
            }
        }
    }
    None
}

/// Relative altitude of DJI subtitles at the video times (`subtitle_altitude`):
/// captions with `rel_alt`, linearly interpolated, video time 0 at `offset` s
/// into the subtitle timeline.
pub fn subtitle_altitude(path: &Path, video_times: &[f64], offset: f64) -> Result<Vec<f64>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let mut end_time = None;
    for caption in text.split("\n\n") {
        let span = caption.lines().find_map(|l| {
            let (a, b) = l.split_once("-->")?;
            Some((parse_timecode(a)?, parse_timecode(b)?))
        });
        if let (Some((t0, t1)), Some(h)) = (span, relative_altitude(caption)) {
            samples.push((t0, h));
            end_time = Some(t1);
        }
    }
    ensure!(
        samples.len() >= 2,
        "DJI subtitles must contain at least two rel_alt measurements"
    );
    let t0v = video_times[0];
    let q: Vec<f64> = video_times.iter().map(|t| t - t0v + offset).collect();
    ensure!(
        samples.windows(2).all(|w| w[1].0 > w[0].0)
            && q[0] >= samples[0].0 - 0.001
            && *q.last().unwrap() <= end_time.unwrap() + 0.001,
        "DJI subtitle times do not cover the video interval"
    );
    Ok(q.iter().map(|t| interp(&samples, *t)).collect())
}

/// `numpy.interp` with clamped ends.
pub fn interp(xy: &[(f64, f64)], x: f64) -> f64 {
    let i = xy.partition_point(|p| p.0 <= x);
    if i == 0 {
        return xy[0].1;
    }
    if i == xy.len() {
        return xy[xy.len() - 1].1;
    }
    let ((x0, y0), (x1, y1)) = (xy[i - 1], xy[i]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

// ------------------------------------------------------------------ stream

/// Raw sensor sources of a video.
pub enum RawImu<'a> {
    Bag {
        path: &'a Path,
        imu_topic: &'a str,
        altitude_topic: &'a str,
    },
    Csv(&'a Path),
}

/// The calibrated stream of a video (`sensor_stream`): IMU from a bag or a
/// CSV, altitude from subtitles or the bag's altitude topic; returns the
/// stream and the altitude source (None: no altitude).
pub fn sensor_stream(
    video_times: &[f64],
    calibration: &Path,
    imu_source: RawImu<'_>,
    subtitles: Option<&Path>,
    subtitle_offset: f64,
) -> Result<(SensorStream, Option<String>)> {
    let mut metadata: Value = serde_json::from_str(
        &std::fs::read_to_string(calibration)
            .with_context(|| format!("reading {}", calibration.display()))?,
    )?;
    let (imu_times, imu, height_data, altitude_topic) = match imu_source {
        RawImu::Bag {
            path,
            imu_topic,
            altitude_topic,
        } => {
            let (t, v, h) = read_bag(path, imu_topic, altitude_topic)?;
            (t, v, h, Some(altitude_topic))
        }
        RawImu::Csv(path) => {
            let (t, v) = read_csv_imu(path)?;
            (t, v, Vec::new(), None)
        }
    };
    let mut height = vec![0.0; video_times.len()];
    let mut source = None;
    if let Some(srt) = subtitles {
        height = subtitle_altitude(srt, video_times, subtitle_offset)?;
        source = Some("DJI subtitle relative altitude".to_string());
    } else if height_data.len() >= 2 {
        let mut hd = height_data.clone();
        hd.sort_by(|a, b| a.0.total_cmp(&b.0));
        hd.dedup_by(|a, b| a.0 == b.0);
        let period = if hd.len() > 1 {
            let mut d: Vec<f64> = hd.windows(2).map(|w| w[1].0 - w[0].0).collect();
            d.sort_by(|a, b| a.total_cmp(b));
            let n = d.len();
            if n % 2 == 1 {
                d[n / 2]
            } else {
                0.5 * (d[n / 2 - 1] + d[n / 2])
            }
        } else {
            0.0
        };
        // a low-rate altitude topic may start or finish within one sample of the camera interval
        if hd.len() >= 2
            && video_times[0] >= hd[0].0 - period
            && *video_times.last().unwrap() <= hd[hd.len() - 1].0 + period
        {
            height = video_times.iter().map(|t| interp(&hd, *t)).collect();
            source = altitude_topic.map(str::to_string);
        }
    }
    let obj = metadata
        .as_object_mut()
        .ok_or_else(|| anyhow!("IMU calibration must be a JSON object"))?;
    obj.insert("schema".into(), "orthostereo_sensors_v1".into());
    obj.insert("admitted_to_estimator".into(), true.into());
    obj.insert(
        "altitude_source".into(),
        source.clone().map_or(Value::Null, Value::from),
    );
    // ROS stamps are quantized to nanoseconds: align boundary values within rounding
    let mut vt = video_times.to_vec();
    let tol = (2.0 * f64::EPSILON * vt.iter().fold(0f64, |m, t| m.max(t.abs()))).max(1e-9);
    if imu_times[0] - vt[0] > 0.0 && imu_times[0] - vt[0] <= tol {
        vt[0] = imu_times[0];
    }
    let n = vt.len();
    if vt[n - 1] - imu_times[imu_times.len() - 1] > 0.0
        && vt[n - 1] - imu_times[imu_times.len() - 1] <= tol
    {
        vt[n - 1] = imu_times[imu_times.len() - 1];
    }
    let stream = SensorStream::from_parts(
        (0..n as i64).collect(),
        vt,
        imu_times,
        imu,
        height,
        metadata,
    )?;
    Ok((stream, source))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ROS field list: `len name=value` per field.
    fn field_list(fields: &[(&str, &[u8])]) -> Vec<u8> {
        let mut h = Vec::new();
        for (k, v) in fields {
            let f = [k.as_bytes(), b"=", v].concat();
            h.extend_from_slice(&(f.len() as u32).to_le_bytes());
            h.extend_from_slice(&f);
        }
        h
    }

    fn rec(fields: &[(&str, &[u8])], data: &[u8]) -> Vec<u8> {
        let h = field_list(fields);
        let mut out = (h.len() as u32).to_le_bytes().to_vec();
        out.extend(h);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    fn imu_msg(stamp_s: u32, gz: f64, az: f64) -> Vec<u8> {
        let mut m = Vec::new();
        m.extend_from_slice(&0u32.to_le_bytes());
        m.extend_from_slice(&stamp_s.to_le_bytes());
        m.extend_from_slice(&0u32.to_le_bytes());
        m.extend_from_slice(&4u32.to_le_bytes());
        m.extend_from_slice(b"body");
        for v in std::iter::repeat_n(0.0, 13)
            .chain([0.0, 0.0, gz])
            .chain(std::iter::repeat_n(0.0, 9))
            .chain([0.0, 0.0, az])
            .chain(std::iter::repeat_n(0.0, 9))
        {
            m.extend_from_slice(&f64::to_le_bytes(v));
        }
        m
    }

    #[test]
    fn reads_imu_from_an_lz4_chunked_bag() {
        // the connection record's data is the connection header field list
        let conn_fields = field_list(&[
            ("topic", IMU_TOPIC.as_bytes()),
            ("type", b"sensor_msgs/Imu"),
        ]);
        let mut chunk = rec(
            &[
                ("op", &[7]),
                ("conn", &0u32.to_le_bytes()),
                ("topic", IMU_TOPIC.as_bytes()),
            ],
            &conn_fields,
        );
        for (i, t) in [10u32, 11, 11, 12].iter().enumerate() {
            let time = [t.to_le_bytes(), 0u32.to_le_bytes()].concat();
            chunk.extend(rec(
                &[("op", &[2]), ("conn", &0u32.to_le_bytes()), ("time", &time)],
                &imu_msg(*t, i as f64, 9.81),
            ));
        }
        let mut lz = lz4_flex::frame::FrameEncoder::new(Vec::new());
        std::io::Write::write_all(&mut lz, &chunk).unwrap();
        let comp = lz.finish().unwrap();
        let mut bag = b"#ROSBAG V2.0\n".to_vec();
        bag.extend(rec(&[("op", &[3])], &[0u8; 8]));
        bag.extend(rec(
            &[
                ("op", &[5]),
                ("compression", b"lz4"),
                ("size", &(chunk.len() as u32).to_le_bytes()),
            ],
            &comp,
        ));
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.bag");
        std::fs::write(&p, bag).unwrap();
        let (t, v, alt) = read_bag(&p, IMU_TOPIC, ALTITUDE_TOPIC).unwrap();
        assert_eq!(t, vec![10.0, 11.0, 12.0]);
        assert_eq!(v[1][2], 1.0); // the first of the repeated stamps
        assert_eq!(v[0][5], 9.81);
        assert!(alt.is_empty());
    }

    #[test]
    fn subtitle_altitude_interpolates_rel_alt() {
        let srt = "1\n00:00:00,000 --> 00:00:01,000\n[rel_alt: 10.0 abs_alt: 200]\n\n2\n00:00:01,000 --> 00:00:02,000\n[rel_alt: 12.0 abs_alt: 202]\n\n";
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.srt");
        std::fs::write(&p, srt).unwrap();
        let h = subtitle_altitude(&p, &[100.0, 100.5, 101.0, 101.9], 0.0).unwrap();
        assert_eq!(h, vec![10.0, 11.0, 12.0, 12.0]);
        assert!(subtitle_altitude(&p, &[100.0, 103.0], 0.0).is_err());
    }
}
