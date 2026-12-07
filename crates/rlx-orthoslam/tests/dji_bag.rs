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

//! ROS1 bags written by the `rosbags` library (bz2 and lz4 chunks), read
//! like OrthoSLAM's `dji.read_bag`. Env-gated: `DJI_BAG_DIR` with
//! `flight_bz2.bag` and `flight_lz4.bag` (400 IMU messages at 400 Hz from
//! t = 1000 s, gyro x = 0.01 k; a NavSatFix every 40th with altitude
//! 500 + 0.1 k).

use std::path::PathBuf;

use rlx_orthoslam::dji::{ALTITUDE_TOPIC, IMU_TOPIC, read_bag};

#[test]
fn reads_rosbags_written_bags() {
    let Some(dir) = rlx_ir::env::read_os("DJI_BAG_DIR") else {
        eprintln!("skipped: set DJI_BAG_DIR");
        return;
    };
    for name in ["flight_bz2.bag", "flight_lz4.bag"] {
        let (t, imu, alt) =
            read_bag(&PathBuf::from(&dir).join(name), IMU_TOPIC, ALTITUDE_TOPIC).unwrap();
        assert_eq!(t.len(), 400, "{name}");
        assert!((t[0] - 1000.0).abs() < 1e-9 && (t[399] - 1000.9975).abs() < 1e-9);
        assert!((imu[123][0] - 1.23).abs() < 1e-12 && imu[123][5] == 9.81);
        assert_eq!(alt.len(), 10);
        assert!((alt[3].0 - 1000.3).abs() < 1e-9 && (alt[3].1 - 512.0).abs() < 1e-12);
    }
}

/// The calibrated stream of a flight from its DJI bag (altitude topic) and
/// from its subtitles, against OrthoSLAM's `dji.sensor_stream`. Env-gated:
/// `DJI_RAW_DIR` with `flight.bag`, `flight.srt`, `imu_calibration.json` and
/// the Python streams `py_stream_{bag,srt}.npz` (camera times 1000 + k / 10).
#[test]
fn sensor_stream_matches_orthoslam() {
    use rlx_orthoslam::dji::{RawImu, sensor_stream};
    let Some(dir) = rlx_ir::env::read_os("DJI_RAW_DIR") else {
        eprintln!("skipped: set DJI_RAW_DIR");
        return;
    };
    let dir = PathBuf::from(dir);
    let times: Vec<f64> = (0..120).map(|k| 1000.0 + k as f64 / 10.0).collect();
    for (name, srt) in [("bag", None), ("srt", Some(dir.join("flight.srt")))] {
        let (s, src) = sensor_stream(
            &times,
            &dir.join("imu_calibration.json"),
            RawImu::Bag {
                path: &dir.join("flight.bag"),
                imu_topic: IMU_TOPIC,
                altitude_topic: ALTITUDE_TOPIC,
            },
            srt.as_deref(),
            0.0,
        )
        .unwrap();
        assert!(src.is_some(), "{name}: no altitude source");
        let py = rlx_orthoslam::npz::read_npz(&dir.join(format!("py_stream_{name}.npz"))).unwrap();
        let get = |k: &str| py[k].as_f64().unwrap();
        let close = |a: &[f64], b: &[f64], tol: f64| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
        };
        assert!(
            close(&s.camera_times, &get("camera_times"), 1e-9),
            "{name}: camera times"
        );
        assert!(
            close(&s.imu_times, &get("imu_times"), 1e-9),
            "{name}: imu times"
        );
        let imu: Vec<f64> = s.imu.iter().flatten().copied().collect();
        assert!(close(&imu, &get("imu"), 1e-12), "{name}: imu");
        assert!(
            close(&s.altitude, &get("altitude"), 1e-9),
            "{name}: altitude"
        );
    }
}
