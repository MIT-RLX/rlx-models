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

//! End-to-end runs of a recorded flight (`pose_estimator.run`,
//! `queued_replay.run_queued`, `retrieval/delayed.run_delayed`): FlexGlue
//! orthophoto matches on pose-guided crops feed the estimator frame by frame,
//! synchronously, as a live replay at the camera rate with background
//! matching and optimization, or after a prior-free start.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail, ensure};
use rand::rngs::StdRng;
use serde_json::json;

use crate::flexglue::{FlexGlue, MatchOptions, Rgb};
use crate::imu::ImuData;
use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::npz::{self, Array};
use crate::rectify::Rectifier;
use crate::retrieval::DopLocalizer;
use crate::romav2::RomaV2;
use crate::scene::{FrameSource, Orthophoto, SensorStream, tracking_gray};
use crate::startup::FirstPose;
use crate::surface::Surface;
use crate::system::{
    FrameInput, FrameOutput, FramePose, MatchKind, MatchRequest, MatchResult, System, SystemConfig,
};
use crate::video::VideoSource;

/// Which orthophoto constraints stay on after startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapConstraints {
    /// Landmarks and pose fixes (the paper's system).
    Joint,
    /// Pose fixes only.
    Pose,
    /// Landmark factors only.
    Landmarks,
    /// The first map match only; afterwards visual-inertial odometry.
    Startup,
}

/// Frame consumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Every frame, map matches integrated two frames after their request.
    Sync,
    /// Live replay at the camera rate: a bounded frame queue that drops,
    /// map matching in a worker, window optimization on snapshots.
    Async,
}

#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Barometric altitude prior (m); 0 disables it.
    pub altitude_sigma: f64,
    pub use_imu: bool,
    pub map_constraints: MapConstraints,
    pub mode: Mode,
    pub seed: u64,
    /// Rotation (deg) of the start attitude about camera x (experiments).
    pub initial_tilt_deg: f64,
    /// Rotation (deg) of the IMU axes about x (experiments).
    pub imu_axes_deg: f64,
    pub match_options: MatchOptions,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            altitude_sigma: 0.5,
            use_imu: true,
            map_constraints: MapConstraints::Joint,
            mode: Mode::Sync,
            seed: 0,
            initial_tilt_deg: 0.0,
            imu_axes_deg: 0.0,
            match_options: MatchOptions::default(),
        }
    }
}

/// How the first frame is placed on the orthophoto.
#[derive(Debug, Clone)]
pub enum Start {
    /// Known camera-to-world rotation, centre (`z` in the run's height
    /// reference) and height above ground.
    Known { r: Mat3, c: Vec3, agl: f64 },
    /// Coarse rotation, horizontal position and height above ground; the pose
    /// is fitted to the matches of a crop around it.
    Prior { r: Mat3, xy: Vec2, agl: f64 },
    /// Matches and pose of a prior-free localization (`--agl-range`).
    Retrieved(FirstPose),
}

/// The estimator settings of the paper's runs (`estimator_config`).
pub fn estimator_config(stream: &SensorStream, opt: &RunOptions) -> SystemConfig {
    let mut cfg = SystemConfig {
        imu_sig_deg: 0.3,
        imu_sig_min: 0.02,
        imu_adaptive: opt.use_imu,
        inertial: opt.use_imu,
        free_triangulation_ratio: 0.03,
        baro_sig: opt.altitude_sigma,
        dop_latency_frames: if opt.mode == Mode::Sync { 2 } else { 0 },
        reseat_min_inliers: 600,
        reseat_big_m: 10.0,
        reseat_confirm_rel: 0.0,
        seed: opt.seed,
        ba_pose_priors: opt.map_constraints != MapConstraints::Landmarks,
        ..SystemConfig::default()
    };
    cfg.backend.max_kfs = 8;
    cfg.backend.marginalize_tilt_priors = true;
    if matches!(
        opt.map_constraints,
        MapConstraints::Pose | MapConstraints::Startup
    ) {
        cfg.ba_map_sigma = 1e6;
    }
    if opt.use_imu {
        let [g, a, gb, ab] = stream.noise;
        cfg.backend.gyro_noise = g;
        cfg.backend.accel_noise = a;
        cfg.backend.gyro_bias_walk = gb;
        cfg.backend.accel_bias_walk = ab;
        cfg.backend.init_ba_sigma = 0.2;
        let mean: Vec<f64> = stream.metadata["prefix_gyro_mean"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_f64())
            .collect();
        if mean.len() == 3 {
            cfg.init_gyro_bias = stream.q * Vec3::new(mean[0], mean[1], mean[2]);
        }
    } else {
        cfg.imu_sig_deg = cfg.inertial_attitude_sigma_deg;
    }
    cfg
}

// ------------------------------------------------------------------ frames

enum ImageSource {
    Numbered(FrameSource),
    Video(Mutex<VideoSource>),
}

/// The calibrated camera frames: numbered images or a video, optionally
/// rectified from raw footage (`SceneImages`, `RectifiedImages`).
pub struct Frames {
    source: ImageSource,
    rectifier: Option<Rectifier>,
}

impl Frames {
    pub fn numbered(source: FrameSource) -> Self {
        Self {
            source: ImageSource::Numbered(source),
            rectifier: None,
        }
    }

    pub fn video(path: &Path) -> Result<Self> {
        Ok(Self {
            source: ImageSource::Video(Mutex::new(VideoSource::open(path)?)),
            rectifier: None,
        })
    }

    pub fn with_rectifier(mut self, r: Rectifier) -> Self {
        self.rectifier = Some(r);
        self
    }

    /// Number of frames of a video source.
    pub fn video_count(&self) -> Option<usize> {
        match &self.source {
            ImageSource::Video(v) => Some(v.lock().unwrap().info.count),
            ImageSource::Numbered(_) => None,
        }
    }

    pub fn frame(&self, i: i64) -> Result<Rgb> {
        let img = match &self.source {
            ImageSource::Numbered(f) => f.frame(i)?,
            ImageSource::Video(v) => {
                ensure!(i >= 0, "negative frame {i}");
                v.lock().unwrap().frame(i as usize)?
            }
        };
        match &self.rectifier {
            Some(r) => r.apply(&img),
            None => Ok(img),
        }
    }
}

/// Frame inputs of the estimator (`FrameReader`): the image, the tracking
/// image, the start attitude, the altitude relative to the first frame and
/// the IMU samples since the previous read.
struct Reader<'a> {
    stream: &'a SensorStream,
    frames: &'a Frames,
    size: (usize, usize),
    start: i64,
    tilt: Mat3,
    opt: RunOptions,
    imu_rotation: Mat3,
    last_time: f64,
    height_origin: f64,
}

impl<'a> Reader<'a> {
    fn new(
        stream: &'a SensorStream,
        frames: &'a Frames,
        size: (usize, usize),
        start: i64,
        tilt: Mat3,
        opt: &RunOptions,
    ) -> Result<Self> {
        Ok(Self {
            stream,
            frames,
            size,
            start,
            tilt,
            opt: opt.clone(),
            imu_rotation: SO3::exp(&Vec3::new(opt.imu_axes_deg.to_radians(), 0.0, 0.0)).matrix()
                * stream.q,
            last_time: stream.time(start)?,
            height_origin: stream.altitude[stream.index(start)?],
        })
    }

    fn read(&mut self, f: i64) -> Result<(Arc<Rgb>, FrameInput)> {
        let img = Arc::new(self.frames.frame(f)?);
        ensure!(
            (img.w, img.h) == self.size,
            "frame {f} is {}x{}, the camera is {}x{}",
            img.w,
            img.h,
            self.size.0,
            self.size.1
        );
        let t = self.stream.time(f)?;
        let attitude = (f == self.start).then(|| {
            self.tilt
                * SO3::exp(&Vec3::new(self.opt.initial_tilt_deg.to_radians(), 0.0, 0.0))
                    .matrix()
                    .transpose()
        });
        let imu = if self.opt.use_imu {
            let s = self.stream;
            let lo = s.imu_times.partition_point(|x| *x <= self.last_time);
            let hi = s.imu_times.partition_point(|x| *x <= t);
            self.last_time = t;
            (lo..hi)
                .map(|i| {
                    let v = s.imu[i];
                    ImuData {
                        t_ns: (s.imu_times[i] * 1e9).round() as i64,
                        gyro: self.imu_rotation * Vec3::new(v[0], v[1], v[2]),
                        accel: self.imu_rotation * Vec3::new(v[3], v[4], v[5]),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let input = FrameInput {
            frame: f,
            timestamp: t,
            gray: tracking_gray(&img),
            attitude,
            gyro_attitude: None,
            altitude: (self.opt.altitude_sigma > 0.0)
                .then(|| self.stream.altitude[self.stream.index(f).unwrap()] - self.height_origin),
            imu,
        };
        Ok((img, input))
    }
}

// ------------------------------------------------------------------ map matching

/// Orthophoto matching of a camera image around an estimated pose.
pub struct MapMatcher {
    pub model: FlexGlue,
    pub ortho: Arc<Orthophoto>,
    pub k: Mat3,
    pub size: (usize, usize),
    pub options: MatchOptions,
    pub rng: StdRng,
    /// Optional surface model and the first camera's elevation in its height
    /// reference: matches carry surface heights in the run's datum.
    pub surface: Option<(Arc<Surface>, f64)>,
    pub durations_s: Vec<f64>,
}

impl MapMatcher {
    pub fn match_image(
        &mut self,
        id: i64,
        image: &Rgb,
        r: &Mat3,
        c: &Vec3,
        agl: f64,
        pad_m: f64,
    ) -> Result<MatchResult> {
        let begin = Instant::now();
        let (crop, a) =
            self.ortho
                .crop_from_estimate(&self.k, r, c.xy(), agl.max(10.0), self.size, pad_m, 640);
        self.match_crop(id, image, &crop, &a, begin)
    }

    /// Matches against a given map crop (`match_crop`).
    pub fn match_crop(
        &mut self,
        id: i64,
        image: &Rgb,
        crop: &Rgb,
        a: &[[f64; 3]; 2],
        begin: Instant,
    ) -> Result<MatchResult> {
        let m = self
            .model
            .match_pair(image, crop, &self.options, &mut self.rng)?;
        let (sx, sy) = (
            self.size.0 as f64 / image.w as f64,
            self.size.1 as f64 / image.h as f64,
        );
        let mut out = MatchResult {
            id,
            ok: true,
            ..Default::default()
        };
        for (p0, p1) in m.kpts0.iter().zip(&m.kpts1) {
            // FlexGlue pixel edges -> pixel centres, then the camera grid
            let x = Vec2::new(p0[0] as f64 * sx - 0.5, p0[1] as f64 * sy - 0.5);
            let (u, v) = (p1[0] as f64 - 0.5, p1[1] as f64 - 0.5);
            let xy = Vec2::new(
                a[0][0] * u + a[0][1] * v + a[0][2],
                a[1][0] * u + a[1][1] * v + a[1][2],
            );
            if let Some((s, elevation)) = &self.surface {
                let z = s.at(xy.x, xy.y) - elevation;
                if !z.is_finite() {
                    continue;
                }
                out.z.push(z);
            }
            out.x.push(x);
            out.xy.push(xy);
        }
        self.durations_s.push(begin.elapsed().as_secs_f64());
        Ok(out)
    }

    fn request(&mut self, req: &MatchRequest, image: &Rgb) -> MatchResult {
        self.match_image(req.id, image, &req.r, &req.c, req.agl, req.pad_m)
            .unwrap_or_else(|_| failed(req.id))
    }
}

fn failed(id: i64) -> MatchResult {
    MatchResult {
        id,
        ..Default::default()
    }
}

/// A matcher shared by runs (one compiled model for several flights).
pub type SharedMatcher = Arc<Mutex<MapMatcher>>;

// ------------------------------------------------------------------ results

/// Everything a run produces.
pub struct RunResult {
    pub poses: Vec<FramePose>,
    pub timestamps: Vec<f64>,
    pub keyframes: Vec<i64>,
    pub points: Vec<Vec3>,
    pub anchored: Vec<bool>,
    pub triangulated: Vec<bool>,
    /// `(frame, tracks, map tracks, keyframe)`
    pub stats: Vec<(i64, usize, usize, bool)>,
    pub relief: Vec<f64>,
    pub log: Vec<BTreeMap<String, f64>>,
    pub timing: serde_json::Value,
}

fn collect(
    sys: &System,
    stream: &SensorStream,
    stats: Vec<(i64, usize, usize, bool)>,
    timing: serde_json::Value,
) -> RunResult {
    let poses = sys.frame_poses();
    let lms = sys.landmarks();
    RunResult {
        timestamps: poses
            .iter()
            .map(|p| stream.time(p.frame).unwrap_or(f64::NAN))
            .collect(),
        keyframes: sys.keyframe_poses().iter().map(|k| k.0).collect(),
        points: lms.iter().map(|l| l.point()).collect(),
        anchored: lms.iter().map(|l| l.anchored).collect(),
        triangulated: lms.iter().map(|l| l.triangulated).collect(),
        relief: sys
            .log()
            .iter()
            .filter(|e| {
                e.contains_key("relief") && matches!(e.get("fix").map(|v| *v as i64), Some(0 | 3))
            })
            .map(|e| e["relief"])
            .collect(),
        poses,
        stats,
        log: sys.log().to_vec(),
        timing,
    }
}

// ------------------------------------------------------------------ runs

/// Runs the estimator over `frames` (consecutive, increasing) from `start`;
/// `initial_tilt` replaces the accelerometer vertical of the first frame.
#[allow(clippy::too_many_arguments)]
pub fn run(
    stream: &SensorStream,
    images: &Frames,
    matcher: SharedMatcher,
    frames: std::ops::Range<i64>,
    start: Start,
    initial_tilt: Option<Mat3>,
    opt: &RunOptions,
    mut progress: impl FnMut(i64, &FrameOutput),
) -> Result<RunResult> {
    ensure!(
        frames.end > frames.start,
        "the requested frame range is empty"
    );
    let (k, size) = {
        let mut m = matcher.lock().unwrap();
        m.durations_s.clear();
        (m.k, m.size)
    };
    let mut sys = System::new(k, estimator_config(stream, opt));
    let first = frames.start;
    let tilt = match initial_tilt {
        Some(t) => t,
        None => stream.gravity_attitude(first)?,
    };
    let mut reader = Reader::new(stream, images, size, first, tilt, opt)?;

    let begin = Instant::now();
    let (img0, input0) = reader.read(first)?;
    let (m0, pose) = match &start {
        Start::Known { r, c, agl } => (
            matcher
                .lock()
                .unwrap()
                .match_image(-1, &img0, r, c, *agl, 10.0)?,
            Some((*r, c.xy())),
        ),
        Start::Prior { r, xy, agl } => (
            matcher.lock().unwrap().match_image(
                -1,
                &img0,
                r,
                &Vec3::new(xy.x, xy.y, 0.0),
                *agl,
                10.0,
            )?,
            None,
        ),
        Start::Retrieved(fp) => (
            MatchResult {
                id: -1,
                ok: true,
                x: fp.x.clone(),
                xy: fp.xy.clone(),
                z: fp.z.clone(),
                w: Vec::new(),
            },
            Some((fp.r, fp.cxy)),
        ),
    };
    if !sys.initialize(&input0, &m0, pose, 0.0) {
        bail!(
            "the first image could not be localized in the orthophoto ({} matches)",
            m0.x.len()
        );
    }
    if let Start::Prior { xy, .. } = start {
        let c = sys.keyframe_poses()[0].2;
        ensure!(
            (c.xy() - xy).norm() <= 35.0,
            "the first map pose is more than 35 m from the supplied prior"
        );
    }
    let init_s = begin.elapsed().as_secs_f64();
    let startup_only = opt.map_constraints == MapConstraints::Startup;
    let mut stats = Vec::new();
    let mut per_frame = Vec::new();
    let mut record = |f: i64, out: &FrameOutput| {
        stats.push((f, out.n_tracked, out.n_map_tracked, out.keyframe));
        per_frame.push(out.timing_ms.clone());
        progress(f, out);
    };

    let mut timing = json!({});
    if opt.mode == Mode::Async && frames.end - frames.start > 1 {
        let q = run_queued(
            &mut sys,
            reader,
            &matcher,
            frames.clone(),
            startup_only,
            &mut record,
        )?;
        let processing_s = q.elapsed_s;
        let elapsed = begin.elapsed().as_secs_f64();
        timing["async_input_frames"] = json!(q.offered);
        timing["async_input_fps"] = json!(
            q.last_offered_s
                .filter(|s| *s > 0.0)
                .map(|s| q.offered as f64 / s)
        );
        timing["dropped"] = json!(q.dropped);
        timing["dropped_percent"] = json!(if q.offered > 0 {
            100.0 * q.dropped as f64 / q.offered as f64
        } else {
            0.0
        });
        timing["elapsed_s"] = json!(elapsed);
        timing["processing_s"] = json!(processing_s);
    } else {
        let recent: Arc<Mutex<VecDeque<(i64, Arc<Rgb>)>>> = Arc::new(Mutex::new(VecDeque::new()));
        {
            let (matcher, recent) = (matcher.clone(), recent.clone());
            sys.set_matcher(Box::new(move |req: &MatchRequest| {
                if startup_only {
                    return failed(req.id);
                }
                let img = recent
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|(f, _)| *f == req.frame)
                    .map(|(_, i)| i.clone());
                match img {
                    Some(img) => matcher.lock().unwrap().request(req, &img),
                    None => failed(req.id),
                }
            }));
        }
        let loop_start = Instant::now();
        for f in frames.start + 1..frames.end {
            let (img, input) = reader.read(f)?;
            {
                let mut r = recent.lock().unwrap();
                r.push_back((f, img));
                while r.len() > 4 {
                    r.pop_front();
                }
            }
            let out = sys.process(&input);
            record(f, &out);
        }
        sys.flush_matches();
        timing["elapsed_s"] = json!(begin.elapsed().as_secs_f64());
        timing["processing_s"] = json!(loop_start.elapsed().as_secs_f64());
        timing["dropped"] = json!(0);
        timing["dropped_percent"] = json!(0.0);
    }
    let poses = sys.frame_poses().len();
    let processing_s = timing["processing_s"].as_f64().unwrap_or(0.0);
    timing["initialization_s"] = json!(init_s);
    timing["frames_requested"] = json!(frames.end - frames.start);
    timing["poses"] = json!(poses);
    timing["output_poses_per_s"] = json!((poses as f64 - 1.0) / processing_s.max(1e-9));
    timing["match_s"] = json!(matcher.lock().unwrap().durations_s.clone());
    timing["per_frame_ms"] = json!(per_frame);
    Ok(collect(&sys, stream, stats, timing))
}

/// A bounded queue of arriving frames; the IMU of dropped frames goes to
/// the next admitted one (`FrameBuffer`).
struct FrameBuffer {
    state: Mutex<BufferState>,
    cv: Condvar,
}

struct BufferState {
    items: VecDeque<(Arc<Rgb>, FrameInput)>,
    pending_imu: Vec<ImuData>,
    closed: bool,
    error: Option<String>,
    offered: usize,
    dropped: usize,
    last_offered_s: Option<f64>,
}

const BUFFER_CAPACITY: usize = 10;

impl FrameBuffer {
    fn new() -> Self {
        Self {
            state: Mutex::new(BufferState {
                items: VecDeque::new(),
                pending_imu: Vec::new(),
                closed: false,
                error: None,
                offered: 0,
                dropped: 0,
                last_offered_s: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn offer(&self, img: Arc<Rgb>, mut input: FrameInput, epoch: Instant) {
        let mut s = self.state.lock().unwrap();
        s.offered += 1;
        s.last_offered_s = Some(epoch.elapsed().as_secs_f64());
        if s.items.len() == BUFFER_CAPACITY {
            s.dropped += 1;
            let imu = std::mem::take(&mut input.imu);
            s.pending_imu.extend(imu);
            return;
        }
        if !s.pending_imu.is_empty() {
            let mut imu = std::mem::take(&mut s.pending_imu);
            imu.append(&mut input.imu);
            input.imu = imu;
        }
        s.items.push_back((img, input));
        self.cv.notify_all();
    }

    fn take(&self) -> Result<Option<(Arc<Rgb>, FrameInput)>> {
        let mut s = self.state.lock().unwrap();
        while s.items.is_empty() && !s.closed {
            s = self.cv.wait(s).unwrap();
        }
        if let Some(e) = &s.error {
            bail!("input producer failed: {e}");
        }
        Ok(s.items.pop_front())
    }

    fn close(&self, error: Option<String>) {
        let mut s = self.state.lock().unwrap();
        s.closed = true;
        if error.is_some() {
            s.error = error;
        }
        self.cv.notify_all();
    }
}

struct QueuedStats {
    elapsed_s: f64,
    offered: usize,
    dropped: usize,
    last_offered_s: Option<f64>,
}

/// Live replay (`run_queued`): frames arrive at their camera times through
/// a bounded queue, keyframe map requests run in a worker while tracking
/// continues, and the window is optimized on background snapshots.
fn run_queued(
    sys: &mut System,
    mut reader: Reader<'_>,
    matcher: &Arc<Mutex<MapMatcher>>,
    frames: std::ops::Range<i64>,
    startup_only: bool,
    record: &mut dyn FnMut(i64, &FrameOutput),
) -> Result<QueuedStats> {
    let stream = reader.stream;
    let times: Vec<f64> = frames
        .clone()
        .map(|f| stream.time(f))
        .collect::<Result<_>>()?;
    ensure!(
        times.iter().all(|t| t.is_finite()) && times.windows(2).all(|w| w[1] > w[0]),
        "camera timestamps must be finite and strictly increasing"
    );
    let buffer = FrameBuffer::new();
    let current: Arc<Mutex<Option<(i64, Arc<Rgb>)>>> = Arc::new(Mutex::new(None));
    // blocking matches (relocalization) of the active frame
    {
        let (matcher, current) = (matcher.clone(), current.clone());
        sys.set_matcher(Box::new(move |req: &MatchRequest| {
            if startup_only {
                return failed(req.id);
            }
            let img = current
                .lock()
                .unwrap()
                .as_ref()
                .filter(|(f, _)| *f == req.frame)
                .map(|(_, i)| i.clone());
            match img {
                Some(img) => matcher.lock().unwrap().request(req, &img),
                None => failed(req.id),
            }
        }));
    }
    let (tx, rx) = std::sync::mpsc::channel::<(MatchRequest, Arc<Rgb>)>();
    // shared so that the run can close the channel and end the worker
    let tx = Arc::new(Mutex::new(Some(tx)));
    let submitted = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    {
        let (current, submitted, tx) = (current.clone(), submitted.clone(), tx.clone());
        sys.set_match_submitter(Box::new(move |req: &MatchRequest| {
            let img = current
                .lock()
                .unwrap()
                .as_ref()
                .filter(|(f, _)| *f == req.frame)
                .map(|(_, i)| i.clone());
            if let (Some(img), Some(tx)) = (img, tx.lock().unwrap().as_ref()) {
                submitted.fetch_add(1, Ordering::SeqCst);
                let _ = tx.send((req.clone(), img));
            }
        }))?;
    }
    sys.start_background_ba()?;
    let queue = sys.result_queue();
    let epoch = Instant::now();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut result = Ok(());
    std::thread::scope(|scope| {
        // map matching worker: one request at a time
        let worker = {
            let (matcher, completed) = (matcher.clone(), completed.clone());
            scope.spawn(move || {
                for (req, img) in rx {
                    let r = if startup_only {
                        failed(req.id)
                    } else {
                        matcher.lock().unwrap().request(&req, &img)
                    };
                    queue.push(r);
                    completed.fetch_add(1, Ordering::SeqCst);
                }
            })
        };
        // producer at the camera rate
        let feeder = {
            let (buffer, stop, times) = (&buffer, &stop, &times);
            let frames = frames.clone();
            scope.spawn(move || {
                let t0 = times[0];
                for (k, f) in frames.clone().enumerate().skip(1) {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    match reader.read(f) {
                        Ok((img, input)) => {
                            let due = Duration::from_secs_f64((times[k] - t0).max(0.0));
                            if let Some(wait) = due.checked_sub(epoch.elapsed()) {
                                std::thread::sleep(wait);
                            }
                            buffer.offer(img, input, epoch);
                        }
                        Err(e) => {
                            buffer.close(Some(e.to_string()));
                            return;
                        }
                    }
                }
                buffer.close(None);
            })
        };
        result = (|| -> Result<()> {
            while let Some((img, input)) = buffer.take()? {
                *current.lock().unwrap() = Some((input.frame, img));
                let out = sys.process(&input);
                record(input.frame, &out);
            }
            // every submitted request answered, then integrated
            while completed.load(Ordering::SeqCst) < submitted.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            sys.finish_background_matching()?;
            sys.finish_background_ba();
            Ok(())
        })();
        stop.store(true, Ordering::SeqCst);
        // unblock a feeder waiting on a full queue, then end the worker
        while buffer.take().ok().flatten().is_some() {}
        let _ = feeder.join();
        tx.lock().unwrap().take();
        let _ = worker.join();
    });
    result?;
    let s = buffer.state.lock().unwrap();
    Ok(QueuedStats {
        elapsed_s: epoch.elapsed().as_secs_f64(),
        offered: s.offered,
        dropped: s.dropped,
        last_offered_s: s.last_offered_s,
    })
}

/// Prior-free start with delayed alignment (`run_delayed`, the paper's
/// Table 7): local VIO from the measured vertical; keyframe map searches by
/// retrieval until two agree, then the window is moved into the map frame.
/// Poses are reported only after an alignment, causal ones from its frame on.
#[allow(clippy::too_many_arguments)]
pub fn run_delayed(
    stream: &SensorStream,
    images: &Frames,
    matcher: SharedMatcher,
    localizer: DopLocalizer,
    roma: RomaV2,
    frames: std::ops::Range<i64>,
    opt: &RunOptions,
    mut progress: impl FnMut(i64, &FrameOutput),
) -> Result<RunResult> {
    ensure!(
        frames.end > frames.start,
        "the requested frame range is empty"
    );
    let (k, size) = {
        let mut m = matcher.lock().unwrap();
        m.durations_s.clear();
        (m.k, m.size)
    };
    let mut sys = System::new(k, estimator_config(stream, opt));
    let start = frames.start;
    let tilt = stream.gravity_attitude(start)?;
    let mut reader = Reader::new(stream, images, size, start, tilt, opt)?;
    let retrieval = Arc::new(Mutex::new((localizer, roma)));
    let queries: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
    let recent: Arc<Mutex<VecDeque<(i64, Arc<Rgb>)>>> = Arc::new(Mutex::new(VecDeque::new()));
    {
        let (matcher, retrieval, queries, recent) = (
            matcher.clone(),
            retrieval.clone(),
            queries.clone(),
            recent.clone(),
        );
        sys.set_matcher(Box::new(move |req: &MatchRequest| {
            let img = recent
                .lock()
                .unwrap()
                .iter()
                .find(|(f, _)| *f == req.frame)
                .map(|(_, i)| i.clone());
            let Some(img) = img else {
                return failed(req.id);
            };
            if req.kind != MatchKind::Init {
                return matcher.lock().unwrap().request(req, &img);
            }
            let begin = Instant::now();
            let mut rv = retrieval.lock().unwrap();
            let (loc, roma) = &mut *rv;
            let found = loc.localize(&img, roma);
            let (ok, score) = found
                .as_ref()
                .map_or((false, 0.0), |f| (f.success, f.score));
            queries
                .lock()
                .unwrap()
                .push(json!({"frame": req.frame, "accepted": ok, "inliers": score}));
            let found = match found {
                Ok(f) if f.success => f,
                _ => return failed(req.id),
            };
            let Some((center, yaw, hw, hh)) = found.oriented_crop(&loc.dop, size) else {
                return failed(req.id);
            };
            let (crop, a) = loc.dop.crop(center, yaw, hw, hh, 640);
            drop(rv);
            matcher
                .lock()
                .unwrap()
                .match_crop(req.id, &img, &crop, &a, begin)
                .unwrap_or_else(|_| failed(req.id))
        }));
    }
    let begin = Instant::now();
    let (img0, input0) = reader.read(start)?;
    recent.lock().unwrap().push_back((start, img0));
    if !sys.initialize_vio(&input0) {
        bail!("visual-inertial initialization failed (needs the IMU and an attitude)");
    }
    let init_s = begin.elapsed().as_secs_f64();
    let mut per_frame = Vec::new();
    for f in frames.start + 1..frames.end {
        let (img, input) = reader.read(f)?;
        {
            let mut r = recent.lock().unwrap();
            r.push_back((f, img));
            while r.len() > 4 {
                r.pop_front();
            }
        }
        let out = sys.process(&input);
        per_frame.push(out.timing_ms.clone());
        progress(f, &out);
    }
    let elapsed = begin.elapsed().as_secs_f64();
    let aligned = sys.map_aligned();
    let align_frame = sys.align_frame();
    let mut res = collect(&sys, stream, Vec::new(), json!({}));
    if !aligned {
        res.poses.clear();
        res.timestamps.clear();
    }
    for p in &mut res.poses {
        if p.frame < align_frame {
            p.r_causal = Mat3::from_element(f64::NAN);
            p.c_causal = Vec3::from_element(f64::NAN);
        }
    }
    res.timing = json!({
        "elapsed_s": elapsed,
        "initialization_s": init_s,
        "processing_s": elapsed - init_s,
        "frames_requested": frames.end - frames.start,
        "poses": res.poses.iter().filter(|p| p.frame >= align_frame).count(),
        "aligned": aligned,
        "first_map_pose": align_frame,
        "anchor_keyframe": sys.align_keyframe_frame(),
        "retrieval": *queries.lock().unwrap(),
        "per_frame_ms": per_frame,
        "map_matching_s": matcher.lock().unwrap().durations_s.clone(),
    });
    Ok(res)
}

impl RunResult {
    /// Adds `elevation` to every height (results in the map's height reference).
    pub fn offset_heights(&mut self, elevation: f64) {
        for p in &mut self.poses {
            p.c.z += elevation;
            p.c_causal.z += elevation;
        }
        for p in &mut self.points {
            p.z += elevation;
        }
    }

    /// `trajectory.npz` with OrthoSLAM's keys, `timing.json`, `log.jsonl`
    /// and `trajectory.csv`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let n = self.poses.len();
        let mats = |f: &dyn Fn(&FramePose) -> Mat3| -> Vec<f64> {
            self.poses
                .iter()
                .flat_map(|p| {
                    let m = f(p);
                    (0..9).map(move |i| m[(i / 3, i % 3)])
                })
                .collect()
        };
        let vecs = |f: &dyn Fn(&FramePose) -> Vec3| -> Vec<f64> {
            self.poses
                .iter()
                .flat_map(|p| f(p).iter().copied().collect::<Vec<_>>())
                .collect()
        };
        let mut a = BTreeMap::new();
        a.insert(
            "frames".into(),
            Array::i64(self.poses.iter().map(|p| p.frame).collect()),
        );
        a.insert(
            "timestamps".into(),
            Array::f64(&[n], self.timestamps.clone()),
        );
        a.insert("R".into(), Array::f64(&[n, 3, 3], mats(&|p| p.r)));
        a.insert("C".into(), Array::f64(&[n, 3], vecs(&|p| p.c)));
        a.insert(
            "causal_R".into(),
            Array::f64(&[n, 3, 3], mats(&|p| p.r_causal)),
        );
        a.insert(
            "causal_C".into(),
            Array::f64(&[n, 3], vecs(&|p| p.c_causal)),
        );
        a.insert("keyframes".into(), Array::i64(self.keyframes.clone()));
        let m = self.points.len();
        a.insert(
            "points".into(),
            Array::f64(
                &[m, 3],
                self.points.iter().flat_map(|p| [p.x, p.y, p.z]).collect(),
            ),
        );
        a.insert("anchored".into(), Array::bool(self.anchored.clone()));
        a.insert(
            "triangulated".into(),
            Array::bool(self.triangulated.clone()),
        );
        if !self.stats.is_empty() {
            a.insert(
                "statistics_frames".into(),
                Array::i64(self.stats.iter().map(|s| s.0).collect()),
            );
            a.insert(
                "tracks".into(),
                Array::i64(self.stats.iter().map(|s| s.1 as i64).collect()),
            );
            a.insert(
                "map_tracks".into(),
                Array::i64(self.stats.iter().map(|s| s.2 as i64).collect()),
            );
            a.insert(
                "is_keyframe".into(),
                Array::bool(self.stats.iter().map(|s| s.3).collect()),
            );
            a.insert(
                "matched_relief_m".into(),
                Array::f64(&[self.relief.len()], self.relief.clone()),
            );
        }
        npz::write_npz(&dir.join("trajectory.npz"), &a)?;
        std::fs::write(
            dir.join("timing.json"),
            serde_json::to_string_pretty(&self.timing)? + "\n",
        )?;
        let log: String = self
            .log
            .iter()
            .map(|e| serde_json::to_string(e).unwrap() + "\n")
            .collect();
        std::fs::write(dir.join("log.jsonl"), log)?;
        let mut csv = String::from(
            "frame,timestamp,keyframe_frame,x,y,z,qw,qx,qy,qz,causal_x,causal_y,causal_z,causal_qw,causal_qx,causal_qy,causal_qz\n",
        );
        for (p, t) in self.poses.iter().zip(&self.timestamps) {
            let q = SO3::from_matrix(&p.r).0;
            let qc = if p.r_causal.iter().all(|v| v.is_finite()) {
                SO3::from_matrix(&p.r_causal).0.coords
            } else {
                nalgebra::Vector4::from_element(f64::NAN)
            };
            csv.push_str(&format!(
                "{},{:.6},{},{:.4},{:.4},{:.4},{:.8},{:.8},{:.8},{:.8},{:.4},{:.4},{:.4},{:.8},{:.8},{:.8},{:.8}\n",
                p.frame, t, p.kf_frame, p.c.x, p.c.y, p.c.z, q.w, q.i, q.j, q.k,
                p.c_causal.x, p.c_causal.y, p.c_causal.z, qc[3], qc[0], qc[1], qc[2]
            ));
        }
        std::fs::write(dir.join("trajectory.csv"), csv)?;
        Ok(())
    }
}

/// Fails with the frame interval check of `run.py`.
pub fn check_interval(
    stream: &SensorStream,
    start: i64,
    end: i64,
    video_count: Option<usize>,
) -> Result<()> {
    let (f0, f1) = (stream.frames[0], *stream.frames.last().unwrap());
    ensure!(
        f0 <= start && start < end && end <= f1 + 1,
        "the requested interval is outside the sensor stream ({f0}..{})",
        f1 + 1
    );
    if let Some(n) = video_count {
        ensure!(
            start >= 0 && end as usize <= n,
            "the requested interval is outside the video ({n} frames)"
        );
    }
    Ok(())
}

/// The no-prior startup cache with surface heights (`run.py`): matches on
/// no-data are dropped.
pub fn retrieved_with_surface(
    mut fp: FirstPose,
    surface: &Surface,
    elevation: f64,
) -> Result<FirstPose> {
    let (mut x, mut xy, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for (a, b) in fp.x.iter().zip(&fp.xy) {
        let h = surface.at(b.x, b.y) - elevation;
        if h.is_finite() {
            x.push(*a);
            xy.push(*b);
            z.push(h);
        }
    }
    if x.is_empty() {
        return Err(anyhow!("no first-frame match lies on the surface model"));
    }
    (fp.x, fp.xy, fp.z) = (x, xy, z);
    Ok(fp)
}
