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

//! The OrthoSLAM estimator (port of OrthoSLAM `system.cpp`, synchronous
//! mode; BSD-3-Clause, OrthoSLAM contributors).
//!
//! Tracks features, keeps keyframes, integrates orthophoto matches as
//! map-anchored landmarks and single-frame pose fixes, and runs the
//! sliding-window optimizer. Orthophoto matches come from a caller-supplied
//! [`Matcher`] and are integrated `dop_latency_frames` frames after the
//! request, like the paper's synchronous runs.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand_distr::{Distribution, Normal};

use crate::backend::{Backend, BackendConfig, LandmarkId, to_se3};
use crate::camera::{Pinhole, RadTan};
use crate::image::Gray;
use crate::imu::{ImuData, ImuMeasurement};
use crate::lie::{Mat3, SE3, SO3, Vec2, Vec3, Vec4};
use crate::lsq::{Loss, LsqOptions, least_squares};
use crate::ortho::{
    OrthoPose, epi_residual, ortho_f, project_point, ransac_ortho, ransac_ortho_gravity, ray_world,
    refine_ortho_prior, select, triangulate_height,
};
use crate::tracker::{
    DetectConfig, FlowBatch, FlowConfig, FlowTrack, ImagePtr, Mat2f, TrackingImage, Vec2f,
    detect_grid_fast, homography_jacobian, track_patch_batches, track_patches,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackReference {
    Anchored,
    FrameToFrame,
    FrameToFrameKfRefine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyframePolicy {
    MapTracks,
    Vins,
}

/// Estimator settings; defaults are the C++ `SystemConfig` defaults.
#[derive(Debug, Clone)]
pub struct SystemConfig {
    /// Rad-tan `(k1, k2, p1, p2)` of the raw image; zero: plain pinhole.
    pub distortion: Vec4,
    pub scale: f64,
    pub flow: FlowConfig,
    pub active_kfs: usize,
    pub anchor_track_kfs: usize,
    pub tex_rel: f64,
    pub zncc_min: f64,
    pub gate_px: f64,
    pub prewarp: bool,
    pub map_reference: TrackReference,
    pub free_reference: TrackReference,
    pub kf_policy: KeyframePolicy,
    pub kf_min_map_tracks: usize,
    pub kf_max_frames: usize,
    pub kf_baseline_ratio: f64,
    pub kf_min_frames: usize,
    pub vins_px_460: f64,
    pub kf_min_tracked: usize,
    pub free_tracks: bool,
    pub detect_every_frame: bool,
    pub free_max_new: usize,
    pub detect: DetectConfig,
    pub free_triangulation_ratio: f64,
    pub max_new_cells: usize,
    pub assoc_m: f64,
    pub assoc_px: f64,
    pub sig_dop: f64,
    pub ba_map_sigma: f64,
    pub dop_fix: bool,
    pub fix_c: f64,
    pub fix_sig_match: f64,
    pub fix_min_inliers: usize,
    pub fix_agl_rel: f64,
    pub fix_tilt_deg: f64,
    pub reseat_min_inliers: usize,
    pub reseat_big_m: f64,
    pub reseat_confirm_rel: f64,
    pub checked_anchor_admission: bool,
    pub agl_gate_map: bool,
    pub grav_single: bool,
    pub robust_recovery: bool,
    pub dop_pad_m: f64,
    pub dsm_sigma: f64,
    pub sig_px: f64,
    pub huber_px: f64,
    pub max_step_m: f64,
    pub reloc_min: usize,
    pub reloc_pad_m: f64,
    pub gyro_noise_deg: f64,
    pub imu_sig_deg: f64,
    pub imu_adaptive: bool,
    pub imu_d0: f64,
    pub imu_sig_min: f64,
    pub backend: BackendConfig,
    pub reject_px: f64,
    pub ba_pose_priors: bool,
    pub altitude_hold_m: f64,
    pub altitude_hold_kfs: usize,
    pub baro_sig: f64,
    pub inertial: bool,
    pub inertial_attitude_sigma_deg: f64,
    pub imu_bridge_s: f64,
    pub imu_pred_accel_sigma: f64,
    pub lost_vio: bool,
    pub follow_keyframe_updates: bool,
    pub local_reloc_min: usize,
    pub local_reloc_min_score: usize,
    pub local_reloc_radius_m: f64,
    pub local_reloc_max_m: f64,
    pub local_reloc_spacing: f64,
    pub local_reloc_grid: usize,
    pub local_reloc_score_lms: usize,
    pub recovery_flow: bool,
    pub recovery_flow_levels: usize,
    pub recovery_fb_px: f64,
    pub zncc_min_free: f64,
    pub free_fb_dist2: f64,
    pub init_gyro_bias: Vec3,
    /// Processed frames between a keyframe's map request and its integration
    /// in synchronous mode; 0 integrates before the keyframe's window solve.
    pub dop_latency_frames: usize,
    pub seed: u64,

    /// Weighted keyframe / relocalization map pose (prior-free start; used
    /// only when the match carries weights, `MatchResult::w`): RANSAC and
    /// everything after it use the `dop_weight_keep` share with the largest
    /// weight; the single-frame pose is then refined over all gated matches
    /// (`dop_weight_rounds` re-selections at `dop_weight_thr_px`).
    pub dop_refine_weighted: bool,
    pub dop_weight_keep: f64,
    pub dop_weight_thr_px: f64,
    pub dop_weight_rounds: usize,
    /// Prior-free start: track this long before solving the initial velocity,
    /// and give up (zero velocity) after `boot_max_s`.
    pub boot_s: f64,
    pub boot_max_s: f64,
    /// Coplanarity equations the velocity solve needs.
    pub boot_min_eqs: usize,
    /// Map alignment: RANSAC inliers (and share) of a candidate, agreeing
    /// earlier candidates among the last `init_window`, agreement tolerances.
    pub init_min_inliers: usize,
    pub init_min_inlier_ratio: f64,
    pub init_confirm: usize,
    pub init_window: usize,
    pub init_agree_m: f64,
    pub init_agree_deg: f64,
    /// m/s, first-keyframe velocity prior after the bootstrap solve.
    pub init_vel_sigma_boot: f64,
    /// External tilt prior at each keyframe with a measured attitude in the
    /// inertial window.
    pub inertial_tilt_prior: bool,
    /// Relocalization consensus: accept when an earlier candidate within
    /// `reloc_consensus_frames` re-found the same place (offsets from the IMU
    /// prediction within `reloc_consensus_tol_m`), or with overwhelming
    /// support (`reloc_strong_fraction` of the matches).
    pub reloc_consensus: bool,
    pub reloc_consensus_frames: u64,
    pub reloc_consensus_tol_m: f64,
    pub reloc_strong_fraction: f64,
    pub reloc_min_inliers: usize,
    /// Anchors from a rejected fix also need this share of the matches.
    pub reject_anchor_min_share: f64,
}

impl Default for SystemConfig {
    fn default() -> Self {
        Self {
            distortion: Vec4::zeros(),
            scale: 0.5,
            flow: FlowConfig::default(),
            active_kfs: 6,
            anchor_track_kfs: 12,
            tex_rel: 0.5,
            zncc_min: 0.95,
            gate_px: 40.0,
            prewarp: true,
            map_reference: TrackReference::Anchored,
            free_reference: TrackReference::Anchored,
            kf_policy: KeyframePolicy::MapTracks,
            kf_min_map_tracks: 200,
            kf_max_frames: 20,
            kf_baseline_ratio: 0.0,
            kf_min_frames: 3,
            vins_px_460: 10.0,
            kf_min_tracked: 120,
            free_tracks: true,
            detect_every_frame: false,
            free_max_new: 150,
            detect: DetectConfig::default(),
            free_triangulation_ratio: 0.03,
            max_new_cells: 300,
            assoc_m: 0.75,
            assoc_px: 6.0,
            sig_dop: 1.0,
            ba_map_sigma: -1.0,
            dop_fix: true,
            fix_c: 0.1,
            fix_sig_match: 1.0,
            fix_min_inliers: 150,
            fix_agl_rel: 0.3,
            fix_tilt_deg: 3.0,
            reseat_min_inliers: 0,
            reseat_big_m: 10.0,
            reseat_confirm_rel: 0.5,
            checked_anchor_admission: true,
            agl_gate_map: true,
            grav_single: true,
            robust_recovery: true,
            dop_pad_m: 10.0,
            dsm_sigma: 1e-3,
            sig_px: 1.0,
            huber_px: 2.0,
            max_step_m: 3.0,
            reloc_min: 30,
            reloc_pad_m: 40.0,
            gyro_noise_deg: 0.05,
            imu_sig_deg: 0.3,
            imu_adaptive: true,
            imu_d0: 8.0,
            imu_sig_min: 0.02,
            backend: BackendConfig::default(),
            reject_px: 2.0,
            ba_pose_priors: true,
            altitude_hold_m: 0.0,
            altitude_hold_kfs: 2,
            baro_sig: 0.0,
            inertial: false,
            inertial_attitude_sigma_deg: 0.1,
            imu_bridge_s: 0.5,
            imu_pred_accel_sigma: 0.2,
            lost_vio: true,
            follow_keyframe_updates: false,
            local_reloc_min: 100,
            local_reloc_min_score: 10,
            local_reloc_radius_m: 1.0,
            local_reloc_max_m: 10.0,
            local_reloc_spacing: 0.75,
            local_reloc_grid: 7,
            local_reloc_score_lms: 200,
            recovery_flow: true,
            recovery_flow_levels: 5,
            recovery_fb_px: 1.0,
            zncc_min_free: -1.0,
            free_fb_dist2: -1.0,
            init_gyro_bias: Vec3::zeros(),
            dop_latency_frames: 2,
            seed: 0,
            dop_refine_weighted: false,
            dop_weight_keep: 0.25,
            dop_weight_thr_px: 4.0,
            dop_weight_rounds: 3,
            boot_s: 1.0,
            boot_max_s: 4.0,
            boot_min_eqs: 40,
            init_min_inliers: 150,
            init_min_inlier_ratio: 0.0,
            init_confirm: 1,
            init_window: 4,
            init_agree_m: 5.0,
            init_agree_deg: 5.0,
            init_vel_sigma_boot: 1.0,
            inertial_tilt_prior: false,
            reloc_consensus: false,
            reloc_consensus_frames: 5,
            reloc_consensus_tol_m: 3.0,
            reloc_strong_fraction: 0.4,
            reloc_min_inliers: 60,
            reject_anchor_min_share: 0.0,
        }
    }
}

/// One input frame.
#[derive(Debug, Clone)]
pub struct FrameInput {
    pub frame: i64,
    /// s
    pub timestamp: f64,
    /// Tracking resolution.
    pub gray: Gray,
    /// Measured camera-to-world rotation (tilt prior).
    pub attitude: Option<Mat3>,
    /// Integrated gyro attitude (only increments are used).
    pub gyro_attitude: Option<Mat3>,
    /// Barometric altitude relative to the first frame (m).
    pub altitude: Option<f64>,
    /// IMU samples since the previous frame in the camera frame.
    pub imu: Vec<ImuData>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    Init,
    Keyframe,
    Relocalization,
}

/// A request for orthophoto correspondences of one image.
#[derive(Debug, Clone)]
pub struct MatchRequest {
    pub id: i64,
    pub kind: MatchKind,
    pub frame: i64,
    pub r: Mat3,
    pub c: Vec3,
    /// Height above ground for the crop.
    pub agl: f64,
    pub pad_m: f64,
}

/// Image-to-orthophoto correspondences.
#[derive(Debug, Clone, Default)]
pub struct MatchResult {
    pub id: i64,
    pub ok: bool,
    /// Full-resolution raw image pixels (undistorted on ingestion).
    pub x: Vec<Vec2>,
    /// Orthophoto metric coordinates.
    pub xy: Vec<Vec2>,
    /// Optional DSM height of each XY in the system's vertical datum.
    pub z: Vec<f64>,
    /// Optional positive weight per match (`dop_refine_weighted`).
    pub w: Vec<f64>,
}

pub type Matcher = Box<dyn FnMut(&MatchRequest) -> MatchResult + Send>;
/// Background matching: hands a request to a worker without waiting.
pub type MatchSubmitter = Box<dyn FnMut(&MatchRequest) + Send>;

/// Completed background matches, filled by the matching worker.
#[derive(Clone, Default)]
pub struct ResultQueue(Arc<(Mutex<Vec<MatchResult>>, std::sync::Condvar)>);

impl ResultQueue {
    pub fn push(&self, r: MatchResult) {
        self.0.0.lock().unwrap().push(r);
        self.0.1.notify_all();
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<MatchResult>> {
        self.0.0.lock().unwrap()
    }

    /// Removes and returns the result `id`, waiting up to `timeout` (or
    /// until `stop`).
    fn wait_for(
        &self,
        id: i64,
        timeout: std::time::Duration,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Option<MatchResult> {
        let deadline = Instant::now() + timeout;
        let mut q = self.lock();
        loop {
            if let Some(i) = q.iter().position(|r| r.id == id) {
                return Some(q.remove(i));
            }
            let now = Instant::now();
            if now >= deadline || stop.load(std::sync::atomic::Ordering::SeqCst) {
                return None;
            }
            q = self
                .0
                .1
                .wait_timeout(
                    q,
                    (deadline - now).min(std::time::Duration::from_millis(50)),
                )
                .unwrap()
                .0;
        }
    }
}

/// The request side of the worker-thread mode (`startAsync`): map requests
/// for the caller and the stop flag.
#[derive(Clone, Default)]
pub struct RequestQueue {
    pub(crate) queue: Arc<(Mutex<VecDeque<MatchRequest>>, std::sync::Condvar)>,
    pub(crate) stop: Arc<std::sync::atomic::AtomicBool>,
}

impl RequestQueue {
    fn push(&self, r: MatchRequest, front: bool) {
        let mut q = self.queue.0.lock().unwrap();
        if front {
            q.push_front(r);
        } else {
            q.push_back(r);
        }
        self.queue.1.notify_all();
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TrackObs {
    pub id: LandmarkId,
    pub px: Vec2,
    pub anchored: bool,
}

#[derive(Debug, Clone, Default)]
pub struct FrameOutput {
    pub frame: i64,
    pub r: Mat3,
    pub c: Vec3,
    pub keyframe: bool,
    pub relocalized: bool,
    pub reloc_ok: bool,
    pub pose_supported: bool,
    pub n_tracked: usize,
    pub n_map_tracked: usize,
    pub n_free_tracked: usize,
    pub num_keyframes: usize,
    pub num_landmarks: usize,
    /// False until a prior-free start has aligned the window to the map.
    pub map_aligned: bool,
    pub tracks: Vec<TrackObs>,
    pub timing_ms: BTreeMap<String, f64>,
}

/// Causal (as output) and current (following its reference keyframe) pose.
#[derive(Debug, Clone, Copy)]
pub struct FramePose {
    pub frame: i64,
    pub kf_frame: i64,
    pub r_causal: Mat3,
    pub c_causal: Vec3,
    pub r: Mat3,
    pub c: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct Fix {
    r: Mat3,
    c: Vec3,
    sig_rot_deg: f64,
    sig_xy: f64,
}

#[derive(Debug, Clone)]
struct Keyframe {
    frame: i64,
    t_ns: i64,
    r: Mat3,
    c: Vec3,
    image: Option<ImagePtr>,
    obs_ids: Vec<LandmarkId>,
    obs_px: Vec<Vec2>,
    fix: Option<Fix>,
    attitude: Option<Mat3>,
    /// Attitude from the input, not the window's own prediction.
    attitude_measured: bool,
    altitude: Option<f64>,
}

/// A landmark of the front end.
#[derive(Debug, Clone)]
pub struct Landmark {
    pub id: LandmarkId,
    /// Orthophoto cell (vertical line) or free point.
    pub anchored: bool,
    pub alive: bool,
    /// Usable for motion-only tracking.
    pub metric: bool,
    pub triangulated: bool,
    pub refined: bool,
    /// 3D position from the DSM, fixed in the window.
    pub dsm: bool,
    pub xy: Vec2,
    pub dxy: Vec2,
    pub z: f64,
    src_kf: i64,
    src_px: Vec2,
    last_kf: i64,
    last_px: Vec2,
    pub n_obs: usize,
    pending_image: Option<ImagePtr>,
    pending_px: Vec2,
    pending_r: Mat3,
    pending_c: Vec3,
}

impl Landmark {
    pub fn point(&self) -> Vec3 {
        Vec3::new(self.xy.x + self.dxy.x, self.xy.y + self.dxy.y, self.z)
    }
}

#[derive(Debug, Clone, Copy)]
struct Track {
    id: LandmarkId,
    /// Full resolution, ideal pinhole.
    px: Vec2,
}

#[derive(Debug, Clone, Copy, Default)]
struct TrajEntry {
    kf: usize,
    r_rel: Mat3,
    c_rel: Vec3,
    r_causal: Mat3,
    c_causal: Vec3,
}

struct PendingMatch {
    request: MatchRequest,
    result: MatchResult,
    ready_count: u64,
}

#[derive(Debug, Clone, Copy)]
struct BootFrame {
    frame: i64,
    t_ns: i64,
    r: Mat3,
}

#[derive(Debug, Clone, Copy)]
struct InitCandidate {
    kf_idx: usize,
    r: Mat3,
    cxy: Vec2,
}

/// Keeps the `keep` share (at least 8) with the largest weight, ties by row.
fn top_share(w: &[f64], keep: f64) -> Vec<bool> {
    let n = w.len();
    let k = n.min(((keep * n as f64).round() as usize).max(8));
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
    let mut top = vec![false; n];
    for &i in &idx[..k] {
        top[i] = true;
    }
    top
}

type LogEntry = BTreeMap<String, f64>;

fn log_entry(items: &[(&str, f64)]) -> LogEntry {
    items.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut v = v.to_vec();
    let k = v.len() / 2;
    v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    if v.len() % 2 == 1 {
        return v[k];
    }
    let hi = v[k];
    let lo = v[..k].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    0.5 * (hi + lo)
}

fn bucket_key(x: i64, y: i64) -> i64 {
    (x << 32) ^ (y & 0xffff_ffff)
}

fn plane_homography(ks: &Mat3, r: &Mat3, c: &Vec3, z: f64) -> Mat3 {
    let rt = r.transpose();
    let mut m = Mat3::zeros();
    m.set_column(0, &rt.column(0));
    m.set_column(1, &rt.column(1));
    m.set_column(2, &(rt * (Vec3::new(0.0, 0.0, z) - c)));
    ks * m
}

fn tilt_deg(ra: &Mat3, rb: &Mat3) -> f64 {
    let c = (ra.transpose() * Vec3::z()).dot(&(rb.transpose() * Vec3::z()));
    c.clamp(-1.0, 1.0).acos().to_degrees()
}

fn normalize_rot(r: &Mat3) -> Mat3 {
    SO3::from_matrix(r).matrix()
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

pub struct System {
    cfg: SystemConfig,
    k: Mat3,
    kinv: Mat3,
    ks: Mat3,
    cam: Option<RadTan>,
    backend: Backend,
    backend_kfs: usize,
    matcher: Option<Matcher>,
    rng: StdRng,
    lms: Vec<Landmark>,
    grid: HashMap<i64, Vec<LandmarkId>>,
    kfs: Vec<Keyframe>,
    pending_free: BTreeSet<LandmarkId>,
    traj: BTreeMap<i64, TrajEntry>,
    good: Option<(i64, bool)>,
    good_t_ns: i64,
    steps: VecDeque<(Vec3, Vec3)>,
    vel: Vec3,
    omega: Vec3,
    last_gyro: Option<Mat3>,
    imu_buffer: VecDeque<ImuData>,
    last_t_ns: i64,
    prev_t_ns: i64,
    last_frame: i64,
    frames_since_kf: usize,
    recovering: bool,
    processed: u64,
    last_image: Option<ImagePtr>,
    last_tracked: HashMap<LandmarkId, Vec2>,
    pending_fix: Option<(usize, Vec2)>,
    agl_hist: VecDeque<(i64, f64)>,
    regime_d: Option<f64>,
    next_request_id: i64,
    pending: Vec<PendingMatch>,
    log: Vec<LogEntry>,

    // prior-free start
    map_aligned: bool,
    boot: bool,
    boot_vel: Vec3,
    boot_vel_sigma: Option<f64>,
    boot_alt: Vec<(usize, f64)>,
    boot_frames: Vec<BootFrame>,
    boot_obs: HashMap<LandmarkId, Vec<(usize, Vec2)>>,
    init_cands: Vec<InitCandidate>,
    init_outstanding: bool,
    current_frame: i64,
    align_frame: i64,
    align_kf_frame: i64,
    align_r: Mat3,
    align_t: Vec3,
    reloc_hist: VecDeque<(u64, Vec2, Vec2)>,

    // background matching and optimization
    submitter: Option<MatchSubmitter>,
    /// Worker-thread mode: requests go to the caller's queue.
    pub(crate) async_link: Option<RequestQueue>,
    outstanding: BTreeMap<i64, MatchRequest>,
    results: ResultQueue,
    background_ba: bool,
    background_dirty: bool,
    background_revision: i64,
    background_job: Option<std::thread::JoinHandle<Box<System>>>,
    background_observations: Vec<Vec<LandmarkId>>,
    background_started: Option<Instant>,
    ba_updated: BTreeSet<LandmarkId>,
}

const RECENT_GROUND_KFS: usize = 50;

impl System {
    pub fn new(k: Mat3, config: SystemConfig) -> Self {
        let s = config.scale;
        let mut ks = k;
        ks[(0, 0)] *= s;
        ks[(0, 1)] *= s;
        ks[(1, 0)] *= s;
        ks[(1, 1)] *= s;
        ks[(0, 2)] = (k[(0, 2)] + 0.5) * s - 0.5;
        ks[(1, 2)] = (k[(1, 2)] + 0.5) * s - 0.5;
        let cam = (config.distortion != Vec4::zeros()).then(|| RadTan {
            pin: Pinhole::from_k(&k),
            k1: config.distortion[0],
            k2: config.distortion[1],
            p1: config.distortion[2],
            p2: config.distortion[3],
        });
        let mut bc = config.backend.clone();
        bc.obs_std_dev = config.sig_px;
        bc.huber_thresh = config.huber_px;
        bc.outlier_threshold = 2.0 * config.reject_px;
        bc.inertial = config.inertial;
        Self {
            backend: Backend::new(Pinhole::from_k(&k), bc),
            kinv: k.try_inverse().expect("invertible intrinsics"),
            rng: StdRng::seed_from_u64(config.seed),
            k,
            ks,
            cam,
            cfg: config,
            backend_kfs: 0,
            matcher: None,
            lms: Vec::new(),
            grid: HashMap::new(),
            kfs: Vec::new(),
            pending_free: BTreeSet::new(),
            traj: BTreeMap::new(),
            good: None,
            good_t_ns: 0,
            steps: VecDeque::new(),
            vel: Vec3::zeros(),
            omega: Vec3::zeros(),
            last_gyro: None,
            imu_buffer: VecDeque::new(),
            last_t_ns: 0,
            prev_t_ns: 0,
            last_frame: -1,
            frames_since_kf: 0,
            recovering: false,
            processed: 0,
            last_image: None,
            last_tracked: HashMap::new(),
            pending_fix: None,
            agl_hist: VecDeque::new(),
            regime_d: None,
            next_request_id: 0,
            pending: Vec::new(),
            log: Vec::new(),
            map_aligned: true,
            boot: false,
            boot_vel: Vec3::zeros(),
            boot_vel_sigma: None,
            boot_alt: Vec::new(),
            boot_frames: Vec::new(),
            boot_obs: HashMap::new(),
            init_cands: Vec::new(),
            init_outstanding: false,
            current_frame: -1,
            align_frame: -1,
            align_kf_frame: -1,
            align_r: Mat3::identity(),
            align_t: Vec3::zeros(),
            reloc_hist: VecDeque::new(),
            submitter: None,
            async_link: None,
            outstanding: BTreeMap::new(),
            results: ResultQueue::default(),
            background_ba: false,
            background_dirty: false,
            background_revision: 0,
            background_job: None,
            background_observations: Vec::new(),
            background_started: None,
            ba_updated: BTreeSet::new(),
        }
    }

    pub fn config(&self) -> &SystemConfig {
        &self.cfg
    }

    /// Matches are computed by `matcher` when requested (synchronous mode).
    pub fn set_matcher(&mut self, matcher: Matcher) {
        self.matcher = Some(matcher);
    }

    // ------------------------------------------------------------ camera

    fn distort(&self, px: &Vec2) -> Vec2 {
        match &self.cam {
            None => *px,
            Some(cam) => cam.project(&(self.kinv * Vec3::new(px.x, px.y, 1.0))),
        }
    }

    fn undistort(&self, px: &Vec2) -> Vec2 {
        match &self.cam {
            None => *px,
            Some(cam) => {
                let ray = cam.unproject(px);
                let p = self.k * (ray / ray.z);
                p.xy()
            }
        }
    }

    fn to_tracking(&self, px: &Vec2) -> Vec2 {
        (self.distort(px).add_scalar(0.5)) * self.cfg.scale - Vec2::repeat(0.5)
    }

    fn to_full(&self, q: &Vec2) -> Vec2 {
        self.undistort(&((q.add_scalar(0.5)) / self.cfg.scale - Vec2::repeat(0.5)))
    }

    fn warp_jacobian(&self, h: &Mat3, q: &Vec2) -> Mat2f {
        let g = |p: Vec2| {
            let f = self.to_full(&p);
            let v = h * Vec3::new(f.x, f.y, 1.0);
            self.to_tracking(&Vec2::new(v.x / v.z, v.y / v.z))
        };
        let e = 0.5;
        let c0 = (g(q + Vec2::new(e, 0.0)) - g(q - Vec2::new(e, 0.0))) / (2.0 * e);
        let c1 = (g(q + Vec2::new(0.0, e)) - g(q - Vec2::new(0.0, e))) / (2.0 * e);
        Mat2f::new(c0.x as f32, c1.x as f32, c0.y as f32, c1.y as f32)
    }

    fn undistort_match(&self, m: &mut MatchResult) {
        if self.cam.is_none() {
            return;
        }
        let x: Vec<Vec2> = m.x.iter().map(|p| self.undistort(p)).collect();
        m.x = x;
    }

    fn pyramid_levels(&self) -> usize {
        if self.cfg.recovery_flow {
            self.cfg.flow.levels.max(self.cfg.recovery_flow_levels)
        } else {
            self.cfg.flow.levels
        }
    }

    fn tracking_image(&self, gray: &Gray) -> ImagePtr {
        TrackingImage::new(gray.clone(), self.pyramid_levels())
    }

    // ------------------------------------------------------------ landmarks

    fn add_landmark(&mut self, xy: Vec2, z: f64, kf: i64, px: Vec2, anchored: bool) -> LandmarkId {
        let id = self.lms.len() as LandmarkId;
        self.lms.push(Landmark {
            id,
            anchored,
            alive: true,
            metric: anchored,
            triangulated: false,
            refined: false,
            dsm: false,
            xy,
            dxy: Vec2::zeros(),
            z,
            src_kf: kf,
            src_px: px,
            last_kf: kf,
            last_px: px,
            n_obs: usize::from(kf >= 0),
            pending_image: None,
            pending_px: Vec2::zeros(),
            pending_r: Mat3::identity(),
            pending_c: Vec3::zeros(),
        });
        if anchored {
            self.grid
                .entry(bucket_key(xy.x.floor() as i64, xy.y.floor() as i64))
                .or_default()
                .push(id);
        }
        id
    }

    fn query_anchored(&self, xy: &Vec2, r: f64) -> Option<LandmarkId> {
        let reach = r.ceil() as i64;
        let (ix, iy) = (xy.x.floor() as i64, xy.y.floor() as i64);
        let mut best = None;
        let mut best_d = r;
        for dx in -reach..=reach {
            for dy in -reach..=reach {
                let Some(ids) = self.grid.get(&bucket_key(ix + dx, iy + dy)) else {
                    continue;
                };
                for &id in ids {
                    let lm = &self.lms[id as usize];
                    if !lm.alive {
                        continue;
                    }
                    let d = (lm.xy - xy).norm();
                    if d < best_d {
                        best_d = d;
                        best = Some(id);
                    }
                }
            }
        }
        best
    }

    fn lm(&self, id: LandmarkId) -> &Landmark {
        &self.lms[id as usize]
    }

    fn lm_mut(&mut self, id: LandmarkId) -> &mut Landmark {
        &mut self.lms[id as usize]
    }

    // ------------------------------------------------------------ helpers

    fn imu_sig(&self) -> f64 {
        if self.cfg.inertial {
            return self.cfg.inertial_attitude_sigma_deg;
        }
        match (self.cfg.imu_adaptive, self.regime_d) {
            (true, Some(d)) => (self.cfg.imu_sig_deg * (self.cfg.imu_d0 / d.max(1e-3)).powi(2))
                .clamp(self.cfg.imu_sig_min, self.cfg.imu_sig_deg),
            _ => self.cfg.imu_sig_deg,
        }
    }

    fn local_ground(&self, kf: &Keyframe) -> Option<f64> {
        let (mut anchored, mut seen, mut all) = (Vec::new(), Vec::new(), Vec::new());
        for &id in &kf.obs_ids {
            let lm = self.lm(id);
            if lm.anchored {
                anchored.push(lm.z);
            }
            if lm.n_obs >= 2 {
                seen.push(lm.z);
            }
            all.push(lm.z);
        }
        [anchored, seen, all]
            .into_iter()
            .find(|v| v.len() >= 10)
            .map(|v| median(&v))
    }

    fn recent_ground(&self, max_kfs: usize) -> Option<f64> {
        let n = self.kfs.len();
        (n.saturating_sub(max_kfs)..n)
            .rev()
            .find_map(|i| self.local_ground(&self.kfs[i]))
    }

    fn agl(&self, c: &Vec3) -> Option<f64> {
        if self.lms.is_empty() {
            return None;
        }
        if let Some(g) = self.recent_ground(RECENT_GROUND_KFS) {
            return Some(c.z - g);
        }
        let z: Vec<f64> = self.lms.iter().filter(|l| l.alive).map(|l| l.z).collect();
        (!z.is_empty()).then(|| c.z - median(&z))
    }

    fn last_agl(&self) -> Option<f64> {
        let n = self.kfs.len();
        for i in (n.saturating_sub(6)..n).rev() {
            if let Some(g) = self.local_ground(&self.kfs[i])
                && self.kfs[i].c.z - g > 1.0
            {
                return Some(self.kfs[i].c.z - g);
            }
        }
        None
    }

    fn agl_ref(&self, frame: i64) -> (Option<f64>, f64) {
        if let Some(&(fl, _)) = self.agl_hist.back() {
            let a: Vec<f64> = self.agl_hist.iter().rev().take(5).map(|v| v.1).collect();
            return (
                Some(median(&a)),
                (self.cfg.fix_agl_rel + 0.001 * (frame - fl).max(0) as f64).min(1.0),
            );
        }
        (self.last_agl(), self.cfg.fix_agl_rel)
    }

    fn ransac(
        &mut self,
        x: &[Vec2],
        xy: &[Vec2],
        attitude: Option<&Mat3>,
        iters: usize,
    ) -> Option<OrthoPose> {
        let mut res = if x.len() >= 8 {
            ransac_ortho(&self.k, x, xy, 4.0, iters, &mut self.rng)
        } else {
            None
        };
        let use_att = attitude.is_some() && self.cfg.grav_single;
        if let (Some(r), true) = (res.as_mut(), use_att) {
            let (xs, xys) = (select(x, &r.inliers), select(xy, &r.inliers));
            refine_ortho_prior(
                &self.k,
                &xs,
                &xys,
                &mut r.r,
                &mut r.cxy,
                attitude.unwrap(),
                self.imu_sig(),
                1.0,
            );
        }
        if !(self.cfg.robust_recovery && use_att) {
            return res;
        }
        let att = attitude.unwrap();
        let tilt = res
            .as_ref()
            .filter(|r| r.r.iter().all(|v| v.is_finite()) && r.cxy.iter().all(|v| v.is_finite()))
            .map(|r| tilt_deg(&r.r, att));
        if tilt.is_none_or(|t| t > self.cfg.fix_tilt_deg) {
            res = ransac_ortho_gravity(&self.k, x, xy, att, 4.0, iters, &mut self.rng);
            self.log.push(log_entry(&[
                ("gravity_fallback", 1.0),
                ("accepted", f64::from(res.is_some() as u8)),
            ]));
        }
        res
    }

    fn init_heights(&self, r: &Mat3, c: &Vec3, x: &[Vec2], xy: &[Vec2]) -> Vec<f64> {
        let n = x.len();
        let mut dz = vec![0.0; n];
        let mut sig_z = vec![0.0; n];
        for i in 0..n {
            dz[i] = triangulate_height(&self.kinv, r, c, &x[i], &xy[i]).0;
            let d = ray_world(&self.kinv, r, &x[i]);
            sig_z[i] = self.cfg.sig_dop * d.z.abs() / d.xy().norm().max(1e-9);
        }
        if n < 5 {
            return dz;
        }
        let neg: Vec<f64> = dz
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v < 0.0)
            .collect();
        let finite: Vec<f64> = dz.iter().copied().filter(|v| v.is_finite()).collect();
        let agl_est = if neg.len() >= 5 {
            -median(&neg)
        } else {
            -median(&finite)
        };
        let good: Vec<bool> = (0..n)
            .map(|i| dz[i].is_finite() && dz[i] < 0.0 && sig_z[i] < (3.0f64).max(0.1 * agl_est))
            .collect();
        let kept: Vec<f64> = (0..n).filter(|&i| good[i]).map(|i| dz[i]).collect();
        if kept.len() < 5 {
            return dz;
        }
        let med = median(&kept);
        let dev: Vec<f64> = kept.iter().map(|v| (v - med).abs()).collect();
        let mad = 1.4826 * median(&dev) + 1e-6;
        for i in 0..n {
            if !(good[i] && (dz[i] - med).abs() < (6.0 * mad).max(30.0)) {
                dz[i] = med;
            }
        }
        dz
    }

    fn recovery_altitude(
        &self,
        r: &Mat3,
        cxy: &Vec2,
        x: &[Vec2],
        xy: &[Vec2],
        predicted_z: f64,
        agl_val: f64,
    ) -> f64 {
        let mut nearest: BTreeMap<LandmarkId, (f64, usize)> = BTreeMap::new();
        for i in 0..x.len() {
            let Some(id) = self.query_anchored(&xy[i], self.cfg.assoc_m) else {
                continue;
            };
            let lm = self.lm(id);
            if lm.n_obs < 2 || !lm.refined {
                continue;
            }
            let d = (xy[i] - lm.xy).norm();
            let e = nearest.entry(id).or_insert((d, i));
            if d < e.0 {
                *e = (d, i);
            }
        }
        if nearest.len() < 10 {
            return predicted_z;
        }
        let mut heights = Vec::new();
        let mut good = Vec::new();
        for (&id, &(_, row)) in &nearest {
            let p = self.lm(id).point();
            let d = ray_world(&self.kinv, r, &x[row]);
            let dh2 = d.xy().norm_squared();
            let t = (p.xy() - cxy).dot(&d.xy()) / dh2.max(1e-12);
            let sigma_z = self.cfg.sig_dop * d.z.abs() / dh2.max(1e-12).sqrt();
            let h = p.z - t * d.z;
            if t > 0.0 && h.is_finite() && sigma_z < (3.0f64).max(0.1 * agl_val) {
                heights.push(h);
                good.push((id, row));
            }
        }
        if heights.len() < 10 {
            return predicted_z;
        }
        let z = median(&heights);
        let supported = good
            .iter()
            .filter(|(id, row)| {
                let (uv, depth) = project_point(
                    &self.k,
                    r,
                    &Vec3::new(cxy.x, cxy.y, z),
                    &self.lm(*id).point(),
                );
                depth > 0.0 && (uv - x[*row]).norm() < self.cfg.assoc_px
            })
            .count();
        if supported < 10 || (supported as f64) < 0.5 * good.len() as f64 {
            return predicted_z;
        }
        z
    }

    // ------------------------------------------------------------ initialization

    /// First frame: the orthophoto match gives pose and cells. The vertical
    /// datum is the first camera altitude (`initial_z`). A supplied pose
    /// `(R, Cxy)` anchors the first keyframe using consistent matches.
    pub fn initialize(
        &mut self,
        input: &FrameInput,
        raw: &MatchResult,
        pose: Option<(Mat3, Vec2)>,
        initial_z: f64,
    ) -> bool {
        if !raw.ok || !initial_z.is_finite() || !self.kfs.is_empty() {
            return false;
        }
        let mut m = raw.clone();
        self.undistort_match(&mut m);
        let res = match pose {
            Some((r, cxy)) => {
                let f = ortho_f(&self.k, &r, &Vec3::new(cxy.x, cxy.y, 0.0));
                let inliers: Vec<bool> =
                    m.x.iter()
                        .zip(&m.xy)
                        .map(|(a, b)| epi_residual(&f, a, b).abs() < 4.0)
                        .collect();
                let p = OrthoPose { r, cxy, inliers };
                if p.num_inliers() < 20 {
                    return false;
                }
                Some(p)
            }
            None => self.ransac(&m.x, &m.xy, input.attitude.as_ref(), 1000),
        };
        let Some(res) = res else { return false };
        let r = res.r;
        let c = Vec3::new(res.cxy.x, res.cxy.y, initial_z);
        let (xi, xyi) = (select(&m.x, &res.inliers), select(&m.xy, &res.inliers));
        let dz = self.init_heights(&r, &c, &xi, &xyi);
        let dsm = !m.z.is_empty() && m.z.len() == m.x.len();
        let zi: Vec<f64> = if dsm {
            select(&m.z, &res.inliers)
        } else {
            Vec::new()
        };
        let mut ii: Vec<usize> = (0..xi.len()).collect();
        ii.shuffle(&mut self.rng);
        ii.truncate(self.cfg.max_new_cells);

        let image = self.tracking_image(&input.gray);
        let t_ns = (input.timestamp * 1e9).round() as i64;
        self.kfs.push(Keyframe {
            frame: input.frame,
            t_ns,
            r,
            c,
            image: Some(image.clone()),
            obs_ids: Vec::new(),
            obs_px: Vec::new(),
            fix: None,
            attitude: input.attitude,
            attitude_measured: false,
            altitude: input.altitude,
        });
        self.last_t_ns = t_ns;
        self.imu_buffer.clear();
        for &i in &ii {
            let z = if dsm { zi[i] } else { c.z + dz[i] };
            let id = self.add_landmark(xyi[i], z, 0, xi[i], true);
            self.lm_mut(id).dsm = dsm;
            self.kfs[0].obs_ids.push(id);
            self.kfs[0].obs_px.push(xi[i]);
        }
        self.set_frame_pose(input.frame, &r, &c, 0);
        let e = self.traj.get_mut(&input.frame).unwrap();
        e.r_causal = r;
        e.c_causal = c;
        self.good = Some((input.frame, false));
        self.good_t_ns = t_ns;
        self.prev_t_ns = t_ns;
        self.last_gyro = input.gyro_attitude;
        self.last_frame = input.frame;
        if self.cfg.free_tracks {
            let existing: Vec<Vec2f> = self.kfs[0]
                .obs_px
                .iter()
                .map(|p| self.to_tracking(p).map(|v| v as f32))
                .collect();
            self.spawn_free(&image, &r, &c, &existing, 0);
        }
        self.last_image = Some(image);
        self.last_tracked = self.kfs[0]
            .obs_ids
            .iter()
            .zip(&self.kfs[0].obs_px)
            .map(|(id, px)| (*id, self.to_tracking(px)))
            .collect();
        self.log.push(log_entry(&[
            ("frame", input.frame as f64),
            ("init", 1.0),
            ("inliers", res.num_inliers() as f64),
            ("cells", ii.len() as f64),
        ]));
        true
    }

    // ------------------------------------------------------------ per frame

    fn predict(&self, input: &FrameInput) -> (Mat3, Vec3) {
        let last = *self.traj.keys().next_back().unwrap();
        let (r1, c1) = self.tracking_pose(last);
        if self.traj.len() < 2 {
            return (r1, c1);
        }
        let t_ns = (input.timestamp * 1e9).round() as i64;
        let dt = (t_ns - self.last_t_ns) as f64 * 1e-9;
        let mut c_pred = c1 + self.vel * dt;
        if dt > self.cfg.imu_bridge_s
            && let Some(c) = self.imu_position(t_ns)
        {
            c_pred = c;
        }
        if let (Some(g), Some(lg)) = (input.gyro_attitude, self.last_gyro) {
            return (r1 * (lg.transpose() * g), c_pred);
        }
        (SO3::exp(&(self.omega * dt)).matrix() * r1, c_pred)
    }

    fn anchored_ref(&self, lm: &Landmark, n_kf: usize) -> Option<(ImagePtr, Vec2, Mat3, Vec3)> {
        if lm.src_kf < 0 {
            let img = lm.pending_image.clone()?;
            return Some((
                img,
                self.to_tracking(&lm.pending_px),
                lm.pending_r,
                lm.pending_c,
            ));
        }
        let use_src = lm.src_kf as usize + self.cfg.anchor_track_kfs >= n_kf;
        let kf = &self.kfs[if use_src { lm.src_kf } else { lm.last_kf } as usize];
        let img = kf.image.clone()?;
        let px = if use_src { lm.src_px } else { lm.last_px };
        Some((img, self.to_tracking(&px), kf.r, kf.c))
    }

    fn prewarp(&self, q: &Vec2, r: &Mat3, c: &Vec3, z: f64, r_pred: &Mat3, c_pred: &Vec3) -> Mat2f {
        let a = if self.cam.is_some() {
            let h = plane_homography(&self.k, r_pred, c_pred, z)
                * plane_homography(&self.k, r, c, z)
                    .try_inverse()
                    .unwrap_or_else(Mat3::identity);
            self.warp_jacobian(&h, q)
        } else {
            let h = plane_homography(&self.ks, r_pred, c_pred, z)
                * plane_homography(&self.ks, r, c, z)
                    .try_inverse()
                    .unwrap_or_else(Mat3::identity);
            homography_jacobian(&h, q)
        };
        if a.iter().all(|v| v.is_finite()) {
            a
        } else {
            Mat2f::identity()
        }
    }

    /// Tracks the active landmarks into `image`. `max_lms > 0`: only metric
    /// landmarks, every k-th (at most `max_lms`), not logged (scoring).
    fn track(
        &mut self,
        input: &FrameInput,
        image: &ImagePtr,
        r_pred: &Mat3,
        c_pred: &Vec3,
        max_lms: usize,
    ) -> Vec<Track> {
        let n_kf = self.kfs.len();
        let (w, h) = (image.gray.w as f64, image.gray.h as f64);
        let mut seen = BTreeSet::new();
        for k in n_kf.saturating_sub(self.cfg.active_kfs)..n_kf {
            for &id in &self.kfs[k].obs_ids {
                let lm = self.lm(id);
                if lm.alive && lm.last_kf + self.cfg.active_kfs as i64 >= n_kf as i64 {
                    seen.insert(id);
                }
            }
        }
        seen.extend(self.pending_free.iter().copied());
        let mut active: Vec<LandmarkId> = seen.into_iter().collect();
        if max_lms > 0 {
            active.retain(|&id| self.lm(id).anchored || self.lm(id).triangulated);
            if active.len() > max_lms {
                let stride = active.len().div_ceil(max_lms);
                active = active.into_iter().step_by(stride).collect();
            }
        }
        let mut flow_free = self.cfg.flow;
        if self.cfg.free_fb_dist2 >= 0.0 {
            flow_free.max_recovered_dist2 = self.cfg.free_fb_dist2 as f32;
        }
        let zncc_free = if self.cfg.zncc_min_free >= 0.0 {
            self.cfg.zncc_min_free
        } else {
            self.cfg.zncc_min
        };

        // Groups by (reference image, free track).
        struct Job {
            id: LandmarkId,
            guess: Vec2f,
            refine: bool,
        }
        type Key = (usize, bool);
        let mut images: BTreeMap<Key, ImagePtr> = BTreeMap::new();
        let mut groups: BTreeMap<Key, Vec<FlowTrack>> = BTreeMap::new();
        let mut jobs: BTreeMap<Key, Vec<Job>> = BTreeMap::new();
        let (mut n_vis, mut n_tex) = (0, 0);

        let rec =
            self.cfg.recovery_flow && self.recovering && max_lms == 0 && self.last_image.is_some();
        let (last_r, last_c) = self.processed_pose(self.last_frame);
        let h_rot = self.k * r_pred.transpose() * last_r * self.kinv;
        let mut rec_tracks = Vec::new();
        let mut rec_ids = Vec::new();
        for &id in &active {
            let lm = self.lm(id).clone();
            if rec && !lm.anchored && !lm.triangulated {
                let last_img = self.last_image.as_ref().unwrap();
                let q = if let Some(q) = self.last_tracked.get(&id) {
                    Some(*q)
                } else if lm
                    .pending_image
                    .as_ref()
                    .is_some_and(|p| std::sync::Arc::ptr_eq(p, last_img))
                {
                    Some(self.to_tracking(&lm.pending_px))
                } else if lm.src_kf >= 0 && self.kfs[lm.src_kf as usize].frame == self.last_frame {
                    Some(self.to_tracking(&lm.src_px))
                } else {
                    None
                };
                if let Some(q) = q {
                    let f = self.to_full(&q);
                    let g = h_rot * Vec3::new(f.x, f.y, 1.0);
                    let guess = self.to_tracking(&Vec2::new(g.x / g.z, g.y / g.z));
                    let hs = self.ks * r_pred.transpose() * last_r * self.ks.try_inverse().unwrap();
                    let mut a = homography_jacobian(&hs, &q);
                    if !a.iter().all(|v| v.is_finite()) {
                        a = Mat2f::identity();
                    }
                    rec_tracks.push(FlowTrack::new(
                        q.map(|v| v as f32),
                        guess.map(|v| v as f32),
                        a,
                    ));
                    rec_ids.push(id);
                    continue;
                }
            }
            let p = lm.point();
            let (uv, depth) = if self.cam.is_some() {
                let (uv, d) = project_point(&self.k, r_pred, c_pred, &p);
                (self.to_tracking(&uv), d)
            } else {
                project_point(&self.ks, r_pred, c_pred, &p)
            };
            if !(depth > 0.0 && uv.x > 5.0 && uv.y > 5.0 && uv.x < w - 6.0 && uv.y < h - 6.0) {
                continue;
            }
            n_vis += 1;
            let mode = if lm.anchored {
                self.cfg.map_reference
            } else {
                self.cfg.free_reference
            };
            let f2f = self.last_tracked.get(&id).copied();
            let (img, q, r, c, refine) = match (mode, f2f, &self.last_image) {
                (m, Some(q), Some(li)) if m != TrackReference::Anchored => (
                    li.clone(),
                    q,
                    last_r,
                    last_c,
                    m == TrackReference::FrameToFrameKfRefine,
                ),
                _ => match self.anchored_ref(&lm, n_kf) {
                    Some((img, q, r, c)) => (img, q, r, c, false),
                    None => continue,
                },
            };
            if !img.textured(&q.map(|v| v as f32), self.cfg.tex_rel) {
                continue;
            }
            n_tex += 1;
            let mut t =
                FlowTrack::new(q.map(|v| v as f32), uv.map(|v| v as f32), Mat2f::identity());
            if self.cfg.prewarp {
                t.a = self.prewarp(&q, &r, &c, p.z, r_pred, c_pred);
            }
            let key = (std::sync::Arc::as_ptr(&img) as usize, !lm.anchored);
            images.insert(key, img);
            groups.entry(key).or_default().push(t);
            jobs.entry(key).or_default().push(Job {
                id,
                guess: t.guess,
                refine,
            });
        }

        let gate = (self.cfg.gate_px * self.cfg.scale) as f32;
        let zncc_map = self.cfg.zncc_min as f32;
        let zf = zncc_free as f32;
        let (wf, hf) = (w as f32, h as f32);
        let accept = |t: &FlowTrack, guess: &Vec2f, free: bool| {
            t.ok && (t.dst - guess).norm() < gate
                && t.dst.x > 2.0
                && t.dst.y > 2.0
                && t.dst.x < wf - 3.0
                && t.dst.y < hf - 3.0
                && t.zncc > if free { zf } else { zncc_map }
        };
        {
            let batches: Vec<FlowBatch<'_>> = groups
                .iter_mut()
                .map(|(key, tracks)| FlowBatch {
                    source: images[key].as_ref(),
                    tracks: tracks.as_mut_slice(),
                    config: if key.1 { flow_free } else { self.cfg.flow },
                })
                .collect();
            track_patch_batches(image, batches);
        }
        let (mut n_flow, mut n_gate, mut n_zncc) = (0, 0, 0);
        let mut out = Vec::new();
        let mut rimages: BTreeMap<Key, ImagePtr> = BTreeMap::new();
        let mut rgroups: BTreeMap<Key, Vec<FlowTrack>> = BTreeMap::new();
        let mut rjobs: BTreeMap<Key, Vec<Job>> = BTreeMap::new();
        for (key, tracks) in &groups {
            let js = &jobs[key];
            for (t, job) in tracks.iter().zip(js) {
                n_flow += usize::from(t.ok);
                if t.ok && (t.dst - job.guess).norm() < gate {
                    n_gate += 1;
                }
                if !accept(t, &job.guess, key.1) {
                    continue;
                }
                n_zncc += 1;
                if job.refine {
                    let lm = self.lm(job.id).clone();
                    if let Some((img, q, r, c)) = self.anchored_ref(&lm, n_kf) {
                        let mut rt = FlowTrack::new(q.map(|v| v as f32), t.dst, Mat2f::identity());
                        if self.cfg.prewarp {
                            rt.a = self.prewarp(&q, &r, &c, lm.z, r_pred, c_pred);
                        }
                        let rkey = (std::sync::Arc::as_ptr(&img) as usize, key.1);
                        rimages.insert(rkey, img);
                        rgroups.entry(rkey).or_default().push(rt);
                        rjobs.entry(rkey).or_default().push(Job {
                            id: job.id,
                            guess: t.dst,
                            refine: false,
                        });
                        continue;
                    }
                }
                out.push(Track {
                    id: job.id,
                    px: self.to_full(&t.dst.map(|v| v as f64)),
                });
            }
        }
        if !rgroups.is_empty() {
            {
                let batches: Vec<FlowBatch<'_>> = rgroups
                    .iter_mut()
                    .map(|(key, tracks)| FlowBatch {
                        source: rimages[key].as_ref(),
                        tracks: tracks.as_mut_slice(),
                        config: if key.1 { flow_free } else { self.cfg.flow },
                    })
                    .collect();
                track_patch_batches(image, batches);
            }
            for (key, tracks) in &rgroups {
                for (t, job) in tracks.iter().zip(&rjobs[key]) {
                    if accept(t, &job.guess, key.1) {
                        out.push(Track {
                            id: job.id,
                            px: self.to_full(&t.dst.map(|v| v as f64)),
                        });
                    }
                }
            }
        }
        let mut n_rec = 0;
        if !rec_tracks.is_empty() {
            let mut flow_rec = self.cfg.flow;
            flow_rec.levels = self.cfg.recovery_flow_levels;
            flow_rec.max_recovered_dist2 =
                (self.cfg.recovery_fb_px * self.cfg.recovery_fb_px) as f32;
            let last_img = self.last_image.clone().unwrap();
            track_patches(&last_img, image, &mut rec_tracks, flow_rec);
            for (t, id) in rec_tracks.iter().zip(&rec_ids) {
                if t.ok
                    && t.dst.x > 2.0
                    && t.dst.y > 2.0
                    && t.dst.x < wf - 3.0
                    && t.dst.y < hf - 3.0
                    && t.zncc > zf
                {
                    out.push(Track {
                        id: *id,
                        px: self.to_full(&t.dst.map(|v| v as f64)),
                    });
                    n_rec += 1;
                }
            }
        }
        if max_lms > 0 {
            return out;
        }
        let f = input.frame as f64;
        self.log.push(log_entry(&[
            ("frame", f),
            ("trk_rec", rec_tracks.len() as f64),
            ("trk_rec_ok", n_rec as f64),
        ]));
        self.log.push(log_entry(&[
            ("frame", f),
            ("trk_active", active.len() as f64),
            ("trk_vis", n_vis as f64),
            ("trk_tex", n_tex as f64),
            ("trk_flow", n_flow as f64),
            ("trk_gate", n_gate as f64),
            ("trk_zncc", n_zncc as f64),
        ]));
        out
    }

    /// Local relocalization: tracks again from position hypotheses around the
    /// prediction and keeps the one with the most tracks.
    fn local_relocalize(
        &mut self,
        input: &FrameInput,
        image: &ImagePtr,
        t_ns: i64,
        r_pred: &Mat3,
        c_pred: &mut Vec3,
        tracks: &mut Vec<Track>,
    ) {
        let mut it = self.traj.keys().rev();
        let (l1, l0) = (*it.next().unwrap(), *it.next().unwrap());
        let c1 = self.tracking_pose(l1).1;
        let c0 = self.tracking_pose(l0).1;
        let c_imu = self.imu_position(t_ns);
        let mut hyps = vec![*c_pred];
        if let Some(c) = c_imu {
            hyps.push(c);
        }
        hyps.push(c1);
        hyps.push(
            c1 + (c1 - c0) * (t_ns - self.last_t_ns) as f64
                / (self.last_t_ns - self.prev_t_ns).max(1) as f64,
        );
        let (mut r, mut step) = (0.0, 0.0);
        if self.cfg.local_reloc_min > 0 {
            let c = c_imu.unwrap_or(*c_pred);
            let dt = (t_ns - self.good_t_ns) as f64 * 1e-9;
            r = self.cfg.local_reloc_radius_m
                + if c_imu.is_some() {
                    0.5 * self.cfg.imu_pred_accel_sigma * dt * dt
                } else {
                    0.0
                };
            r = r.min(self.cfg.local_reloc_max_m);
            let depth = self.agl(&c).or_else(|| self.last_agl()).unwrap_or(50.0);
            step = self.cfg.local_reloc_spacing * self.cfg.gate_px * depth / self.k[(0, 0)];
            let mut half = (r / step).ceil() as i64;
            let max_half = (self.cfg.local_reloc_grid.saturating_sub(1) / 2) as i64;
            if half > max_half {
                half = max_half;
                step = r / half.max(1) as f64;
            }
            for i in -half..=half {
                for j in -half..=half {
                    if i != 0 || j != 0 {
                        hyps.push(c + Vec3::new(i as f64 * step, j as f64 * step, 0.0));
                    }
                }
            }
        }
        let n_score = self.cfg.local_reloc_score_lms;
        let (mut best, mut best_score, mut score0) = (0usize, -1i64, 0i64);
        for (k, hyp) in hyps.clone().iter().enumerate() {
            let sc = self.track(input, image, r_pred, hyp, n_score).len() as i64;
            if k == 0 {
                score0 = sc;
            }
            if sc > best_score {
                best_score = sc;
                best = k;
            }
        }
        let mut entry = log_entry(&[
            ("frame", input.frame as f64),
            ("lreloc_hyps", hyps.len() as f64),
            ("lreloc_r", r),
            ("lreloc_step", step),
            ("lreloc_score0", score0 as f64),
            ("lreloc_score", best_score as f64),
            ("lreloc_tracks0", tracks.len() as f64),
        ]);
        if best > 0
            && best_score
                >= (score0 + 3.max(score0 / 10)).max(self.cfg.local_reloc_min_score as i64)
        {
            let t2 = self.track(input, image, r_pred, &hyps[best], 0);
            entry.insert("lreloc_tracks".into(), t2.len() as f64);
            entry.insert("lreloc_dxy".into(), (hyps[best] - *c_pred).xy().norm());
            if t2.len() > tracks.len() {
                *tracks = t2;
                *c_pred = hyps[best];
                self.steps.clear();
                entry.insert("lreloc_ok".into(), 1.0);
            }
        }
        self.log.push(entry);
    }

    /// Motion-only pose from metric landmarks; `inliers[i]` for `tracks[i]`.
    fn motion_only(
        &self,
        r0: &Mat3,
        c0: &Vec3,
        tracks: &[Track],
        attitude: Option<&Mat3>,
    ) -> (bool, Mat3, Vec3, Vec<bool>) {
        let mut inliers = vec![true; tracks.len()];
        let rows: Vec<usize> = (0..tracks.len())
            .filter(|&i| {
                let lm = self.lm(tracks[i].id);
                lm.metric && lm.alive
            })
            .collect();
        if rows.len() < 12 {
            return (false, *r0, *c0, inliers);
        }
        let pts: Vec<Vec3> = rows
            .iter()
            .map(|&i| self.lm(tracks[i].id).point())
            .collect();
        let sig_tilt = self.imu_sig().to_radians();
        let up_meas = attitude.map(|a| a.transpose() * Vec3::z());
        let (k, sig_px) = (self.k, self.cfg.sig_px);
        let n = rows.len();
        let res = |th: &nalgebra::SVector<f64, 6>| {
            let ri = SO3::exp(&Vec3::new(th[0], th[1], th[2])).matrix() * r0;
            let ci = c0 + Vec3::new(th[3], th[4], th[5]);
            let mut r =
                nalgebra::DVector::<f64>::zeros(2 * n + if up_meas.is_some() { 2 } else { 0 });
            for (j, &i) in rows.iter().enumerate() {
                let e = (project_point(&k, &ri, &ci, &pts[j]).0 - tracks[i].px) / sig_px;
                r[2 * j] = e.x;
                r[2 * j + 1] = e.y;
            }
            if let Some(u) = up_meas {
                let d = ri * u.cross(&(ri.transpose() * Vec3::z()));
                r[2 * n] = d.x / sig_tilt;
                r[2 * n + 1] = d.y / sig_tilt;
            }
            r
        };
        let opt = LsqOptions {
            loss: Loss::Cauchy,
            f_scale: self.cfg.huber_px,
            max_iterations: 20,
            ..Default::default()
        };
        let sol = least_squares::<6>(res, nalgebra::SVector::<f64, 6>::zeros(), &opt);
        let r = SO3::exp(&Vec3::new(sol[0], sol[1], sol[2])).matrix() * r0;
        let c = c0 + Vec3::new(sol[3], sol[4], sol[5]);
        let mut n_inl = 0;
        for (j, &i) in rows.iter().enumerate() {
            let ok = (project_point(&self.k, &r, &c, &pts[j]).0 - tracks[i].px).norm()
                < 4.0 * self.cfg.huber_px;
            inliers[i] = ok;
            n_inl += usize::from(ok);
        }
        (n_inl >= 12, r, c, inliers)
    }

    fn update_motion(&mut self, frame: i64, t_ns: i64, r: &Mat3, c: &Vec3) {
        let prev = self.traj.range(..frame).next_back().map(|(f, _)| *f);
        if let (Some(prev), Some((fg, tracked))) = (prev, self.good) {
            let (rg, cg) = self.processed_pose(fg);
            if fg == prev && tracked {
                let dt = ((t_ns - self.good_t_ns) as f64 * 1e-9).max(1e-3);
                let v = (c - cg) / dt;
                let w = SO3::from_matrix(&(r * rg.transpose())).log() / dt;
                if (c - cg).norm() / ((frame - prev).max(1) as f64) <= self.cfg.max_step_m {
                    self.steps.push_back((v, w));
                    while self.steps.len() > 7 {
                        self.steps.pop_front();
                    }
                    for a in 0..3 {
                        let va: Vec<f64> = self.steps.iter().map(|s| s.0[a]).collect();
                        let wa: Vec<f64> = self.steps.iter().map(|s| s.1[a]).collect();
                        self.vel[a] = median(&va);
                        self.omega[a] = median(&wa);
                    }
                }
            }
        }
        self.good = Some((frame, true));
        self.good_t_ns = t_ns;
    }

    fn vins_parallax(&self, r: &Mat3, tracks: &[Track]) -> f64 {
        let kf = self.kfs.last().unwrap();
        if tracks.is_empty() || kf.obs_ids.is_empty() {
            return 0.0;
        }
        let pos: HashMap<LandmarkId, usize> = kf
            .obs_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        let hr = self.k * r.transpose() * kf.r * self.kinv;
        let (mut sum, mut n) = (0.0, 0);
        for t in tracks {
            let Some(&i) = pos.get(&t.id) else { continue };
            let b = hr * Vec3::new(kf.obs_px[i].x, kf.obs_px[i].y, 1.0);
            sum += (t.px - Vec2::new(b.x / b.z, b.y / b.z)).norm();
            n += 1;
        }
        if n < 10 {
            f64::INFINITY
        } else {
            sum / n as f64
        }
    }

    /// Processes one frame.
    pub fn process(&mut self, input: &FrameInput) -> FrameOutput {
        let t_start = Instant::now();
        let mut out = FrameOutput {
            frame: input.frame,
            r: Mat3::identity(),
            ..Default::default()
        };
        self.current_frame = input.frame;
        self.processed += 1;
        let t = Instant::now();
        self.poll_background_ba(false);
        out.timing_ms.insert("ba_commit".into(), ms_since(t));
        let t = Instant::now();
        self.poll_matches(false);
        // Start from the just-integrated map observations before this frame
        // can create another keyframe whose map response has not arrived.
        if self.submitter.is_some() {
            self.launch_background_ba();
        }
        out.timing_ms.insert("dop_integrate+ba".into(), ms_since(t));

        let t = Instant::now();
        let image = self.tracking_image(&input.gray);
        out.timing_ms.insert("pyramid".into(), ms_since(t));

        let t = Instant::now();
        let t_ns = (input.timestamp * 1e9).round() as i64;
        for d in &input.imu {
            if self.imu_buffer.back().is_none_or(|b| d.t_ns > b.t_ns) {
                self.imu_buffer.push_back(*d);
            }
        }
        let (mut r_pred, mut c_pred) = self.predict(input);
        if input.gyro_attitude.is_some()
            && self.last_gyro.is_some()
            && self.traj.len() >= 2
            && self.cfg.gyro_noise_deg > 0.0
        {
            let nd = Normal::new(0.0, self.cfg.gyro_noise_deg.to_radians()).unwrap();
            let w = Vec3::new(
                nd.sample(&mut self.rng),
                nd.sample(&mut self.rng),
                nd.sample(&mut self.rng),
            );
            r_pred *= SO3::exp(&w).matrix();
        }
        let mut attitude = input.attitude;
        if self.cfg.inertial {
            let bg = self.current_biases().0;
            let mut dr = SO3::identity();
            let mut prev = self.last_t_ns;
            for d in &self.imu_buffer {
                if d.t_ns <= self.last_t_ns {
                    continue;
                }
                if d.t_ns > t_ns {
                    break;
                }
                dr = dr * SO3::exp(&((d.gyro - bg) * ((d.t_ns - prev) as f64 * 1e-9)));
                prev = d.t_ns;
            }
            let last = *self.traj.keys().next_back().unwrap();
            r_pred = self.tracking_pose(last).0 * dr.matrix();
            if attitude.is_none() {
                attitude = Some(r_pred);
            }
        }
        let mut tracks = self.track(input, &image, &r_pred, &c_pred, 0);
        out.timing_ms.insert("tracking".into(), ms_since(t));
        if self.map_aligned
            && tracks.len() < self.cfg.reloc_min.max(self.cfg.local_reloc_min)
            && self.traj.len() >= 2
        {
            let t = Instant::now();
            self.local_relocalize(input, &image, t_ns, &r_pred, &mut c_pred, &mut tracks);
            out.timing_ms.insert("local_reloc".into(), ms_since(t));
        }

        let t = Instant::now();
        let (pose_supported, mut r, mut c, keep) = if self.boot {
            // velocity bootstrap: gyro rotation, IMU position
            let keep = vec![true; tracks.len()];
            (
                false,
                r_pred,
                self.boot_position(t_ns, &self.boot_vel),
                keep,
            )
        } else {
            self.motion_only(&r_pred, &c_pred, &tracks, attitude.as_ref())
        };
        tracks = tracks
            .into_iter()
            .zip(keep)
            .filter(|(_, k)| *k)
            .map(|(t, _)| t)
            .collect();
        // Pending free tracks that were lost end here.
        let tracked: BTreeSet<LandmarkId> = tracks.iter().map(|t| t.id).collect();
        let lost: Vec<LandmarkId> = self
            .pending_free
            .iter()
            .filter(|id| !tracked.contains(id))
            .copied()
            .collect();
        for id in lost {
            let lm = self.lm_mut(id);
            lm.alive = false;
            lm.pending_image = None;
            self.pending_free.remove(&id);
        }
        if !pose_supported
            && tracks.len() >= self.cfg.reloc_min
            && let Some(ci) = self.imu_position(t_ns)
        {
            c = ci;
        }
        out.timing_ms.insert("motion_only".into(), ms_since(t));

        let cur_kf = self.kfs.len() - 1;
        self.set_frame_pose(input.frame, &r, &c, cur_kf);
        self.frames_since_kf += 1;
        out.pose_supported = pose_supported;

        if self.boot {
            self.bootstrap_step(input, t_ns, &r, &tracks);
            if self.boot {
                return self.finish(out, input, image, &tracks, r, c, t_ns, t_start);
            }
            // velocity solved: this frame on the solved trajectory, the second
            // keyframe and the first window solve
            c = self.boot_position(t_ns, &self.boot_vel);
            let t = Instant::now();
            let kf_idx = self.make_keyframe(input, &image, &r, &c, &tracks, attitude);
            self.frames_since_kf = 0;
            self.request_init_match(kf_idx);
            self.window_ba();
            out.timing_ms.insert("window_ba".into(), ms_since(t));
            (r, c) = self.frame_pose(input.frame);
            self.vel = self.backend.frame_state(kf_idx as i64).vel_w_i;
            self.good = Some((input.frame, true));
            self.good_t_ns = t_ns;
            out.keyframe = true;
            return self.finish(out, input, image, &tracks, r, c, t_ns, t_start);
        }

        if tracks.len() < self.cfg.reloc_min {
            // before the alignment: odometry only
            out.relocalized = self.map_aligned;
            if self.map_aligned {
                let t = Instant::now();
                out.reloc_ok = self.relocalize(input, &image, r_pred, c_pred, attitude.as_ref());
                out.timing_ms.insert("relocalization".into(), ms_since(t));
            }
            let vio = self.cfg.inertial && self.cfg.lost_vio && self.backend_kfs > 0;
            if out.reloc_ok || !vio {
                self.frames_since_kf = 0;
            }
            if out.reloc_ok {
                (r, c) = self.frame_pose(input.frame);
                self.good = Some((input.frame, false));
                self.good_t_ns = t_ns;
                tracks.clear();
            } else if let Some((gf, _)) = self.good {
                let cg = self.processed_pose(gf).1;
                if !vio || !pose_supported {
                    c = self
                        .imu_position(t_ns)
                        .unwrap_or(cg + self.vel * ((t_ns - self.good_t_ns) as f64 * 1e-9));
                    r = r_pred;
                }
                let cur_kf = self.kfs.len() - 1;
                self.set_frame_pose(input.frame, &r, &c, cur_kf);
                if vio {
                    if self.frames_since_kf >= self.cfg.kf_min_frames {
                        let t = Instant::now();
                        let kf_idx = self.make_keyframe(input, &image, &r, &c, &tracks, attitude);
                        self.frames_since_kf = 0;
                        if !self.map_aligned {
                            self.request_init_match(kf_idx);
                        }
                        self.window_ba();
                        out.timing_ms.insert("window_ba".into(), ms_since(t));
                        (r, c) = self.frame_pose(input.frame);
                        out.keyframe = true;
                    } else if self.cfg.free_tracks {
                        let existing: Vec<Vec2f> = tracks
                            .iter()
                            .map(|t| self.to_tracking(&t.px).map(|v| v as f32))
                            .collect();
                        self.spawn_free(&image, &r, &c, &existing, -1);
                    }
                }
            }
            return self.finish(out, input, image, &tracks, r, c, t_ns, t_start);
        }

        // Keyframe decision.
        let n_map = tracks.iter().filter(|t| self.lm(t.id).anchored).count();
        let is_kf = match self.cfg.kf_policy {
            KeyframePolicy::MapTracks => {
                let mut far = false;
                if self.cfg.kf_baseline_ratio > 0.0
                    && let Some(a) = self.agl(&c).filter(|a| *a > 1.0)
                {
                    far = (c - self.kfs.last().unwrap().c).norm() > self.cfg.kf_baseline_ratio * a;
                }
                // A pending map response has not supplied its tracks yet: no
                // keyframes for that temporary map-track deficit alone.
                let awaiting_map = self.submitter.is_some() && !self.outstanding.is_empty();
                (self.frames_since_kf >= self.cfg.kf_min_frames
                    && ((n_map < self.cfg.kf_min_map_tracks && !awaiting_map) || far))
                    || self.frames_since_kf >= self.cfg.kf_max_frames
            }
            KeyframePolicy::Vins => {
                let par = self.vins_parallax(&r, &tracks);
                par > self.cfg.vins_px_460 * self.k[(0, 0)] / 460.0
                    || tracks.len() < self.cfg.kf_min_tracked
                    || self.frames_since_kf >= self.cfg.kf_max_frames
            }
        };
        if is_kf {
            let t = Instant::now();
            let kf_idx = self.make_keyframe(input, &image, &r, &c, &tracks, attitude);
            self.frames_since_kf = 0;
            out.timing_ms.insert("kf_create".into(), ms_since(t));
            let t = Instant::now();
            if self.map_aligned {
                self.request_keyframe_match(kf_idx);
            } else {
                self.request_init_match(kf_idx);
            }
            out.timing_ms.insert("dop_request".into(), ms_since(t));
            let t = Instant::now();
            self.window_ba();
            out.timing_ms.insert("window_ba".into(), ms_since(t));
            (r, c) = self.frame_pose(input.frame);
            out.keyframe = true;
        } else if self.cfg.free_tracks && self.cfg.detect_every_frame {
            let existing: Vec<Vec2f> = tracks
                .iter()
                .map(|t| self.to_tracking(&t.px).map(|v| v as f32))
                .collect();
            self.spawn_free(&image, &r, &c, &existing, -1);
        }
        self.update_motion(input.frame, t_ns, &r, &c);
        self.finish(out, input, image, &tracks, r, c, t_ns, t_start)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        mut out: FrameOutput,
        input: &FrameInput,
        image: ImagePtr,
        tracks: &[Track],
        r: Mat3,
        c: Vec3,
        t_ns: i64,
        t_start: Instant,
    ) -> FrameOutput {
        out.r = r;
        out.c = c;
        out.n_tracked = tracks.len();
        for t in tracks {
            let a = self.lm(t.id).anchored;
            out.n_map_tracked += usize::from(a);
            out.n_free_tracked += usize::from(!a);
            out.tracks.push(TrackObs {
                id: t.id,
                px: self.distort(&t.px),
                anchored: a,
            });
        }
        out.num_keyframes = self.kfs.len();
        out.num_landmarks = self.lms.len();
        self.last_image = Some(image);
        self.last_tracked = tracks
            .iter()
            .map(|t| (t.id, self.to_tracking(&t.px)))
            .collect();
        self.recovering =
            self.boot || out.n_tracked < self.cfg.reloc_min.max(self.cfg.local_reloc_min);
        out.map_aligned = self.map_aligned;
        let e = self.traj.get_mut(&input.frame).unwrap();
        e.r_causal = r;
        e.c_causal = c;
        self.last_gyro = input.gyro_attitude;
        self.last_frame = input.frame;
        self.prev_t_ns = self.last_t_ns;
        self.last_t_ns = t_ns;
        let t = Instant::now();
        self.launch_background_ba();
        out.timing_ms.insert("ba_snapshot".into(), ms_since(t));
        out.timing_ms.insert("total".into(), ms_since(t_start));
        let mut entry = log_entry(&[
            ("frame", input.frame as f64),
            ("n_tracked", out.n_tracked as f64),
            ("n_map", out.n_map_tracked as f64),
            ("n_free", out.n_free_tracked as f64),
            ("kf", f64::from(out.keyframe as u8)),
            ("reloc", f64::from(out.relocalized as u8)),
            ("reloc_ok", f64::from(out.reloc_ok as u8)),
            ("n_cells", self.lms.len() as f64),
        ]);
        for (k, v) in &out.timing_ms {
            entry.insert(format!("t_{k}"), *v);
        }
        self.log.push(entry);
        out
    }

    // ------------------------------------------------------------ keyframes and free tracks

    fn make_keyframe(
        &mut self,
        input: &FrameInput,
        image: &ImagePtr,
        r: &Mat3,
        c: &Vec3,
        tracks: &[Track],
        attitude: Option<Mat3>,
    ) -> usize {
        let idx = self.kfs.len();
        let mut kf = Keyframe {
            frame: input.frame,
            t_ns: (input.timestamp * 1e9).round() as i64,
            r: *r,
            c: *c,
            image: Some(image.clone()),
            obs_ids: Vec::new(),
            obs_px: Vec::new(),
            fix: None,
            attitude,
            attitude_measured: input.attitude.is_some(),
            altitude: input.altitude,
        };
        for t in tracks {
            let lm = &mut self.lms[t.id as usize];
            if !lm.alive {
                continue;
            }
            kf.obs_ids.push(t.id);
            kf.obs_px.push(t.px);
            lm.last_kf = idx as i64;
            lm.last_px = t.px;
            lm.n_obs += 1;
            if lm.src_kf < 0 {
                lm.src_kf = idx as i64;
                lm.src_px = t.px;
                lm.pending_image = None;
                self.pending_free.remove(&t.id);
            }
        }
        self.kfs.push(kf);
        self.set_frame_pose(input.frame, r, c, idx);
        if self.cfg.free_tracks {
            let existing: Vec<Vec2f> = self.kfs[idx]
                .obs_px
                .iter()
                .map(|p| self.to_tracking(p).map(|v| v as f32))
                .collect();
            self.spawn_free(image, r, c, &existing, idx as i64);
        }
        self.triangulate_free(idx);
        self.release_images();
        idx
    }

    fn spawn_free(
        &mut self,
        image: &ImagePtr,
        r: &Mat3,
        c: &Vec3,
        existing: &[Vec2f],
        kf_idx: i64,
    ) {
        let mut corners = detect_grid_fast(&image.gray, existing, &self.cfg.detect);
        if corners.is_empty() {
            return;
        }
        corners.shuffle(&mut self.rng);
        corners.truncate(self.cfg.free_max_new);
        let mut g = if kf_idx >= 0 {
            self.local_ground(&self.kfs[kf_idx as usize])
        } else {
            None
        };
        if g.is_none() {
            g = self.recent_ground(RECENT_GROUND_KFS);
        }
        let z_ground = g.unwrap_or_else(|| {
            let z: Vec<f64> = self
                .lms
                .iter()
                .filter(|l| l.anchored)
                .map(|l| l.z)
                .collect();
            if z.is_empty() {
                c.z - self.agl(c).unwrap_or(50.0)
            } else {
                median(&z)
            }
        });
        for q in corners {
            let px = self.to_full(&q.map(|v| v as f64));
            let d = ray_world(&self.kinv, r, &px);
            let tt = (z_ground - c.z) / d.z.min(-1e-3);
            let p = c + tt * d;
            let id = self.add_landmark(p.xy(), p.z, kf_idx, px, false);
            if kf_idx >= 0 {
                let kf = &mut self.kfs[kf_idx as usize];
                kf.obs_ids.push(id);
                kf.obs_px.push(px);
            } else {
                let lm = self.lm_mut(id);
                lm.pending_image = Some(image.clone());
                lm.pending_px = px;
                lm.pending_r = *r;
                lm.pending_c = *c;
                self.pending_free.insert(id);
            }
        }
    }

    fn triangulate_free(&mut self, kf_idx: usize) {
        let kf = self.kfs[kf_idx].clone();
        for (i, &id) in kf.obs_ids.iter().enumerate() {
            let lm = self.lm(id).clone();
            if lm.anchored
                || lm.triangulated
                || !lm.alive
                || lm.src_kf < 0
                || lm.src_kf as usize == kf_idx
            {
                continue;
            }
            let src = &self.kfs[lm.src_kf as usize];
            let baseline = (kf.c - src.c).norm();
            let depth = (lm.point() - src.c).norm();
            if baseline / depth.max(1e-6) <= self.cfg.free_triangulation_ratio {
                continue;
            }
            let d1 = ray_world(&self.kinv, &src.r, &lm.src_px).normalize();
            let d2 = ray_world(&self.kinv, &kf.r, &kf.obs_px[i]).normalize();
            let w0 = src.c - kf.c;
            let (a, b, c, d, e) = (
                d1.dot(&d1),
                d1.dot(&d2),
                d2.dot(&d2),
                d1.dot(&w0),
                d2.dot(&w0),
            );
            let den = a * c - b * b;
            if den.abs() < 1e-9 {
                continue;
            }
            let (s1, s2) = ((b * e - c * d) / den, (a * e - b * d) / den);
            if s1 <= 0.0 || s2 <= 0.0 {
                continue;
            }
            let p = 0.5 * (src.c + s1 * d1 + kf.c + s2 * d2);
            let (u1, z1) = project_point(&self.k, &src.r, &src.c, &p);
            let (u2, z2) = project_point(&self.k, &kf.r, &kf.c, &p);
            let lim = 4.0 * self.cfg.huber_px;
            if z1 <= 0.0
                || z2 <= 0.0
                || (u1 - lm.src_px).norm() > lim
                || (u2 - kf.obs_px[i]).norm() > lim
            {
                continue;
            }
            let lm = self.lm_mut(id);
            lm.dxy = p.xy() - lm.xy;
            lm.z = p.z;
            lm.triangulated = true;
            lm.metric = true;
        }
    }

    fn release_images(&mut self) {
        let keep = self.cfg.anchor_track_kfs.max(self.cfg.active_kfs) + 1;
        let n = self.kfs.len();
        for k in 0..n.saturating_sub(keep) {
            self.kfs[k].image = None;
        }
    }

    // ------------------------------------------------------------ inertial

    fn preintegrate(&self, t0: i64, t1: i64, bg: &Vec3, ba: &Vec3) -> ImuMeasurement {
        let bc = self.backend.config();
        let mut meas = ImuMeasurement::new(t0, *bg, *ba);
        let mut prev = t0;
        let mut add = |d: ImuData, meas: &mut ImuMeasurement| {
            let dt = ((d.t_ns - prev) as f64 * 1e-9).max(1e-4);
            meas.integrate(
                &d,
                &Vec3::repeat(bc.accel_noise * bc.accel_noise / dt),
                &Vec3::repeat(bc.gyro_noise * bc.gyro_noise / dt),
            );
            prev = d.t_ns;
        };
        let mut last = None;
        for d in &self.imu_buffer {
            if d.t_ns <= t0 {
                continue;
            }
            if d.t_ns > t1 {
                break;
            }
            add(*d, &mut meas);
            last = Some(*d);
        }
        if last.is_none_or(|l| l.t_ns < t1) {
            let mut d = last.unwrap_or_else(|| {
                self.imu_buffer
                    .iter()
                    .find(|b| b.t_ns > t1)
                    .copied()
                    .unwrap_or_default()
            });
            d.t_ns = t1;
            add(d, &mut meas);
        }
        meas
    }

    fn current_biases(&self) -> (Vec3, Vec3) {
        if self.backend_kfs > 0 && self.backend.has_frame(self.backend_kfs as i64 - 1) {
            let s = self.backend.frame_state(self.backend_kfs as i64 - 1);
            return (s.bias_gyro, s.bias_accel);
        }
        (self.cfg.init_gyro_bias, Vec3::zeros())
    }

    fn imu_position(&self, t_ns: i64) -> Option<Vec3> {
        if !self.cfg.inertial
            || self.backend_kfs == 0
            || !self.backend.has_frame(self.backend_kfs as i64 - 1)
        {
            return None;
        }
        let kf = &self.kfs[self.backend_kfs - 1];
        if t_ns <= kf.t_ns {
            return None;
        }
        let s0 = self.backend.frame_state(self.backend_kfs as i64 - 1);
        let meas = self.preintegrate(kf.t_ns, t_ns, &s0.bias_gyro, &s0.bias_accel);
        Some(
            meas.predict_state(s0, &self.backend.config().gravity)
                .t_w_i
                .t,
        )
    }

    // ------------------------------------------------------------ orthophoto matches

    fn match_now(&mut self, req: &MatchRequest) -> MatchResult {
        if let Some(link) = self.async_link.clone() {
            // a blocking request goes first; its result is awaited (60 s)
            link.push(req.clone(), true);
            return self
                .results
                .wait_for(req.id, std::time::Duration::from_secs(60), &link.stop)
                .unwrap_or(MatchResult {
                    id: req.id,
                    ..Default::default()
                });
        }
        if self.submitter.is_some() {
            // Recovery changes the live map: commit the older optimization
            // first so that it cannot overwrite the recovery afterwards.
            self.poll_background_ba(true);
        }
        match self.matcher.as_mut() {
            Some(m) => m(req),
            None => MatchResult {
                id: req.id,
                ..Default::default()
            },
        }
    }

    fn request_keyframe_match(&mut self, kf_idx: usize) {
        let kf = &self.kfs[kf_idx];
        let req = MatchRequest {
            id: self.next_request_id,
            kind: MatchKind::Keyframe,
            frame: kf.frame,
            r: kf.r,
            c: kf.c,
            agl: self.agl(&kf.c).unwrap_or(50.0),
            pad_m: self.cfg.dop_pad_m,
        };
        self.next_request_id += 1;
        if let Some(link) = &self.async_link {
            link.push(req.clone(), false);
            self.outstanding.insert(req.id, req);
            return;
        }
        if let Some(submit) = self.submitter.as_mut() {
            if self.outstanding.len() >= 2 {
                self.log.push(log_entry(&[
                    ("frame", req.frame as f64),
                    ("dop_busy_skip", 1.0),
                ]));
                return;
            }
            submit(&req);
            self.outstanding.insert(req.id, req.clone());
            self.log.push(log_entry(&[
                ("frame", req.frame as f64),
                ("dop_submit", req.id as f64),
                ("dop_outstanding", self.outstanding.len() as f64),
            ]));
            return;
        }
        if self.matcher.is_none() {
            return;
        }
        let mut result = self.match_now(&req);
        self.undistort_match(&mut result);
        if self.cfg.dop_latency_frames == 0 {
            if result.ok {
                self.integrate_dop(kf_idx, &result.x, &result.xy, &result.z, &result.w, false);
            } else {
                self.log.push(log_entry(&[
                    ("frame", req.frame as f64),
                    ("dop_error", 1.0),
                ]));
            }
            return;
        }
        let ready_count = self.processed + self.cfg.dop_latency_frames.max(1) as u64;
        self.pending.push(PendingMatch {
            request: req,
            result,
            ready_count,
        });
    }

    /// Prior-free search of a keyframe's map region (one at a time).
    fn request_init_match(&mut self, kf_idx: usize) {
        if self.init_outstanding {
            return;
        }
        let kf = &self.kfs[kf_idx];
        let req = MatchRequest {
            id: self.next_request_id,
            kind: MatchKind::Init,
            frame: kf.frame,
            // local frame: only the tilt means anything
            r: kf.r,
            c: kf.c,
            // odometry AGL estimate, -1 = none
            agl: self.agl(&kf.c).unwrap_or(-1.0),
            pad_m: 0.0,
        };
        self.next_request_id += 1;
        self.init_outstanding = true;
        self.log.push(log_entry(&[
            ("frame", kf.frame as f64),
            ("init_request", 1.0),
        ]));
        if let Some(link) = &self.async_link {
            link.push(req.clone(), false);
            self.outstanding.insert(req.id, req);
            return;
        }
        if self.matcher.is_none() {
            return;
        }
        let mut result = self.match_now(&req);
        self.undistort_match(&mut result);
        let ready_count = self.processed + self.cfg.dop_latency_frames.max(1) as u64;
        self.pending.push(PendingMatch {
            request: req,
            result,
            ready_count,
        });
    }

    fn integrate_result(&mut self, req: &MatchRequest, r: &MatchResult) {
        if req.kind == MatchKind::Init {
            self.init_outstanding = false;
        }
        if !r.ok {
            self.log.push(log_entry(&[
                ("frame", req.frame as f64),
                ("dop_error", 1.0),
            ]));
            return;
        }
        if let Some(idx) = self.kfs.iter().position(|k| k.frame == req.frame) {
            if req.kind == MatchKind::Init && !self.map_aligned {
                self.integrate_init(idx, r);
            } else {
                self.integrate_dop(idx, &r.x, &r.xy, &r.z, &r.w, true);
            }
        }
    }

    fn poll_matches(&mut self, wait_all: bool) {
        if self.submitter.is_some() || self.async_link.is_some() {
            // Map fixes and BA both change geometry: integrate completed
            // matches only after the preceding snapshot has committed.
            if self.background_job.is_some() {
                return;
            }
            let mut arrived: Vec<MatchResult> = {
                let mut q = self.results.lock();
                let (mine, rest): (Vec<_>, Vec<_>) = q
                    .drain(..)
                    .partition(|r| self.outstanding.contains_key(&r.id));
                *q = rest;
                mine
            };
            arrived.sort_by_key(|r| r.id);
            for mut r in arrived {
                self.undistort_match(&mut r);
                let req = self.outstanding.remove(&r.id).unwrap();
                self.integrate_result(&req, &r);
                if r.ok {
                    self.log.push(log_entry(&[
                        ("frame", self.last_frame as f64),
                        ("dop_integrated", req.id as f64),
                        ("dop_source_frame", req.frame as f64),
                    ]));
                }
            }
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        for p in pending {
            if !wait_all && p.ready_count > self.processed {
                self.pending.push(p);
                continue;
            }
            self.integrate_result(&p.request, &p.result);
        }
    }

    /// A prior-free candidate: single-frame map pose with the window's tilt,
    /// checked against the window and against earlier candidates; enough
    /// agreement aligns the window and integrates the match.
    fn integrate_init(&mut self, kf_idx: usize, r: &MatchResult) {
        let kf = self.kfs[kf_idx].clone();
        let weighted = self.cfg.dop_refine_weighted && r.w.len() == r.x.len() && !r.x.is_empty();
        let top = if weighted {
            top_share(&r.w, self.cfg.dop_weight_keep)
        } else {
            vec![true; r.x.len()]
        };
        let (x, xy) = (select(&r.x, &top), select(&r.xy, &top));
        let mut entry = log_entry(&[
            ("frame", kf.frame as f64),
            ("init_cand", 1.0),
            ("init_matches", x.len() as f64),
        ]);
        // the window's tilt as the attitude prior: only yaw and XY are new
        let mut res = self.ransac(&x, &xy, Some(&kf.r), 1000);
        if let (Some(rs), true) = (res.as_mut(), weighted) {
            let (mut rw, mut cw) = (rs.r, rs.cxy);
            if crate::ortho::refine_ortho_weighted(
                &self.k,
                &r.x,
                &r.xy,
                &r.w,
                &mut rw,
                &mut cw,
                self.cfg.dop_weight_thr_px,
                self.cfg.dop_weight_rounds,
            )
            .is_some()
            {
                let inl = crate::ortho::epi_inliers(&self.k, &rw, &cw, &x, &xy, 4.0);
                if inl.iter().filter(|v| **v).count() >= 5 {
                    rs.r = rw;
                    rs.cxy = cw;
                    rs.inliers = inl;
                }
            }
        }
        let inl = res.as_ref().map_or(0, |r| r.num_inliers());
        entry.insert("init_inliers".into(), inl as f64);
        let Some(res) = res.filter(|_| {
            inl >= self.cfg.init_min_inliers
                && inl as f64 >= self.cfg.init_min_inlier_ratio * x.len() as f64
        }) else {
            self.log.push(entry);
            return;
        };
        let dtilt = tilt_deg(&res.r, &kf.r);
        let dz: Vec<f64> = (0..x.len())
            .filter(|&i| res.inliers[i])
            .map(|i| {
                triangulate_height(
                    &self.kinv,
                    &res.r,
                    &Vec3::new(res.cxy.x, res.cxy.y, 0.0),
                    &x[i],
                    &xy[i],
                )
                .0
            })
            .collect();
        let agl_dop = -median(&dz);
        let rv = SO3::from_matrix(&res.r).log();
        for (k, v) in [
            ("init_dtilt", dtilt),
            ("init_agl_dop", agl_dop),
            ("init_agl_vio", self.agl(&kf.c).unwrap_or(-1.0)),
            ("init_x", res.cxy.x),
            ("init_y", res.cxy.y),
            ("init_rx", rv.x),
            ("init_ry", rv.y),
            ("init_rz", rv.z),
            ("init_kx", kf.c.x),
            ("init_ky", kf.c.y),
            ("init_kz", kf.c.z),
            ("init_kyaw", kf.r[(1, 0)].atan2(kf.r[(0, 0)]).to_degrees()),
        ] {
            entry.insert(k.into(), v);
        }
        // contradicts the window's vertical
        if dtilt > self.cfg.fix_tilt_deg || agl_dop.is_nan() || agl_dop <= 0.0 {
            entry.insert("init_reject".into(), 1.0);
            self.log.push(entry);
            return;
        }
        // map <- local alignment of a candidate from its keyframe's current pose
        let align_of = |s: &Self, ki: usize, rm: &Mat3, cm: &Vec2| {
            let dr = rm * s.kfs[ki].r.transpose();
            let yaw = dr[(1, 0)].atan2(dr[(0, 0)]);
            let rz = SO3::exp(&Vec3::new(0.0, 0.0, yaw)).matrix();
            (yaw, cm - (rz * s.kfs[ki].c).xy())
        };
        let (yaw, t) = align_of(self, kf_idx, &res.r, &res.cxy);
        let agree = self
            .init_cands
            .iter()
            .filter(|c| {
                let (yc, tc) = align_of(self, c.kf_idx, &c.r, &c.cxy);
                let dyaw = (yaw - yc + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
                    - std::f64::consts::PI;
                (t - tc).norm() <= self.cfg.init_agree_m
                    && dyaw.abs().to_degrees() <= self.cfg.init_agree_deg
            })
            .count();
        for (k, v) in [
            ("init_yaw", yaw.to_degrees()),
            ("init_tx", t.x),
            ("init_ty", t.y),
            ("init_agree", agree as f64),
        ] {
            entry.insert(k.into(), v);
        }
        self.init_cands.push(InitCandidate {
            kf_idx,
            r: res.r,
            cxy: res.cxy,
        });
        while self.init_cands.len() > self.cfg.init_window.max(1) {
            self.init_cands.remove(0);
        }
        self.log.push(entry);
        if agree < self.cfg.init_confirm {
            return;
        }
        self.apply_alignment(
            &SO3::exp(&Vec3::new(0.0, 0.0, yaw)).matrix(),
            &Vec3::new(t.x, t.y, 0.0),
        );
        self.align_kf_frame = kf.frame;
        self.init_cands.clear();
        // the accepted match: first cells and the fix
        self.integrate_dop(kf_idx, &r.x, &r.xy, &r.z, &r.w, true);
    }

    /// Moves the whole estimate by `map <- local` (`rz` about the vertical, `t`).
    fn apply_alignment(&mut self, rz: &Mat3, t: &Vec3) {
        let g = SE3 {
            so3: SO3::from_matrix(rz),
            t: *t,
        };
        if self.backend_kfs > 0 {
            self.backend.apply_gauge(&g);
        }
        for kf in &mut self.kfs {
            kf.r = rz * kf.r;
            kf.c = rz * kf.c + t;
            if let Some(a) = kf.attitude.as_mut() {
                *a = rz * *a;
            }
        }
        // R_rel, C_rel are keyframe-relative
        for e in self.traj.values_mut() {
            e.r_causal = rz * e.r_causal;
            e.c_causal = rz * e.c_causal + t;
        }
        let r2 = rz.fixed_view::<2, 2>(0, 0).into_owned();
        for lm in &mut self.lms {
            lm.xy = r2 * lm.xy + t.xy();
            lm.dxy = r2 * lm.dxy;
            lm.pending_r = rz * lm.pending_r;
            lm.pending_c = rz * lm.pending_c + t;
        }
        self.vel = rz * self.vel;
        self.omega = rz * self.omega;
        for (v, w) in &mut self.steps {
            *v = rz * *v;
            *w = rz * *w;
        }
        self.boot_vel = rz * self.boot_vel;
        self.align_r = *rz;
        self.align_t = *t;
        self.map_aligned = true;
        self.align_frame = self.current_frame;
        let yaw = rz[(1, 0)].atan2(rz[(0, 0)]);
        self.log.push(log_entry(&[
            ("frame", self.current_frame as f64),
            ("aligned", 1.0),
            ("align_yaw", yaw.to_degrees()),
            ("align_tx", t.x),
            ("align_ty", t.y),
        ]));
    }

    /// Integrates all outstanding matches (end of a sequence).
    pub fn flush_matches(&mut self) {
        self.poll_matches(true);
    }

    #[allow(clippy::too_many_arguments)]
    fn integrate_dop(
        &mut self,
        kf_idx: usize,
        x_in: &[Vec2],
        xy_in: &[Vec2],
        z_in: &[f64],
        w_in: &[f64],
        optimize: bool,
    ) {
        let (mut r, mut c) = (self.kfs[kf_idx].r, self.kfs[kf_idx].c);
        // Weighted mode: the top share by weight is the match set below; all
        // matches only refine the single-frame pose after RANSAC.
        let weighted = self.cfg.dop_refine_weighted && w_in.len() == x_in.len() && !x_in.is_empty();
        let top = if weighted {
            top_share(w_in, self.cfg.dop_weight_keep)
        } else {
            vec![true; x_in.len()]
        };
        let (x_sel, xy_sel) = (select(x_in, &top), select(xy_in, &top));
        let z_sel = if weighted && z_in.len() == x_in.len() {
            select(z_in, &top)
        } else {
            z_in.to_vec()
        };
        let (x_all, xy_all, z_all) = (&x_sel[..], &xy_sel[..], &z_sel[..]);
        let n = x_all.len();
        if n == 0 {
            return;
        }
        let f = ortho_f(&self.k, &r, &c);
        let res: Vec<f64> = (0..n)
            .map(|i| epi_residual(&f, &x_all[i], &xy_all[i]).abs())
            .collect();
        let gate = (3.0 * 1.4826 * median(&res)).max(4.0);
        let anchor_px = 8.0;
        let good: Vec<bool> = res.iter().map(|v| *v < gate).collect();
        let mut anchor_ok: Vec<bool> = (0..n).map(|i| good[i] && res[i] < anchor_px).collect();
        let n_anchor = anchor_ok.iter().filter(|b| **b).count();
        if n_anchor < 20 || (n_anchor as f64) < self.cfg.reject_anchor_min_share * n as f64 {
            anchor_ok.fill(false);
        }
        let (xg, xyg) = (select(x_all, &good), select(xy_all, &good));
        let good_rows: Vec<usize> = (0..n).filter(|&i| good[i]).collect();

        let mut pose_only_reject = false;
        let mut pose_validated = false;
        let attitude = self.kfs[kf_idx].attitude;
        let kf_frame = self.kfs[kf_idx].frame;
        let mut ransac = self.ransac(&xg, &xyg, attitude.as_ref(), 500);
        let mut entry = log_entry(&[
            ("frame", kf_frame as f64),
            ("dop_matches", n as f64),
            ("anchor_candidates", n_anchor as f64),
        ]);
        if let (Some(rs), true) = (ransac.as_mut(), weighted) {
            // refine over all gated matches, weighted; inliers again among the top share
            let gi: Vec<bool> = x_in
                .iter()
                .zip(xy_in)
                .map(|(a, b)| epi_residual(&f, a, b).abs() < gate)
                .collect();
            let (mut rw, mut cw) = (rs.r, rs.cxy);
            let refined = crate::ortho::refine_ortho_weighted(
                &self.k,
                &select(x_in, &gi),
                &select(xy_in, &gi),
                &select(w_in, &gi),
                &mut rw,
                &mut cw,
                self.cfg.dop_weight_thr_px,
                self.cfg.dop_weight_rounds,
            );
            let inl = refined
                .map(|_| crate::ortho::epi_inliers(&self.k, &rw, &cw, &xg, &xyg, 4.0))
                .unwrap_or_default();
            let ok = inl.iter().filter(|v| **v).count() >= 5;
            if ok {
                rs.r = rw;
                rs.cxy = cw;
                rs.inliers = inl;
            }
            entry.insert("weighted".into(), f64::from(u8::from(ok)));
            entry.insert(
                "weighted_matches".into(),
                gi.iter().filter(|v| **v).count() as f64,
            );
        }
        if let Some(rs) = &ransac {
            // the single-frame map pose and the tracked pose it is judged against
            let (rd, rt) = (SO3::from_matrix(&rs.r).log(), SO3::from_matrix(&r).log());
            for (k, v) in [
                ("dop_rx", rd.x),
                ("dop_ry", rd.y),
                ("dop_rz", rd.z),
                ("dop_cx", rs.cxy.x),
                ("dop_cy", rs.cxy.y),
                ("dop_inliers", rs.num_inliers() as f64),
                ("trk_rx", rt.x),
                ("trk_ry", rt.y),
                ("trk_rz", rt.z),
                ("trk_cx", c.x),
                ("trk_cy", c.y),
                ("trk_cz", c.z),
            ] {
                entry.insert(k.into(), v);
            }
        }
        if let Some(rs) = ransac
            .as_ref()
            .filter(|r| self.cfg.dop_fix && r.num_inliers() >= self.cfg.fix_min_inliers)
        {
            let (r5, c5) = (rs.r, rs.cxy);
            let dz5: Vec<f64> = (0..good_rows.len())
                .filter(|&k| rs.inliers[k])
                .map(|k| {
                    triangulate_height(
                        &self.kinv,
                        &r5,
                        &Vec3::new(c5.x, c5.y, 0.0),
                        &xg[k],
                        &xyg[k],
                    )
                    .0
                })
                .collect();
            let med5 = median(&dz5);
            let dev: Vec<f64> = dz5.iter().map(|v| (v - med5).abs()).collect();
            let (agl5, relief5) = (-med5, 1.4826 * median(&dev) + 1e-3);
            let d = self.cfg.fix_sig_match * agl5 / relief5;
            let sig_xy = (self.cfg.fix_c * d).max(0.1);
            let sig_rot = (self.cfg.fix_c * d / agl5.max(1.0)).to_degrees().max(0.05);
            let cfix = Vec3::new(c5.x, c5.y, c.z);
            let mut verdict = 0; // 0 ok, 1 implausible, 2 unconfirmed, 3 reseat
            let mut weak_reseat = false;
            let (agl_ref, tol) = self.agl_ref(kf_frame);
            let dtilt = tilt_deg(&r5, &r);
            let mut agl_ok = agl_ref.is_none_or(|a| (agl5 - a).abs() <= tol * a);
            if !agl_ok && self.cfg.agl_gate_map {
                let kf = &self.kfs[kf_idx];
                if let Some(g) = self.local_ground(kf).filter(|g| kf.c.z - g > 1.0) {
                    let a = kf.c.z - g;
                    agl_ok = (agl5 - a).abs() <= self.cfg.fix_agl_rel * a;
                }
            }
            if !agl_ok || dtilt > self.cfg.fix_tilt_deg {
                verdict = 1;
            } else {
                let off = c5 - c.xy();
                let pf = self.pending_fix;
                self.pending_fix = Some((kf_idx, off));
                if sig_xy < off.norm() {
                    let ok = pf.is_some_and(|(pk, po)| {
                        kf_idx as i64 - pk as i64 <= 3
                            && (off - po).norm()
                                < (2.0f64)
                                    .max(3.0 * sig_xy)
                                    .max(self.cfg.reseat_confirm_rel * off.norm())
                    });
                    weak_reseat = off.norm() > self.cfg.reseat_big_m
                        && rs.num_inliers() < self.cfg.reseat_min_inliers;
                    verdict = if ok && !weak_reseat { 3 } else { 2 };
                }
            }
            for (k, v) in [
                ("regime_D", d),
                ("agl", agl5),
                ("relief", relief5),
                ("imu_sig", self.imu_sig()),
                ("fix", verdict as f64),
                ("dtilt", dtilt),
                ("off", (c5 - c.xy()).norm()),
                ("sig_xy", sig_xy),
            ] {
                entry.insert(k.into(), v);
            }
            if weak_reseat {
                entry.insert("weak_reseat".into(), 1.0);
            }
            if verdict == 1 || verdict == 2 {
                pose_only_reject = true;
            } else {
                pose_validated = true;
                self.kfs[kf_idx].fix = Some(Fix {
                    r: r5,
                    c: cfix,
                    sig_rot_deg: sig_rot,
                    sig_xy,
                });
                self.regime_d = Some(d);
                self.agl_hist.push_back((kf_frame, agl5));
                while self.agl_hist.len() > 20 {
                    self.agl_hist.pop_front();
                }
                if verdict == 3 {
                    r = r5;
                    c = cfix;
                }
            }
        }
        if pose_only_reject {
            ransac = None;
        }
        if ransac.is_none() && !pose_only_reject {
            self.log.push(entry);
            if optimize {
                self.window_ba();
            }
            return;
        }
        let gi: Vec<usize> = match &ransac {
            None => (0..n).filter(|&i| anchor_ok[i]).collect(),
            Some(rs) => {
                let checked = self.cfg.checked_anchor_admission && !pose_validated;
                (0..good_rows.len())
                    .filter(|&k| rs.inliers[k] && (!checked || anchor_ok[good_rows[k]]))
                    .map(|k| good_rows[k])
                    .collect()
            }
        };
        entry.insert("anchors".into(), gi.len() as f64);
        entry.insert(
            "ransac_inliers".into(),
            ransac.as_ref().map_or(0.0, |r| r.num_inliers() as f64),
        );
        self.log.push(entry);
        let mut already: BTreeSet<LandmarkId> = self.kfs[kf_idx].obs_ids.iter().copied().collect();
        let mut fresh = Vec::new();
        for i in gi {
            let (xy, x) = (xy_all[i], x_all[i]);
            let Some(j) = self.query_anchored(&xy, self.cfg.assoc_m) else {
                fresh.push(i);
                continue;
            };
            let (uv, _) = project_point(&self.k, &r, &c, &self.lm(j).point());
            if (uv - x).norm() < self.cfg.assoc_px && !already.contains(&j) {
                self.kfs[kf_idx].obs_ids.push(j);
                self.kfs[kf_idx].obs_px.push(x);
                already.insert(j);
                let lm = self.lm_mut(j);
                if kf_idx as i64 >= lm.last_kf {
                    lm.last_kf = kf_idx as i64;
                    lm.last_px = x;
                }
                lm.n_obs += 1;
            }
        }
        fresh.shuffle(&mut self.rng);
        fresh.truncate(self.cfg.max_new_cells);
        if !fresh.is_empty() {
            let xn: Vec<Vec2> = fresh.iter().map(|&i| x_all[i]).collect();
            let xyn: Vec<Vec2> = fresh.iter().map(|&i| xy_all[i]).collect();
            let dz = self.init_heights(&r, &c, &xn, &xyn);
            let dsm = !z_all.is_empty() && z_all.len() == x_all.len();
            for (k, &i) in fresh.iter().enumerate() {
                let z = if dsm { z_all[i] } else { c.z + dz[k] };
                let id = self.add_landmark(xyn[k], z, kf_idx as i64, xn[k], true);
                self.lm_mut(id).dsm = dsm;
                self.kfs[kf_idx].obs_ids.push(id);
                self.kfs[kf_idx].obs_px.push(xn[k]);
            }
        }
        if optimize {
            self.window_ba();
        }
    }

    fn relocalize(
        &mut self,
        input: &FrameInput,
        image: &ImagePtr,
        mut r_pred: Mat3,
        mut c_pred: Vec3,
        attitude: Option<&Mat3>,
    ) -> bool {
        let mut pad = self.cfg.reloc_pad_m;
        let (agl_ref, tol) = self.agl_ref(input.frame);
        if let Some((gf, _)) = self.good {
            let cg = self.processed_pose(gf).1;
            let t_ns = (input.timestamp * 1e9).round() as i64;
            let dt = (t_ns - self.good_t_ns) as f64 * 1e-9;
            if let Some(ci) = self.imu_position(t_ns) {
                c_pred = ci;
                pad = (self.cfg.reloc_pad_m + 0.5 * self.cfg.imu_pred_accel_sigma * dt * dt)
                    .min(150.0);
            } else {
                c_pred = cg + self.vel * dt;
                pad = (self.cfg.reloc_pad_m + 0.3 * self.vel.norm() * dt).min(150.0);
            }
        }
        let agl_val = agl_ref.unwrap_or_else(|| self.agl(&c_pred).unwrap_or(50.0));
        if (r_pred * Vec3::z()).z > -0.5 {
            let last = self.kfs.last().unwrap();
            r_pred = last.r;
            c_pred = last.c;
        }
        let req = MatchRequest {
            id: self.next_request_id,
            kind: MatchKind::Relocalization,
            frame: input.frame,
            r: r_pred,
            c: c_pred,
            agl: agl_val,
            pad_m: pad,
        };
        self.next_request_id += 1;
        let mut m = self.match_now(&req);
        self.undistort_match(&mut m);
        let mut why = log_entry(&[
            ("frame", input.frame as f64),
            ("reloc_matches", m.x.len() as f64),
            ("reloc_pad", pad),
        ]);
        if !m.ok || m.x.is_empty() {
            why.insert("reloc_fail".into(), 0.0);
            self.log.push(why);
            return false;
        }
        // Weighted mode: RANSAC and everything after it on the top share; the
        // pose is then refined over all matches.
        let weighted = self.cfg.dop_refine_weighted && m.w.len() == m.x.len();
        let (x_full, xy_full) = (m.x.clone(), m.xy.clone());
        if weighted {
            let top = top_share(&m.w, self.cfg.dop_weight_keep);
            if m.z.len() == m.x.len() {
                m.z = select(&m.z, &top);
            }
            m.x = select(&m.x, &top);
            m.xy = select(&m.xy, &top);
        }
        let Some(mut res) = self.ransac(&m.x, &m.xy, attitude, 1000) else {
            why.insert("reloc_fail".into(), 1.0);
            self.log.push(why);
            return false;
        };
        if weighted {
            let (mut rw, mut cw) = (res.r, res.cxy);
            let refined = crate::ortho::refine_ortho_weighted(
                &self.k,
                &x_full,
                &xy_full,
                &m.w,
                &mut rw,
                &mut cw,
                self.cfg.dop_weight_thr_px,
                self.cfg.dop_weight_rounds,
            );
            let inl = refined
                .map(|_| crate::ortho::epi_inliers(&self.k, &rw, &cw, &m.x, &m.xy, 4.0))
                .unwrap_or_default();
            let ok = inl.iter().filter(|v| **v).count() >= 5;
            if ok {
                res.r = rw;
                res.cxy = cw;
                res.inliers = inl;
            }
            why.insert("reloc_weighted".into(), f64::from(u8::from(ok)));
        }
        let (xi, xyi) = (select(&m.x, &res.inliers), select(&m.xy, &res.inliers));
        let mut dz = Vec::with_capacity(xi.len());
        let mut near_z = Vec::new();
        for i in 0..xi.len() {
            dz.push(
                triangulate_height(
                    &self.kinv,
                    &res.r,
                    &Vec3::new(res.cxy.x, res.cxy.y, 0.0),
                    &xi[i],
                    &xyi[i],
                )
                .0,
            );
            if let Some(j) = self.query_anchored(&xyi[i], 3.0) {
                near_z.push(self.lm(j).z);
            }
        }
        let agl_k = -median(&dz);
        let ground = if near_z.len() >= 10 {
            median(&near_z)
        } else {
            c_pred.z - agl_val
        };
        let mut c = Vec3::new(res.cxy.x, res.cxy.y, ground + agl_k);
        if self.cfg.robust_recovery {
            c.z = self.recovery_altitude(&res.r, &res.cxy, &xi, &xyi, c_pred.z, agl_val);
        }
        let mut agl_ok = agl_ref.is_none_or(|a| (agl_k - a).abs() <= tol * a);
        if !agl_ok
            && self.cfg.agl_gate_map
            && let Some(a) = self.last_agl()
        {
            agl_ok = (agl_k - a).abs() <= self.cfg.fix_agl_rel * a;
        }
        let dxy = (res.cxy - c_pred.xy()).norm();
        let bad = !c.iter().all(|v| v.is_finite())
            || !agl_k.is_finite()
            || agl_k <= 0.0
            || res.num_inliers() < self.cfg.reloc_min_inliers
            || dxy > pad
            || !agl_ok;
        for (k, v) in [
            ("reloc_inliers", res.num_inliers() as f64),
            ("reloc_dxy", dxy),
            ("reloc_agl", agl_k),
            ("reloc_dz", c.z - c_pred.z),
        ] {
            why.insert(k.into(), v);
        }
        if !bad && self.cfg.reloc_consensus {
            // the same place re-found by an earlier candidate, both judged by
            // their offsets from the IMU prediction (the motion cancels)
            let off = res.cxy - c_pred.xy();
            while self
                .reloc_hist
                .front()
                .is_some_and(|h| self.processed - h.0 > self.cfg.reloc_consensus_frames)
            {
                self.reloc_hist.pop_front();
            }
            let agree = self
                .reloc_hist
                .iter()
                .filter(|(_, cc, pc)| (off - (cc - pc)).norm() <= self.cfg.reloc_consensus_tol_m)
                .count();
            let strong =
                res.num_inliers() as f64 >= self.cfg.reloc_strong_fraction * m.x.len() as f64;
            why.insert("reloc_agree".into(), agree as f64);
            why.insert("reloc_strong".into(), f64::from(u8::from(strong)));
            if !strong && agree == 0 {
                self.reloc_hist
                    .push_back((self.processed, res.cxy, c_pred.xy()));
                why.insert("reloc_fail".into(), 3.0);
                self.log.push(why);
                return false;
            }
            self.reloc_hist.clear();
        }
        if bad {
            why.insert("reloc_fail".into(), 2.0);
            self.log.push(why);
            return false;
        }
        self.log.push(why);
        self.agl_hist.push_back((input.frame, agl_k));
        while self.agl_hist.len() > 20 {
            self.agl_hist.pop_front();
        }
        let kf_idx = self.make_keyframe(input, image, &res.r, &c, &[], attitude.copied());
        let zi = if !m.z.is_empty() && m.z.len() == m.x.len() {
            select(&m.z, &res.inliers)
        } else {
            Vec::new()
        };
        self.integrate_dop(kf_idx, &xi, &xyi, &zi, &[], true);
        true
    }

    // ------------------------------------------------------------ window BA

    fn window_ba(&mut self) {
        if self.background_ba {
            // With background matching the map-triggered solve follows the
            // inference: optimizing an unmatched keyframe could change its
            // geometry before its map control arrives.
            if self.submitter.is_none() || self.outstanding.is_empty() {
                self.background_dirty = true;
            }
            return;
        }
        self.ba_updated.clear();
        for ki in self.backend_kfs..self.kfs.len() {
            let kf = &self.kfs[ki];
            let pose = to_se3(&kf.r, &kf.c);
            if ki == 0 {
                self.backend.initialize_with(
                    0,
                    pose,
                    self.boot_vel,
                    self.cfg.init_gyro_bias,
                    Vec3::zeros(),
                    self.boot_vel_sigma,
                );
            } else if self.cfg.inertial
                && self.backend.has_frame(ki as i64 - 1)
                && kf.t_ns > self.kfs[ki - 1].t_ns
            {
                let s0 = *self.backend.frame_state(ki as i64 - 1);
                let meas = self.preintegrate(
                    self.kfs[ki - 1].t_ns,
                    kf.t_ns,
                    &s0.bias_gyro,
                    &s0.bias_accel,
                );
                let pred = meas.predict_state(&s0, &self.backend.config().gravity);
                let t_ns = kf.t_ns;
                self.backend.add_frame(
                    ki as i64,
                    pose,
                    true,
                    pred.vel_w_i,
                    s0.bias_gyro,
                    s0.bias_accel,
                );
                self.backend
                    .add_imu_measurement(ki as i64 - 1, ki as i64, meas);
                while self.imu_buffer.front().is_some_and(|d| d.t_ns <= t_ns) {
                    self.imu_buffer.pop_front();
                }
            } else {
                self.backend.add_frame(
                    ki as i64,
                    pose,
                    true,
                    Vec3::zeros(),
                    Vec3::zeros(),
                    Vec3::zeros(),
                );
            }
        }
        self.backend_kfs = self.kfs.len();
        let window: Vec<i64> = self.backend.keyframes().iter().copied().collect();
        let map_sigma = if self.cfg.ba_map_sigma > 0.0 {
            self.cfg.ba_map_sigma
        } else {
            self.cfg.sig_dop
        };
        let mut sent: BTreeMap<i64, usize> = BTreeMap::new();
        for (pos, &ki) in window.iter().enumerate() {
            let kf = self.kfs[ki as usize].clone();
            self.backend.clear_observations(ki);
            let mut n_sent = 0;
            for (i, &id) in kf.obs_ids.iter().enumerate() {
                let lm = self.lm(id).clone();
                if !lm.alive {
                    continue;
                }
                if lm.anchored {
                    if !self.backend.state().map_lms.contains_key(&id) {
                        let (sig, zp) = if lm.dsm {
                            (self.cfg.dsm_sigma, Some((lm.z, self.cfg.dsm_sigma)))
                        } else {
                            (map_sigma, None)
                        };
                        self.backend.add_map_landmark(
                            id,
                            lm.xy,
                            Vec3::new(lm.dxy.x, lm.dxy.y, lm.z),
                            sig,
                            zp,
                        );
                    }
                    self.backend.add_map_observation(id, ki, kf.obs_px[i]);
                    n_sent += 1;
                } else if lm.triangulated {
                    if !self.backend.state().free_lms.contains_key(&id) {
                        let host = if self.backend.has_frame(lm.src_kf) {
                            lm.src_kf
                        } else {
                            ki
                        };
                        self.backend.add_free_landmark(id, host, lm.point());
                    }
                    self.backend.add_free_observation(id, ki, kf.obs_px[i]);
                    n_sent += 1;
                }
            }
            sent.insert(ki, n_sent);
            if let Some(att) = kf.attitude
                && (!self.cfg.inertial || (self.cfg.inertial_tilt_prior && kf.attitude_measured))
            {
                let sig = if self.cfg.inertial {
                    self.cfg.imu_sig_deg
                } else {
                    self.imu_sig()
                };
                self.backend
                    .add_tilt_prior(ki, att.transpose() * Vec3::z(), sig);
            }
            let fix = if self.cfg.dop_fix && self.cfg.ba_pose_priors {
                kf.fix
            } else {
                None
            };
            let baro = self.cfg.baro_sig > 0.0 && kf.altitude.is_some();
            let hold = !baro
                && self.cfg.altitude_hold_m > 0.0
                && window[0] != 0
                && pos < self.cfg.altitude_hold_kfs.min(window.len() - 1);
            if fix.is_some() || hold || baro {
                let inf = f64::INFINITY;
                let (rr, mut cr) = fix.map_or((kf.r, kf.c), |f| (f.r, f.c));
                let mut sig_pos = fix.map_or(Vec3::repeat(inf), |f| Vec3::repeat(f.sig_xy));
                if baro {
                    cr.z = kf.altitude.unwrap();
                    sig_pos.z = self.cfg.baro_sig;
                } else if hold {
                    cr.z = kf.c.z;
                    sig_pos.z = sig_pos.z.min(self.cfg.altitude_hold_m);
                }
                self.backend.add_pose_prior(
                    ki,
                    to_se3(&rr, &cr),
                    fix.map_or(inf, |f| f.sig_rot_deg),
                    sig_pos,
                );
            }
        }
        let stats = self.backend.optimize();
        self.backend.filter_outliers();

        let mut cnt: BTreeMap<LandmarkId, usize> = BTreeMap::new();
        for &ki in &window {
            let t = self.backend.pose(ki);
            let st = self.backend.state();
            let retained: BTreeSet<LandmarkId> = st
                .map_lms
                .iter()
                .filter(|(_, l)| l.obs.contains_key(&ki))
                .map(|(id, _)| *id)
                .chain(
                    st.free_lms
                        .iter()
                        .filter(|(_, l)| l.obs.contains_key(&ki))
                        .map(|(id, _)| *id),
                )
                .collect();
            for id in &retained {
                *cnt.entry(*id).or_default() += 1;
            }
            let kf = &self.kfs[ki as usize];
            let (mut ids, mut pxs) = (kf.obs_ids.clone(), kf.obs_px.clone());
            if retained.len() < sent[&ki] {
                let keep: Vec<bool> = kf
                    .obs_ids
                    .iter()
                    .map(|id| {
                        let lm = self.lm(*id);
                        let was_sent = lm.alive && (lm.anchored || lm.triangulated);
                        !was_sent || retained.contains(id)
                    })
                    .collect();
                ids = select(&ids, &keep);
                pxs = select(&pxs, &keep);
            }
            let kf = &mut self.kfs[ki as usize];
            kf.r = t.so3.matrix();
            kf.c = t.t;
            kf.obs_ids = ids;
            kf.obs_px = pxs;
        }
        for (id, c) in cnt {
            let state = self.backend.state().map_lms.get(&id).map(|l| l.state);
            let lm = self.lm_mut(id);
            if lm.anchored
                && let Some(s) = state
            {
                lm.dxy = s.xy();
                lm.z = s.z;
            }
            lm.n_obs = lm.n_obs.max(c);
            lm.refined = true;
            self.ba_updated.insert(id);
        }
        self.copy_free_landmarks_from_backend();
        let mut entry = log_entry(&[
            ("ba", 1.0),
            ("ba_iterations", stats.iterations as f64),
            ("ba_cost0", stats.initial_cost),
            ("ba_cost", stats.final_cost),
            ("ba_window", window.len() as f64),
        ]);
        if self.cfg.inertial {
            let st = self.backend.frame_state(*window.last().unwrap());
            for i in 0..3 {
                entry.insert(format!("bias_g{i}"), st.bias_gyro[i]);
                entry.insert(format!("bias_a{i}"), st.bias_accel[i]);
                entry.insert(format!("vel{i}"), st.vel_w_i[i]);
            }
            entry.insert(
                "frame".into(),
                self.kfs[*window.last().unwrap() as usize].frame as f64,
            );
        }
        self.backend.marginalize();
        self.log.push(entry);
    }

    fn copy_free_landmarks_from_backend(&mut self) {
        let ids: Vec<LandmarkId> = self.backend.state().free_lms.keys().copied().collect();
        for id in ids {
            let fl = &self.backend.state().free_lms[&id];
            if fl.inv_dist == 0.0 && fl.direction.iter().all(|v| v.is_finite()) {
                // A bearing at infinity has no finite position: retire the track.
                let lm = self.lm_mut(id);
                lm.alive = false;
                lm.metric = false;
                lm.triangulated = false;
                self.ba_updated.insert(id);
                continue;
            }
            let p = self.backend.free_point_world(id);
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            let lm = self.lm_mut(id);
            lm.dxy = p.xy() - lm.xy;
            lm.z = p.z;
            self.ba_updated.insert(id);
        }
    }

    // ------------------------------------------------------------ prior-free start

    /// Prior-free start (inertial only): the first keyframe at the origin of
    /// a local frame, rotation from the measured vertical (`input.attitude`)
    /// with an arbitrary heading, no map cells. The window runs as VIO and
    /// keyframes request map searches (`MatchKind::Init`) until candidates
    /// agree on an alignment.
    pub fn initialize_vio(&mut self, input: &FrameInput) -> bool {
        let Some(att) = input.attitude else {
            return false;
        };
        if !self.cfg.inertial || !self.kfs.is_empty() {
            return false;
        }
        let image = self.tracking_image(&input.gray);
        let t_ns = (input.timestamp * 1e9).round() as i64;
        self.kfs.push(Keyframe {
            frame: input.frame,
            t_ns,
            r: att,
            c: Vec3::zeros(),
            image: Some(image.clone()),
            obs_ids: Vec::new(),
            obs_px: Vec::new(),
            fix: None,
            attitude: Some(att),
            attitude_measured: false,
            altitude: input.altitude,
        });
        self.last_t_ns = t_ns;
        self.imu_buffer.clear();
        self.imu_buffer.extend(input.imu.iter().copied());
        self.set_frame_pose(input.frame, &att, &Vec3::zeros(), 0);
        let e = self.traj.get_mut(&input.frame).unwrap();
        e.r_causal = att;
        e.c_causal = Vec3::zeros();
        self.good = Some((input.frame, false));
        self.good_t_ns = t_ns;
        self.prev_t_ns = t_ns;
        self.last_gyro = input.gyro_attitude;
        self.last_frame = input.frame;
        if self.cfg.free_tracks {
            self.spawn_free(&image, &att, &Vec3::zeros(), &[], 0);
        }
        self.last_image = Some(image);
        self.last_tracked.clear();
        self.boot_obs.clear();
        for i in 0..self.kfs[0].obs_ids.len() {
            let (id, px) = (self.kfs[0].obs_ids[i], self.kfs[0].obs_px[i]);
            self.last_tracked.insert(id, self.to_tracking(&px));
            self.boot_obs.entry(id).or_default().push((0, px));
        }
        self.boot_frames = vec![BootFrame {
            frame: input.frame,
            t_ns,
            r: att,
        }];
        self.boot_alt.clear();
        if let Some(a) = input.altitude {
            self.boot_alt.push((0, a));
        }
        self.map_aligned = false;
        self.boot = true;
        // rotation-only flow until the velocity is known
        self.recovering = true;
        self.log.push(log_entry(&[
            ("frame", input.frame as f64),
            ("init_vio", 1.0),
            ("free", self.kfs[0].obs_ids.len() as f64),
        ]));
        self.request_init_match(0);
        true
    }

    pub fn map_aligned(&self) -> bool {
        self.map_aligned
    }

    /// Frame processed when the alignment was accepted (-1 before).
    pub fn align_frame(&self) -> i64 {
        self.align_frame
    }

    /// Keyframe whose match was accepted (-1 before).
    pub fn align_keyframe_frame(&self) -> i64 {
        self.align_kf_frame
    }

    /// The alignment map <- local (rotation about the vertical, translation).
    pub fn alignment(&self) -> (Mat3, Vec3) {
        (self.align_r, self.align_t)
    }

    /// Position on the IMU-propagated trajectory from the first keyframe with
    /// initial velocity `v0`.
    fn boot_position(&self, t_ns: i64, v0: &Vec3) -> Vec3 {
        let b0 = self.boot_frames[0];
        if t_ns <= b0.t_ns {
            return self.kfs[0].c;
        }
        let meas = self.preintegrate(b0.t_ns, t_ns, &self.cfg.init_gyro_bias, &Vec3::zeros());
        let s0 = crate::imu::PoseVelBiasState {
            t_ns: b0.t_ns,
            t_w_i: to_se3(&b0.r, &self.kfs[0].c),
            vel_w_i: *v0,
            bias_gyro: Vec3::zeros(),
            bias_accel: Vec3::zeros(),
        };
        meas.predict_state(&s0, &self.backend.config().gravity)
            .t_w_i
            .t
    }

    /// Coplanarity rows `dt n^T`, right-hand sides and weights of the boot
    /// observations, with the IMU-only positions `a`.
    fn boot_rows(&self, a: &[Vec3]) -> (Vec<Vec3>, Vec<f64>, Vec<f64>) {
        let sig_c = 0.02; // m, coplanarity residual of a ~10 m baseline
        let (mut rows, mut rhs, mut w) = (Vec::new(), Vec::new(), Vec::new());
        let mut ids: Vec<&LandmarkId> = self.boot_obs.keys().collect();
        ids.sort();
        for id in ids {
            let obs = &self.boot_obs[id];
            if obs.len() < 2 {
                continue;
            }
            let ((i, xi), (j, xj)) = (obs[0], obs[obs.len() - 1]);
            let dt = (self.boot_frames[j].t_ns - self.boot_frames[i].t_ns) as f64 * 1e-9;
            if dt < 0.3 {
                continue;
            }
            let di = ray_world(&self.kinv, &self.boot_frames[i].r, &xi).normalize();
            let dj = ray_world(&self.kinv, &self.boot_frames[j].r, &xj).normalize();
            let n = di.cross(&dj);
            if n.norm() < 1e-4 {
                continue; // no parallax
            }
            let n = n.normalize();
            rows.push(dt * n);
            rhs.push(-n.dot(&(a[j] - a[i])));
            w.push(1.0 / sig_c);
        }
        (rows, rhs, w)
    }

    /// Initial velocity from the boot frames: `C_k = a_k + v0 (t_k - t_0)`
    /// with `a_k` the IMU-only position; every feature seen in two boot frames
    /// gives the coplanarity `n . (C_j - C_i) = 0`, the barometer the vertical.
    /// Robust (4 reweighted rounds); also returns the rms (m) and the number of
    /// coplanarity equations.
    fn solve_boot_velocity(&self) -> (Option<Vec3>, f64, usize) {
        let a: Vec<Vec3> = self
            .boot_frames
            .iter()
            .map(|b| self.boot_position(b.t_ns, &Vec3::zeros()))
            .collect();
        let (mut rows, mut rhs, mut w) = self.boot_rows(&a);
        let n_eqs = rows.len();
        if n_eqs < self.cfg.boot_min_eqs {
            return (None, 0.0, n_eqs);
        }
        if self.cfg.baro_sig > 0.0 && self.boot_alt.first().is_some_and(|b| b.0 == 0) {
            let alt0 = self.boot_alt[0].1;
            for &(i, alt) in &self.boot_alt[1..] {
                let dt = (self.boot_frames[i].t_ns - self.boot_frames[0].t_ns) as f64 * 1e-9;
                rows.push(Vec3::new(0.0, 0.0, dt));
                rhs.push(alt - alt0 - (a[i].z - a[0].z));
                w.push(1.0 / (2f64.sqrt() * self.cfg.baro_sig));
            }
        }
        let mut v = Vec3::zeros();
        let mut used = vec![true; rows.len()];
        let mut rms = 0.0;
        for round in 0..4 {
            let mut am = Mat3::zeros();
            let mut b = Vec3::zeros();
            for k in 0..rows.len() {
                if used[k] {
                    am += w[k] * w[k] * rows[k] * rows[k].transpose();
                    b += w[k] * w[k] * rows[k] * rhs[k];
                }
            }
            am += 1e-6 * Mat3::identity();
            v = am.cholesky().map_or(Vec3::zeros(), |c| c.solve(&b));
            let r: Vec<f64> = (0..rows.len())
                .map(|k| w[k] * (rows[k].dot(&v) - rhs[k]).abs())
                .collect();
            let thr = (3.0 * 1.4826 * median(&r)).max(3.0);
            for k in 0..rows.len() {
                used[k] = r[k] < thr;
            }
            if round == 3 {
                let (ss, n) = (0..rows.len())
                    .filter(|&k| used[k])
                    .fold((0.0, 0usize), |(s, n), k| {
                        (s + (r[k] / w[k]).powi(2), n + 1)
                    });
                rms = if n > 0 { (ss / n as f64).sqrt() } else { 0.0 };
            }
        }
        (Some(v), rms, n_eqs)
    }

    /// Collects the boot frame; after `boot_s` solves the velocity (or gives
    /// up after `boot_max_s`) and places the boot frames on the trajectory.
    fn bootstrap_step(&mut self, input: &FrameInput, t_ns: i64, r: &Mat3, tracks: &[Track]) {
        self.boot_frames.push(BootFrame {
            frame: input.frame,
            t_ns,
            r: *r,
        });
        let bi = self.boot_frames.len() - 1;
        for tr in tracks {
            if !self.lm(tr.id).anchored {
                self.boot_obs.entry(tr.id).or_default().push((bi, tr.px));
            }
        }
        if let Some(a) = input.altitude {
            self.boot_alt.push((bi, a));
        }
        let span = (t_ns - self.boot_frames[0].t_ns) as f64 * 1e-9;
        if span < self.cfg.boot_s {
            return;
        }
        let (v0, rms, n_eqs) = self.solve_boot_velocity();
        // the speed along the track is unobservable from coplanarity alone;
        // the conditioning tells how well the rest is determined
        let (mut sv_min, mut sv_max) = (0.0, 0.0);
        if v0.is_some() {
            let a: Vec<Vec3> = self
                .boot_frames
                .iter()
                .map(|b| self.boot_position(b.t_ns, &Vec3::zeros()))
                .collect();
            let (rows, _, _) = self.boot_rows(&a);
            let am = rows
                .iter()
                .fold(Mat3::zeros(), |m, r| m + r * r.transpose());
            let ev = am.symmetric_eigenvalues();
            sv_min = ev.min().max(0.0).sqrt();
            sv_max = ev.max().max(0.0).sqrt();
        }
        let v = v0.unwrap_or_else(Vec3::zeros);
        self.log.push(log_entry(&[
            ("frame", input.frame as f64),
            ("boot_solve", f64::from(u8::from(v0.is_some()))),
            ("boot_eqs", n_eqs as f64),
            ("boot_rms", rms),
            ("boot_vx", v.x),
            ("boot_vy", v.y),
            ("boot_vz", v.z),
            ("boot_sv_min", sv_min),
            ("boot_sv_max", sv_max),
            ("boot_span", span),
        ]));
        if v0.is_none() && span < self.cfg.boot_max_s {
            return;
        }
        self.boot_vel = v;
        self.boot_vel_sigma = Some(if v0.is_some() {
            self.cfg.init_vel_sigma_boot
        } else {
            self.backend.config().init_vel_sigma
        });
        // the boot frames on the solved trajectory
        for b in self.boot_frames.clone() {
            let c = self.boot_position(b.t_ns, &self.boot_vel);
            self.set_frame_pose(b.frame, &b.r, &c, 0);
            let e = self.traj.get_mut(&b.frame).unwrap();
            e.r_causal = b.r;
            e.c_causal = c;
        }
        self.boot = false;
        self.boot_obs.clear();
        self.boot_alt.clear();
    }

    // ------------------------------------------------------------ background matching and BA

    /// Keyframe map requests go to `submitter` without waiting; results come
    /// back through [`System::result_queue`] (at most two outstanding).
    pub fn set_match_submitter(&mut self, submitter: MatchSubmitter) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.kfs.is_empty() && self.submitter.is_none(),
            "background matching requires an initialized synchronous frame consumer"
        );
        self.submitter = Some(submitter);
        Ok(())
    }

    /// The queue background match results are pushed to.
    pub fn result_queue(&self) -> ResultQueue {
        self.results.clone()
    }

    /// Integrates the remaining background results (after the worker has
    /// returned every submitted request).
    pub fn finish_background_matching(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.submitter.is_some(),
            "background matching was not started"
        );
        self.poll_background_ba(true);
        self.poll_matches(true);
        anyhow::ensure!(
            self.outstanding.is_empty(),
            "the background matcher did not return every submitted request"
        );
        Ok(())
    }

    /// Window optimization on a private snapshot in a worker thread, the
    /// result committed between input frames. Enable after initialization
    /// with immediate integration of blocking matches.
    pub fn start_background_ba(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.kfs.is_empty() && !self.background_ba,
            "background BA requires one initialized system"
        );
        anyhow::ensure!(
            self.cfg.dop_latency_frames == 0,
            "background BA requires immediate integration of blocking matches"
        );
        self.background_ba = true;
        Ok(())
    }

    pub fn background_revision(&self) -> i64 {
        self.background_revision
    }

    fn launch_background_ba(&mut self) {
        if !self.background_ba || !self.background_dirty || self.background_job.is_some() {
            return;
        }
        let mut snap = Box::new(System::new(self.k, self.cfg.clone()));
        snap.backend = self.backend.clone();
        snap.backend_kfs = self.backend_kfs;
        snap.kfs = self.kfs.clone();
        snap.lms = self.lms.clone();
        snap.imu_buffer = self.imu_buffer.clone();
        snap.regime_d = self.regime_d;
        snap.boot_vel = self.boot_vel;
        snap.boot_vel_sigma = self.boot_vel_sigma;
        self.background_observations = self.kfs.iter().map(|k| k.obs_ids.clone()).collect();
        self.background_dirty = false;
        self.background_started = Some(Instant::now());
        self.log.push(log_entry(&[
            ("background_submit", 1.0),
            ("frame", self.last_frame as f64),
            ("snapshot_kfs", self.kfs.len() as f64),
            ("snapshot_lms", self.lms.len() as f64),
        ]));
        // No live state is accessed by the worker: the backend and all
        // mutable geometry are value copies, including the marginalization prior.
        self.background_job = Some(std::thread::spawn(move || {
            let t = Instant::now();
            snap.window_ba();
            snap.log
                .push(log_entry(&[("background_solve_ms", ms_since(t))]));
            snap
        }));
    }

    fn poll_background_ba(&mut self, wait: bool) {
        let Some(job) = self.background_job.take() else {
            return;
        };
        if !wait && !job.is_finished() {
            self.background_job = Some(job);
            return;
        }
        let s = job.join().expect("background BA worker panicked");
        let n = s.kfs.len();
        assert!(
            n > 0 && n <= self.kfs.len() && s.lms.len() <= self.lms.len(),
            "background BA snapshot no longer matches the live state"
        );
        // Keep each newer pose relative to the last keyframe of the snapshot;
        // corrections stay on SO(3).
        let rot = |r: &Mat3| normalize_rot(r);
        let dr = rot(&(s.kfs[n - 1].r * self.kfs[n - 1].r.transpose()));
        let dt = s.kfs[n - 1].c - dr * self.kfs[n - 1].c;
        let mut rotations = vec![dr; self.kfs.len()];
        let mut translations = vec![dt; self.kfs.len()];
        for k in 0..n {
            rotations[k] = rot(&(s.kfs[k].r * self.kfs[k].r.transpose()));
            translations[k] = s.kfs[k].c - rotations[k] * self.kfs[k].c;
            self.kfs[k].r = rot(&s.kfs[k].r);
            self.kfs[k].c = s.kfs[k].c;
            // remove only outliers this snapshot tested; keep observations
            // added by matching while the worker optimized
            let before: BTreeSet<LandmarkId> =
                self.background_observations[k].iter().copied().collect();
            let kept: BTreeSet<LandmarkId> = s.kfs[k].obs_ids.iter().copied().collect();
            let kf = &mut self.kfs[k];
            let keep: Vec<bool> = kf
                .obs_ids
                .iter()
                .map(|id| !before.contains(id) || kept.contains(id))
                .collect();
            kf.obs_ids = select(&kf.obs_ids, &keep);
            kf.obs_px = select(&kf.obs_px, &keep);
        }
        for k in n..self.kfs.len() {
            self.kfs[k].r = rot(&(dr * self.kfs[k].r));
            self.kfs[k].c = dr * self.kfs[k].c + dt;
        }
        for lm in &mut self.lms {
            if s.ba_updated.contains(&lm.id) {
                let o = &s.lms[lm.id as usize];
                lm.dxy = o.dxy;
                lm.z = o.z;
                lm.alive = lm.alive && o.alive;
                lm.metric = o.metric;
                lm.triangulated = o.triangulated;
                lm.refined = true;
                lm.n_obs = lm.n_obs.max(o.n_obs);
            } else if !lm.anchored {
                let (r, t) = if lm.src_kf >= 0 {
                    (
                        rotations[lm.src_kf as usize],
                        translations[lm.src_kf as usize],
                    )
                } else {
                    (dr, dt)
                };
                let p = r * lm.point() + t;
                lm.dxy = p.xy() - lm.xy;
                lm.z = p.z;
            }
            if lm.pending_image.is_some() {
                lm.pending_r = rot(&(dr * lm.pending_r));
                lm.pending_c = dr * lm.pending_c + dt;
            }
        }
        self.vel = dr * self.vel;
        self.omega = dr * self.omega;
        for (v, w) in &mut self.steps {
            *v = dr * *v;
            *w = dr * *w;
        }
        let s = *s;
        self.backend = s.backend;
        self.backend_kfs = s.backend_kfs;
        // keep all samples needed by keyframes created after the snapshot
        let t_last = self.kfs[self.backend_kfs - 1].t_ns;
        while self.imu_buffer.front().is_some_and(|d| d.t_ns <= t_last) {
            self.imu_buffer.pop_front();
        }
        self.background_revision += 1;
        for mut e in s.log {
            e.insert(
                "background_revision".into(),
                self.background_revision as f64,
            );
            self.log.push(e);
        }
        self.log.push(log_entry(&[
            ("background_commit", 1.0),
            ("background_revision", self.background_revision as f64),
            ("frame", self.last_frame as f64),
            ("snapshot_frame", s.kfs[n - 1].frame as f64),
            ("elapsed_ms", self.background_started.map_or(0.0, ms_since)),
            ("newer_keyframes", (self.kfs.len() - n) as f64),
        ]));
    }

    /// Commits the running solve and any pending one.
    pub fn finish_background_ba(&mut self) {
        while self.background_job.is_some() || self.background_dirty {
            self.poll_background_ba(true);
            self.launch_background_ba();
        }
    }

    // ------------------------------------------------------------ trajectory

    fn frame_pose(&self, frame: i64) -> (Mat3, Vec3) {
        let e = &self.traj[&frame];
        let kf = &self.kfs[e.kf];
        (kf.r * e.r_rel, kf.c + kf.r * e.c_rel)
    }

    fn tracking_pose(&self, frame: i64) -> (Mat3, Vec3) {
        let e = &self.traj[&frame];
        if self.background_ba || self.cfg.follow_keyframe_updates || self.kfs[e.kf].frame == frame {
            return self.frame_pose(frame);
        }
        (e.r_causal, e.c_causal)
    }

    fn processed_pose(&self, frame: i64) -> (Mat3, Vec3) {
        if self.background_ba || self.cfg.follow_keyframe_updates {
            return self.frame_pose(frame);
        }
        let e = &self.traj[&frame];
        (e.r_causal, e.c_causal)
    }

    fn set_frame_pose(&mut self, frame: i64, r: &Mat3, c: &Vec3, kf: usize) {
        let k = &self.kfs[kf];
        let (kr, kc, kframe) = (k.r, k.c, k.frame);
        let e = self.traj.entry(frame).or_default();
        e.kf = kf;
        if kframe == frame {
            e.r_rel = Mat3::identity();
            e.c_rel = Vec3::zeros();
            return;
        }
        e.r_rel = normalize_rot(&(kr.transpose() * r));
        e.c_rel = kr.transpose() * (c - kc);
    }

    // ------------------------------------------------------------ accessors

    pub fn keyframe_poses(&self) -> Vec<(i64, Mat3, Vec3)> {
        self.kfs.iter().map(|k| (k.frame, k.r, k.c)).collect()
    }

    /// Every processed frame, causal and current pose.
    pub fn frame_poses(&self) -> Vec<FramePose> {
        self.traj
            .iter()
            .map(|(&f, e)| {
                let (r, c) = self.frame_pose(f);
                FramePose {
                    frame: f,
                    kf_frame: self.kfs[e.kf].frame,
                    r_causal: e.r_causal,
                    c_causal: e.c_causal,
                    r,
                    c,
                }
            })
            .collect()
    }

    pub fn landmarks(&self) -> &[Landmark] {
        &self.lms
    }

    pub fn log(&self) -> &[LogEntry] {
        &self.log
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    /// The bootstrap velocity of an accelerating, weaving flight from exact
    /// observations and IMU samples.
    #[test]
    fn boot_velocity_of_an_accelerating_flight() {
        let k = Mat3::new(1000.0, 0.0, 639.5, 0.0, 1000.0, 359.5, 0.0, 0.0, 1.0);
        let down = Mat3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
        let pose = |t: f64| {
            let r = SO3::exp(&Vec3::new(0.02 * t, 0.01, 0.4 + 0.04 * t)).matrix() * down;
            let c = Vec3::new(10.0 * t + t * t, 4.0 * t + 2.0 * t.sin(), 0.3 * t);
            (r, c)
        };
        let cfg = SystemConfig {
            inertial: true,
            ..SystemConfig::default()
        };
        let mut sys = System::new(k, cfg);
        let g = sys.backend.config().gravity;
        let h = 1e-4;
        for i in 1..=220 {
            let t = i as f64 / 200.0;
            let (r0, c0) = pose(t - h);
            let (r1, c1) = pose(t);
            let (r2, c2) = pose(t + h);
            let w = 0.5
                * (SO3::from_matrix(&(r0.transpose() * r1)).log()
                    + SO3::from_matrix(&(r1.transpose() * r2)).log())
                / h;
            let a = (c2 - 2.0 * c1 + c0) / (h * h);
            sys.imu_buffer.push_back(ImuData {
                t_ns: (t * 1e9).round() as i64,
                gyro: w,
                accel: r1.transpose() * (a - g),
            });
        }
        let (r0, _) = pose(0.0);
        sys.kfs.push(Keyframe {
            frame: 0,
            t_ns: 0,
            r: r0,
            c: Vec3::zeros(),
            image: None,
            obs_ids: Vec::new(),
            obs_px: Vec::new(),
            fix: None,
            attitude: None,
            attitude_measured: false,
            altitude: None,
        });
        let mut rng = StdRng::seed_from_u64(3);
        let pts: Vec<Vec3> = (0..200)
            .map(|_| {
                Vec3::new(
                    rng.gen_range(-30.0..50.0),
                    rng.gen_range(-30.0..40.0),
                    -60.0,
                )
            })
            .collect();
        for f in 0..=10 {
            let t = f as f64 / 10.0;
            let (r, c) = pose(t);
            sys.boot_frames.push(BootFrame {
                frame: f,
                t_ns: (t * 1e9).round() as i64,
                r,
            });
            for (id, p) in pts.iter().enumerate() {
                let (uv, z) = project_point(&k, &r, &c, p);
                if z > 0.0 && uv.x > 0.0 && uv.y > 0.0 && uv.x < 1280.0 && uv.y < 720.0 {
                    sys.boot_obs
                        .entry(id as LandmarkId)
                        .or_default()
                        .push((f as usize, uv));
                }
            }
        }
        let (v, rms, n) = sys.solve_boot_velocity();
        let v = v.unwrap();
        assert!(n > 100, "{n} equations");
        assert!(
            (v - Vec3::new(10.0, 6.0, 0.3)).norm() < 0.05,
            "v {v:?}, rms {rms}"
        );
    }
}
