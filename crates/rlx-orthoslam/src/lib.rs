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

//! OrthoSLAM on RLX: georeferenced camera poses and sparse 3D landmarks
//! from drone video, IMU, relative altitude and a digital orthophoto,
//! without a surface model.
//!
//! A Rust port of [OrthoSLAM](https://github.com/tum-vision/OrthoSLAM)
//! (Dhaouadi, Muhle, Hübner, Gross, Cremers; BSD-3-Clause), including the
//! parts it adapts from Basalt (Usenko and Demmel; BSD-3-Clause), with the
//! FlexGlue matcher (Lindenberger et al.; MIT) running as RLX graphs.
//!
//! | Module | Role |
//! |---|---|
//! | [`flexglue`] | Image-to-orthophoto matcher (descriptor, transformer, head on RLX) |
//! | [`ortho`] | Ortho-epipolar geometry and single-frame pose solvers |
//! | [`tracker`], [`image`] | Patch-flow tracking, FAST corners, image pyramids |
//! | [`imu`] | IMU preintegration and first-estimate states |
//! | [`backend`] | Sliding-window bundle adjustment and marginalization |
//! | [`system`] | Per-frame estimator: tracking, keyframes, map fixes, recovery |
//! | [`scene`], [`pipeline`] | Inputs, orthophoto crops, end-to-end runs |

pub mod backend;
pub mod baselines;
pub mod camera;
pub mod cli;
pub mod datasets;
pub mod dji;
pub mod evaluation;
pub mod experiments;
pub mod flexglue;
pub mod image;
pub mod imgproc;
pub mod imu;
pub mod lie;
pub mod lsq;
pub mod nn;
pub mod npz;
pub mod ortho;
pub mod pipeline;
pub mod rectify;
pub mod retrieval;
pub mod romav2;
pub mod scene;
pub mod startup;
pub mod surface;
pub mod system;
pub mod system_async;
pub mod tools;
pub mod tracker;
pub mod video;
pub mod visualization;
pub mod vit;
