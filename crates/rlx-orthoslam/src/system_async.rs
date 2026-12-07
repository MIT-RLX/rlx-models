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

//! The worker-thread mode of `System` (`startAsync`, `pushFrame`,
//! `popOutput`, `nextRequest`, `addResult`, `finishAsync`): frames are queued
//! (dropping the oldest when full, its IMU carried to the next) and processed
//! in a worker; map requests are served by the caller.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::system::{
    FrameInput, FrameOutput, MatchRequest, MatchResult, RequestQueue, ResultQueue, System,
};

struct Queues {
    frames: VecDeque<FrameInput>,
    outputs: VecDeque<FrameOutput>,
    finishing: bool,
}

struct Shared {
    q: Mutex<Queues>,
    frames_cv: Condvar,
    outputs_cv: Condvar,
    stop: Arc<AtomicBool>,
    dropped: AtomicI64,
    capacity: usize,
}

/// A `System` running in a worker thread.
pub struct AsyncSystem {
    shared: Arc<Shared>,
    requests: RequestQueue,
    results: ResultQueue,
    worker: Option<JoinHandle<System>>,
}

impl System {
    /// Starts the worker; `frame_queue_size` frames are buffered (`startAsync`).
    pub fn start_async(mut self, frame_queue_size: usize) -> AsyncSystem {
        let requests = RequestQueue::default();
        self.async_link = Some(requests.clone());
        let results = self.result_queue();
        let shared = Arc::new(Shared {
            q: Mutex::new(Queues {
                frames: VecDeque::new(),
                outputs: VecDeque::new(),
                finishing: false,
            }),
            frames_cv: Condvar::new(),
            outputs_cv: Condvar::new(),
            stop: requests.stop.clone(),
            dropped: AtomicI64::new(0),
            capacity: frame_queue_size.max(1),
        });
        let sh = shared.clone();
        let rq = requests.clone();
        let worker = std::thread::spawn(move || {
            let mut sys = self;
            loop {
                let input = {
                    let mut q = sh.q.lock().unwrap();
                    while !(sh.stop.load(Ordering::SeqCst) || q.finishing || !q.frames.is_empty()) {
                        q = sh.frames_cv.wait(q).unwrap();
                    }
                    if sh.stop.load(Ordering::SeqCst) || (q.finishing && q.frames.is_empty()) {
                        break;
                    }
                    q.frames.pop_front().unwrap()
                };
                let out = sys.process(&input);
                sh.q.lock().unwrap().outputs.push_back(out);
                sh.outputs_cv.notify_all();
            }
            sh.stop.store(true, Ordering::SeqCst);
            sh.outputs_cv.notify_all();
            rq.queue.1.notify_all();
            sys.async_link = None;
            sys
        });
        AsyncSystem {
            shared,
            requests,
            results,
            worker: Some(worker),
        }
    }
}

impl AsyncSystem {
    /// Queues a frame; false when a queued frame was dropped (`pushFrame`).
    pub fn push_frame(&self, mut input: FrameInput) -> bool {
        let mut dropped = false;
        {
            let mut q = self.shared.q.lock().unwrap();
            if q.frames.len() >= self.shared.capacity {
                // the IMU samples of a dropped frame belong to the next one
                let mut imu = q.frames.pop_front().unwrap().imu;
                let next = match q.frames.front_mut() {
                    Some(f) => f,
                    None => &mut input,
                };
                imu.append(&mut next.imu);
                next.imu = imu;
                dropped = true;
                self.shared.dropped.fetch_add(1, Ordering::SeqCst);
            }
            q.frames.push_back(input);
        }
        self.shared.frames_cv.notify_all();
        !dropped
    }

    /// The next processed frame, waiting up to `timeout` (`popOutput`).
    pub fn pop_output(&self, timeout: Duration) -> Option<FrameOutput> {
        let q = self.shared.q.lock().unwrap();
        let (mut q, _) = self
            .shared
            .outputs_cv
            .wait_timeout_while(q, timeout, |q| {
                q.outputs.is_empty() && !self.shared.stop.load(Ordering::SeqCst)
            })
            .unwrap();
        q.outputs.pop_front()
    }

    /// The next map request for the caller (`nextRequest`).
    pub fn next_request(&self, timeout: Duration) -> Option<MatchRequest> {
        let q = self.requests.queue.0.lock().unwrap();
        let (mut q, _) = self
            .requests
            .queue
            .1
            .wait_timeout_while(q, timeout, |q| {
                q.is_empty() && !self.shared.stop.load(Ordering::SeqCst)
            })
            .unwrap();
        q.pop_front()
    }

    /// A map result for an earlier request (`addResult`).
    pub fn add_result(&self, r: MatchResult) {
        self.results.push(r);
    }

    pub fn dropped_frames(&self) -> i64 {
        self.shared.dropped.load(Ordering::SeqCst)
    }

    /// Processes the queued frames, stops the worker and returns the system
    /// (`finishAsync`).
    pub fn finish(mut self) -> System {
        self.shared.q.lock().unwrap().finishing = true;
        self.shared.frames_cv.notify_all();
        self.worker.take().unwrap().join().expect("worker panicked")
    }
}

impl Drop for AsyncSystem {
    fn drop(&mut self) {
        if let Some(w) = self.worker.take() {
            self.shared.stop.store(true, Ordering::SeqCst);
            self.shared.frames_cv.notify_all();
            let _ = w.join();
        }
    }
}
