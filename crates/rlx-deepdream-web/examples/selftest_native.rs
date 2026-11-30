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

//! The browser self-test's dream, run natively: same [`Session`], same test
//! card, same options. `web/compare.py` holds the two JSON reports side by
//! side.
//!
//! ```text
//! cargo run -p rlx-deepdream-web --release --example selftest_native -- WEIGHTS [cpu|metal|…] [objectives]
//! ```

use anyhow::{Context, Result};
use rlx_deepdream_web::{Options, Session, planar_to_rgba, test_card};

/// Must match `selftest()` in `web/main.js`.
const OPTIONS: &str =
    r#"{"layers":"inception4c,inception3b:12*0.5","octaves":2,"steps":3,"maxSize":0}"#;
const W: usize = 160;
const H: usize = 120;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let weights = args
        .next()
        .context("usage: selftest_native WEIGHTS.pth [device]")?;
    let device = args
        .next()
        .unwrap_or_else(|| "cpu".into())
        .parse()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut s = Session::with_net(rlx_deepdream::load(&weights)?, device);
    let mut opts = Options::from_json(OPTIONS)?;
    if let Some(layers) = args.next() {
        opts.layers = layers;
    } else {
        opts.layers = "inception4c,inception3b:12*0.5".into();
    }
    let gradient = s.gradient(&test_card(W, H), W, H, &opts.layers)?;
    s.start(&test_card(W, H), W, H, &opts)?;
    let mut objectives = Vec::new();
    loop {
        let info = s.step()?;
        objectives.push(info["objective"].as_f64().unwrap_or(f64::NAN));
        if info["done"].as_bool() == Some(true) {
            break;
        }
    }
    let frame = planar_to_rgba(&s.frame().context("no frame")?);
    let mean = frame.iter().map(|&b| b as f64).sum::<f64>() / frame.len() as f64;
    println!(
        "{}",
        serde_json::json!({
            "backend": "native",
            "gradient": gradient,
            "objectives": objectives,
            "frameMean": mean,
            "frame": frame,
        })
    );
    Ok(())
}
