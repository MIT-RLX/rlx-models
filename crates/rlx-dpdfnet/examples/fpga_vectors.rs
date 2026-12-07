// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! Reference vectors for the `rlx-dpdfnet-fpga` RTL, and the work one frame gives it.
//!
//! ```text
//! cargo run -p rlx-dpdfnet --release --example fpga_vectors [-- baseline]
//! ```
//!
//! Needs `weights/audio/dpdfnet/<model>.rdpf` (`embedded_export`). Writes to
//! `crates/rlx-dpdfnet-fpga/build/<model>/` (32-bit hex words, one per line):
//!
//! * `rows.hex` — row-engine jobs: rows of every matrix in the model, fed activations the
//!   core produced on speech, with `net::row`'s result (and ReLU on some);
//! * `act.hex` — tanh / sigmoid jobs at every activation scale the model uses;
//! * `tanh.hex` — the model's tanh table.
//!
//! and prints rows, multiply-accumulates, weight bytes and activations per 10 ms frame, and
//! the row engine's cycles per frame at 8, 16 and 32 lanes.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use rlx_dpdfnet::embedded::export::aligned;
use rlx_dpdfnet_core::fixed::{sigmoid_q15, tanh_q15};
use rlx_dpdfnet_core::model::{Mat, Model, W};
use rlx_dpdfnet_core::net::{State, Tensor, row, step, step_with};
use rlx_dpdfnet_core::tally;

/// Rows sampled per matrix (first, last and spread between).
const ROWS_PER_MAT: usize = 4;

fn mats<'a>(m: &Model<'a>) -> Vec<(String, Mat<'a>)> {
    let t = &m.mats;
    let mut v: Vec<(String, Mat<'a>)> = vec![("erb_conv0".into(), t.erb_conv0)];
    for (i, [a, b]) in t.erb_conv.iter().enumerate() {
        v.push((format!("erb_conv{}.dw", i + 1), *a));
        v.push((format!("erb_conv{}.pw", i + 1), *b));
    }
    v.push(("df_conv0".into(), t.df_conv0));
    v.push(("df_conv1.dw".into(), t.df_conv1[0]));
    v.push(("df_conv1.pw".into(), t.df_conv1[1]));
    v.push(("df_fc_emb".into(), t.df_fc_emb));
    if let Some(e) = t.erb_fc_emb {
        v.push(("erb_fc_emb".into(), e));
    }
    v.push(("emb_in".into(), t.emb_in));
    v.push(("emb_gru.ih".into(), t.emb_gru.ih));
    v.push(("emb_gru.hh".into(), t.emb_gru.hh));
    v.push(("emb_out".into(), t.emb_out));
    v.push(("erb_dec_in".into(), t.erb_dec_in));
    for (i, g) in t.erb_dec_gru.iter().enumerate() {
        v.push((format!("erb_dec_gru{i}.ih"), g.ih));
        v.push((format!("erb_dec_gru{i}.hh"), g.hh));
    }
    v.push(("erb_dec_out".into(), t.erb_dec_out));
    if let Some(e) = t.erb_dec_emb {
        v.push(("erb_dec_emb".into(), e));
    }
    for (i, p) in t.pathway.iter().enumerate() {
        v.push((format!("pathway{i}"), *p));
    }
    for (i, (parts, pw)) in t.up.iter().enumerate() {
        for (j, p) in parts.iter().enumerate() {
            if let Some(p) = p {
                v.push((format!("up{i}.part{j}"), *p));
            }
        }
        v.push((format!("up{i}.pw"), *pw));
    }
    v.push(("conv0_out".into(), t.conv0_out));
    v.push(("df_dec_in".into(), t.df_dec_in));
    for (i, g) in t.df_dec_gru.iter().enumerate() {
        v.push((format!("df_dec_gru{i}.ih"), g.ih));
        v.push((format!("df_dec_gru{i}.hh"), g.hh));
    }
    v.push(("df_skip".into(), t.df_skip));
    v.push(("df_out".into(), t.df_out));
    v.push(("convp1".into(), t.convp1));
    v.push(("convp2".into(), t.convp2));
    for (b, d) in m.dprnn.iter().enumerate() {
        let Some(d) = d else { continue };
        for (s, g) in d.intra.iter().enumerate() {
            v.push((format!("dprnn{b}.intra{s}.ih"), g.ih));
            v.push((format!("dprnn{b}.intra{s}.hh"), g.hh));
        }
        v.push((format!("dprnn{b}.fc_intra"), d.fc_intra));
        v.push((format!("dprnn{b}.ln_intra"), d.ln_intra));
        v.push((format!("dprnn{b}.inter.ih"), d.inter.ih));
        v.push((format!("dprnn{b}.inter.hh"), d.inter.hh));
        v.push((format!("dprnn{b}.fc_inter"), d.fc_inter));
        v.push((format!("dprnn{b}.ln_inter"), d.ln_inter));
    }
    v
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 16
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn pairs(out: &mut String, v: impl Iterator<Item = i16>) {
    let v: Vec<i16> = v.collect();
    for c in v.chunks(2) {
        let lo = c[0] as u16 as u32;
        let hi = c.get(1).map_or(0, |&h| h as u16 as u32);
        writeln!(out, "{:08x}", lo | hi << 16).unwrap();
    }
}

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("weights/audio/dpdfnet");
    let models: Vec<String> = match std::env::args().skip(1).collect::<Vec<_>>() {
        v if v.is_empty() => vec!["baseline".into(), "dpdfnet2_8khz".into()],
        v => v,
    };
    for model in &models {
        let blob = std::fs::read(dir.join(format!("{model}.rdpf")))
            .with_context(|| format!("{model}.rdpf (just dpdfnet-embedded-export)"))?;
        let bytes = aligned(&blob);
        let m = Model::parse(&bytes).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let hop = m.dims.hop;
        let pcm: Vec<i16> =
            std::fs::read(root.join(format!("crates/rlx-dpdfnet-mcu/data/{model}/pcm.bin")))
                .with_context(|| format!("MCU vectors for {model} (embedded_export)"))?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect();

        // Work per frame, then the activations of one frame as the rows' inputs.
        let mut st = Box::new(State::new(&m));
        let mut out = vec![0i16; hop];
        let frames = pcm.len() / hop;
        tally::take();
        tally::take_rows_by_k();
        for fr in pcm.chunks_exact(hop).take(frames - 1) {
            step(&m, &mut st, fr, &mut out);
        }
        let w = tally::take();
        let by_k = tally::take_rows_by_k();
        let n = (frames - 1) as u64;
        let mut pool: Vec<i16> = Vec::new();
        step_with(
            &m,
            &mut st,
            &pcm[(frames - 1) * hop..],
            &mut out,
            &mut |_, t| {
                if let Tensor::I16(v, _) = t {
                    pool.extend_from_slice(v);
                }
            },
        );
        println!(
            "{model}: per 10 ms frame {} rows, {:.2} M multiply-accumulates, {:.2} MB of weights read, {} tanh/sigmoid",
            w.rows / n,
            w.macs as f64 / n as f64 / 1e6,
            w.weight_bytes as f64 / n as f64 / 1e6,
            w.acts / n
        );
        // `dpdf_row` issues ceil(k / LANES) beats per row and starts the next row a cycle
        // after the last (tb_row measures this); the activation unit takes one job a cycle.
        for lanes in [8u64, 16, 32] {
            let cycles: u64 = by_k
                .iter()
                .map(|&(k, c)| c * ((k as u64).div_ceil(lanes) + 1))
                .sum::<u64>()
                / n;
            println!(
                "  LANES={lanes}: {:.2} M row-engine cycles per frame ({:.1} ms at 100 MHz)",
                cycles as f64 / 1e6,
                cycles as f64 / 1e5
            );
        }

        let mut rng = Rng(7);
        let mut rows = String::new();
        let mut jobs = 0;
        for (_, mat) in mats(&m) {
            let picks = [0, mat.o / 3, 2 * mat.o / 3, mat.o - 1];
            for &r in picks.iter().take(ROWS_PER_MAT.min(mat.o)) {
                let start = rng.below(pool.len() - mat.k);
                let x = &pool[start..start + mat.k];
                let relu = rng.below(4) == 0;
                let y = row(&mat, r, x);
                let y = if relu { y.max(0) } else { y };
                let (wide, bias, ws): (bool, i64, Vec<i16>) = match mat.w {
                    W::I8(w) => (
                        false,
                        mat.bias[r] as i64,
                        w[r * mat.k..(r + 1) * mat.k]
                            .iter()
                            .map(|&v| v as i16)
                            .collect(),
                    ),
                    W::I16(w) => (
                        true,
                        (mat.bias[2 * r] as u32 as i64) | ((mat.bias[2 * r + 1] as i64) << 32),
                        w[r * mat.k..(r + 1) * mat.k].to_vec(),
                    ),
                };
                let head = mat.k as u32
                    | (wide as u32) << 16
                    | (relu as u32) << 17
                    | (mat.shift[r] as u32) << 24;
                writeln!(
                    rows,
                    "{head:08x}\n{:08x}\n{:08x}",
                    bias as u32,
                    (bias >> 32) as u32
                )?;
                writeln!(rows, "{:08x}\n{:08x}", mat.mul[r] as u32, y as u16 as u32)?;
                pairs(&mut rows, ws.into_iter());
                pairs(&mut rows, x.iter().copied());
                jobs += 1;
            }
        }

        let mut qs: Vec<i8> = mats(&m).iter().map(|(_, t)| t.q).collect();
        qs.sort();
        qs.dedup();
        let mut act = String::new();
        let mut acts = 0;
        for &q in &qs {
            for i in 0..1024 {
                // Half a sweep of the int16 range, half wider sums (GRU gates add two).
                let x = if i < 512 {
                    (i - 256) * 128 + rng.below(128) as i32
                } else {
                    rng.below(1 << 19) as i32 - (1 << 18)
                };
                for sig in [false, true] {
                    let y = if sig {
                        sigmoid_q15(x, q, m.tanh)
                    } else {
                        tanh_q15(x, q, m.tanh)
                    };
                    writeln!(act, "{:08x}", x as u32)?;
                    writeln!(
                        act,
                        "{:08x}",
                        (q as u8 as u32) | (sig as u32) << 8 | (y as u16 as u32) << 16
                    )?;
                    acts += 1;
                }
            }
        }

        let d = root.join(format!("crates/rlx-dpdfnet-fpga/build/{model}"));
        std::fs::create_dir_all(&d)?;
        std::fs::write(d.join("rows.hex"), format!("{jobs:08x}\n{rows}"))?;
        std::fs::write(d.join("act.hex"), format!("{acts:08x}\n{act}"))?;
        let table: String = m
            .tanh
            .iter()
            .map(|&t| format!("{:04x}\n", t as u16))
            .collect();
        std::fs::write(d.join("tanh.hex"), table)?;
        println!(
            "  {jobs} row jobs, {acts} activation jobs ({} scales) → {}",
            qs.len(),
            d.display()
        );
    }
    Ok(())
}
