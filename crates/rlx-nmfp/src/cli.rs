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

//! `rlx-nmfp` command line.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_device, req};

use crate::index::IvfPqParams;
use crate::{Database, Fingerprints, Nmfp};

const HELP: &str = "\
rlx-nmfp — neural music fingerprinting (NMFP) on RLX

  rlx-nmfp extract  --weights DIR [flags] AUDIO... [-o OUT_DIR]
  rlx-nmfp identify --weights DIR [flags] --db PATH... --query PATH...
  rlx-nmfp index    --weights DIR [flags] --db PATH... -o DB.nmfpdb
  rlx-nmfp identify --weights DIR [flags] --index DB.nmfpdb --query PATH...

  --weights DIR   released model dir (config.yaml + TF checkpoint), e.g.
                  weights/audio/nmfp-triplet
  --device NAME   cpu|metal|mlx|cuda|rocm|gpu|vulkan    (default cpu)
  --hop SEC       fingerprint every SEC seconds         (default 0.5)
  --batch N       segments per graph run                (default 64)

  extract writes AUDIO's fingerprints as OUT_DIR/<stem>.npy (rows x dim f32,
  the reference's format; default: next to AUDIO).

  identify fingerprints every --db and --query path (WAV, mp3, m4a/AAC, FLAC,
  Ogg, or .npy from extract; a directory means every such file under it) and
  prints, per query, the best aligned tracks: score, track, offset in seconds.
  --top-k K       candidates per query fingerprint      (default 10)
  --show N        matches printed per query             (default 3)

  index fingerprints every --db path, trains an IVF-PQ index on them (the
  reference's FAISS setup: 256 lists, 64 one-byte sub-quantizers) and saves
  both to one file; identify --index searches it, probing --nprobe lists
  per query fingerprint, then scores candidates with the exact fingerprints.
  --nlist N       index lists                           (default 256)
  --m N           sub-quantizers, dividing 128          (default 64)
  --nprobe N      lists probed per query fingerprint    (default 40)
  --exact         with --index: ignore the index, scan every fingerprint
  --device-scan   exact scan on --device (a GPU) instead of the host; the
                  database is uploaded once
";

pub fn run(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first() else {
        print!("{HELP}");
        return Ok(());
    };
    if matches!(cmd.as_str(), "-h" | "--help" | "help") {
        print!("{HELP}");
        return Ok(());
    }
    let mut weights: Option<PathBuf> = None;
    let mut device = "cpu".to_string();
    let mut hop_s = 0.5f64;
    let mut batch = crate::DEFAULT_BATCH;
    let mut top_k = 10usize;
    let mut show = 3usize;
    let mut out: Option<PathBuf> = None;
    let mut db: Vec<PathBuf> = Vec::new();
    let mut query: Vec<PathBuf> = Vec::new();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut index: Option<PathBuf> = None;
    let mut params = IvfPqParams::default();
    let mut nprobe: Option<usize> = None;
    let mut exact = false;
    let mut device_scan = false;
    let num = |s: String, flag: &str| -> Result<f64> {
        s.parse()
            .with_context(|| format!("{flag}: expected a number"))
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights = Some(req(args, &mut i)?.into()),
            "--device" => device = req(args, &mut i)?,
            "--hop" => hop_s = num(req(args, &mut i)?, "--hop")?,
            "--batch" => batch = num(req(args, &mut i)?, "--batch")? as usize,
            "--top-k" => top_k = num(req(args, &mut i)?, "--top-k")? as usize,
            "--show" => show = num(req(args, &mut i)?, "--show")? as usize,
            "-o" | "--out" => out = Some(req(args, &mut i)?.into()),
            "--db" => db.push(req(args, &mut i)?.into()),
            "--query" => query.push(req(args, &mut i)?.into()),
            "--index" => index = Some(req(args, &mut i)?.into()),
            "--nlist" => params.nlist = num(req(args, &mut i)?, "--nlist")? as usize,
            "--m" => params.m = num(req(args, &mut i)?, "--m")? as usize,
            "--nprobe" => nprobe = Some(num(req(args, &mut i)?, "--nprobe")? as usize),
            "--exact" => {
                exact = true;
                i += 1;
            }
            "--device-scan" => {
                device_scan = true;
                i += 1;
            }
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            f if f.starts_with('-') => bail!("unknown flag {f}\n\n{HELP}"),
            f => {
                files.push(f.into());
                i += 1;
            }
        }
    }
    let weights = weights.context("--weights DIR is required")?;
    let device = parse_device(&device)?;
    let t0 = Instant::now();
    let mut nmfp = Nmfp::load(&weights, device)?.with_batch(batch);
    eprintln!(
        "{}: {} conv blocks, {}-d fingerprints, loaded in {:.2?}",
        nmfp.config.name,
        nmfp.arch().blocks.len(),
        nmfp.arch().emb_dim(),
        t0.elapsed()
    );
    ensure!(hop_s > 0.0, "--hop must be positive");
    let hop = (hop_s * nmfp.config.sample_rate as f64) as usize;

    match cmd.as_str() {
        "extract" => {
            ensure!(!files.is_empty(), "extract: no audio given\n\n{HELP}");
            for f in expand(&files)? {
                let t = Instant::now();
                let fp = fingerprint_path(&mut nmfp, &f, hop)?;
                let dst = match &out {
                    Some(d) => {
                        std::fs::create_dir_all(d)?;
                        d.join(f.file_stem().unwrap_or_default())
                            .with_extension("npy")
                    }
                    None => f.with_extension("npy"),
                };
                write_npy(&dst, &fp.data, fp.rows(), fp.dim)?;
                eprintln!(
                    "{} → {} ({} fingerprints, {:.2?})",
                    f.display(),
                    dst.display(),
                    fp.rows(),
                    t.elapsed()
                );
            }
        }
        "index" => {
            let dst = out.context("index needs -o DB.nmfpdb")?;
            ensure!(!db.is_empty(), "index needs --db");
            let mut database = fingerprint_database(&mut nmfp, &db, hop)?;
            if let Some(n) = nprobe {
                params.nprobe = n;
            }
            let t = Instant::now();
            database.build_index(params, device)?;
            eprintln!(
                "index: {} lists, m = {}, trained in {:.2?}",
                params.nlist,
                params.m,
                t.elapsed()
            );
            database.save(&dst)?;
            eprintln!("wrote {}", dst.display());
        }
        "identify" => {
            ensure!(!query.is_empty(), "identify needs --query");
            let mut database = match &index {
                Some(p) => {
                    ensure!(db.is_empty(), "give --db or --index, not both");
                    let d = Database::load(p)?;
                    ensure!(
                        d.dim() == nmfp.arch().emb_dim(),
                        "{}: {}-d fingerprints, model is {}-d",
                        p.display(),
                        d.dim(),
                        nmfp.arch().emb_dim()
                    );
                    d
                }
                None => {
                    ensure!(!db.is_empty(), "identify needs --db or --index");
                    fingerprint_database(&mut nmfp, &db, hop)?
                }
            };
            let hop = if database.hop > 0 { database.hop } else { hop };
            if let Some(n) = nprobe {
                database.set_nprobe(n);
            }
            if exact || device_scan {
                database.clear_index();
            }
            let mut scan = if device_scan {
                Some(crate::search::DeviceScan::new(&database, device, top_k)?)
            } else {
                None
            };
            eprintln!(
                "database: {} fingerprints, {}",
                database.len(),
                match database.index() {
                    Some(ix) => format!("IVF-PQ index, nprobe {}", ix.params.nprobe),
                    None if scan.is_some() => format!("exact scan on {device:?}"),
                    None => "exact scan".into(),
                }
            );
            for f in expand(&query)? {
                let fp = fingerprint_path(&mut nmfp, &f, hop)?;
                let t = Instant::now();
                let hits = match &mut scan {
                    Some(s) => database.search_on(s, &fp.data, top_k)?,
                    None => database.search(&fp.data, top_k)?,
                };
                let took = t.elapsed();
                println!(
                    "{} ({} fingerprints, searched in {took:.2?})",
                    f.display(),
                    fp.rows()
                );
                if hits.is_empty() {
                    println!("  no aligned candidates");
                }
                for m in hits.iter().take(show) {
                    println!(
                        "  {:.4}  {}  @ {:.1} s",
                        m.score,
                        database.track_name(m.track),
                        (m.start * hop) as f64 / nmfp.config.sample_rate as f64
                    );
                }
            }
        }
        c => bail!("unknown command {c}\n\n{HELP}"),
    }
    Ok(())
}

/// Every `paths` entry fingerprinted into one database, at `hop` samples.
fn fingerprint_database(nmfp: &mut Nmfp, paths: &[PathBuf], hop: usize) -> Result<Database> {
    let mut database = Database::new(nmfp.arch().emb_dim());
    database.hop = hop;
    let files = expand(paths)?;
    let t = Instant::now();
    for (n, f) in files.iter().enumerate() {
        let fp = fingerprint_path(nmfp, f, hop)?;
        database.add_track(f.display().to_string(), &fp.data)?;
        if (n + 1) % 100 == 0 {
            eprintln!("  {} / {} tracks, {:.1?}", n + 1, files.len(), t.elapsed());
        }
    }
    eprintln!(
        "database: {} tracks, {} fingerprints ({:.2?})",
        files.len(),
        database.len(),
        t.elapsed()
    );
    Ok(database)
}

/// Files, with directories replaced by the audio / .npy files anywhere under
/// them (recursively), sorted.
fn expand(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        for e in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
            let p = e?.path();
            if p.is_dir() {
                walk(&p, out)?;
            } else if crate::audio::supported(&p) || p.extension().is_some_and(|x| x == "npy") {
                out.push(p);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut v = Vec::new();
            walk(p, &mut v)?;
            v.sort();
            out.extend(v);
        } else {
            out.push(p.clone());
        }
    }
    Ok(out)
}

/// Fingerprints of an audio file, or read back from an `.npy`.
fn fingerprint_path(nmfp: &mut Nmfp, path: &Path, hop: usize) -> Result<Fingerprints> {
    if path.extension().is_some_and(|x| x == "npy") {
        let (data, rows, dim) = read_npy(path)?;
        ensure!(
            dim == nmfp.arch().emb_dim(),
            "{}: {rows}x{dim}, model is {}-d",
            path.display(),
            nmfp.arch().emb_dim()
        );
        return Ok(Fingerprints { dim, data, hop });
    }
    let (pcm, rate) = crate::audio::load_mono(path)?;
    let audio = crate::to_model_rate(&nmfp.config, pcm, rate);
    nmfp.fingerprint(&audio, hop)
        .with_context(|| path.display().to_string())
}

/// A 2-D little-endian f32 `.npy` (format 1.0).
pub fn write_npy(path: &Path, data: &[f32], rows: usize, cols: usize) -> Result<()> {
    ensure!(
        data.len() == rows * cols,
        "npy: {} values for {rows}x{cols}",
        data.len()
    );
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    // Magic (6) + version (2) + length (2) + header + '\n' is a multiple of 64.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut bytes = Vec::with_capacity(10 + header.len() + data.len() * 4);
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

/// A C-order `.npy`'s header: `(dims, payload)` for the little-endian dtype
/// `descr` (`<f4`, `<i8`, …).
fn npy_payload<'a>(b: &'a [u8], descr: &str, path: &Path) -> Result<(Vec<usize>, &'a [u8])> {
    ensure!(
        b.len() >= 10 && &b[..6] == b"\x93NUMPY",
        "{}: not .npy",
        path.display()
    );
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
        v => bail!("{}: npy version {v}", path.display()),
    };
    ensure!(
        b.len() >= start + hlen,
        "{}: truncated header",
        path.display()
    );
    let header = std::str::from_utf8(&b[start..start + hlen])?;
    ensure!(
        header.contains(&format!("'{descr}'")) && header.contains("'fortran_order': False"),
        "{}: want {descr} in C order, header {header}",
        path.display()
    );
    let shape = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .context("npy header without shape")?;
    let dims: Vec<usize> = shape
        .trim()
        .trim_start_matches('(')
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().context("npy shape"))
        .collect::<Result<_>>()?;
    Ok((dims, &b[start + hlen..]))
}

/// Read a 2-D little-endian f32 C-order `.npy`: `(data, rows, cols)`.
pub fn read_npy(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let b = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (dims, payload) = npy_payload(&b, "<f4", path)?;
    ensure!(
        dims.len() == 2,
        "{}: shape {dims:?}, want 2-D",
        path.display()
    );
    let data: Vec<f32> = payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    ensure!(
        data.len() == dims[0] * dims[1],
        "{}: truncated",
        path.display()
    );
    Ok((data, dims[0], dims[1]))
}

/// Read a 1-D or 2-D little-endian int64 `.npy` (NumPy's default integer
/// array, e.g. the dataset's query boundaries): `(data, rows, cols)`, a 1-D
/// array as one row.
pub fn read_npy_i64(path: &Path) -> Result<(Vec<i64>, usize, usize)> {
    let b = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (dims, payload) = npy_payload(&b, "<i8", path)?;
    let (rows, cols) = match dims[..] {
        [n] => (1, n),
        [r, c] => (r, c),
        _ => bail!("{}: shape {dims:?}, want 1-D or 2-D", path.display()),
    };
    let data: Vec<i64> = payload
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    ensure!(data.len() == rows * cols, "{}: truncated", path.display());
    Ok((data, rows, cols))
}
