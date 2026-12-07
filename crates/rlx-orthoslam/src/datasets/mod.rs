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

//! Benchmark data preparation (`datasets/`): map and sensor preparation,
//! assembly of the downloaded MovingDrone, UAVScenes and MultiFly media into
//! prepared scenes, and verification of the prepared files.

pub mod multifly;
pub mod prepare_map;
pub mod prepare_sensors;

use std::io::Read;
use std::path::{Component, Path};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn relative(p: &str) -> Result<&Path> {
    let path = Path::new(p);
    ensure!(
        !path.is_absolute() && !path.components().any(|c| c == Component::ParentDir),
        "manifest paths must be relative to the benchmark directory"
    );
    Ok(path)
}

/// Checks the prepared benchmark files against their recorded sizes and
/// SHA-256 digests (`verify.py`): `prepared_files.json` plus any
/// `prepared*maps.json`; returns the number of files.
pub fn verify(root: &Path) -> Result<usize> {
    let mut entries: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(root.join("prepared_files.json"))?)?;
    let mut maps: Vec<_> = std::fs::read_dir(root)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("prepared") && n.ends_with("maps.json"))
        })
        .collect();
    maps.sort();
    for m in maps {
        let more: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(m)?)?;
        entries.extend(more);
    }
    for row in &entries {
        let rel = relative(
            row["path"]
                .as_str()
                .context("manifest entry without path")?,
        )?;
        let path = root.join(rel);
        let size = std::fs::metadata(&path)
            .with_context(|| format!("missing {}", rel.display()))?
            .len();
        ensure!(
            Some(size) == row["bytes"].as_u64(),
            "unexpected file size: {}",
            rel.display()
        );
        ensure!(
            Some(sha256_file(&path)?.as_str()) == row["sha256"].as_str(),
            "unexpected file digest: {}",
            rel.display()
        );
    }
    Ok(entries.len())
}

/// Symlinks `target` at `path` unless `path` exists (`media.link`).
pub fn link(path: &Path, target: &Path) -> Result<()> {
    if path.exists() || path.is_symlink() {
        return Ok(());
    }
    ensure!(target.exists(), "missing {}", target.display());
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let abs = std::fs::canonicalize(target)?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(abs, path)?;
    #[cfg(not(unix))]
    {
        if abs.is_dir() {
            bail!("directory links need a Unix platform: {}", path.display());
        }
        std::fs::copy(&abs, path)?;
    }
    Ok(())
}

/// Links a scene's orthophotos and surface model from the media directory
/// (`link_maps`).
pub fn link_maps(scene: &Path, media: &Path, meta: &Value) -> Result<()> {
    let dops = meta["dops"].as_object().context("meta.json without dops")?;
    for e in dops.values() {
        let rel = relative(e["file"].as_str().context("dop entry without file")?)?;
        if media.join(rel).is_file() {
            link(&scene.join(rel), &media.join(rel))?;
        }
    }
    if !dops
        .values()
        .any(|e| e["file"].as_str().is_some_and(|f| scene.join(f).is_file()))
    {
        bail!(
            "no benchmark orthophoto for {} in {}",
            scene.display(),
            media.display()
        );
    }
    if media.join("dsm.npz").is_file() {
        link(&scene.join("dsm.npz"), &media.join("dsm.npz"))?;
    }
    Ok(())
}

fn read_meta(scene: &Path) -> Result<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(
        scene.join("meta.json"),
    )?)?)
}

/// MovingDrone: the published video (or frames) and map crops.
pub fn assemble_movingdrone(scene: &Path, source: &Path) -> Result<()> {
    let name = scene.file_name().context("scene name")?;
    let media = source.join("scenes").join(name);
    let meta = read_meta(scene)?;
    if media.join("video.mp4").is_file() {
        link(&scene.join("video.mp4"), &media.join("video.mp4"))?;
    } else {
        link(&scene.join("images"), &media.join("images"))?;
    }
    link_maps(scene, &media, &meta)
}

/// UAVScenes: the original camera images on the benchmark frame grid
/// (`SortedImageID` of `sampleinfos_interpolated.json`).
pub fn assemble_uavscenes(scene: &Path, source: &Path) -> Result<()> {
    let name = scene
        .file_name()
        .context("scene name")?
        .to_string_lossy()
        .into_owned();
    let media = source.join("scenes").join(&name);
    let meta = read_meta(scene)?;
    let raw = source.join(format!("interval1_{name}"));
    if media.join("images").is_dir() {
        link(&scene.join("images"), &media.join("images"))?;
    } else if raw.is_dir() {
        let index: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(
            raw.join("sampleinfos_interpolated.json"),
        )?)?;
        let cam = ["interval1_CAM", "interval1_CAM_LIDAR"]
            .iter()
            .map(|c| raw.join(c))
            .find(|p| p.is_dir())
            .with_context(|| {
                format!(
                    "extract the UAVScenes camera images under {}",
                    raw.display()
                )
            })?;
        let count = meta["num_frames"]
            .as_u64()
            .context("meta.json without num_frames")? as i64;
        let mut ids: Vec<i64> = index
            .iter()
            .map(|r| {
                r["SortedImageID"]
                    .as_i64()
                    .or_else(|| r["SortedImageID"].as_str()?.parse().ok())
            })
            .collect::<Option<_>>()
            .context("index without SortedImageID")?;
        ids.sort();
        ensure!(
            ids == (0..count).collect::<Vec<_>>(),
            "the UAVScenes image index differs from the benchmark in {}",
            raw.display()
        );
        for r in &index {
            let f = r["SortedImageID"]
                .as_i64()
                .or_else(|| r["SortedImageID"].as_str()?.parse().ok())
                .unwrap();
            let file = Path::new(
                r["OriginalImageName"]
                    .as_str()
                    .context("OriginalImageName")?,
            )
            .file_name()
            .context("image name")?;
            link(
                &scene.join("images").join(format!("{f:06}.jpg")),
                &cam.join(file),
            )?;
        }
    } else if !scene.join("images").is_dir() {
        bail!("no UAVScenes images in {} for {name}", source.display());
    }
    link_maps(scene, &media, &meta)
}

/// Connects the prepared inputs of every (or the named) flight of a dataset
/// to the downloaded media (`assemble.py`).
pub fn assemble(dataset: &str, source: &Path, output: &Path, names: &[String]) -> Result<()> {
    let root = output.join(dataset).join("scenes");
    ensure!(
        root.is_dir(),
        "extract the benchmark input bundle under {}",
        output.display()
    );
    let mut scenes: Vec<String> = if names.is_empty() {
        let mut v: Vec<String> = std::fs::read_dir(&root)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    } else {
        names.to_vec()
    };
    scenes.dedup();
    for name in scenes {
        let scene = root.join(&name);
        ensure!(
            scene.join("benchmark.json").is_file(),
            "no prepared benchmark inputs for {dataset}/{name}"
        );
        match dataset {
            "MultiFly" => multifly::assemble_flight(&scene, source)?,
            "MovingDrone" => assemble_movingdrone(&scene, source)?,
            "UAVScenes" => assemble_uavscenes(&scene, source)?,
            other => bail!("dataset: MovingDrone, UAVScenes or MultiFly (got {other})"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_checks_sizes_and_digests() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a.txt"), b"abc").unwrap();
        let sha = sha256_file(&d.path().join("a.txt")).unwrap();
        assert_eq!(
            sha,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let m = serde_json::json!([{"path": "a.txt", "bytes": 3, "sha256": sha}]);
        std::fs::write(d.path().join("prepared_files.json"), m.to_string()).unwrap();
        assert_eq!(verify(d.path()).unwrap(), 1);
        let bad = serde_json::json!([{"path": "../a.txt", "bytes": 3, "sha256": "x"}]);
        std::fs::write(d.path().join("prepared_files.json"), bad.to_string()).unwrap();
        assert!(verify(d.path()).is_err());
    }
}
