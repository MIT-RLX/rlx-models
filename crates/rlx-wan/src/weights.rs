// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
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

//! Checkpoint access for all four components.
//!
//! A component is one safetensors file, a directory of shards, or one GGUF
//! file. Every layout is read under the diffusers / transformers tensor names;
//! the original single-file names (Comfy-Org, GGUF) are mapped by
//! [`index`]. Files are memory-mapped and quantized matrices are handed to the
//! graph in their stored width.

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rlx_gguf::{GgmlType, GgufFile};
use rlx_ir::DType;
use rlx_ir::lowp_codec::{decode_slice, fp8_b128};
use rlx_ir::quant::{QuantScheme, ScaledFormat};
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::names;

/// How a tensor's values are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repr {
    F32,
    F16,
    Bf16,
    /// FP8 E4M3 codes, with an optional scale tensor beside them.
    Fp8,
    I8,
    U8,
    /// A GGUF block quant.
    Block(GgmlType),
    Other,
}

impl Repr {
    pub fn from_safetensors(d: Dtype) -> Self {
        match d {
            Dtype::F32 => Self::F32,
            Dtype::F16 => Self::F16,
            Dtype::BF16 => Self::Bf16,
            Dtype::F8_E4M3 => Self::Fp8,
            Dtype::I8 => Self::I8,
            Dtype::U8 => Self::U8,
            _ => Self::Other,
        }
    }

    pub fn from_ggml(t: GgmlType) -> Self {
        match t {
            GgmlType::F32 => Self::F32,
            GgmlType::F16 => Self::F16,
            GgmlType::BF16 => Self::Bf16,
            t if rlx_gguf::quant_scheme(t).is_some() => Self::Block(t),
            _ => Self::Other,
        }
    }
}

/// Which component a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Transformer,
    Vae,
    Umt5,
}

/// One tensor as a header describes it.
#[derive(Debug, Clone)]
pub struct Raw {
    pub repr: Repr,
    /// Row-major shape.
    pub shape: Vec<usize>,
}

/// A tensor under its diffusers / transformers name.
#[derive(Debug, Clone)]
pub struct Entry {
    /// Name in the file.
    pub source: String,
    pub repr: Repr,
    pub shape: Vec<usize>,
    /// File name of the scale an FP8 weight is multiplied by.
    pub scale: Option<String>,
}

/// The tensors of a component and the ones set aside.
#[derive(Debug, Default)]
pub struct Index {
    pub tensors: BTreeMap<String, Entry>,
    /// Tensors that are not weights, with the reason they are not read.
    pub unused: Vec<(String, &'static str)>,
}

/// Map the header `raw` of a `family` checkpoint to diffusers names. Fails on
/// the Wan variants and quantized formats this crate does not run.
pub fn index(family: Family, raw: &BTreeMap<String, Raw>) -> Result<Index> {
    let prefix = ["model.diffusion_model.", "diffusion_model."]
        .into_iter()
        .find(|p| !raw.is_empty() && raw.keys().all(|k| k.starts_with(p)))
        .unwrap_or("");
    if family == Family::Transformer {
        names::reject_variants(raw.keys().map(|k| &k[prefix.len()..]))?;
    }
    let mut out = Index::default();
    for (source, t) in raw {
        let name = &source[prefix.len()..];
        let weight_of = |suffix: &str| {
            name.strip_suffix(suffix)
                .map(|base| format!("{prefix}{base}.weight"))
                .filter(|w| raw.contains_key(w))
        };
        if name == "scaled_fp8" {
            out.unused.push((source.clone(), "marks a scaled FP8 file"));
            continue;
        }
        if family == Family::Umt5 && name == "spiece_model" {
            out.unused.push((
                source.clone(),
                "the tokenizer, read by the tokenizer loader",
            ));
            continue;
        }
        if family == Family::Umt5
            && name == "encoder.embed_tokens.weight"
            && raw.contains_key(&format!("{prefix}shared.weight"))
        {
            out.unused.push((source.clone(), "a copy of shared.weight"));
            continue;
        }
        if weight_of(".scale_input").is_some() {
            out.unused.push((
                source.clone(),
                "range of an FP8 activation cast, which is not done here",
            ));
            continue;
        }
        if weight_of(".comfy_quant").is_some() {
            out.unused.push((
                source.clone(),
                "names the quantized format, checked on open",
            ));
            continue;
        }
        if weight_of(".scale_weight").is_some() || weight_of(".weight_scale").is_some() {
            continue;
        }
        if t.repr == Repr::I8 {
            bail!(
                "`{source}` is an int8 weight (Comfy int8_tensorwise / int8_convrot); \
                 its layout is not supported, use the GGUF or fp8_scaled file"
            );
        }
        ensure!(
            t.repr != Repr::Other && t.repr != Repr::U8,
            "`{source}` has a dtype this crate does not read \
             (F32, F16, BF16, F8_E4M3 or a GGUF block quant)"
        );
        let canonical = match family {
            Family::Transformer => names::transformer(name),
            Family::Vae => names::vae(name),
            Family::Umt5 => names::umt5(name),
        }
        .with_context(|| format!("`{source}` is not a tensor of a Wan {family:?} file"))?;
        let scale = source.strip_suffix("weight").and_then(|base| {
            ["scale_weight", "weight_scale"]
                .iter()
                .map(|s| format!("{base}{s}"))
                .find(|k| raw.contains_key(k))
        });
        ensure!(
            scale.is_none() || t.repr == Repr::Fp8,
            "`{source}` has a scale beside it but is not an FP8 weight"
        );
        let entry = Entry {
            source: source.clone(),
            repr: t.repr,
            shape: t.shape.clone(),
            scale,
        };
        if let Some(old) = out.tensors.insert(canonical.clone(), entry) {
            bail!("`{}` and `{source}` are both `{canonical}`", old.source);
        }
    }
    Ok(out)
}

impl Index {
    /// Every tensor of `want` is there with its shape, and nothing else is.
    pub fn expect(&self, want: &BTreeMap<String, Vec<usize>>) -> Result<()> {
        let mut bad = Vec::new();
        for (name, shape) in want {
            match self.tensors.get(name) {
                None => bad.push(format!("`{name}` is missing")),
                Some(e) if &e.shape != shape => bad.push(format!(
                    "`{}` has shape {:?}, expected {shape:?}",
                    e.source, e.shape
                )),
                Some(_) => {}
            }
        }
        for (name, e) in &self.tensors {
            if !want.contains_key(name) {
                bad.push(format!("`{}` is not part of this model", e.source));
            }
        }
        if bad.is_empty() {
            return Ok(());
        }
        let n = bad.len();
        bad.truncate(6);
        bail!("{n} tensors do not fit: {}", bad.join("; "))
    }

    /// The number of blocks named `{prefix}N.`: one more than the largest N.
    pub fn layers(&self, prefix: &str) -> Result<usize> {
        let numbers = self
            .tensors
            .keys()
            .filter_map(|k| k.strip_prefix(prefix)?.split_once('.')?.0.parse().ok());
        let n = numbers.max().map_or(0, |n: usize| n.saturating_add(1));
        self.check_layers(n)?;
        Ok(n)
    }

    /// Refuse a layer count that a damaged file or configuration claims, before
    /// the tensors of every layer are listed.
    pub fn check_layers(&self, n: usize) -> Result<()> {
        let have = self.tensors.len();
        ensure!(n <= have, "{n} layers in a file of {have} tensors");
        Ok(())
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self
            .tensors
            .get(name)
            .with_context(|| format!("`{name}` is missing"))?
            .shape)
    }
}

enum File {
    Safetensors {
        map: Mmap,
        /// Name to byte range in `map`.
        ranges: HashMap<String, (usize, usize)>,
    },
    Gguf(Box<GgufFile>),
}

/// A matrix kept in its stored width: `[out, in]` rows.
pub struct Packed {
    pub bytes: Vec<u8>,
    pub scheme: QuantScheme,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// An open component.
pub struct Store {
    path: PathBuf,
    files: Vec<File>,
    /// Source name to file.
    home: HashMap<String, usize>,
    raw: BTreeMap<String, Raw>,
    index: Index,
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
}

/// The safetensors shards of a directory: those its index names, else all.
fn shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut indexes = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let p = e?.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with(".safetensors.index.json") {
            indexes.push(p);
        } else if name.ends_with(".safetensors") || name.ends_with(".gguf") {
            files.push(p);
        }
    }
    if let [one] = indexes.as_slice() {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(one)?)
            .with_context(|| format!("parsing {}", one.display()))?;
        let map = v["weight_map"]
            .as_object()
            .with_context(|| format!("{} has no weight_map", one.display()))?;
        files = map
            .values()
            .map(|f| Ok(dir.join(f.as_str().context("weight_map value is not a string")?)))
            .collect::<Result<_>>()?;
    }
    files.sort();
    files.dedup();
    ensure!(
        !files.is_empty(),
        "{} has no .safetensors or .gguf file",
        dir.display()
    );
    Ok(files)
}

impl Store {
    /// Open a file, or a directory holding one component.
    pub fn open(path: &Path, family: Family) -> Result<Self> {
        Self::open_inner(path, family).with_context(|| format!("{}", path.display()))
    }

    fn open_inner(path: &Path, family: Family) -> Result<Self> {
        let paths = if path.is_dir() {
            shards(path)?
        } else {
            vec![path.to_path_buf()]
        };
        let mut files = Vec::new();
        let mut home = HashMap::new();
        let mut raw = BTreeMap::new();
        for (n, p) in paths.iter().enumerate() {
            let (file, tensors) = if is_gguf(p) {
                open_gguf(p)?
            } else {
                open_safetensors(p)?
            };
            for (name, t) in tensors {
                ensure!(
                    home.insert(name.clone(), n).is_none(),
                    "`{name}` is in two shards"
                );
                raw.insert(name, t);
            }
            files.push(file);
        }
        let index = index(family, &raw)?;
        let store = Self {
            path: path.to_path_buf(),
            files,
            home,
            raw,
            index,
        };
        store.check_quant_markers()?;
        Ok(store)
    }

    /// `X.comfy_quant` is a JSON object naming the format of `X.weight`.
    fn check_quant_markers(&self) -> Result<()> {
        for (name, _) in &self.index.unused {
            if !name.ends_with(".comfy_quant") {
                continue;
            }
            let v: serde_json::Value = serde_json::from_slice(self.bytes(name)?)
                .with_context(|| format!("`{name}` is not JSON"))?;
            let format = v["format"].as_str().unwrap_or("");
            ensure!(
                format == "float8_e4m3fn",
                "`{name}`: quantized format `{format}` is not supported (float8_e4m3fn is)"
            );
        }
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    /// The GGUF header, when the component is one GGUF file.
    pub fn gguf(&self) -> Option<&GgufFile> {
        match self.files.as_slice() {
            [File::Gguf(g)] => Some(g),
            _ => None,
        }
    }

    /// A non-weight tensor's bytes (`spiece_model`), if the file has it.
    pub fn blob(&self, source: &str) -> Option<&[u8]> {
        self.bytes(source).ok()
    }

    fn bytes(&self, source: &str) -> Result<&[u8]> {
        let file = *self
            .home
            .get(source)
            .with_context(|| format!("`{source}` is missing"))?;
        match &self.files[file] {
            File::Safetensors { map, ranges } => {
                let (a, b) = ranges[source];
                Ok(&map[a..b])
            }
            File::Gguf(g) => g.tensor_bytes(g.get(source).context("tensor vanished")?),
        }
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.index
            .tensors
            .get(name)
            .with_context(|| format!("`{name}` is missing"))
    }

    /// Stored size of `name` in bytes.
    pub fn stored_bytes(&self, name: &str) -> usize {
        self.entry(name)
            .and_then(|e| self.bytes(&e.source))
            .map_or(0, <[u8]>::len)
    }

    /// The scale of an FP8 weight, one per row.
    fn row_scales(&self, e: &Entry) -> Result<Vec<f32>> {
        let rows = e.shape.first().copied().unwrap_or(1);
        let Some(key) = &e.scale else {
            return Ok(vec![1.0; rows]);
        };
        let r = &self.raw[key];
        let v = decode(r.repr, self.bytes(key)?, r.shape.iter().product(), key)?;
        ensure!(v.iter().all(|s| s.is_finite()), "`{key}` is not finite");
        match v.len() {
            1 => Ok(vec![v[0]; rows]),
            n if n == rows => Ok(v),
            n => bail!("`{key}` has {n} values for {rows} rows"),
        }
    }

    /// `name` widened to f32, in its own row-major order.
    pub fn load(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        let n = e.shape.iter().product();
        let mut v = decode(e.repr, self.bytes(&e.source)?, n, &e.source)?;
        if e.scale.is_some() {
            let scales = self.row_scales(e)?;
            let cols = v.len() / scales.len().max(1);
            for (row, s) in v.chunks_mut(cols.max(1)).zip(scales) {
                row.iter_mut().for_each(|x| *x *= s);
            }
        }
        Ok(v)
    }

    /// The rows `ids` of matrix `name`, one after another.
    pub fn rows(&self, name: &str, ids: &[u32]) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        let &[rows, cols] = e.shape.as_slice() else {
            bail!("`{name}` is not a matrix");
        };
        let bytes = self.bytes(&e.source)?;
        let width = bytes.len() / rows.max(1);
        let mut out = Vec::with_capacity(ids.len() * cols);
        for &id in ids {
            let i = id as usize;
            ensure!(i < rows, "row {i} of `{name}`, which has {rows}");
            let row = &bytes[i * width..][..width];
            out.extend(decode(e.repr, row, cols, &e.source)?);
        }
        if e.scale.is_some() {
            let scales = self.row_scales(e)?;
            for (row, &id) in out.chunks_mut(cols).zip(ids) {
                row.iter_mut().for_each(|x| *x *= scales[id as usize]);
            }
        }
        Ok(out)
    }

    /// Matrix `name` in its block-quantized or FP8 form; `None` when it is stored
    /// as plain floats.
    pub fn packed(&self, name: &str) -> Result<Option<Packed>> {
        let e = self.entry(name)?;
        let &[out_dim, in_dim] = e.shape.as_slice() else {
            return Ok(None);
        };
        let bytes = self.bytes(&e.source)?;
        let (bytes, scheme) = match e.repr {
            Repr::Block(t) => {
                let Some(scheme) = rlx_gguf::quant_scheme(t) else {
                    return Ok(None);
                };
                (bytes.to_vec(), scheme)
            }
            Repr::Fp8 if in_dim.is_multiple_of(fp8_b128::QK) => {
                let per_row = in_dim / fp8_b128::QK;
                let scales: Vec<f32> = self
                    .row_scales(e)?
                    .into_iter()
                    .flat_map(|s| std::iter::repeat_n(s, per_row))
                    .collect();
                let packed = fp8_b128::pack(bytes, &scales, out_dim, in_dim)
                    .map_err(|m| anyhow::anyhow!("`{name}`: {m}"))?;
                (packed, QuantScheme::Fp8E4m3B128)
            }
            _ => return Ok(None),
        };
        Ok(Some(Packed {
            bytes,
            scheme,
            in_dim,
            out_dim,
        }))
    }

    /// Matrix `name` transposed to `[in, out]` in its own half-precision bytes;
    /// `None` when it is stored otherwise.
    pub fn half_transposed(&self, name: &str) -> Result<Option<(Vec<u8>, DType)>> {
        let e = self.entry(name)?;
        let dtype = match e.repr {
            Repr::F16 => DType::F16,
            Repr::Bf16 => DType::BF16,
            _ => return Ok(None),
        };
        let &[rows, cols] = e.shape.as_slice() else {
            return Ok(None);
        };
        let src = self.bytes(&e.source)?.as_chunks::<2>().0;
        let mut out = vec![0u8; src.len() * 2];
        transpose(src, out.as_chunks_mut::<2>().0, rows, cols);
        Ok(Some((out, dtype)))
    }
}

/// `[rows, cols]` to `[cols, rows]` in 64 x 64 tiles.
pub fn transpose<T: Copy + Send + Sync>(src: &[T], out: &mut [T], rows: usize, cols: usize) {
    use rayon::prelude::*;
    const TILE: usize = 64;
    if rows == 0 || cols == 0 {
        return;
    }
    out.par_chunks_mut(TILE * rows)
        .enumerate()
        .for_each(|(band, dst)| {
            let c0 = band * TILE;
            for r0 in (0..rows).step_by(TILE) {
                let r1 = (r0 + TILE).min(rows);
                for (c, line) in dst.chunks_mut(rows).enumerate() {
                    for r in r0..r1 {
                        line[r] = src[r * cols + c0 + c];
                    }
                }
            }
        });
}

/// `n` values of `repr` as f32.
fn decode(repr: Repr, bytes: &[u8], n: usize, name: &str) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    Ok(match repr {
        Repr::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Repr::F16 => bytes
            .as_chunks::<2>()
            .0
            .par_iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect(),
        Repr::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .par_iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect(),
        Repr::Fp8 => {
            let mut out = vec![0.0; bytes.len()];
            decode_slice(ScaledFormat::F8E4M3, bytes, &mut out);
            out
        }
        Repr::Block(t) => rlx_gguf::dequant_typed(t, bytes, n, name)?,
        Repr::I8 | Repr::U8 | Repr::Other => bail!("`{name}` does not hold floats"),
    })
}

type Opened = (File, Vec<(String, Raw)>);

fn map_file(path: &Path) -> Result<Mmap> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: the mapping is read-only and lives with the store.
    unsafe { Mmap::map(&f) }.with_context(|| format!("mapping {}", path.display()))
}

fn open_safetensors(path: &Path) -> Result<Opened> {
    let map = map_file(path)?;
    let mut ranges = HashMap::new();
    let mut tensors = Vec::new();
    {
        let st = SafeTensors::deserialize(&map)
            .with_context(|| format!("{} is not a complete safetensors file", path.display()))?;
        for (name, view) in st.tensors() {
            let at = view.data().as_ptr() as usize - map.as_ptr() as usize;
            ranges.insert(name.clone(), (at, at + view.data().len()));
            tensors.push((
                name,
                Raw {
                    repr: Repr::from_safetensors(view.dtype()),
                    shape: view.shape().to_vec(),
                },
            ));
        }
    }
    Ok((File::Safetensors { map, ranges }, tensors))
}

fn open_gguf(path: &Path) -> Result<Opened> {
    let g = GgufFile::from_path_mmap(path)?;
    let mut tensors = Vec::new();
    for (name, t) in &g.tensors {
        g.tensor_bytes(t)
            .with_context(|| format!("{} is cut short at `{name}`", path.display()))?;
        // GGML lists dimensions innermost first. The converter notes the real
        // shape of tensors it had to flatten.
        let mut shape: Vec<usize> = t.shape.iter().rev().copied().collect();
        if let Some(orig) = g
            .metadata
            .get(&format!("comfy.gguf.orig_shape.{name}"))
            .and_then(|v| v.as_array())
        {
            let orig: Option<Vec<usize>> = orig
                .iter()
                .map(|d| d.as_u32().map(|d| d as usize))
                .collect();
            let orig = orig.with_context(|| format!("orig_shape of `{name}`"))?;
            ensure!(
                orig.iter().product::<usize>() == t.n_elements(),
                "orig_shape of `{name}` does not hold its elements"
            );
            shape = orig;
        }
        tensors.push((
            name.clone(),
            Raw {
                repr: Repr::from_ggml(t.dtype),
                shape,
            },
        ));
    }
    Ok((File::Gguf(Box::new(g)), tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_moves_every_element() {
        let (r, c) = (70, 131);
        let v: Vec<usize> = (0..r * c).collect();
        let mut out = vec![0; r * c];
        transpose(&v, &mut out, r, c);
        for i in 0..r {
            for j in 0..c {
                assert_eq!(out[j * r + i], v[i * c + j]);
            }
        }
    }
}
