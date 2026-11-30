// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Inkling 2 as an [`rlx_quantc::Model`].
//!
//! Inkling 2 runs packed: dequant-matmuls over its linears and grouped
//! dequant-matmuls over its expert banks, each with a scheme fixed when the
//! graph is built. To swap one weight's code without rebuilding, the model is
//! opened with a **carrier** ([`Inkling2Source::with_carrier`]): every BF16
//! linear and every expert bank is served re-encoded in one type (Q8_0), and a
//! measurement writes `carrier(code(W))` into that one blob. The reference
//! runs through the same carrier, so the carrier's own error (Q8_0, the noise
//! floor) is common to both sides of every KL.
//!
//! Items are the packed blobs the compiled graph binds; a bank `[E, out, in]`
//! is one item of `E·out` rows, its per-expert factor left in the graph.

use anyhow::{Context, Result, bail};
use rlx_gguf::GgmlType;
use rlx_inkling::inkling2::{Inkling2Model, Inkling2Source, expected_shapes, gguf_stored_name};
use rlx_quantc::{Code, Item, Layout, Model};

/// One canonical weight of an Inkling 2 GGUF.
pub struct Stored {
    pub dtype: GgmlType,
    pub bytes: usize,
}

/// The stored type and size of canonical `key` in `src` (a GGUF source).
pub fn stored(src: &Inkling2Source, key: &str) -> Result<Stored> {
    let (file, dialect) = match (src.gguf(), src.dialect()) {
        (Some(f), Some(d)) => (f, d),
        _ => bail!("{}: not a GGUF source", src.path().display()),
    };
    let name = gguf_stored_name(dialect, key);
    let t = file
        .get(&name)
        .with_context(|| format!("{}: no tensor {name}", src.path().display()))?;
    Ok(Stored {
        dtype: t.dtype,
        bytes: file.tensor_bytes(t)?.len(),
    })
}

/// An item per carried linear and per expert bank of `model`'s compiled
/// graphs, as `[rows, cols]` with blocks along `cols` (a bank's experts
/// stacked). Banks are items whether or not this model carries them.
pub fn items(model: &Inkling2Model) -> Result<Vec<Item>> {
    let shapes: std::collections::HashMap<String, Vec<usize>> =
        expected_shapes(&model.cfg).into_iter().collect();
    model
        .packed_weights()
        .into_iter()
        .filter(|k| model.source().carried(k) || k.ends_with("_exps.weight"))
        .map(|k| {
            let s = shapes
                .get(&k)
                .with_context(|| format!("no expected shape for {k}"))?;
            let shape = match s.as_slice() {
                [r, c] => [*r, *c],
                [e, o, i] => [e * o, *i],
                _ => bail!("{k}: shape {s:?}"),
            };
            Ok(Item::whole(k, shape, Layout::Rows))
        })
        .collect()
}

/// The role of a canonical key: the key without its layer (`attn_q.weight`).
pub fn role(key: &str) -> String {
    match key.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((_, rest)) => rest.to_string(),
        None => key.to_string(),
    }
}

/// The layer of a canonical key, if any.
pub fn layer(key: &str) -> Option<usize> {
    key.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// [`Inkling2Model`] on fixed token windows, weights swapped through the
/// carrier.
pub struct InklingModel {
    pub model: Inkling2Model,
    pub windows: Vec<Vec<u32>>,
    carrier: Code,
    /// Importance per packed blob (`"{key}\0q"`), for weighted IQ encodes.
    pub imatrix: Option<std::sync::Arc<rlx_quantc::Imatrix>>,
    /// The last item's original carrier bytes, so restoring it uploads
    /// instead of re-encoding.
    original_bytes: Option<(String, Vec<u8>)>,
}

impl InklingModel {
    pub fn new(model: Inkling2Model, windows: Vec<Vec<u32>>) -> Result<Self> {
        let carrier = model
            .source()
            .carrier()
            .context("open the source with_carrier")?;
        Ok(Self {
            model,
            windows,
            carrier: Code(carrier),
            imatrix: None,
            original_bytes: None,
        })
    }

    /// Compile the all-logits graph for the windows' length (the items are
    /// its blobs).
    pub fn warm(&mut self) -> Result<()> {
        let w = self.windows.first().context("no windows")?.clone();
        self.model.forward_all(&w)?;
        Ok(())
    }
}

impl Model for InklingModel {
    fn batches(&self) -> usize {
        self.windows.len()
    }

    // The logits are narrowed to the unpadded vocabulary.
    #[allow(clippy::misnamed_getters)]
    fn vocab(&self) -> usize {
        self.model.cfg.unpadded_vocab
    }

    fn logits(&mut self, b: usize) -> Result<Vec<f32>> {
        let rows = self.model.forward_all(&self.windows[b].clone())?;
        Ok(rows.concat())
    }

    fn original(&self, item: &Item) -> Result<Vec<f32>> {
        Ok(self.model.source().stored_values(&item.param)?.0)
    }

    fn importance(&self, item: &Item) -> Option<Vec<f32>> {
        importance(self.imatrix.as_deref()?, &self.model.cfg, item)
    }

    fn restore(&mut self, item: &Item, orig: &[f32]) -> Result<()> {
        let cached = matches!(&self.original_bytes, Some((k, _)) if *k == item.param);
        if !cached {
            self.original_bytes = Some((item.param.clone(), self.carrier.encode(orig)?));
        }
        let (_, bytes) = self.original_bytes.as_ref().expect("set above");
        if self.model.set_packed_weight(&item.param, bytes)? == 0 {
            bail!("no compiled graph binds {}", item.param);
        }
        Ok(())
    }

    fn install(&mut self, item: &Item, values: &[f32]) -> Result<()> {
        let bytes = self.carrier.encode(values)?;
        if self.model.set_packed_weight(&item.param, &bytes)? == 0 {
            bail!("no compiled graph binds {}", item.param);
        }
        Ok(())
    }
}

/// `item`'s importance from `im`: one row of columns per expert of a bank,
/// one for a linear.
pub fn importance(
    im: &rlx_quantc::Imatrix,
    cfg: &rlx_inkling::inkling2::Inkling2Config,
    item: &Item,
) -> Option<Vec<f32>> {
    let imp = im.get(&format!("{}\0q", item.param))?;
    let groups = if item.param.ends_with("_exps.weight") {
        cfg.experts
    } else {
        1
    };
    Some(imp.flat(groups))
}

/// Collect the importance matrix of the teacher (linears carried) over
/// `windows`, through a model compiled only for it.
pub fn collect_imatrix(
    source: Inkling2Source,
    opts: &rlx_inkling::inkling2::Inkling2Options,
    windows: &[Vec<u32>],
) -> Result<rlx_quantc::Imatrix> {
    let tap = std::rc::Rc::new(rlx_quantc::ImatrixTap::new());
    let mut opts = opts.clone();
    // The plain run path (no resident K/V feeds) strips the tap's outputs.
    opts.resident_kv = false;
    rlx_runtime::taps::with_tap(tap.clone(), || -> Result<()> {
        let mut m = Inkling2Model::from_source(source, opts)?;
        for w in windows {
            m.forward_all(w)?;
        }
        Ok(())
    })?;
    Ok(tap.imatrix())
}

/// Write `plan` as a GGUF: `base` (the teacher, or a stock file to compare
/// with at equal bytes) with each item re-encoded at its plan code from the
/// teacher's values. A bank is stored in `base`'s convention for its
/// per-expert factor; an item at the teacher's own type (and factor) is copied.
pub fn write_plan_gguf(
    base: &Inkling2Source,
    teacher: &Inkling2Source,
    plan: &rlx_quantc::Plan,
    imatrix: Option<&rlx_quantc::Imatrix>,
    path: &std::path::Path,
) -> Result<()> {
    let (file, dialect) = match (base.gguf(), base.dialect()) {
        (Some(f), Some(d)) => (f, d),
        _ => bail!("{}: not a GGUF source", base.path().display()),
    };
    let cfg = teacher.config();
    let mut retype = std::collections::HashMap::new();
    let mut by_name = std::collections::HashMap::new();
    for c in &plan.choices {
        let name = gguf_stored_name(dialect, &c.item.param);
        retype.insert(name.clone(), c.code.ggml());
        by_name.insert(name, (c.item.clone(), c.code));
    }
    rlx_gguf::rewrite_gguf(file, path, &retype, |t, _| {
        let (item, code) = &by_name[&t.name];
        let key = &item.param;
        let (raw, _, dtype) = teacher.stored_values(key)?;
        let ts = teacher.expert_scale(key)?;
        let bs = base.expert_scale(key)?;
        if code.ggml() == dtype && ts == bs {
            let tf = teacher.gguf().context("teacher GGUF")?;
            let tt = tf
                .get(&gguf_stored_name(
                    teacher.dialect().context("dialect")?,
                    key,
                ))
                .context("teacher tensor")?;
            return Ok(tf.tensor_bytes(tt)?.to_vec());
        }
        let mut v = raw;
        if ts.is_some() || bs.is_some() {
            let e = ts.as_ref().or(bs.as_ref()).map_or(1, Vec::len);
            let per = v.len() / e;
            for (x, chunk) in v.chunks_mut(per).enumerate() {
                let f = ts.as_ref().map_or(1.0, |s| s[x]) / bs.as_ref().map_or(1.0, |s| s[x]);
                if f != 1.0 {
                    chunk.iter_mut().for_each(|w| *w *= f);
                }
            }
        }
        let qw = imatrix.and_then(|im| importance(im, cfg, item));
        code.encode_weighted(&v, item.quant_dims().1, qw.as_deref())
    })
}

/// Mean per-position KL of `model`'s log-probabilities on `windows` from the
/// reference ones in `reference` (`windows × seq × vocab` f32, as
/// [`save_reference`] writes them).
pub fn kl_vs_reference(
    model: &mut Inkling2Model,
    windows: &[Vec<u32>],
    reference: &std::path::Path,
) -> Result<f64> {
    let v = model.cfg.unpadded_vocab;
    let mut f = std::io::BufReader::new(std::fs::File::open(reference)?);
    let (mut sum, mut n) = (0f64, 0usize);
    for w in windows {
        let q = model.forward_all(w)?.concat();
        let (s, k) = crate::kl_from_reader(&mut f, &q, v)?;
        sum += s;
        n += k;
    }
    Ok(sum / n.max(1) as f64)
}

/// Write `model`'s log-probabilities on `windows` to `path`.
pub fn save_reference(
    model: &mut Inkling2Model,
    windows: &[Vec<u32>],
    path: &std::path::Path,
) -> Result<()> {
    use std::io::Write;
    let v = model.cfg.unpadded_vocab;
    let tmp = path.with_extension("partial");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    for w in windows {
        let mut l = model.forward_all(w)?.concat();
        rlx_quantc::measure::log_softmax_rows(&mut l, v);
        for x in l {
            f.write_all(&x.to_le_bytes())?;
        }
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}
