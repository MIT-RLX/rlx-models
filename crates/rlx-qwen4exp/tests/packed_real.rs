// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! **Packed == dequantized** on a real `qwen4exp` checkpoint subset.
//!
//! The runner builds packed by default: every 2-D projection becomes an
//! `Op::DequantMatMul` and every routed bank an `Op::DequantGroupedMatMul`
//! over the file's own quant blocks. `tests/real_weights.rs` only ever runs the
//! dequantized path, so a quant type whose fused kernel is wrong (or that
//! silently falls back to an f32 expansion) is invisible there. This test
//! builds the same two layers both ways from one file and compares.
//!
//! Written for `oracomputing/Qwen4-35B-A3B-Ora-GGUF`, whose allocator spreads
//! six i-quants over the trunk (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S /
//! IQ4_XS, next to Q4_K–Q8_0 and BF16). Blocks 1 + 27 of the 2.6bpw file and
//! 1 + 31 of the 3.5bpw file between them carry every type each file uses:
//!
//! ```sh
//! just fetch-qwen4-ora-subset 2.6bpw 1,27      # ~121 MB
//! RLX_QWEN4EXP_SUBSET=…/ora-2.6bpw-blk1-blk27.gguf \
//!   cargo test -p rlx-qwen4exp --test packed_real -- --nocapture
//! ```
//!
//! Any `scripts/qwen4exp_subset.py` file works: the test takes the subset's
//! PLE layer (a linear-attention block) and its first gated-attention block
//! and runs them as a two-layer model. Without the env var it passes
//! trivially. `RLX_TEST_DEVICE` picks the backend (default CPU).

use rlx_core::flow_bridge::PackedWeightLoaderSource;
use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_flow::{GgufPackedBank, GgufPackedLinear, WeightSource};
use rlx_gguf::{GgmlType, GgufFile};
use rlx_qwen4exp::config::LayerKind;
use rlx_qwen4exp::rope::mrope_tables;
use rlx_qwen4exp::{FlowOptions, OutputKind, Qwen4ExpConfig, SplitMergedSource};
use rlx_runtime::Device;
use std::collections::{BTreeMap, BTreeSet};

fn subset_path() -> Option<String> {
    rlx_ir::env::var_result("RLX_QWEN4EXP_SUBSET")
        .ok()
        .filter(|s| !s.is_empty())
}

fn dev() -> Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(Device::Cpu)
}

/// Serves `blk.0.*` / `blk.1.*` from the subset's real block indices and
/// records, per file tensor, whether it left packed or as f32.
struct Audit<'a> {
    inner: &'a mut dyn WeightSource,
    blocks: [usize; 2],
    packed: BTreeSet<String>,
    dense: BTreeSet<String>,
}

impl Audit<'_> {
    fn map(&self, key: &str) -> String {
        for (slot, real) in self.blocks.iter().enumerate() {
            if let Some(rest) = key.strip_prefix(&format!("blk.{slot}.")) {
                return format!("blk.{real}.{rest}");
            }
        }
        key.to_string()
    }
}

impl WeightSource for Audit<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let k = self.map(key);
        let out = self.inner.take(&k, transpose)?;
        self.dense.insert(k);
        Ok(out)
    }
    fn has(&self, key: &str) -> bool {
        self.inner.has(&self.map(key))
    }
    fn take_packed(&mut self, key: &str) -> anyhow::Result<Option<GgufPackedLinear>> {
        let k = self.map(key);
        let out = self.inner.take_packed(&k)?;
        if out.is_some() {
            self.packed.insert(k);
        }
        Ok(out)
    }
    fn has_packed(&self, key: &str) -> bool {
        self.inner.has_packed(&self.map(key))
    }
    fn take_packed_bank(&mut self, key: &str) -> anyhow::Result<Option<GgufPackedBank>> {
        let k = self.map(key);
        let out = self.inner.take_packed_bank(&k)?;
        if out.is_some() {
            self.packed.insert(k);
        }
        Ok(out)
    }
    fn stored_dtype(&self, key: &str) -> Option<rlx_ir::DType> {
        self.inner.stored_dtype(&self.map(key))
    }
}

/// The subset as a two-layer model: its PLE layer, then its first QSA layer.
fn two_layer(path: &str, hdr: &GgufFile) -> (Qwen4ExpConfig, [usize; 2]) {
    let full = Qwen4ExpConfig::from_gguf_path(path).expect("parse the subset's metadata");
    let present: BTreeSet<usize> = hdr
        .tensors
        .values()
        .filter_map(|t| t.name.strip_prefix("blk.")?.split('.').next()?.parse().ok())
        .collect();
    let linear = *full
        .ple_layers
        .first()
        .filter(|l| present.contains(l))
        .expect("the subset should carry the PLE layer");
    assert_eq!(full.layer_kind(linear), LayerKind::Linear);
    let indexed = *present
        .iter()
        .find(|&&l| l < full.num_hidden_layers && full.layer_kind(l) == LayerKind::Indexed)
        .expect("the subset should carry a gated-attention block");

    let mut c = full.clone();
    c.num_hidden_layers = 2;
    c.layer_types = vec![LayerKind::Linear, LayerKind::Indexed];
    c.compress_ratios = vec![0, c.indexer_compress_ratio];
    c.ple_layers = vec![0];
    c.num_nextn_predict_layers = 0;
    c.with_mtp = false;
    let experts = rlx_qwen4exp::moe::gguf_expert_count(path)
        .expect("header")
        .expect("the subset should carry routed banks");
    c.num_experts = experts;
    c.num_experts_per_tok = c.num_experts_per_tok.min(experts);
    (c, [linear, indexed])
}

fn is_float(t: GgmlType) -> bool {
    matches!(t, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// Below the 2048-token budget QSA is the identity and the indexer is never
/// emitted; force it so its projections are read too — once there is at least
/// one complete key block to select (at one row there is none).
fn forces_qsa(cfg: &Qwen4ExpConfig, seq: usize) -> bool {
    seq >= cfg.indexer_compress_ratio
}

/// Build + run the two layers over `src`, returning the final hidden state.
fn run(cfg: &Qwen4ExpConfig, src: &mut dyn WeightSource, seq: usize) -> Vec<f32> {
    let hidden = cfg.hidden_size;
    let emb_dim = cfg.ple_embed_dim();
    let embeds: Vec<f32> = (0..seq * hidden)
        .map(|i| ((i as f32) * 0.013).sin() * 0.25)
        .collect();
    let ple: Vec<f32> = (0..seq * emb_dim)
        .map(|i| ((i as f32) * 0.007).cos() * 0.05)
        .collect();
    let ids: Vec<f32> = (0..seq).map(|t| (t + 3) as f32).collect();

    let mut split = SplitMergedSource::new(cfg, src);
    let mut opts = FlowOptions::prefill(seq);
    opts.output = OutputKind::Hidden;
    opts.host_embed = true;
    opts.runtime_mrope = true;
    opts.force_qsa = forces_qsa(cfg, seq);
    let built = rlx_qwen4exp::build_qwen4exp_text_flow_with_options(cfg, &mut split, opts)
        .expect("build the two-layer flow");
    let (cos, sin) = mrope_tables(cfg, seq, None);
    compile_built(built, dev())
        .expect("compile")
        .run(&[
            ("input_ids", ids.as_slice()),
            ("inputs_embeds", embeds.as_slice()),
            (rlx_qwen4exp::ROPE_COS_INPUT, cos.as_slice()),
            (rlx_qwen4exp::ROPE_SIN_INPUT, sin.as_slice()),
            (&rlx_qwen4exp::ple_embed_input(0), ple.as_slice()),
        ])
        .pop()
        .expect("hidden output")
}

/// Every quantized tensor the two layers read stays packed, and the packed
/// graph reproduces the dequantized one — at one row (decode: the backends'
/// fused GEMV kernels) and at four (prefill: the matrix-matrix path).
#[test]
fn packed_layers_match_dequantized_layers_on_real_weights() {
    let Some(path) = subset_path() else {
        eprintln!("RLX_QWEN4EXP_SUBSET unset; skipping");
        return;
    };
    for seq in [1, 4] {
        check(&path, seq);
    }
}

fn check(path: &str, seq: usize) {
    let path = path.to_string();
    let hdr = GgufFile::header_from_path(&path).expect("subset header");
    let (cfg, blocks) = two_layer(&path, &hdr);
    eprintln!(
        "{path}: blk.{} (linear + PLE) and blk.{} (QSA), {} experts, seq {seq}, device {:?}",
        blocks[0],
        blocks[1],
        cfg.num_experts,
        dev()
    );

    // ── dequantized reference ──
    let want = {
        let mut loader = rlx_core::weight_loader::load_from_path(&path).expect("open");
        let mut map = WeightMap::from_weight_loader_dequant_all(loader.as_mut()).expect("dequant");
        let mut inner = WeightMapSource(&mut map);
        let mut audit = Audit {
            inner: &mut inner,
            blocks,
            packed: BTreeSet::new(),
            dense: BTreeSet::new(),
        };
        run(&cfg, &mut audit, seq)
    };
    assert!(want.iter().all(|v| v.is_finite()), "reference not finite");

    // ── packed, exactly as the runner builds it ──
    let mut loader = rlx_core::weight_loader::load_from_path(&path).expect("open");
    let mut inner = PackedWeightLoaderSource(loader.as_mut());
    let mut audit = Audit {
        inner: &mut inner,
        blocks,
        packed: BTreeSet::new(),
        dense: BTreeSet::new(),
    };
    let got = run(&cfg, &mut audit, seq);

    // No quantized tensor may have been widened to f32: on the full model that
    // fallback is a ~140 GB expansion, not a slowdown.
    let widened: Vec<String> = audit
        .dense
        .iter()
        .filter(|k| hdr.get(k).is_some_and(|t| !is_float(t.dtype)))
        .cloned()
        .collect();
    assert!(
        widened.is_empty(),
        "quantized tensors fell back to f32: {widened:?}"
    );
    // Every tensor of both blocks was read one way or the other (the indexer
    // only when QSA was forced).
    let forced = forces_qsa(&cfg, seq);
    let read: BTreeSet<&String> = audit.packed.iter().chain(&audit.dense).collect();
    let unread: Vec<&str> = hdr
        .tensors
        .values()
        .map(|t| t.name.as_str())
        .filter(|n| blocks.iter().any(|b| n.starts_with(&format!("blk.{b}."))))
        .filter(|n| forced || !n.contains(".indexer."))
        .filter(|n| !read.contains(&n.to_string()))
        .collect();
    assert!(
        unread.is_empty(),
        "tensors the build never read: {unread:?}"
    );

    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    for k in &audit.packed {
        let t = hdr.get(k).expect("packed key is a file tensor");
        *by_type.entry(format!("{:?}", t.dtype)).or_default() += 1;
    }
    eprintln!("packed tensors by type: {by_type:?}");
    // And every quant type the two blocks carry was actually exercised packed.
    let carried: BTreeSet<String> = hdr
        .tensors
        .values()
        .filter(|t| {
            blocks
                .iter()
                .any(|b| t.name.starts_with(&format!("blk.{b}.")))
        })
        .filter(|t| !is_float(t.dtype))
        .map(|t| format!("{:?}", t.dtype))
        .collect();
    let exercised: BTreeSet<String> = by_type.keys().cloned().collect();
    assert_eq!(carried, exercised, "quant types carried vs run packed");

    assert_eq!(got.len(), want.len());
    let max_abs = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
    let rel = max_abs / scale;
    eprintln!("packed vs dequantized: max |Δ| {max_abs:.3e}, {rel:.3e} of the {scale:.3} scale");
    assert!(
        rel < 1e-4,
        "packed and dequantized layers differ by {max_abs} ({rel:.3e} relative)"
    );
}
