// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Tensor parallelism for the Kimi-K3 text decoder.
//!
//! Each rank of a [`TpGroup`] holds `1 / world` of every layer and computes a
//! partial result; one all-reduce per sublayer sums the partials:
//!
//! | Block | Split | Reduced after |
//! |---|---|---|
//! | KDA | heads: q/k/v/g/f_b/b projections, convs, `A_log` by head, `dt_bias` by channel; `f_a`, `o_norm` replicated | `o_proj` (rows by head) |
//! | MLA | heads: `q_b`, `kv_b`, `g_proj` columns; `q_a`, `kv_a` replicated | `o_proj` (rows by head) |
//! | dense MLP, shared experts | intermediate channels (gate and up split alike) | `down_proj` (rows) |
//! | routed experts | each expert's intermediate channels | the latent sum, *before* `routed_expert_norm` |
//! | latent up-projection | rows of `routed_expert_up_proj` (latent channels) | with the shared experts |
//!
//! Router, latent down-projection, AttnRes, norms, embedding and `lm_head` are
//! replicated. So a layer costs three all-reduces: attention output
//! `[rows, hidden]`, routed latent `[rows, latent]`, FFN output `[rows, hidden]`
//! (two for a dense layer).
//!
//! Use it by sharding the weights and config with [`shard_flow`] /
//! [`local_config`] and building inside a [`TpScope`]: the builders read the
//! group from the scope, and with no scope (or [`TpGroup::single`]) they emit
//! no collectives. KDA state and the MLA KV cache are per head, so in decode
//! each rank keeps only its own heads' state.
//!
//! The checkpoint runner ([`crate::runner`], [`generate`]) shards the backbone
//! the same way as it loads each layer, but pages routed experts from disk, so
//! there the group splits **whole experts** instead: each rank pages and runs
//! every `world`-th distinct fired expert (rank 0's routing is broadcast so all
//! ranks agree), the latent partials are summed, and the MoE tail (latent norm,
//! up-projection, shared experts) runs on every rank. Each rank reads
//! `1 / world` of the expert bytes.

use crate::flow::{AttnWeights, FfnWeights, FlowConfig, FlowWeights, LayerWeights};
use crate::kda::{KdaDims, KdaWeights};
use crate::mla::{MlaDims, MlaWeights};
use crate::moe::{DenseMlpWeights, MoeDims, MoeWeights};
use anyhow::{Context, Result, ensure};
use rlx_collectives::tp::{shard_col_blocks_batched, shard_cols, shard_rows, shard_rows_batched};
use std::cell::Cell;
use std::collections::HashMap;

pub use rlx_collectives::tp::{HirTpExt, TpGroup, run_local_ranks};

thread_local! {
    static CURRENT: Cell<(TpGroup, bool)> = const { Cell::new((TpGroup::single(), false)) };
    /// The global MLA head count [`local_mla`] last split on this thread.
    static MLA_HEADS: Cell<usize> = const { Cell::new(0) };
    /// Graphs built now are differentiated ([`TpScope::training`]).
    static TRAINING: Cell<bool> = const { Cell::new(false) };
    /// Sequence-parallel prefill MoE on this thread ([`set_seq_parallel`]).
    static SEQ_PARALLEL: Cell<bool> = const { Cell::new(true) };
    /// MoE layers this thread ran sequence parallel ([`seq_parallel_layers`]).
    static SEQ_PARALLEL_RUNS: Cell<usize> = const { Cell::new(0) };
    /// Base weight → whether its LoRA `A` (else `B`) is the whole factor, for
    /// layer graphs built on this thread ([`TpSource`]).
    static LORA_WHOLE: std::cell::RefCell<HashMap<String, bool>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Makes `tp` the group graph builders on this thread shard over, until
/// dropped (then the previous group is restored, so scopes nest).
pub struct TpScope {
    prev: (TpGroup, bool),
    prev_training: bool,
}

impl TpScope {
    pub fn new(tp: TpGroup) -> Self {
        Self::set(tp, false)
    }

    /// Like [`TpScope::new`], and also **decode context parallelism**: the
    /// latent MLA cache is split by token over the group (rank `r` keeps the
    /// tokens `t` with `t % world == r`), each rank attends over its share for
    /// every head and the partial softmaxes merge exactly (shared max, summed
    /// numerators and denominators). Each rank then holds `1 / world` of the
    /// context. Needs the latent cache. DSA (Kimi-K3.1) layers select across
    /// the group: each rank scores its keys, the scores are all-gathered and
    /// every rank runs the same top-k.
    pub fn with_dcp(tp: TpGroup) -> Self {
        Self::set(tp, !tp.is_single())
    }

    /// Like [`TpScope::new`], for graphs that are differentiated: builders
    /// also mark where replicated values enter sharded computation
    /// ([`enter`]), so the backward pass sums each rank's partial gradient
    /// (Megatron's `f`); the row-parallel all-reduces already pass the
    /// gradient through unchanged (`g`). Inference graphs skip the markers.
    pub fn training(tp: TpGroup) -> Self {
        let s = Self::set(tp, false);
        TRAINING.with(|t| t.set(true));
        s
    }

    fn set(tp: TpGroup, dcp: bool) -> Self {
        Self {
            prev: CURRENT.with(|c| c.replace((tp, dcp))),
            prev_training: TRAINING.with(|t| t.replace(false)),
        }
    }
}

impl Drop for TpScope {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.prev));
        TRAINING.with(|t| t.set(self.prev_training));
    }
}

/// `x`, a replicated value about to feed a sharded computation (a
/// column-parallel projection, or a replicated param applied to sharded
/// values): marked so its gradient is summed across the group, in a training
/// graph under tensor parallelism ([`TpScope::training`]); `x` itself
/// otherwise. A replicated computation must read the unmarked value: the
/// sum would count its full gradient once per rank.
pub fn enter(g: &mut rlx_ir::hir::HirMut, x: rlx_ir::hir::HirNodeId) -> rlx_ir::hir::HirNodeId {
    let tp = current();
    if tp.is_single() || !TRAINING.with(Cell::get) {
        return x;
    }
    g.tp_enter(x, &tp)
}

/// The group when decode context parallelism is on ([`TpScope::with_dcp`]).
pub fn dcp() -> Option<TpGroup> {
    CURRENT.with(|c| {
        let (tp, on) = c.get();
        on.then_some(tp)
    })
}

/// Whether rank `tp.rank()` keeps token `t` of a context-parallel cache.
pub fn dcp_owns(t: usize, tp: &TpGroup) -> bool {
    t % tp.world() as usize == tp.rank() as usize
}

/// Rows of rank `tp.rank()`'s context-parallel cache after `s_past` tokens:
/// its tokens plus the masked row 0 that the first step adds (`0` before it).
pub fn dcp_cache_rows(s_past: usize, tp: &TpGroup) -> usize {
    if s_past == 0 {
        0
    } else {
        1 + dcp_local_len(s_past, tp)
    }
}

/// How many of tokens `0..n` rank `tp.rank()` keeps.
pub fn dcp_local_len(n: usize, tp: &TpGroup) -> usize {
    (0..n).filter(|&t| dcp_owns(t, tp)).count()
}

/// Every rank's MLA heads as `(this rank's offset, the largest count)` in a
/// gather that pads each rank to the largest count, for a rank holding
/// `local` heads. With shares ([`TpGroup::set_shares`]) ranks hold different
/// counts; the global count is the one [`local_mla`] split on this thread.
pub fn mla_head_layout(local: usize, tp: &TpGroup) -> (usize, usize) {
    let global = MLA_HEADS.with(Cell::get);
    match tp.split(global) {
        Ok(split) if split.get(tp.rank() as usize).map(|r| r.len()) == Some(local) => {
            let max = split.iter().map(|r| r.len()).max().unwrap_or(local);
            (tp.rank() as usize * max, max)
        }
        _ => (tp.rank() as usize * local, local),
    }
}

/// How a tensor-parallel group splits its work: `even` (the default), fixed
/// numbers per rank (`1,3`: rank 1 gets three quarters), or `auto`, each
/// rank's device timed on a matmul ([`measure_device_speed`]). Parses from
/// those strings.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum TpShares {
    #[default]
    Even,
    Fixed(Vec<f64>),
    Measure,
}

impl std::str::FromStr for TpShares {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim() {
            "" | "even" => TpShares::Even,
            "auto" => TpShares::Measure,
            list => TpShares::Fixed(
                list.split(',')
                    .map(|x| x.trim().parse::<f64>().context("a share must be a number"))
                    .collect::<Result<_>>()?,
            ),
        })
    }
}

impl TpShares {
    /// The shares for ranks on `devices` (one per rank, all in this
    /// process), measured here for `auto`; `None` for `even`.
    pub fn for_devices(&self, devices: &[rlx_runtime::Device]) -> Result<Option<Vec<f64>>> {
        Ok(match self {
            TpShares::Even => None,
            TpShares::Fixed(v) => {
                ensure!(
                    v.len() == devices.len(),
                    "{} shares for {} ranks",
                    v.len(),
                    devices.len()
                );
                Some(v.clone())
            }
            TpShares::Measure => Some(
                devices
                    .iter()
                    .map(|&d| measure_device_speed(d))
                    .collect::<Result<_>>()?,
            ),
        })
    }

    /// Apply to a group whose ranks are separate processes: `auto` measures
    /// this rank's `device` and agrees the list with one host all-reduce, so
    /// every rank must call this at the same point.
    pub fn apply(&self, tp: &TpGroup, device: rlx_runtime::Device) -> Result<()> {
        match self {
            TpShares::Even => {}
            TpShares::Fixed(v) => tp.set_shares(v)?,
            TpShares::Measure => {
                let all = tp
                    .agree_shares(measure_device_speed(device)?)
                    .map_err(|e| anyhow::anyhow!("agreeing tensor-parallel shares: {e}"))?;
                eprintln!("tensor-parallel shares (measured): {all:?}");
            }
        }
        Ok(())
    }
}

/// Matmuls per second of a `[64, 2048] x [2048, 2048]` f32 product on
/// `device`: a decode-sized proxy for a rank's speed, for [`TpShares::Measure`].
pub fn measure_device_speed(device: rlx_runtime::Device) -> Result<f64> {
    use rlx_ir::hir::{HirModule, HirMut};
    use rlx_ir::{DType, HirGraphExt, Shape};
    let (m, k) = (64usize, 2048usize);
    let mut hir = HirModule::new("tp_speed");
    let mut g = HirMut::new(&mut hir);
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[k, k], DType::F32));
    let y = g.mm(x, w);
    g.set_outputs(vec![y]);
    let mut params = std::collections::HashMap::new();
    params.insert("w".to_string(), vec![0.01f32; k * k]);
    let built = rlx_core::flow_util::built_from_hir(hir, params)?;
    let mut c = rlx_core::flow_util::compile_built(built, device)?;
    let xs = vec![0.5f32; m * k];
    for _ in 0..3 {
        c.run(&[("x", xs.as_slice())]);
    }
    let n = 10;
    let t = std::time::Instant::now();
    for _ in 0..n {
        c.run(&[("x", xs.as_slice())]);
    }
    Ok(n as f64 / t.elapsed().as_secs_f64().max(1e-9))
}

/// The group of the innermost [`TpScope`] on this thread, else
/// [`TpGroup::single`].
pub fn current() -> TpGroup {
    CURRENT.with(|c| c.get().0)
}

/// Every shape this rank builds with: head and dense-MLP counts divided by the
/// group size (MoE dims stay global, see [`local_moe`]). Fails when a count
/// does not divide evenly.
pub fn local_config(cfg: &FlowConfig, tp: &TpGroup) -> Result<FlowConfig> {
    let mut c = cfg.clone();
    c.kda = local_kda(cfg.kda, tp)?;
    c.mla = local_mla(cfg.mla, tp)?;
    c.moe = local_moe(cfg.moe, tp)?;
    c.dense_inter = tp.local(cfg.dense_inter).context("dense MLP width")?;
    Ok(c)
}

pub fn local_kda(d: KdaDims, tp: &TpGroup) -> Result<KdaDims> {
    Ok(KdaDims {
        num_heads: tp.local(d.num_heads).context("KDA heads")?,
        ..d
    })
}

pub fn local_mla(d: MlaDims, tp: &TpGroup) -> Result<MlaDims> {
    MLA_HEADS.with(|c| c.set(d.num_heads));
    Ok(MlaDims {
        num_heads: tp.local(d.num_heads).context("MLA heads")?,
        ..d
    })
}

/// MoE dims stay **global**: the in-graph builder slices each expert's width
/// and the latent up-projection itself, and the host-paged runner splits
/// whole experts. This only checks that the split is even.
pub fn local_moe(d: MoeDims, tp: &TpGroup) -> Result<MoeDims> {
    tp.local(d.latent).context("MoE latent width")?;
    tp.local(d.moe_inter).context("expert width")?;
    Ok(d)
}

/// This rank's share of every layer (embedding-side tensors and `lm_head`
/// are replicated).
pub fn shard_flow(w: &FlowWeights, cfg: &FlowConfig, tp: &TpGroup) -> Result<FlowWeights> {
    Ok(FlowWeights {
        layers: w
            .layers
            .iter()
            .enumerate()
            .map(|(i, lw)| shard_layer(lw, cfg, tp).with_context(|| format!("layer {i}")))
            .collect::<Result<_>>()?,
        final_norm: w.final_norm.clone(),
        out_res_norm: w.out_res_norm.clone(),
        out_res_proj: w.out_res_proj.clone(),
        lm_head: w.lm_head.clone(),
    })
}

/// This rank's share of one layer. `cfg` is the *global* config.
pub fn shard_layer(lw: &LayerWeights, cfg: &FlowConfig, tp: &TpGroup) -> Result<LayerWeights> {
    ensure!(
        !crate::common::prequant_load_active(),
        "tensor parallelism needs f32 weights; prequantized int8 loading is not sharded"
    );
    let attn = match &lw.attn {
        AttnWeights::Kda(w) => AttnWeights::Kda(Box::new(shard_kda(w, cfg.kda, tp)?)),
        AttnWeights::Mla(w) => AttnWeights::Mla(Box::new(shard_mla(w, cfg.mla, tp)?)),
    };
    let ffn = match &lw.ffn {
        FfnWeights::Dense(w) => {
            FfnWeights::Dense(Box::new(shard_dense(w, cfg.hidden, cfg.dense_inter, tp)?))
        }
        FfnWeights::Moe(w) => FfnWeights::Moe(Box::new(shard_moe(w, cfg.moe, tp)?)),
    };
    Ok(LayerWeights {
        input_ln: lw.input_ln.clone(),
        post_ln: lw.post_ln.clone(),
        sa_res_norm: lw.sa_res_norm.clone(),
        sa_res_proj: lw.sa_res_proj.clone(),
        mlp_res_norm: lw.mlp_res_norm.clone(),
        mlp_res_proj: lw.mlp_res_proj.clone(),
        attn,
        ffn,
    })
}

pub fn shard_kda(w: &KdaWeights, d: KdaDims, tp: &TpGroup) -> Result<KdaWeights> {
    let (hidden, hd, proj, k) = (d.hidden, d.head_dim, d.proj(), d.conv_kernel);
    let ch = tp.shard_units(d.num_heads, hd).context("KDA heads")?;
    let heads = tp.shard(d.num_heads)?;
    Ok(KdaWeights {
        q_proj: shard_cols(&w.q_proj, hidden, proj, ch.clone()),
        k_proj: shard_cols(&w.k_proj, hidden, proj, ch.clone()),
        v_proj: shard_cols(&w.v_proj, hidden, proj, ch.clone()),
        q_conv: shard_rows(&w.q_conv, proj, k, ch.clone()),
        k_conv: shard_rows(&w.k_conv, proj, k, ch.clone()),
        v_conv: shard_rows(&w.v_conv, proj, k, ch.clone()),
        f_a: w.f_a.clone(),
        f_b: shard_cols(&w.f_b, hd, proj, ch.clone()),
        dt_bias: shard_rows(&w.dt_bias, proj, 1, ch.clone()),
        a_log: shard_rows(&w.a_log[..d.num_heads], d.num_heads, 1, heads.clone()),
        b_proj: shard_cols(&w.b_proj, hidden, d.num_heads, heads.clone()),
        g_proj: shard_cols(&w.g_proj, hidden, proj, ch.clone()),
        o_norm: w.o_norm.clone(),
        o_proj: shard_rows(&w.o_proj, proj, hidden, ch),
    })
}

pub fn shard_mla(w: &MlaWeights, d: MlaDims, tp: &TpGroup) -> Result<MlaWeights> {
    let (h, qk, nope, vd) = (d.num_heads, d.qk(), d.qk_nope_head_dim, d.v_head_dim);
    let q_cols = tp.shard_units(h, qk).context("MLA heads")?;
    let kv_cols = tp.shard_units(h, nope + vd)?;
    let v_cols = tp.shard_units(h, vd)?;
    Ok(MlaWeights {
        q_a_proj: w.q_a_proj.clone(),
        q_a_layernorm: w.q_a_layernorm.clone(),
        q_b_proj: shard_cols(&w.q_b_proj, d.q_lora_rank, h * qk, q_cols),
        kv_a_proj_with_mqa: w.kv_a_proj_with_mqa.clone(),
        kv_a_layernorm: w.kv_a_layernorm.clone(),
        kv_b_proj: shard_cols(&w.kv_b_proj, d.kv_lora_rank, h * (nope + vd), kv_cols),
        g_proj: shard_cols(&w.g_proj, d.hidden, h * vd, v_cols.clone()),
        o_proj: shard_rows(&w.o_proj, h * vd, d.hidden, v_cols),
        indexer: w.indexer.clone(),
    })
}

pub fn shard_dense(
    w: &DenseMlpWeights,
    hidden: usize,
    inter: usize,
    tp: &TpGroup,
) -> Result<DenseMlpWeights> {
    if w.gate.is_empty() {
        // a MoE layer's placeholder (the runner pages its FFN separately)
        return Ok(DenseMlpWeights::default());
    }
    let r = tp.shard(inter).context("dense MLP width")?;
    Ok(DenseMlpWeights {
        gate: shard_cols(&w.gate, hidden, inter, r.clone()),
        up: shard_cols(&w.up, hidden, inter, r.clone()),
        down: shard_rows(&w.down, inter, hidden, r),
    })
}

pub fn shard_moe(w: &MoeWeights, d: MoeDims, tp: &TpGroup) -> Result<MoeWeights> {
    let (hidden, l, mi, e) = (d.hidden, d.latent, d.moe_inter, d.num_experts);
    let si = d.num_shared * mi;
    let lat = tp.shard(l).context("MoE latent width")?;
    let inter = tp.shard(mi).context("expert width")?;
    let shared = tp.shard(si).context("shared expert width")?;
    Ok(MoeWeights {
        router: w.router.clone(),
        e_score_bias: w.e_score_bias.clone(),
        down_latent: w.down_latent.clone(),
        up_latent: shard_rows(&w.up_latent, l, hidden, lat),
        routed_norm: w.routed_norm.clone(),
        // a paged source's layer carries no banks ([`TpSource::experts`])
        experts_gate_up: if w.experts_gate_up.is_empty() {
            Vec::new()
        } else {
            shard_col_blocks_batched(&w.experts_gate_up, e, l, &[mi, mi], tp)?
        },
        experts_down: if w.experts_down.is_empty() {
            Vec::new()
        } else {
            shard_rows_batched(&w.experts_down, e, mi, l, inter)
        },
        shared_gate: shard_cols(&w.shared_gate, hidden, si, shared.clone()),
        shared_up: shard_cols(&w.shared_up, hidden, si, shared.clone()),
        shared_down: shard_rows(&w.shared_down, si, hidden, shared),
    })
}

/// Greedy generation on this rank of `tp`: loads and slices this rank's shard
/// of `model_dir`, runs [`crate::runner::run_generate`] inside a [`TpScope`].
/// Every rank of the group calls it with the same prompt and returns the same
/// tokens. A one-rank group is plain single-node generation.
pub fn generate(
    model_dir: &std::path::Path,
    prompt: &[u32],
    n_gen: usize,
    tp: TpGroup,
    device: rlx_runtime::Device,
) -> Result<Vec<u32>> {
    generate_opts(model_dir, prompt, n_gen, tp, false, device)
}

/// [`generate`], with decode context parallelism when `dcp` ([`TpScope::with_dcp`]).
pub fn generate_opts(
    model_dir: &std::path::Path,
    prompt: &[u32],
    n_gen: usize,
    tp: TpGroup,
    dcp: bool,
    device: rlx_runtime::Device,
) -> Result<Vec<u32>> {
    let tc = crate::source::CheckpointSource::open(model_dir)?
        .text_config()
        .clone();
    // check every split before loading anything
    local_config(&tc.flow_config(1, 1), &tp)?;
    ensure!(
        !dcp || crate::runner::mla_latent_cache(),
        "decode context parallelism needs the latent MLA cache (unset RLX_KIMI_MLA_FULL_KV)"
    );
    let mut ck = crate::loader::CheckpointLoader::open(model_dir)?;
    let _scope = if dcp {
        TpScope::with_dcp(tp)
    } else {
        TpScope::new(tp)
    };
    let make =
        |seq: usize| local_config(&tc.flow_config(1, seq), &tp).expect("split checked above");
    crate::runner::run_generate(
        &mut ck,
        &tc,
        make,
        prompt,
        n_gen,
        tc.num_hidden_layers,
        device,
    )
}

/// [`generate`] over `devices.len()` ranks in this process (one thread each,
/// collectives in memory) — tensor parallelism across the GPUs of one machine,
/// which may be of different kinds (`[Cuda, Cpu]`, `[Metal, Mlx]`). Returns
/// rank 0's tokens; fails if the ranks disagree.
pub fn generate_local(
    model_dir: &std::path::Path,
    prompt: &[u32],
    n_gen: usize,
    devices: &[rlx_runtime::Device],
) -> Result<Vec<u32>> {
    generate_local_opts(model_dir, prompt, n_gen, devices, false)
}

/// [`generate_local`], with decode context parallelism when `dcp`.
pub fn generate_local_opts(
    model_dir: &std::path::Path,
    prompt: &[u32],
    n_gen: usize,
    devices: &[rlx_runtime::Device],
    dcp: bool,
) -> Result<Vec<u32>> {
    generate_local_shares(model_dir, prompt, n_gen, devices, dcp, &TpShares::Even)
}

/// How a tensor-parallel run is set up beyond its devices.
#[derive(Debug, Clone, Default)]
pub struct TpRun {
    /// Decode context parallelism ([`TpScope::with_dcp`]).
    pub dcp: bool,
    /// How the work splits ([`TpShares`]).
    pub shares: TpShares,
    /// Wire dtype of the all-reduces (`F32`, `BF16`, `F16`); see
    /// [`TpGroup::set_wire`].
    pub wire: Option<rlx_ir::DType>,
    /// Run the collectives GPU-to-GPU (NCCL / RCCL) when every rank is on
    /// CUDA, or every rank on ROCm (one GPU per process); otherwise the host
    /// collectives stay. Needs the `nccl` / `rccl` feature.
    pub device_collectives: bool,
    /// Sequence-parallel prefill MoE ([`set_seq_parallel`]; on by default).
    pub seq_parallel: bool,
}

impl TpRun {
    /// Apply shares and wire to a group whose ranks are separate processes
    /// (all ranks call this at the same point; see [`TpShares::apply`]).
    pub fn apply(&self, tp: &TpGroup, device: rlx_runtime::Device) -> Result<()> {
        self.shares.apply(tp, device)?;
        set_seq_parallel(self.seq_parallel);
        if let Some(w) = self.wire {
            tp.set_wire(w);
        }
        if self.device_collectives
            && let Some(pg) = tp.process_group()
        {
            let b = rlx_runtime::device_collectives::init(tp.group_id(), &pg, device)
                .map_err(anyhow::Error::msg)?;
            if tp.rank() == 0 {
                eprintln!("tensor-parallel collectives: {b:?}");
            }
        }
        Ok(())
    }
}

/// Parse a wire dtype: `f32`, `bf16` or `f16`.
pub fn parse_wire(s: &str) -> Result<rlx_ir::DType> {
    Ok(match s {
        "f32" => rlx_ir::DType::F32,
        "bf16" => rlx_ir::DType::BF16,
        "f16" => rlx_ir::DType::F16,
        other => anyhow::bail!("wire dtype {other:?}: give f32, bf16 or f16"),
    })
}

/// [`generate_local_opts`] with the work split by `shares` (e.g. a fast GPU
/// beside a slow one: `TpShares::Measure`).
pub fn generate_local_shares(
    model_dir: &std::path::Path,
    prompt: &[u32],
    n_gen: usize,
    devices: &[rlx_runtime::Device],
    dcp: bool,
    shares: &TpShares,
) -> Result<Vec<u32>> {
    let run = TpRun {
        dcp,
        shares: shares.clone(),
        wire: None,
        device_collectives: false,
        seq_parallel: true,
    };
    generate_local_with(model_dir, prompt, n_gen, devices, &run)
}

/// [`generate_local`] with every [`TpRun`] option.
pub fn generate_local_with(
    model_dir: &std::path::Path,
    prompt: &[u32],
    n_gen: usize,
    devices: &[rlx_runtime::Device],
    run_opts: &TpRun,
) -> Result<Vec<u32>> {
    ensure!(!devices.is_empty(), "give at least one device");
    let (dcp, wire, seq_parallel) = (run_opts.dcp, run_opts.wire, run_opts.seq_parallel);
    let shares = run_opts.shares.for_devices(devices)?;
    if let Some(s) = &shares {
        eprintln!("tensor-parallel shares: {s:?}");
    }
    let devices = devices.to_vec();
    let (dir, prompt) = (model_dir.to_path_buf(), prompt.to_vec());
    let outs = run_local_ranks(devices.len() as u32, move |tp| {
        let run = || -> Result<Vec<u32>> {
            if let Some(s) = &shares {
                tp.set_shares(s)?;
            }
            if let Some(w) = wire {
                tp.set_wire(w);
            }
            set_seq_parallel(seq_parallel);
            generate_opts(&dir, &prompt, n_gen, tp, dcp, devices[tp.rank() as usize])
        };
        let r = run().map_err(|e| format!("rank {}: {e:#}", tp.rank()));
        tp.release();
        r
    });
    let outs: Vec<Vec<u32>> = outs
        .into_iter()
        .collect::<std::result::Result<_, _>>()
        .map_err(anyhow::Error::msg)?;
    ensure!(
        outs.windows(2).all(|w| w[0] == w[1]),
        "tensor-parallel ranks disagree: {outs:?}"
    );
    Ok(outs.into_iter().next().unwrap_or_default())
}

/// A graph build's param values and shapes, by name.
type Built = (HashMap<String, Vec<f32>>, HashMap<String, Vec<usize>>);

/// Element indices are encoded as two `f32`s, `i % HALF` and `i / HALF`,
/// both exact.
const INDEX_HALF: usize = 1 << 20;

/// Overwrite `t` with `part(element index + 1)` (0 is left for values no
/// weight made).
fn encode(t: &mut [f32], part: &dyn Fn(usize) -> f32) {
    for (i, v) in t.iter_mut().enumerate() {
        *v = part(i + 1);
    }
}

/// Where every trainable value of a tensor-parallel rank lives in the
/// unsharded model: built once per rank ([`TpLayout::new`]), then used to
/// build the rank's training graph ([`TpLayout::rank_graph`]), to complete
/// the gradient-norm clip ([`TpLayout::is_sharded`]) and to put the trained
/// shards back together ([`TpLayout::merge`]).
///
/// No per-split inverse is written out: each weight element's global index is
/// encoded into the weights (two exact `f32` halves), the indices are sharded
/// and built into the training graph exactly as the real weights were, and the
/// graph's params then say where each local value belongs — through any
/// transpose or reshape the builders apply.
///
/// LoRA: an adapter on a weight split by rows (row-parallel) splits `A` the
/// same way and keeps `B` whole on every rank; split by columns
/// (column-parallel), `B` splits and `A` stays whole. The whole factor only
/// sees this rank's part of its gradient, so the rank graph reads it through
/// the `copy_to_parallel` marker, whose backward sums the parts. The adapters
/// start as the single-rank run's (same seed), sharded — so a tensor-parallel
/// run trains the same adapters.
pub struct TpLayout {
    /// Unsharded shape of every param.
    shapes: HashMap<String, Vec<usize>>,
    /// Per param this rank holds a slice of: each local element's flat index
    /// in the unsharded param. Absent = whole on every rank.
    maps: HashMap<String, Vec<usize>>,
    /// Split params no weight element maps to (computed by the builders).
    unmapped: std::collections::HashSet<String>,
    /// Base weight → `true` when its LoRA `A` is the whole factor
    /// (column-parallel), `false` for `B` (row-parallel). Absent: neither
    /// factor splits.
    whole_factor: HashMap<String, bool>,
    /// Single-rank LoRA initial values, unsharded.
    adapters: HashMap<String, Vec<f32>>,
}

impl TpLayout {
    /// `load` returns the unsharded weights (it is called three times).
    /// `seed` is the LoRA init seed of the run.
    pub fn new(
        tp: &TpGroup,
        load: &mut dyn FnMut() -> Result<(FlowWeights, Vec<f32>)>,
        cfg: &FlowConfig,
        spec: &crate::train::TrainSpec,
        seed: u64,
    ) -> Result<Self> {
        use crate::train::{TrainSpec, build_train_graph};
        let none = HashMap::new();
        let mut global = || -> Result<Built> {
            let (w, e) = load()?;
            let _single = TpScope::new(TpGroup::single());
            let g = build_train_graph(&w, &e, cfg, spec, &none, seed)?;
            Ok((g.params, g.shapes))
        };
        let global = global()?;
        // The base weights alone carry the indices (no adapters).
        let base_spec = TrainSpec::full();
        let mut index = |part: &dyn Fn(usize) -> f32| -> Result<Built> {
            let (mut w, e) = load()?;
            w.for_each_tensor_mut(&mut |t| encode(t, part));
            let (ws, cs) = (shard_flow(&w, cfg, tp)?, local_config(cfg, tp)?);
            let _scope = TpScope::training(*tp);
            let g = build_train_graph(&ws, &e, &cs, &base_spec, &none, 0)?;
            Ok((g.params, g.shapes))
        };
        Self::traced(tp, spec, global, &mut index)
    }

    /// The layout of decoder layer `i` alone, for a trainer that pages one
    /// layer at a time ([`TpSource`]). `lw` is the unsharded layer as the
    /// source returns it (a MoE layer without its expert banks), `cfg` the
    /// global config.
    pub fn for_layer(
        tp: &TpGroup,
        i: usize,
        lw: &LayerWeights,
        cfg: &FlowConfig,
        spec: &crate::train::TrainSpec,
        seed: u64,
    ) -> Result<Self> {
        use crate::layer_exec::{LayerRouting, LayerSpec, build_layer_graph, is_boundary};
        let none = HashMap::new();
        let n_snaps = (0..i).filter(|&j| is_boundary(j, cfg)).count();
        // One expert picked everywhere: the bank's shape is all the graph
        // needs (the streamed path never trains it).
        let rows = cfg.batch * cfg.seq;
        let routing = LayerRouting::from_idx(vec![0.0; rows * cfg.moe.top_k]);
        let build = |lw: &LayerWeights,
                     c: &FlowConfig,
                     lora: Option<&rlx_tune::LoraSpec>,
                     seed: u64|
         -> Result<Built> {
            let ls = LayerSpec {
                cfg: c,
                device: rlx_runtime::Device::Cpu,
                lora,
                overrides: &none,
                seed,
                cache: None,
            };
            let (l, mi) = (c.moe.latent, current().local(c.moe.moe_inter)?);
            let bank = match &lw.ffn {
                FfnWeights::Moe(m) if m.experts_gate_up.is_empty() => {
                    Some((&routing, vec![0.0; l * 2 * mi], vec![0.0; mi * l]))
                }
                _ => None,
            };
            let g = build_layer_graph(i, lw, n_snaps, bank, &ls, false)?;
            Ok((g.params, g.shapes))
        };
        let global = {
            let _single = TpScope::new(TpGroup::single());
            build(lw, cfg, spec.lora_spec(), seed)?
        };
        let cs = local_config(cfg, tp)?;
        let mut index = |part: &dyn Fn(usize) -> f32| -> Result<Built> {
            let mut w = lw.clone();
            w.for_each_tensor_mut(&mut |t| encode(t, part));
            let ws = shard_layer(&w, cfg, tp)?;
            let _scope = TpScope::training(*tp);
            build(&ws, &cs, None, 0)
        };
        Self::traced(tp, spec, global, &mut index)
    }

    /// The layout from an unsharded build (`global`: every param, adapters
    /// at their initial values) and sharded builds of index-encoded weights
    /// (`index`, no adapters).
    fn traced(
        tp: &TpGroup,
        spec: &crate::train::TrainSpec,
        global: Built,
        index: &mut dyn FnMut(&dyn Fn(usize) -> f32) -> Result<Built>,
    ) -> Result<Self> {
        let (params, shapes) = global;
        let adapters = params
            .into_iter()
            .filter(|(k, _)| k.starts_with("lora."))
            .collect();
        let mut out = Self {
            shapes,
            maps: HashMap::new(),
            unmapped: Default::default(),
            whole_factor: HashMap::new(),
            adapters,
        };
        if tp.is_single() {
            return Ok(out);
        }
        let (lo, lo_shapes) = index(&|i| (i % INDEX_HALF) as f32)?;
        let (hi, _) = index(&|i| (i / INDEX_HALF) as f32)?;
        for (name, l) in &lo {
            let Some(global) = out.shapes.get(name) else {
                continue;
            };
            let glen: usize = global.iter().product();
            if l.len() == glen {
                continue; // whole on every rank
            }
            let map: Option<Vec<usize>> = l
                .iter()
                .zip(&hi[name])
                .map(|(&l, &h)| {
                    let code = h as usize * INDEX_HALF + l as usize;
                    (code >= 1 && code - 1 < glen).then(|| code - 1)
                })
                .collect();
            match map {
                Some(m) => {
                    out.maps.insert(name.clone(), m);
                }
                // A value the builders compute (a zero pad, a mask), not a
                // weight's: nothing to merge unless it trains.
                None => {
                    out.unmapped.insert(name.clone());
                }
            }
        }
        if let Some(lora) = spec.lora_spec() {
            out.lora_maps(&lo_shapes, lora.rank)?;
        }
        Ok(out)
    }

    /// The factor maps of every adapter whose base weight is split.
    fn lora_maps(&mut self, local: &HashMap<String, Vec<usize>>, r: usize) -> Result<()> {
        let names: Vec<String> = self
            .adapters
            .keys()
            .filter_map(|k| k.strip_prefix("lora.")?.strip_suffix(".a"))
            .map(str::to_string)
            .collect();
        for w in names {
            let Some(map) = self.maps.get(&w) else {
                continue; // neither factor splits
            };
            let (g, l) = (&self.shapes[&w], &local[&w]);
            ensure!(
                g.len() == 2 && l.len() == 2,
                "{w}: LoRA on a {}-d weight",
                g.len()
            );
            let (gn, (k, n)) = (g[1], (l[0], l[1]));
            let row = |i: usize| map[i * n] / gn;
            let col = |c: usize| map[c] % gn;
            for i in 0..k {
                for c in 0..n {
                    ensure!(
                        map[i * n + c] == row(i) * gn + col(c),
                        "{w}: the shard is not a block of rows and columns"
                    );
                }
            }
            let (rows_split, cols_split) = (k < g[0], n < gn);
            ensure!(
                rows_split != cols_split,
                "{w}: split along both axes — no LoRA factor stays whole"
            );
            if rows_split {
                let a = (0..k * r).map(|j| row(j / r) * r + j % r).collect();
                self.maps.insert(format!("lora.{w}.a"), a);
            } else {
                let b = (0..r * n).map(|j| (j / n) * gn + col(j % n)).collect();
                self.maps.insert(format!("lora.{w}.b"), b);
            }
            self.whole_factor.insert(w, cols_split);
        }
        Ok(())
    }

    /// Whether this rank holds only a slice of param `name`.
    pub fn is_sharded(&self, name: &str) -> bool {
        self.maps.contains_key(name)
    }

    /// Unsharded shapes, by param name.
    pub fn shapes(&self) -> &HashMap<String, Vec<usize>> {
        &self.shapes
    }

    /// This rank's slice of `value` (an unsharded param), or a copy when it
    /// is whole on every rank.
    fn take(&self, name: &str, value: &[f32]) -> Vec<f32> {
        match self.maps.get(name) {
            Some(m) => m.iter().map(|&i| value[i]).collect(),
            None => value.to_vec(),
        }
    }

    /// This rank's training graph: [`crate::train::build_train_graph`] over
    /// its shard `ws` / `cs`, with the single-rank adapters sharded in and
    /// each whole LoRA factor read through the gradient-summing marker.
    /// `overrides` replaces unsharded param values (resumed weights, a loaded
    /// adapter) — this rank takes its slice of each.
    pub fn rank_graph(
        &self,
        tp: &TpGroup,
        ws: &FlowWeights,
        embed: &[f32],
        cs: &FlowConfig,
        spec: &crate::train::TrainSpec,
        overrides: &HashMap<String, Vec<f32>>,
    ) -> Result<crate::train::TrainGraph> {
        let mut local: HashMap<String, Vec<f32>> = self
            .adapters
            .iter()
            .map(|(k, v)| (k.clone(), self.take(k, v)))
            .collect();
        for (k, v) in overrides {
            local.insert(k.clone(), self.take(k, v));
        }
        let mut wrap =
            |g: &mut rlx_ir::Graph, w: &str, a: rlx_ir::NodeId, b: rlx_ir::NodeId| match self
                .whole_factor
                .get(w)
            {
                Some(true) => (rlx_collectives::tp::graph_tp_enter(g, a, tp), b),
                Some(false) => (a, rlx_collectives::tp::graph_tp_enter(g, b, tp)),
                None => (a, b),
            };
        let _scope = TpScope::training(*tp);
        crate::train::build_train_graph_wrapped(ws, embed, cs, spec, &local, 0, &mut wrap)
    }

    /// Whole tensors from every rank's trained shard (`local`, canonical names
    /// → values as its graph holds them); every rank gets the full params
    /// back, with their unsharded shapes, ready for [`crate::export`]. Whole
    /// params come from rank 0. A collective: all ranks call it together.
    pub fn merge(
        &self,
        tp: &TpGroup,
        local: &HashMap<String, Vec<f32>>,
    ) -> Result<(HashMap<String, Vec<f32>>, HashMap<String, Vec<usize>>)> {
        let mut names: Vec<&String> = local.keys().collect();
        names.sort(); // the same collective order on every rank
        let (mut out, mut shapes) = (HashMap::new(), HashMap::new());
        for name in names {
            let lv = &local[name];
            let shape = self
                .shapes
                .get(name)
                .with_context(|| format!("{name}: not a param of the unsharded graph"))?;
            ensure!(
                !self.unmapped.contains(name),
                "{name}: split, but no weight element maps to it (a computed param?)"
            );
            let mut buf = vec![0f32; shape.iter().product()];
            match self.maps.get(name) {
                Some(m) => {
                    ensure!(
                        m.len() == lv.len(),
                        "{name}: index map has {} values, shard {}",
                        m.len(),
                        lv.len()
                    );
                    for (&i, &v) in m.iter().zip(lv) {
                        buf[i] = v;
                    }
                }
                None => {
                    ensure!(
                        lv.len() == buf.len(),
                        "{name}: whole param of the wrong size"
                    );
                    if tp.rank() == 0 {
                        buf.copy_from_slice(lv);
                    }
                }
            }
            if !tp.is_single() {
                tp.all_reduce_host(&mut buf)
                    .map_err(|e| anyhow::anyhow!("merging {name}: {e}"))?;
            }
            shapes.insert(name.clone(), shape.clone());
            out.insert(name.clone(), buf);
        }
        Ok((out, shapes))
    }
}

/// Whole tensors from a tensor-parallel training run — [`TpLayout::merge`]
/// with a layout built on the spot ([`TpLayout::new`]; `load` is called
/// three times). LoRA runs should keep the layout their graphs were built
/// from instead, which also holds the adapters' sharding.
pub fn merge_trained(
    tp: &TpGroup,
    local: &HashMap<String, Vec<f32>>,
    load: &mut dyn FnMut() -> Result<(FlowWeights, Vec<f32>)>,
    cfg: &FlowConfig,
    spec: &crate::train::TrainSpec,
) -> Result<(HashMap<String, Vec<f32>>, HashMap<String, Vec<usize>>)> {
    TpLayout::new(tp, load, cfg, spec, 0)?.merge(tp, local)
}

/// The LoRA hook layer graphs inject with ([`rlx_tune::inject_lora_wrapped`]):
/// under a training [`TpScope`], the factor a [`TpSource`] found whole reads
/// through the gradient-summing marker; otherwise `(a, b)` unchanged.
pub(crate) fn wrap_lora_factors(
    g: &mut rlx_ir::Graph,
    w: &str,
    a: rlx_ir::NodeId,
    b: rlx_ir::NodeId,
) -> (rlx_ir::NodeId, rlx_ir::NodeId) {
    let tp = current();
    if tp.is_single() || !TRAINING.with(Cell::get) {
        return (a, b);
    }
    match LORA_WHOLE.with(|m| m.borrow().get(w).copied()) {
        Some(true) => (rlx_collectives::tp::graph_tp_enter(g, a, &tp), b),
        Some(false) => (a, rlx_collectives::tp::graph_tp_enter(g, b, &tp)),
        None => (a, b),
    }
}

/// What a [`TpSource`] learned about the layers it has served, shared with
/// the trainer that reads it ([`crate::train_stream::StreamTrainer::tensor_parallel`]).
#[derive(Default)]
pub struct StreamTpState {
    /// Params this rank holds a slice of.
    pub sharded: std::collections::HashSet<String>,
    /// Initial values the builders must not make up: each LoRA adapter's
    /// slice of the single-rank init. Taken by the trainer.
    pub pending: HashMap<String, Vec<f32>>,
    seen: std::collections::HashSet<usize>,
}

/// One tensor-parallel rank's view of a paged [`crate::source::WeightSource`]:
/// each layer and each compact expert bank comes back sharded as it is
/// read, so a streamed trainer runs its rank's share one layer at a time.
/// The first read of a layer traces its [`TpLayout`] (graph builds only, no
/// compile) to record which params split, which LoRA factor stays whole and
/// the adapters' sharded single-rank init. Use the local config
/// ([`local_config`]) for the graphs and the scope [`TpScope::training`] on
/// the thread that builds them.
pub struct TpSource {
    inner: Box<dyn crate::source::WeightSource + Send>,
    cfg: FlowConfig,
    tp: TpGroup,
    spec: crate::train::TrainSpec,
    seed: u64,
    state: std::sync::Arc<std::sync::Mutex<StreamTpState>>,
}

impl TpSource {
    /// `cfg` is the global config; `spec` / `seed` those of the run.
    pub fn new(
        inner: Box<dyn crate::source::WeightSource + Send>,
        cfg: FlowConfig,
        tp: TpGroup,
        spec: crate::train::TrainSpec,
        seed: u64,
    ) -> Self {
        LORA_WHOLE.with(|m| m.borrow_mut().clear());
        Self {
            inner,
            cfg,
            tp,
            spec,
            seed,
            state: Default::default(),
        }
    }

    /// The state the trainer reads.
    pub fn state(&self) -> std::sync::Arc<std::sync::Mutex<StreamTpState>> {
        self.state.clone()
    }
}

impl crate::source::WeightSource for TpSource {
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn is_moe_layer(&self, i: usize) -> bool {
        self.inner.is_moe_layer(i)
    }

    fn layer(&mut self, i: usize, _local: &FlowConfig) -> Result<LayerWeights> {
        let lw = self.inner.layer(i, &self.cfg)?;
        let mut st = self.state.lock().expect("tensor-parallel source state");
        if st.seen.insert(i) {
            let lay = TpLayout::for_layer(&self.tp, i, &lw, &self.cfg, &self.spec, self.seed)
                .with_context(|| format!("layer {i}: tensor-parallel layout"))?;
            st.sharded.extend(lay.maps.keys().cloned());
            LORA_WHOLE.with(|m| m.borrow_mut().extend(lay.whole_factor.clone()));
            for (k, v) in &lay.adapters {
                st.pending.insert(k.clone(), lay.take(k, v));
            }
        }
        drop(st);
        shard_layer(&lw, &self.cfg, &self.tp).with_context(|| format!("layer {i}"))
    }

    fn experts(
        &mut self,
        i: usize,
        ids: &[usize],
        _local: &FlowConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (gu, dn) = self.inner.experts(i, ids, &self.cfg)?;
        let (n, l, mi) = (ids.len(), self.cfg.moe.latent, self.cfg.moe.moe_inter);
        let inter = self.tp.shard(mi).context("expert width")?;
        Ok((
            shard_col_blocks_batched(&gu, n, l, &[mi, mi], &self.tp)?,
            shard_rows_batched(&dn, n, mi, l, inter),
        ))
    }

    fn embed(&mut self, tokens: &[u32], hidden: usize) -> Result<Vec<f32>> {
        self.inner.embed(tokens, hidden)
    }

    fn embed_table(&mut self) -> Result<Vec<f32>> {
        self.inner.embed_table()
    }

    fn head(&mut self, _local: &FlowConfig) -> Result<crate::source::HeadWeights> {
        // the head is whole on every rank
        self.inner.head(&self.cfg)
    }
}

/// Whole tensors from a streamed tensor-parallel run: `trained` / `shapes`
/// are this rank's (`StreamTrainer::trained`, its stage's shapes); `src` reads
/// the unsharded layers again, one at a time, to trace each layer's layout.
/// Params of no layer (head, embedding) are whole and pass through. A
/// collective: all ranks call it together.
pub fn merge_streamed(
    tp: &TpGroup,
    src: &mut dyn crate::source::WeightSource,
    cfg: &FlowConfig,
    spec: &crate::train::TrainSpec,
    seed: u64,
    trained: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<(HashMap<String, Vec<f32>>, HashMap<String, Vec<usize>>)> {
    let (mut out, mut out_shapes) = (HashMap::new(), HashMap::new());
    let mut rest: HashMap<&String, &Vec<f32>> = trained.iter().collect();
    for i in 0..src.num_layers() {
        let tag = format!("l{i}.");
        let of_layer = |k: &str| k.strip_prefix("lora.").unwrap_or(k).starts_with(&tag);
        if !trained.keys().any(|k| of_layer(k)) {
            continue; // nothing of this layer trained (e.g. `--layers N`)
        }
        let lw = src.layer(i, cfg)?;
        let lay = TpLayout::for_layer(tp, i, &lw, cfg, spec, seed)?;
        let mine: HashMap<String, Vec<f32>> = trained
            .iter()
            .filter(|(k, _)| lay.shapes.contains_key(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if mine.is_empty() {
            continue;
        }
        for k in mine.keys() {
            rest.remove(k);
        }
        let (p, s) = lay.merge(tp, &mine)?;
        out.extend(p);
        out_shapes.extend(s);
    }
    for (k, v) in rest {
        out.insert(k.clone(), v.clone());
        if let Some(s) = shapes.get(k) {
            out_shapes.insert(k.clone(), s.clone());
        }
    }
    Ok((out, out_shapes))
}

/// Turn sequence-parallel prefill on or off for the runner on this thread
/// (on by default): with it, a tensor-parallel MoE layer over at least as
/// many rows as ranks splits its rows across the group for the router, the
/// latent norm and up-projection and the shared experts (`run_moe_tp_seq` in
/// the runner); off, every rank computes those for every row.
pub fn set_seq_parallel(on: bool) {
    SEQ_PARALLEL.with(|c| c.set(on));
}

/// Whether a `rows`-row MoE layer on `tp` runs sequence parallel.
pub(crate) fn seq_parallel_rows(rows: usize, tp: &TpGroup) -> bool {
    SEQ_PARALLEL.with(Cell::get) && rows >= tp.world() as usize && tp.split_rows(rows).is_ok()
}

/// How many MoE layers this thread has run sequence parallel — to check
/// that a run took the path.
pub fn seq_parallel_layers() -> usize {
    SEQ_PARALLEL_RUNS.with(Cell::get)
}

pub(crate) fn count_seq_parallel_layer() {
    SEQ_PARALLEL_RUNS.with(|c| c.set(c.get() + 1));
}
