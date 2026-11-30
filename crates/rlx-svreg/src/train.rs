//! Training loop: windows sampled i.i.d. from fixed trajectories (as in every
//! experiment of the paper), fresh slice directions each step, Adam on the
//! encoder and AdamW on the predictor (Table 6).
//!
//! Beyond plain training, [`TrainOptions`] covers the paper's other
//! protocols: warm starts (`init`, for switching objectives, App. F), frozen
//! parameter groups (`frozen`, for the two-stage baseline), per-term loss
//! logging, and a probe callback for content acquired during training
//! (Fig. 5b, [`train_with`]).

use anyhow::{Result, bail};
use rlx_tensor::{Adam, AdamW, Device, Func, Groups, Lion, MuonAdamW};

use crate::model::{self, Target, WorldModel, WorldModelConfig};
use crate::rng::Rng;

/// One recorded trajectory: `len` observations and `len − 1` actions
/// (`act[t]` moves `obs[t]` to `obs[t+1]`), row-major.
#[derive(Clone, Debug)]
pub struct Trajectory {
    pub obs: Vec<f32>,
    pub act: Vec<f32>,
    pub obs_dim: usize,
    pub act_dim: usize,
}

impl Trajectory {
    pub fn len(&self) -> usize {
        self.obs.len() / self.obs_dim
    }

    pub fn is_empty(&self) -> bool {
        self.obs.is_empty()
    }

    fn check(&self) -> Result<()> {
        let t = self.len();
        if t * self.obs_dim != self.obs.len() {
            bail!("obs length is not a multiple of obs_dim");
        }
        if self.act_dim > 0 && self.act.len() != t.saturating_sub(1) * self.act_dim {
            bail!(
                "expected {} actions of size {}, got {} values",
                t.saturating_sub(1),
                self.act_dim,
                self.act.len()
            );
        }
        Ok(())
    }
}

/// Training settings.
#[derive(Clone, Debug)]
pub struct TrainOptions {
    pub steps: usize,
    pub batch: usize,
    /// Frames per window (≥ 2; ≥ 3 with straightening).
    pub window: usize,
    pub encoder_lr: f32,
    /// Predictor, gate, head and projector learning rate; Table 6 uses 5e-4
    /// with AdamW.
    pub predictor_lr: f32,
    pub seed: u64,
    pub device: Device,
    /// Log the weighted loss terms every `n` steps (stderr and
    /// [`Trained::terms`]).
    pub log_every: Option<usize>,
    /// Start from these parameters (matching names); the rest are freshly
    /// initialized. EMA targets start as copies of the online encoder.
    pub init: Option<Vec<(String, Vec<f32>)>>,
    /// Parameters whose names start with any of these prefixes are not
    /// trained (e.g. `"enc_"` to freeze the trunk).
    pub frozen: Vec<String>,
    /// Draw each batch as runs of this many windows from one group of
    /// trajectories (see [`TrainOptions::groups`]).
    pub group_windows: usize,
    /// Group of every trajectory, e.g. its subject (empty: ungrouped
    /// batches).
    pub groups: Vec<usize>,
    /// Give the runs of a batch to the groups in turn instead of drawing a
    /// group for each, so every batch holds every group in order (datasets).
    pub group_cycle: bool,
    /// Optimizer of the encoder (`enc_*`).
    pub encoder_optimizer: OptimizerKind,
    /// Optimizer of every other parameter.
    pub predictor_optimizer: OptimizerKind,
}

/// Optimizer of one part of the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptimizerKind {
    /// Adam on the encoder, AdamW on the rest (Table 6).
    #[default]
    Adam,
    /// `MuonAdamW`: Muon on the matrices, AdamW on the part's other
    /// parameters (no decay on the encoder).
    Muon,
    /// Lion at a third of the part's learning rate (its usual range).
    Lion,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            steps: 2000,
            batch: 32,
            window: 4,
            encoder_lr: 1e-3,
            predictor_lr: 5e-4,
            seed: 0,
            device: Device::Cpu,
            log_every: None,
            init: None,
            frozen: Vec::new(),
            group_windows: 1,
            groups: Vec::new(),
            group_cycle: false,
            encoder_optimizer: OptimizerKind::default(),
            predictor_optimizer: OptimizerKind::default(),
        }
    }
}

/// `encoder` for `enc_*` parameters, `predictor` for everything else.
pub fn optimizer(opts: &TrainOptions) -> Groups {
    let decay = AdamW::new(1.0).weight_decay;
    let lr = opts.predictor_lr;
    let groups = match opts.predictor_optimizer {
        OptimizerKind::Adam => Groups::new(AdamW::new(lr)),
        OptimizerKind::Muon => Groups::new(MuonAdamW::new(lr).with_weight_decay(decay)),
        OptimizerKind::Lion => Groups::new(Lion::new(lr / 3.0).with_weight_decay(decay)),
    };
    let encoder = |name: &str, _: &[usize]| name.starts_with("enc_");
    let lr = opts.encoder_lr;
    match opts.encoder_optimizer {
        OptimizerKind::Adam => groups.group(encoder, Adam::new(lr)),
        OptimizerKind::Muon => groups.group(encoder, MuonAdamW::new(lr)),
        OptimizerKind::Lion => groups.group(encoder, Lion::new(lr / 3.0).with_weight_decay(0.0)),
    }
}

/// Draws training windows uniformly over every valid start of every
/// trajectory.
pub struct WindowSampler<'a> {
    data: &'a [Trajectory],
    /// `(trajectory, start)` of every window.
    starts: Vec<(usize, usize)>,
    /// Indices into `starts` of each group, and windows per run.
    groups: Vec<Vec<usize>>,
    run: usize,
    cycle: bool,
    window: usize,
}

impl<'a> WindowSampler<'a> {
    pub fn new(data: &'a [Trajectory], window: usize) -> Result<Self> {
        let mut starts = Vec::new();
        for (i, tr) in data.iter().enumerate() {
            tr.check()?;
            if tr.len() >= window {
                starts.extend((0..=tr.len() - window).map(|s| (i, s)));
            }
        }
        if starts.is_empty() {
            bail!("no trajectory has {window} frames");
        }
        Ok(Self {
            data,
            starts,
            groups: Vec::new(),
            run: 1,
            cycle: false,
            window,
        })
    }

    /// Draw batches as runs of `run` windows, each run from one uniformly
    /// drawn group; `group[i]` is trajectory `i`'s.
    pub fn with_groups(mut self, group: &[usize], run: usize) -> Result<Self> {
        if group.len() != self.data.len() || run == 0 {
            bail!(
                "{} groups for {} trajectories",
                group.len(),
                self.data.len()
            );
        }
        let mut ids = group.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let at = |t: usize| ids.binary_search(&group[t]).expect("listed group");
        self.groups = vec![Vec::new(); ids.len()];
        for (k, (t, _)) in self.starts.iter().enumerate() {
            self.groups[at(*t)].push(k);
        }
        self.groups.retain(|g| !g.is_empty());
        self.run = run;
        Ok(self)
    }

    /// Give runs to the groups in turn (see [`TrainOptions::group_cycle`]).
    pub fn cycling(mut self, cycle: bool) -> Self {
        self.cycle = cycle;
        self
    }

    /// `(obs [batch·window, d], act [batch·(window−1), m])`.
    pub fn sample(&self, batch: usize, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
        let w = self.window;
        let mut obs = Vec::new();
        let mut act = Vec::new();
        let mut group = 0;
        for k in 0..batch {
            let (i, s) = if self.groups.is_empty() {
                self.starts[rng.below(self.starts.len())]
            } else {
                if k.is_multiple_of(self.run) {
                    group = if self.cycle {
                        k / self.run % self.groups.len()
                    } else {
                        rng.below(self.groups.len())
                    };
                }
                let g = &self.groups[group];
                self.starts[g[rng.below(g.len())]]
            };
            let tr = &self.data[i];
            obs.extend_from_slice(&tr.obs[s * tr.obs_dim..(s + w) * tr.obs_dim]);
            if tr.act_dim > 0 {
                act.extend_from_slice(&tr.act[s * tr.act_dim..(s + w - 1) * tr.act_dim]);
            }
        }
        (obs, act)
    }
}

/// Weighted loss terms at one step.
#[derive(Clone, Copy, Debug, Default)]
pub struct LossTerms {
    pub step: usize,
    pub prediction: f32,
    pub regularizer: f32,
    pub slowness: f32,
    pub curvature: f32,
}

/// Result of [`train`].
pub struct Trained {
    pub model: WorldModel,
    /// Loss at every step.
    pub losses: Vec<f32>,
    /// Loss terms at every `log_every` step.
    pub terms: Vec<LossTerms>,
}

/// Train a world model on `data`.
pub fn train(cfg: &WorldModelConfig, data: &[Trajectory], opts: &TrainOptions) -> Result<Trained> {
    train_with(cfg, data, opts, 0, |_, _| {})
}

/// [`train`], calling `probe(step, &model)` before the first step, every
/// `probe_every` steps after it (0 = never), and once at the end.
pub fn train_with(
    cfg: &WorldModelConfig,
    data: &[Trajectory],
    opts: &TrainOptions,
    probe_every: usize,
    mut probe: impl FnMut(usize, &WorldModel),
) -> Result<Trained> {
    cfg.check()?;
    for tr in data {
        if tr.obs_dim != cfg.obs_dim || tr.act_dim != cfg.act_dim {
            bail!(
                "trajectory is ({}, {}), model expects ({}, {})",
                tr.obs_dim,
                tr.act_dim,
                cfg.obs_dim,
                cfg.act_dim
            );
        }
    }
    if cfg.anchor > 0
        && !opts
            .init
            .iter()
            .flatten()
            .any(|(n, v)| n == "enc_anchor" && v.len() == cfg.obs_dim * cfg.anchor)
    {
        bail!("an anchored latent needs `enc_anchor` in TrainOptions::init");
    }
    let mut sampler = WindowSampler::new(data, opts.window)?;
    if !opts.groups.is_empty() {
        sampler = sampler
            .with_groups(&opts.groups, opts.group_windows)?
            .cycling(opts.group_cycle);
    }
    let mut f: Func = model::init(
        model::train_graph(cfg, opts.batch, opts.window),
        cfg,
        opts.seed,
    );
    if let Some(init) = &opts.init {
        let names = f.param_names();
        for (n, v) in init {
            if names.iter().any(|x| x == n) {
                f = f.with_param(n.clone(), v.clone());
            }
        }
        f = model::sync_target(f);
    }
    let wrt: Vec<String> = f
        .param_names()
        .into_iter()
        .filter(|n| {
            n != "enc_anchor"
                && !n.starts_with("tgt_")
                && !opts.frozen.iter().any(|p| n.starts_with(p))
        })
        .collect();
    let wrt_refs: Vec<&str> = wrt.iter().map(String::as_str).collect();
    let ema = match cfg.objective.target {
        Target::Ema { momentum } => Some(momentum),
        _ => None,
    };
    let terms_fn = opts
        .log_every
        .map(|_| model::terms_graph(cfg, opts.batch, opts.window));

    let mut opt = optimizer(opts);
    let mut rng = Rng::new(opts.seed.wrapping_add(0x5EED));
    let mut losses = Vec::with_capacity(opts.steps);
    let mut terms = Vec::new();
    for step in 0..opts.steps {
        if probe_every > 0 && step.is_multiple_of(probe_every) {
            probe(step, &finish(cfg, &f, data, opts.device));
        }
        let (obs, act) = sampler.sample(opts.batch, &mut rng);
        let dirs = cfg.directions().map(|k| rng.sphere_columns(cfg.free(), k));
        let mut feed: Vec<(&str, &[f32])> = vec![("obs", &obs)];
        if cfg.act_dim > 0 {
            feed.push(("act", &act));
        }
        if let Some(d) = &dirs {
            feed.push(("dirs", d));
        }
        if let (Some(every), Some(tf)) = (opts.log_every, &terms_fn)
            && (step.is_multiple_of(every) || step + 1 == opts.steps)
        {
            let mut tf = tf.clone();
            for n in tf.param_names() {
                if let Some(v) = f.param_binding(&n) {
                    tf = tf.with_param(n.clone(), v.to_vec());
                }
            }
            let out = tf.run_on(opts.device, &feed);
            let t = LossTerms {
                step,
                prediction: out[0][0],
                regularizer: out[1][0],
                slowness: out[2][0],
                curvature: out[3][0],
            };
            eprintln!(
                "step {step:>6}  pred {:.5}  reg {:.5}  slow {:.5}  curv {:.5}",
                t.prediction, t.regularizer, t.slowness, t.curvature
            );
            terms.push(t);
        }
        let (next, loss) = f.train_step_on(opts.device, &mut opt, &wrt_refs, &feed);
        f = next;
        if let Some(m) = ema {
            f = ema_update(f, m);
        }
        let l = loss[0];
        if !l.is_finite() {
            bail!("loss became {l} at step {step}");
        }
        losses.push(l);
    }
    let model = finish(cfg, &f, data, opts.device);
    if probe_every > 0 {
        probe(opts.steps, &model);
    }
    Ok(Trained {
        model,
        losses,
        terms,
    })
}

/// The model in `f`, with the whitening map of a hard-whitened encoder
/// measured on `data`.
fn finish(cfg: &WorldModelConfig, f: &Func, data: &[Trajectory], device: Device) -> WorldModel {
    let mut model = WorldModel::from_func(*cfg, f, device);
    if cfg.hard_whiten {
        let obs: Vec<f32> = data.iter().flat_map(|t| t.obs.iter().copied()).collect();
        model.calibrate(&obs);
    }
    model
}

/// `θ_tgt ← m·θ_tgt + (1 − m)·θ` for every `tgt_` parameter.
fn ema_update(mut f: Func, m: f32) -> Func {
    for n in f.param_names() {
        let Some(online) = n.strip_prefix("tgt_") else {
            continue;
        };
        let (Some(t), Some(o)) = (f.param_binding(&n), f.param_binding(online)) else {
            continue;
        };
        let v: Vec<f32> = t
            .iter()
            .zip(o)
            .map(|(t, o)| m * t + (1.0 - m) * o)
            .collect();
        f = f.with_param(n.clone(), v);
    }
    f
}

/// Map `f` over `items` on up to `threads` OS threads, preserving order.
/// Each training run builds and compiles its own graphs (the compile cache
/// is per thread), so runs on the CPU device are independent; use one thread
/// for GPU devices ([`default_threads`]).
pub fn par_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    if threads == 1 {
        return items.iter().map(&f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: std::sync::Mutex<Vec<Option<R>>> =
        std::sync::Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= items.len() {
                        break;
                    }
                    let r = f(&items[i]);
                    slots.lock().expect("par_map result lock")[i] = Some(r);
                }
            });
        }
    });
    slots
        .into_inner()
        .expect("par_map result lock")
        .into_iter()
        .map(|r| r.expect("par_map: every item ran"))
        .collect()
}

/// Worker threads for [`par_map`] on `device`: all cores on CPU, 1 on GPUs.
pub fn default_threads(device: Device) -> usize {
    if device == Device::Cpu {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_part_gets_its_optimizer() {
        use rlx_tensor::Optimizer;
        let g = [0.1f32, -0.2, 0.3, 0.4, 0.5, -0.6];
        let start = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let decay = AdamW::new(1e-2).weight_decay;
        let build = |kind, encoder: bool| -> Box<dyn Optimizer> {
            match (kind, encoder) {
                (OptimizerKind::Adam, true) => Box::new(Adam::new(1e-2)),
                (OptimizerKind::Adam, false) => Box::new(AdamW::new(1e-2)),
                (OptimizerKind::Muon, true) => Box::new(MuonAdamW::new(1e-2)),
                (OptimizerKind::Muon, false) => {
                    Box::new(MuonAdamW::new(1e-2).with_weight_decay(decay))
                }
                (OptimizerKind::Lion, e) => {
                    Box::new(Lion::new(1e-2 / 3.0).with_weight_decay(if e { 0.0 } else { decay }))
                }
            }
        };
        let kinds = [
            OptimizerKind::Adam,
            OptimizerKind::Muon,
            OptimizerKind::Lion,
        ];
        for enc in kinds {
            for pred in kinds {
                let opts = TrainOptions {
                    encoder_lr: 1e-2,
                    predictor_lr: 1e-2,
                    encoder_optimizer: enc,
                    predictor_optimizer: pred,
                    ..TrainOptions::default()
                };
                for (name, kind) in [("enc_w0", enc), ("pred_w0", pred), ("gate", pred)] {
                    for shape in [&[2usize, 3][..], &[6]] {
                        let (mut got, mut want) = (start, start);
                        optimizer(&opts).step(name, shape, &mut got, &g);
                        build(kind, name.starts_with("enc_")).step(name, shape, &mut want, &g);
                        assert_eq!(got, want, "{enc:?}/{pred:?} {name} {shape:?}");
                    }
                }
            }
        }
    }
}
