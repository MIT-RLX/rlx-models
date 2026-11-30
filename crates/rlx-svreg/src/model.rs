//! The action-conditioned JEPA world model and its training objective.
//!
//! An encoder maps an observation `o_t` to a latent `z_t`; a predictor maps
//! `(z_t, a_t)` to `ẑ_{t+1}`. The training loss on a batch of windows is
//!
//! ```text
//! L = mean_t ‖ẑ_{t+1} − target_{t+1}‖²          prediction
//!   + regularizer(z)                             SVReg / element-wise floor / VICReg / SIGReg-BN
//!   + β · slowness(slow channels of z)           Equation (2), Slow SVReg
//!   + w · curvature(z)                           SG + straightening baseline
//! ```
//!
//! [`Target`] picks the prediction target: the online latent itself (no
//! stop-gradient, the SVReg setting), the online latent behind a
//! stop-gradient, or a stop-gradient exponential-moving-average copy of the
//! encoder. The gated residual predictor (Equation (3)) replaces
//! `ẑ = f(z, a)` by `ẑ = z + c ⊙ f(z, a)`.
//!
//! The paper's visual models use a ResNet encoder and a block-causal ViT
//! predictor with a 3-frame history. Here the encoder is linear, an MLP or a
//! small strided CNN ([`Net::Cnn`]) and the predictor a linear map or MLP over
//! the last [`WorldModelConfig::history`] frames (1 by default, 3 as in the
//! paper).

use anyhow::{Result, bail};
use rlx_tensor::{Device, Func, GraphScope, Tensor, shape};
use serde::{Deserialize, Serialize};

use crate::loss;
use crate::rng::Rng;

/// Encoder or predictor body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Net {
    /// One matrix, no bias — the linear encoder `Φ(o) = W o` of Section 2.
    Linear,
    /// `Linear → GELU → Linear` with biases.
    Mlp { hidden: usize },
    /// Encoder only: observations are `[channels, height, width]` images
    /// (flattened row-major); three 3×3 stride-2 convolutions with GELU
    /// (`filters`, `2·filters`, `2·filters` channels), then a linear map to
    /// the latent. `height` and `width` must be multiples of 8.
    ///
    /// With `extra > 0` each observation is the image followed by `extra`
    /// more features (e.g. band powers next to a raw signal); they skip the
    /// convolutions and join the flattened conv features before the linear
    /// map.
    Cnn {
        channels: usize,
        height: usize,
        width: usize,
        filters: usize,
        #[serde(default)]
        extra: usize,
    },
    /// Encoder only: EEGNet (Lawhern et al. 2018) on `[channels, samples]`
    /// EEG frames (flattened row-major), laid out for 128 Hz input:
    ///
    /// 1. temporal convolution, `f1` filters of 63 samples (≈ 0.5 s),
    ///    "same" padding — learned band-pass filters;
    /// 2. depthwise spatial convolution across all `channels`, `depth`
    ///    filters per temporal filter, GELU, 1×4 average pooling;
    /// 3. separable convolution: depthwise 1×15, then pointwise to `f2`
    ///    maps, GELU, 1×8 average pooling;
    /// 4. a linear map to the latent from the `f2 · samples / 32` features
    ///    plus any `extra` trailing features of the observation.
    ///
    /// Batch norm and dropout are left out and ELU is GELU (RLX has no
    /// ELU); every convolution has a bias. `samples` must be a multiple
    /// of 32.
    EegNet {
        channels: usize,
        samples: usize,
        f1: usize,
        depth: usize,
        f2: usize,
        #[serde(default)]
        extra: usize,
    },
    /// Encoder only: per-channel then multi-channel modeling of
    /// `[channels, features]` observations (flattened row-major, e.g. each
    /// channel's band powers or samples), plus `extra` trailing features.
    ///
    /// 1. per channel: one MLP shared by every channel, `features → hidden →
    ///    embed` (GELU after both layers). The same weights see every channel,
    ///    so each channel is a training example and the number of channels
    ///    (or ICA components appended as channels) only sizes step 2;
    /// 2. multi-channel: the `channels · embed` embeddings (and the extras)
    ///    mixed by one linear map into the latent.
    PerChannel {
        channels: usize,
        features: usize,
        hidden: usize,
        embed: usize,
        #[serde(default)]
        extra: usize,
    },
    /// Encoder only: multi-channel modeling by self-attention across
    /// channels. Observations are `[channels, features]` (e.g. each channel's
    /// latent from a separately trained channel encoder), plus `extra`
    /// trailing features.
    ///
    /// 1. tokens: each channel's features through one shared linear map to
    ///    `dim`, plus a learned embedding of the channel's identity;
    /// 2. one pre-norm block: single-head self-attention over the channels
    ///    and an MLP (`dim → 2·dim → dim`, GELU), each with a residual;
    /// 3. the mean over channels (or, with `flatten`, every channel's token
    ///    in order, which keeps contrasts between channels) and the extras,
    ///    mapped linearly to the latent.
    ChannelAttention {
        channels: usize,
        features: usize,
        dim: usize,
        #[serde(default)]
        extra: usize,
        #[serde(default)]
        flatten: bool,
    },
}

/// [`Net::PerChannel`] body: shared per-channel MLP, then a cross-channel
/// linear mix.
fn per_channel(s: &mut GraphScope, cfg: &WorldModelConfig, obs: &Tensor, p: &str) -> Tensor {
    let Net::PerChannel {
        channels: c,
        features: d,
        hidden,
        embed,
        extra,
    } = cfg.encoder
    else {
        unreachable!()
    };
    let n = obs.dims()[0];
    let x = if extra > 0 {
        obs.narrow(1, 0, c * d)
    } else {
        obs.clone()
    };
    let x = x.reshape(vec![(n * c) as i64, d as i64]);
    let h = affine(
        s,
        &x,
        &format!("{p}enc_pc_w0"),
        &format!("{p}enc_pc_b0"),
        d,
        hidden,
    )
    .gelu();
    let e = affine(
        s,
        &h,
        &format!("{p}enc_pc_w1"),
        &format!("{p}enc_pc_b1"),
        hidden,
        embed,
    )
    .gelu();
    let mut e = e.reshape(vec![n as i64, (c * embed) as i64]);
    if extra > 0 {
        e = rlx_tensor::cat(&[&e, &obs.narrow(1, c * d, extra)], 1);
    }
    affine(
        s,
        &e,
        &format!("{p}enc_wo"),
        &format!("{p}enc_bo"),
        c * embed + extra,
        cfg.latent,
    )
}

/// [`Net::ChannelAttention`] body.
fn channel_attention(s: &mut GraphScope, cfg: &WorldModelConfig, obs: &Tensor, p: &str) -> Tensor {
    let Net::ChannelAttention {
        channels: c,
        features: f,
        dim: d,
        extra,
        flatten,
    } = cfg.encoder
    else {
        unreachable!()
    };
    let n = obs.dims()[0];
    let (ni, ci, di) = (n as i64, c as i64, d as i64);
    let x = if extra > 0 {
        obs.narrow(1, 0, c * f)
    } else {
        obs.clone()
    };
    let x = x.reshape(vec![ni * ci, f as i64]);
    let lin = |s: &mut GraphScope, t: &Tensor, name: &str, a: usize, b: usize| {
        affine(
            s,
            t,
            &format!("{p}enc_ca_{name}_w"),
            &format!("{p}enc_ca_{name}_b"),
            a,
            b,
        )
    };
    let emb = s.param(format!("{p}enc_ca_chan"), shape![c, d]);
    let tok = &lin(s, &x, "in", f, d).reshape(vec![ni, ci, di]) + &emb.reshape(vec![1, ci, di]);
    let norm = |s: &mut GraphScope, t: &Tensor, name: &str| {
        let g = s.param(format!("{p}enc_ca_{name}_ln_g"), shape![d]);
        let b = s.param(format!("{p}enc_ca_{name}_ln_b"), shape![d]);
        t.layer_norm(&g, &b, 1e-5)
    };
    let flat = |t: &Tensor| t.reshape(vec![ni * ci, di]);
    let back = |t: &Tensor| t.reshape(vec![ni, ci, di]);
    // Self-attention across channels.
    let h = flat(&norm(s, &tok, "a"));
    let (q, k, v) = (
        back(&lin(s, &h, "q", d, d)),
        back(&lin(s, &h, "k", d, d)),
        back(&lin(s, &h, "v", d, d)),
    );
    let att = (&q.matmul_t(&k) * (1.0 / (d as f64).sqrt())).softmax(2);
    let o = back(&lin(s, &flat(&att.matmul(&v)), "o", d, d));
    let t = &tok + &o;
    // MLP.
    let h = flat(&norm(s, &t, "m"));
    let m1 = lin(s, &h, "m1", d, 2 * d).gelu();
    let m = lin(s, &m1, "m2", 2 * d, d);
    let t = &t + &back(&m);
    let (mut pooled, width) = if flatten {
        (t.reshape(vec![ni, ci * di]), c * d)
    } else {
        (t.mean([1], false), d)
    };
    if extra > 0 {
        pooled = rlx_tensor::cat(&[&pooled, &obs.narrow(1, c * f, extra)], 1);
    }
    affine(
        s,
        &pooled,
        &format!("{p}enc_wo"),
        &format!("{p}enc_bo"),
        width + extra,
        cfg.latent,
    )
}

/// EEGNet's temporal kernel (samples) and separable kernel.
const EEGNET_TEMPORAL: usize = 63;
const EEGNET_SEPARABLE: usize = 15;

/// Anti-collapse term applied to every latent of the batch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Regularizer {
    None,
    /// SVReg, Equation (1), with `directions` fresh random slices per step.
    ///
    /// `two_sided` penalizes `(1 − std)²` instead of `max(0, 1 − std)²`
    /// on every slice: a slice may then be neither narrower nor wider than
    /// 1, so no direction can carry most of the variance (the one-sided
    /// floor lets one direction grow while the rest sit at 1, which leaves
    /// an effective dimension near 1).
    Sliced {
        lambda: f32,
        directions: usize,
        #[serde(default)]
        two_sided: bool,
    },
    /// The element-wise floor (SVReg on the coordinate axes; Section 5.6).
    AxisFloor {
        lambda: f32,
    },
    /// VICReg variance + covariance.
    Vicreg {
        lambda: f32,
    },
    /// SIGReg (Epps–Pulley Gaussianity along `directions` random slices)
    /// after a BatchNorm MLP projector, as in LeWM. `per_frame` computes the
    /// statistics over the batch separately for each frame of the window
    /// (LeWM); otherwise they are pooled over batch and time (LeJEPA).
    /// The latent itself, projected on `directions` fresh random slices, is
    /// pulled toward `shape` by the Epps–Pulley statistic (no projector;
    /// `Shape::Gaussian` is SIGReg applied to the encoder output).
    SlicedShape {
        lambda: f32,
        directions: usize,
        shape: crate::loss::Shape,
    },
    SigregBn {
        lambda: f32,
        directions: usize,
        per_frame: bool,
    },
}

/// The slow channels of Slow SVReg: the last `channels` latent dimensions,
/// weighted by `beta`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Slowness {
    pub channels: usize,
    pub beta: f32,
}

/// Variance asked of given latent dimensions (those after the anchored
/// block, see [`WorldModelConfig::anchor`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VarianceTarget {
    /// First of the `count` dimensions.
    pub first: usize,
    pub count: usize,
    /// Standard deviations `∝ (j + 1)^{−decay}` over the dimensions, scaled
    /// to mean variance 1 (0: all equal to 1).
    pub decay: f32,
    pub weight: f32,
    pub kind: VarianceKind,
}

/// How a [`VarianceTarget`] is enforced.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum VarianceKind {
    /// [`loss::axis_floor`]: at least the target on each dimension.
    Floor { decorrelate: bool },
    /// [`loss::target_covariance`] over every frame.
    Covariance,
    /// [`loss::target_covariance`] of the window means, plus `within` ×
    /// [`loss::within_window`].
    WindowCovariance { within: f32 },
    /// [`loss::grouped_covariance`] within runs of `windows` windows of the
    /// batch, plus `variance` × [`loss::group_variance`]; pair it with
    /// [`TrainOptions::groups`](crate::TrainOptions::groups) so a run comes
    /// from one group.
    GroupCovariance { windows: usize, variance: f32 },
    /// [`loss::domain_whitening`] of the batch's runs of `windows` windows,
    /// one per dataset (see [`TrainOptions::group_cycle`](crate::TrainOptions::group_cycle)).
    Domains { windows: usize },
    /// [`loss::split_whitening`]: `private` dimensions per dataset, then the
    /// shared ones.
    SplitDomains { windows: usize, private: usize },
    /// [`loss::target_covariance`] over the whole batch plus
    /// [`loss::moment_match`] between the datasets.
    MatchedDomains { windows: usize },
}

impl VarianceTarget {
    /// The target standard deviations.
    pub fn stds(&self) -> Vec<f64> {
        let v: Vec<f64> = (0..self.count)
            .map(|j| (j as f64 + 1.0).powf(-f64::from(self.decay)))
            .collect();
        let m = (v.iter().map(|x| x * x).sum::<f64>() / self.count as f64).sqrt();
        v.iter().map(|x| x / m).collect()
    }
}

/// What the predictor is trained to match.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Target {
    /// The online latent, with gradient — no stop-gradient.
    Online,
    /// The online latent behind a stop-gradient (SimSiam-style).
    StopGradient,
    /// A stop-gradient copy of the encoder updated as
    /// `θ_tgt ← m·θ_tgt + (1 − m)·θ` after every step (BYOL / I-JEPA style).
    Ema { momentum: f32 },
}

impl Target {
    pub fn stops_gradient(self) -> bool {
        !matches!(self, Target::Online)
    }
}

/// Default number of random slice directions. The paper does not state its
/// count; 64 slices keep the Monte-Carlo estimate of Equation (1) tight for
/// the latent sizes used here (≤ 128).
pub const DEFAULT_DIRECTIONS: usize = 64;

/// Default initial gate of the gated residual predictor (`c₀`, Table 6).
pub const DEFAULT_GATE_INIT: f32 = 0.1;

/// A complete training objective. Build one with the named constructors
/// ([`Objective::svreg`], [`Objective::slow_svreg`], …) and adjust fields for
/// ablations — every combination in Tables 3 and 4 is a field change.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Objective {
    pub target: Target,
    pub regularizer: Regularizer,
    pub slowness: Option<Slowness>,
    /// Gated residual predictor with this initial gate `c₀`.
    pub gated_residual: Option<f32>,
    /// Weight of the straightening curvature penalty (0 = off).
    pub straightening: f32,
    /// Weight of the whitening term `‖C − I‖²_F / r` on the latent's
    /// covariance (0 = off; see [`loss::whitening`]). Random-slice floors
    /// can be met by one direction of variance ≈ r; this term holds every
    /// direction at unit variance and decorrelated, so the latent keeps its
    /// dimensions.
    #[serde(default)]
    pub whiten: f32,
    /// Variance asked of given latent dimensions.
    #[serde(default)]
    pub variance: Option<VarianceTarget>,
    /// Weight of [`loss::cross_correlation`] between the anchored block and
    /// the rest of the latent (0 = off).
    #[serde(default)]
    pub cross: f32,
}

impl Objective {
    /// Stop-gradient target, no regularizer.
    pub fn sg() -> Self {
        Self {
            target: Target::StopGradient,
            regularizer: Regularizer::None,
            slowness: None,
            gated_residual: None,
            straightening: 0.0,
            whiten: 0.0,
            variance: None,
            cross: 0.0,
        }
    }

    /// The same objective with `target` on the latent's variance.
    pub fn with_variance(mut self, target: VarianceTarget) -> Self {
        self.variance = Some(target);
        self
    }

    /// The same objective with the cross-correlation term at weight `w`.
    pub fn with_cross(mut self, w: f32) -> Self {
        self.cross = w;
        self
    }

    /// The same objective plus the whitening term at weight `w`.
    pub fn with_whitening(mut self, w: f32) -> Self {
        self.whiten = w;
        self
    }

    /// EMA target encoder with momentum `m`, no regularizer.
    pub fn sg_ema(momentum: f32) -> Self {
        Self {
            target: Target::Ema { momentum },
            ..Self::sg()
        }
    }

    /// SG plus the curvature penalty of Equation (6).
    pub fn sg_straightening(weight: f32) -> Self {
        Self {
            straightening: weight,
            ..Self::sg()
        }
    }

    /// SG plus SVReg.
    pub fn sg_svreg(lambda: f32) -> Self {
        Self {
            regularizer: Regularizer::Sliced {
                lambda,
                directions: DEFAULT_DIRECTIONS,
                two_sided: false,
            },
            ..Self::sg()
        }
    }

    /// SVReg without stop-gradient.
    pub fn svreg(lambda: f32) -> Self {
        Self {
            target: Target::Online,
            ..Self::sg_svreg(lambda)
        }
    }

    /// Slow SVReg: SVReg + `channels` slow channels with weight `1/λ` (Table 6)
    /// + the gated residual predictor at `c₀ = 0.1`.
    pub fn slow_svreg(lambda: f32, channels: usize) -> Self {
        Self {
            slowness: Some(Slowness {
                channels,
                beta: 1.0 / lambda,
            }),
            gated_residual: Some(DEFAULT_GATE_INIT),
            ..Self::svreg(lambda)
        }
    }

    /// SVReg with the two-sided slice penalty (see [`Regularizer::Sliced`]),
    /// without stop-gradient.
    pub fn iso_svreg(lambda: f32) -> Self {
        let mut o = Self::svreg(lambda);
        if let Regularizer::Sliced { two_sided, .. } = &mut o.regularizer {
            *two_sided = true;
        }
        o
    }

    /// Slow SVReg with the two-sided slice penalty.
    pub fn slow_iso_svreg(lambda: f32, channels: usize) -> Self {
        Self {
            slowness: Some(Slowness {
                channels,
                beta: 1.0 / lambda,
            }),
            gated_residual: Some(DEFAULT_GATE_INIT),
            ..Self::iso_svreg(lambda)
        }
    }

    /// The latent pulled toward `shape` along random slices, without
    /// stop-gradient.
    pub fn shaped(lambda: f32, shape: crate::loss::Shape) -> Self {
        Self {
            target: Target::Online,
            regularizer: Regularizer::SlicedShape {
                lambda,
                directions: DEFAULT_DIRECTIONS,
                shape,
            },
            ..Self::sg()
        }
    }

    /// [`Objective::shaped`] with Slow SVReg's slow channels and gated
    /// residual predictor.
    pub fn slow_shaped(lambda: f32, shape: crate::loss::Shape, channels: usize) -> Self {
        Self {
            slowness: Some(Slowness {
                channels,
                beta: 1.0 / lambda,
            }),
            gated_residual: Some(DEFAULT_GATE_INIT),
            ..Self::shaped(lambda, shape)
        }
    }

    /// VICReg (variance + covariance) without stop-gradient.
    pub fn vicreg(lambda: f32) -> Self {
        Self {
            target: Target::Online,
            regularizer: Regularizer::Vicreg { lambda },
            ..Self::sg()
        }
    }

    /// SIGReg after a BatchNorm MLP projector, without stop-gradient.
    pub fn sigreg_bn(lambda: f32, per_frame: bool) -> Self {
        Self {
            target: Target::Online,
            regularizer: Regularizer::SigregBn {
                lambda,
                directions: DEFAULT_DIRECTIONS,
                per_frame,
            },
            ..Self::sg()
        }
    }

    /// The main regularization weight (λ, or the straightening weight for
    /// `SG + straightening`), for sweeps.
    pub fn weight(&self) -> Option<f32> {
        match self.regularizer {
            Regularizer::Sliced { lambda, .. }
            | Regularizer::AxisFloor { lambda }
            | Regularizer::Vicreg { lambda }
            | Regularizer::SlicedShape { lambda, .. }
            | Regularizer::SigregBn { lambda, .. } => Some(lambda),
            Regularizer::None if self.straightening > 0.0 => Some(self.straightening),
            Regularizer::None => None,
        }
    }

    /// The same objective at weight `w` (see [`Objective::weight`]). For Slow
    /// SVReg the slowness weight follows as `1/λ`.
    pub fn with_weight(mut self, w: f32) -> Self {
        match &mut self.regularizer {
            Regularizer::Sliced { lambda, .. }
            | Regularizer::AxisFloor { lambda }
            | Regularizer::Vicreg { lambda }
            | Regularizer::SlicedShape { lambda, .. }
            | Regularizer::SigregBn { lambda, .. } => *lambda = w,
            Regularizer::None => self.straightening = w,
        }
        if let Some(s) = &mut self.slowness {
            s.beta = 1.0 / w;
        }
        self
    }

    /// Short label for tables.
    pub fn label(&self) -> String {
        let sg = self.target.stops_gradient();
        let ema = matches!(self.target, Target::Ema { .. });
        let mut s = match self.regularizer {
            Regularizer::None if sg && self.straightening > 0.0 => "SG + straightening".into(),
            Regularizer::None if ema => "SG (EMA)".into(),
            Regularizer::None if sg => "SG".to_string(),
            Regularizer::Sliced { two_sided, .. } if sg => if two_sided {
                "SG + Iso SVReg"
            } else {
                "SG + SVReg"
            }
            .into(),
            Regularizer::Sliced { two_sided, .. } => {
                let name = if two_sided { "Iso SVReg" } else { "SVReg" };
                if self.slowness.is_some() && self.gated_residual.is_some() {
                    return format!("Slow {name}");
                }
                name.into()
            }
            Regularizer::AxisFloor { .. } => "element-wise floor".into(),
            Regularizer::Vicreg { .. } => "VICReg".into(),
            Regularizer::SigregBn { .. } => "SIGReg-BN".into(),
            Regularizer::SlicedShape { shape, .. } => {
                let base = format!("{} slices", shape.name());
                if self.slowness.is_some() && self.gated_residual.is_some() {
                    return format!("Slow {base}");
                }
                base
            }
            Regularizer::None => "no SG, no regularizer".into(),
        };
        if self.slowness.is_some() {
            s.push_str(" + slow");
        }
        if self.gated_residual.is_some() {
            s.push_str(" + GR");
        }
        if self.whiten > 0.0 {
            s.push_str(" + whitening");
        }
        s
    }
}

/// Shapes and objective of one world model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldModelConfig {
    pub obs_dim: usize,
    /// 0 for action-free dynamics.
    pub act_dim: usize,
    pub latent: usize,
    pub encoder: Net,
    pub predictor: Net,
    pub objective: Objective,
    /// A `Linear → GELU → Linear` head of this width on the encoder output
    /// (parameters `head_*`). The two-stage baseline freezes the trunk and
    /// trains only the head and predictor.
    pub head: Option<usize>,
    /// Frames of history the predictor sees: it maps the last `history`
    /// latents and actions (concatenated, oldest first) to the next latent.
    /// The paper's predictor uses 3; 1 is the Markov predictor.
    #[serde(default = "one")]
    pub history: usize,
    /// The first `anchor` latent dimensions are a fixed linear map of the
    /// observation (`enc_anchor [obs_dim, anchor]`, set through
    /// [`TrainOptions::init`](crate::TrainOptions::init) and never trained);
    /// the encoder fills the rest, and the regularizers see only the rest.
    #[serde(default)]
    pub anchor: usize,
    /// Add the anchor to the encoder output instead (`z = anchorᵀx + f(x)`,
    /// `anchor` = `latent`, `f` starting at zero); the regularizers see all
    /// of the latent.
    #[serde(default)]
    pub anchor_residual: bool,
    /// Whiten the encoder output: with each batch's statistics while
    /// training ([`loss::batch_whiten`]), with the training data's
    /// (`norm_mu`, `norm_w`) afterwards.
    #[serde(default)]
    pub hard_whiten: bool,
}

fn one() -> usize {
    1
}

impl WorldModelConfig {
    /// Config with no encoder head.
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        latent: usize,
        encoder: Net,
        predictor: Net,
        objective: Objective,
    ) -> Self {
        Self {
            obs_dim,
            act_dim,
            latent,
            encoder,
            predictor,
            objective,
            head: None,
            history: 1,
            anchor: 0,
            anchor_residual: false,
            hard_whiten: false,
        }
    }

    pub fn check(&self) -> Result<()> {
        if self.obs_dim == 0 || self.latent == 0 {
            bail!("obs_dim and latent must be positive");
        }
        if self.history == 0 {
            bail!("history must be at least 1");
        }
        if self.anchor_residual && self.anchor != self.latent {
            bail!("a residual anchor needs anchor = latent ({})", self.latent);
        }
        if !self.anchor_residual && self.anchor >= self.latent {
            bail!("anchor {} must be below {}", self.anchor, self.latent);
        }
        if self.head.is_some() && (self.anchor > 0 || self.hard_whiten) {
            bail!("an encoder head cannot be combined with an anchor or hard whitening");
        }
        if self.hard_whiten && self.anchor > 0 {
            bail!("hard whitening works without an anchor");
        }
        if self.objective.cross > 0.0 && (self.anchor == 0 || self.anchor_residual) {
            bail!("the cross term needs an anchored block");
        }
        if let Some(v) = self.objective.variance
            && (v.count == 0 || v.first + v.count > self.free())
        {
            bail!(
                "variance target on {}..{} of {} dimensions",
                v.first,
                v.first + v.count,
                self.free()
            );
        }
        if let Some(v) = self.objective.variance
            && let VarianceKind::SplitDomains { private, .. } = v.kind
            && (private == 0 || 2 * private >= v.count)
        {
            bail!("{private} private dimensions per dataset leave none shared");
        }
        if let Some(s) = self.objective.slowness
            && (s.channels == 0 || s.channels > self.free())
        {
            bail!(
                "slow channels {} must be in 1..={}",
                s.channels,
                self.latent
            );
        }
        if let Some(0) = self.directions() {
            bail!("sliced regularizers need at least one direction");
        }
        if let Net::Cnn {
            channels,
            height,
            width,
            filters,
            extra,
        } = self.encoder
        {
            if channels * height * width + extra != self.obs_dim {
                bail!(
                    "CNN input {channels}×{height}×{width} + {extra} ≠ obs_dim {}",
                    self.obs_dim
                );
            }
            if height % 8 != 0 || width % 8 != 0 || filters == 0 {
                bail!("CNN needs height and width divisible by 8 and filters > 0");
            }
        }
        if let Net::EegNet {
            channels,
            samples,
            f1,
            depth,
            f2,
            extra,
        } = self.encoder
        {
            if channels * samples + extra != self.obs_dim {
                bail!(
                    "EEGNet input {channels}×{samples} + {extra} ≠ obs_dim {}",
                    self.obs_dim
                );
            }
            if samples % 32 != 0 || f1 == 0 || depth == 0 || f2 == 0 {
                bail!("EEGNet needs samples divisible by 32 and f1, depth, f2 > 0");
            }
        }
        if let Net::PerChannel {
            channels,
            features,
            hidden,
            embed,
            extra,
        } = self.encoder
        {
            if channels * features + extra != self.obs_dim {
                bail!(
                    "per-channel input {channels}×{features} + {extra} ≠ obs_dim {}",
                    self.obs_dim
                );
            }
            if channels == 0 || features == 0 || hidden == 0 || embed == 0 {
                bail!("per-channel encoder needs non-zero sizes");
            }
        }
        if let Net::ChannelAttention {
            channels,
            features,
            dim,
            extra,
            ..
        } = self.encoder
        {
            if channels * features + extra != self.obs_dim {
                bail!(
                    "channel-attention input {channels}×{features} + {extra} ≠ obs_dim {}",
                    self.obs_dim
                );
            }
            if channels == 0 || features == 0 || dim == 0 {
                bail!("channel-attention encoder needs non-zero sizes");
            }
        }
        if matches!(
            self.predictor,
            Net::Cnn { .. }
                | Net::EegNet { .. }
                | Net::PerChannel { .. }
                | Net::ChannelAttention { .. }
        ) {
            bail!("the predictor must be Linear or an MLP");
        }
        Ok(())
    }

    /// Latent dimensions the encoder fills (all but the anchored block).
    pub fn free(&self) -> usize {
        if self.anchor_residual {
            self.latent
        } else {
            self.latent - self.anchor
        }
    }

    /// Slice directions the training graph expects as its `dirs` input.
    pub fn directions(&self) -> Option<usize> {
        match self.objective.regularizer {
            Regularizer::Sliced { directions, .. }
            | Regularizer::SigregBn { directions, .. }
            | Regularizer::SlicedShape { directions, .. } => Some(directions),
            _ => None,
        }
    }
}

/// `x [n, a] · w [a, b] + bias`.
fn affine(s: &mut GraphScope, x: &Tensor, w: &str, b: &str, a: usize, out: usize) -> Tensor {
    let w = s.param(w, shape![a, out]);
    let b = s.param(b, shape![out]);
    &x.matmul(&w) + &b
}

/// `conv3x3/2 + bias → GELU` on `[n, cin, h, w]`.
fn conv_block(s: &mut GraphScope, x: &Tensor, name: &str, cin: usize, cout: usize) -> Tensor {
    let w = s.param(format!("{name}_w"), shape![cout, cin, 3, 3]);
    let b = s.param(format!("{name}_b"), shape![cout]);
    let y = x.conv2d(&w, [3, 3], [2, 2], [1, 1], [1, 1], 1);
    (&y + &b.reshape(vec![1, cout as i64, 1, 1])).gelu()
}

/// [`Net::EegNet`] body: `obs [n, channels·samples + extra]` → `[n, latent]`.
fn eegnet(s: &mut GraphScope, cfg: &WorldModelConfig, obs: &Tensor, p: &str) -> Tensor {
    let Net::EegNet {
        channels: c,
        samples: t,
        f1,
        depth,
        f2,
        extra,
    } = cfg.encoder
    else {
        unreachable!()
    };
    let n = obs.dims()[0];
    let f = f1 * depth;
    let conv =
        |s: &mut GraphScope, x: &Tensor, name: &str, w: [usize; 4], pad: [usize; 2], groups| {
            let wt = s.param(format!("{p}{name}_w"), shape![w[0], w[1], w[2], w[3]]);
            let b = s.param(format!("{p}{name}_b"), shape![w[0]]);
            let y = x.conv2d(&wt, [w[2], w[3]], [1, 1], pad, [1, 1], groups);
            &y + &b.reshape(vec![1, w[0] as i64, 1, 1])
        };
    let img = if extra > 0 {
        obs.narrow(1, 0, c * t)
    } else {
        obs.clone()
    };
    let x = img.reshape(vec![n as i64, 1, c as i64, t as i64]);
    let k = EEGNET_TEMPORAL;
    // 1. Temporal filters: [n, f1, c, t].
    let x = conv(s, &x, "enc_t", [f1, 1, 1, k], [0, k / 2], 1);
    // 2. Depthwise spatial: [n, f, 1, t] → pool → [n, f, 1, t/4].
    let x = conv(s, &x, "enc_s", [f, 1, c, 1], [0, 0], f1).gelu();
    let x = x.avg_pool2d([1, 4], [1, 4], [0, 0]);
    // 3. Separable: depthwise 1×15, pointwise → [n, f2, 1, t/4] → [n, f2, 1, t/32].
    let ks = EEGNET_SEPARABLE;
    let x = conv(s, &x, "enc_d", [f, 1, 1, ks], [0, ks / 2], f);
    let x = conv(s, &x, "enc_p", [f2, f, 1, 1], [0, 0], 1).gelu();
    let x = x.avg_pool2d([1, 8], [1, 8], [0, 0]);
    let flat = f2 * (t / 32);
    let mut x = x.reshape(vec![n as i64, flat as i64]);
    if extra > 0 {
        x = rlx_tensor::cat(&[&x, &obs.narrow(1, c * t, extra)], 1);
    }
    affine(
        s,
        &x,
        &format!("{p}enc_wo"),
        &format!("{p}enc_bo"),
        flat + extra,
        cfg.latent,
    )
}

/// Encoder with parameter names prefixed by `p` (`""` online, `"tgt_"` EMA):
/// the network, then the anchored block or the whitening map. `training`
/// whitens with the batch's statistics.
fn encode(
    s: &mut GraphScope,
    cfg: &WorldModelConfig,
    obs: &Tensor,
    p: &str,
    training: bool,
) -> Tensor {
    let inner = WorldModelConfig {
        latent: cfg.free(),
        ..*cfg
    };
    let z = network(s, &inner, obs, p);
    if cfg.anchor > 0 {
        let a = s.param(format!("{p}enc_anchor"), shape![cfg.obs_dim, cfg.anchor]);
        let a = obs.matmul(&a);
        return if cfg.anchor_residual {
            &a + &z
        } else {
            rlx_tensor::cat(&[&a, &z], 1)
        };
    }
    match (cfg.hard_whiten, training) {
        (false, _) => z,
        (true, true) => loss::batch_whiten(s, &z),
        (true, false) => {
            let mu = s.param("norm_mu", shape![cfg.latent]);
            let w = s.param("norm_w", shape![cfg.latent, cfg.latent]);
            (&z - &mu).matmul(&w)
        }
    }
}

/// The encoder network (and head).
fn network(s: &mut GraphScope, cfg: &WorldModelConfig, obs: &Tensor, p: &str) -> Tensor {
    let (d, r) = (cfg.obs_dim, cfg.latent);
    let n = obs.dims()[0];
    let z = match cfg.encoder {
        Net::EegNet { .. } | Net::PerChannel { .. } | Net::ChannelAttention { .. } => None,
        Net::Linear => Some(obs.matmul(&s.param(format!("{p}enc_w"), shape![d, r]))),
        Net::Mlp { hidden } => {
            let h = affine(
                s,
                obs,
                &format!("{p}enc_w0"),
                &format!("{p}enc_b0"),
                d,
                hidden,
            )
            .gelu();
            Some(affine(
                s,
                &h,
                &format!("{p}enc_w1"),
                &format!("{p}enc_b1"),
                hidden,
                r,
            ))
        }
        Net::Cnn {
            channels,
            height,
            width,
            filters,
            extra,
        } => {
            let image = channels * height * width;
            let img = if extra > 0 {
                obs.narrow(1, 0, image)
            } else {
                obs.clone()
            };
            let x = img.reshape(vec![n as i64, channels as i64, height as i64, width as i64]);
            let x = conv_block(s, &x, &format!("{p}enc_c0"), channels, filters);
            let x = conv_block(s, &x, &format!("{p}enc_c1"), filters, 2 * filters);
            let x = conv_block(s, &x, &format!("{p}enc_c2"), 2 * filters, 2 * filters);
            let flat = 2 * filters * (height / 8) * (width / 8);
            let mut x = x.reshape(vec![n as i64, flat as i64]);
            if extra > 0 {
                x = rlx_tensor::cat(&[&x, &obs.narrow(1, image, extra)], 1);
            }
            Some(affine(
                s,
                &x,
                &format!("{p}enc_wo"),
                &format!("{p}enc_bo"),
                flat + extra,
                r,
            ))
        }
    };
    let z = z.unwrap_or_else(|| match cfg.encoder {
        Net::PerChannel { .. } => per_channel(s, cfg, obs, p),
        Net::ChannelAttention { .. } => channel_attention(s, cfg, obs, p),
        _ => eegnet(s, cfg, obs, p),
    });
    match cfg.head {
        None => z,
        Some(h) => {
            let a = affine(s, &z, &format!("{p}head_w0"), &format!("{p}head_b0"), r, h).gelu();
            affine(s, &a, &format!("{p}head_w1"), &format!("{p}head_b1"), h, r)
        }
    }
}

/// `zh [n, history·latent]` (oldest first), `ah [n, history·act_dim]` →
/// `ẑ [n, latent]`. The gated residual adds the change to the newest latent.
fn predict(s: &mut GraphScope, cfg: &WorldModelConfig, zh: &Tensor, ah: Option<&Tensor>) -> Tensor {
    let (r, m, h) = (cfg.latent, cfg.act_dim, cfg.history);
    let f = match cfg.predictor {
        Net::Linear => {
            let mut f = zh.matmul(&s.param("pred_a", shape![h * r, r]));
            if let Some(a) = ah {
                f = &f + &a.matmul(&s.param("pred_b", shape![h * m, r]));
            }
            f
        }
        Net::Mlp { hidden }
        | Net::Cnn {
            filters: hidden, ..
        }
        | Net::EegNet { f2: hidden, .. }
        | Net::PerChannel { hidden, .. }
        | Net::ChannelAttention { dim: hidden, .. } => {
            let mut x = affine(s, zh, "pred_w0", "pred_b0", h * r, hidden);
            if let Some(a) = ah {
                x = &x + &a.matmul(&s.param("pred_w0a", shape![h * m, hidden]));
            }
            affine(s, &x.gelu(), "pred_w1", "pred_b1", hidden, r)
        }
    };
    match cfg.objective.gated_residual {
        Some(_) => {
            let z = if h == 1 {
                zh.clone()
            } else {
                zh.narrow(1, (h - 1) * r, r)
            };
            &z + &(&s.param("pred_gate", shape![r]) * &f)
        }
        None => f,
    }
}

/// Stack `history` consecutive frames of `x [batch, frames, k]` starting at
/// offsets `0..history`, `count` predictions each → `[batch·count, history·k]`
/// (oldest first).
fn history_rows(x: &Tensor, history: usize, count: usize) -> Tensor {
    let d = x.dims();
    let (b, k) = (d[0], d[2]);
    let parts: Vec<Tensor> = (0..history).map(|o| x.narrow(1, o, count)).collect();
    let stacked = if history == 1 {
        parts[0].clone()
    } else {
        rlx_tensor::cat(&parts.iter().collect::<Vec<_>>(), 2)
    };
    stacked.reshape(vec![(b * count) as i64, (history * k) as i64])
}

/// BatchNorm MLP projector of SIGReg-BN (`proj_*`): `Linear → BN → GELU →
/// Linear`, BN statistics over all rows.
fn projector(s: &mut GraphScope, z: &Tensor, r: usize) -> Tensor {
    let h = 4 * r;
    let a = affine(s, z, "proj_w0", "proj_b0", r, h);
    let mu = a.mean([0], true);
    let var = a.var([0], true);
    let norm = &(&a - &mu) / &(&var + 1e-5_f64).sqrt();
    let g = s.param("proj_bn_g", shape![h]);
    let b = s.param("proj_bn_b", shape![h]);
    let bn = &(&norm * &g) + &b;
    affine(s, &bn.gelu(), "proj_w1", "proj_b1", h, r)
}

/// The loss terms of one batch, each a scalar.
struct Terms {
    prediction: Tensor,
    regularizer: Tensor,
    slowness: Tensor,
    curvature: Tensor,
}

fn terms(s: &mut GraphScope, cfg: &WorldModelConfig, batch: usize, window: usize) -> Terms {
    let (d, r, m) = (cfg.obs_dim, cfg.latent, cfg.act_dim);
    let h = cfg.history;
    let n = batch * window;
    // Predictions per window: targets at frames h..window−1.
    let count = window - h;
    let pairs = batch * count;
    let obs = s.input("obs", shape![n, d]);
    let z = encode(s, cfg, &obs, "", true); // [n, r]
    // What the regularizers see: the latent without its anchored block.
    let fr = cfg.free();
    let free = if fr < r {
        z.narrow(1, cfg.anchor, fr)
    } else {
        z.clone()
    };
    let zw = z.reshape(vec![batch as i64, window as i64, r as i64]);
    let flat = |t: &Tensor| t.reshape(vec![pairs as i64, r as i64]);
    let zh = history_rows(&zw, h, count);
    let act = (m > 0).then(|| {
        let a = s.input("act", shape![batch * (window - 1), m]);
        history_rows(
            &a.reshape(vec![batch as i64, (window - 1) as i64, m as i64]),
            h,
            count,
        )
    });
    let z_hat = predict(s, cfg, &zh, act.as_ref());
    let target = match cfg.objective.target {
        Target::Online => flat(&zw.narrow(1, h, count)),
        Target::StopGradient => flat(&zw.narrow(1, h, count)).stop_gradient(),
        Target::Ema { .. } => {
            let zt = encode(s, cfg, &obs, "tgt_", true)
                .reshape(vec![batch as i64, window as i64, r as i64])
                .stop_gradient();
            flat(&zt.narrow(1, h, count))
        }
    };
    let e = &z_hat - &target;
    let prediction = (&e * &e).sum([1], false).mean_all();

    let zero = || s_zero(&prediction);
    let regularizer = match cfg.objective.regularizer {
        Regularizer::None => zero(),
        Regularizer::Sliced {
            lambda,
            directions,
            two_sided,
        } => {
            let dirs = s.input("dirs", shape![fr, directions]);
            let term = if two_sided {
                loss::svreg_two_sided(&free, &dirs)
            } else {
                loss::svreg(&free, &dirs)
            };
            &term * f64::from(lambda)
        }
        Regularizer::AxisFloor { lambda } => &loss::variance_floor(&free) * f64::from(lambda),
        Regularizer::Vicreg { lambda } => &loss::vicreg(&free) * f64::from(lambda),
        Regularizer::SlicedShape {
            lambda,
            directions,
            shape,
        } => {
            let dirs = s.input("dirs", shape![fr, directions]);
            let knots = loss::SigregKnots::for_shape(s, shape);
            &loss::sigreg(&free.matmul(&dirs), &knots) * f64::from(lambda)
        }
        Regularizer::SigregBn {
            lambda,
            directions,
            per_frame,
        } => {
            let dirs = s.input("dirs", shape![fr, directions]);
            let knots = loss::SigregKnots::new(s);
            let p = projector(s, &free, fr).matmul(&dirs); // [n, k]
            let stat = if per_frame {
                let pw = p.reshape(vec![batch as i64, window as i64, directions as i64]);
                loss::sigreg_frames(&pw, &knots)
            } else {
                loss::sigreg(&p, &knots)
            };
            &stat * f64::from(lambda)
        }
    };
    let regularizer = if cfg.objective.whiten > 0.0 {
        &regularizer + &(&loss::whitening(&free) * f64::from(cfg.objective.whiten))
    } else {
        regularizer
    };
    let regularizer = match cfg.objective.variance {
        Some(v) => {
            let std = v.stds();
            let x = free.narrow(1, v.first, v.count);
            let xw = x.reshape(vec![batch as i64, window as i64, v.count as i64]);
            let term = match v.kind {
                VarianceKind::Floor { decorrelate } => loss::axis_floor(s, &x, &std, decorrelate),
                VarianceKind::Covariance => loss::target_covariance(s, &x, &std),
                VarianceKind::WindowCovariance { within } => {
                    let means = loss::target_covariance(s, &xw.mean([1], false), &std);
                    &means + &(&loss::within_window(&xw) * f64::from(within))
                }
                VarianceKind::Domains { windows } => {
                    loss::domain_whitening(&x, runs(batch, windows))
                }
                VarianceKind::SplitDomains { windows, private } => {
                    loss::split_whitening(&x, runs(batch, windows), private)
                }
                VarianceKind::MatchedDomains { windows } => {
                    let pooled = loss::target_covariance(s, &x, &std);
                    &pooled + &loss::moment_match(&x, runs(batch, windows))
                }
                VarianceKind::GroupCovariance { windows, variance } => {
                    let groups = runs(batch, windows);
                    let cov = loss::grouped_covariance(s, &x, &std, groups);
                    if variance > 0.0 {
                        let var = loss::group_variance(s, &x, &std, groups);
                        &cov + &(&var * f64::from(variance))
                    } else {
                        cov
                    }
                }
            };
            &regularizer + &(&term * f64::from(v.weight))
        }
        None => regularizer,
    };
    let regularizer = if cfg.objective.cross > 0.0 {
        let a = z.narrow(1, 0, cfg.anchor);
        &regularizer + &(&loss::cross_correlation(&a, &free) * f64::from(cfg.objective.cross))
    } else {
        regularizer
    };
    let slowness = match cfg.objective.slowness {
        Some(sl) => {
            let b = zw.narrow(2, r - sl.channels, sl.channels);
            &loss::slowness(&b) * f64::from(sl.beta)
        }
        None => zero(),
    };
    let curvature = if cfg.objective.straightening > 0.0 {
        &loss::curvature(&zw) * f64::from(cfg.objective.straightening)
    } else {
        zero()
    };
    Terms {
        prediction,
        regularizer,
        slowness,
        curvature,
    }
}

/// Runs of `windows` windows in a batch.
fn runs(batch: usize, windows: usize) -> usize {
    assert!(
        windows > 0 && batch.is_multiple_of(windows),
        "a batch of {batch} windows is not groups of {windows}"
    );
    batch / windows
}

/// A scalar 0 in the same graph as `like`.
fn s_zero(like: &Tensor) -> Tensor {
    like * 0.0_f64
}

/// The training loss over `batch` windows of `window` frames.
///
/// Inputs: `obs [batch·window, obs_dim]` (window-major rows), `act
/// [batch·(window−1), act_dim]` when `act_dim > 0`, and `dirs [latent, k]`
/// for sliced regularizers. Output: the scalar loss.
pub fn train_graph(cfg: &WorldModelConfig, batch: usize, window: usize) -> Func {
    check_window(cfg, window);
    let cfg = *cfg;
    Func::new("jepa-train", move |s| {
        let t = terms(s, &cfg, batch, window);
        &(&(&t.prediction + &t.regularizer) + &t.slowness) + &t.curvature
    })
}

/// The same graph with the four terms as separate outputs: prediction,
/// regularizer, slowness, curvature (weighted as in the loss).
pub fn terms_graph(cfg: &WorldModelConfig, batch: usize, window: usize) -> Func {
    check_window(cfg, window);
    let cfg = *cfg;
    Func::multi("jepa-terms", move |s| {
        let t = terms(s, &cfg, batch, window);
        vec![t.prediction, t.regularizer, t.slowness, t.curvature]
    })
}

fn check_window(cfg: &WorldModelConfig, window: usize) {
    assert!(window >= 2, "a training window needs at least 2 frames");
    assert!(
        window > cfg.history,
        "window {window} leaves no prediction for history {}",
        cfg.history
    );
    if cfg.objective.straightening > 0.0 {
        assert!(
            window >= 3,
            "straightening needs windows of at least 3 frames"
        );
    }
}

/// Encoder alone: `obs [n, obs_dim] → z [n, latent]`.
pub fn encoder_graph(cfg: &WorldModelConfig, n: usize) -> Func {
    let cfg = *cfg;
    Func::new("jepa-encoder", move |s| {
        let obs = s.input("obs", shape![n, cfg.obs_dim]);
        encode(s, &cfg, &obs, "", false)
    })
}

/// Predictor alone: `z [n, history·latent]`, `act [n, history·act_dim]`
/// (oldest frame first) → `ẑ [n, latent]`.
pub fn predictor_graph(cfg: &WorldModelConfig, n: usize) -> Func {
    let cfg = *cfg;
    Func::new("jepa-predictor", move |s| {
        let h = cfg.history;
        let z = s.input("z", shape![n, h * cfg.latent]);
        let act = (cfg.act_dim > 0).then(|| s.input("act", shape![n, h * cfg.act_dim]));
        predict(s, &cfg, &z, act.as_ref())
    })
}

/// Initialize every parameter of `f`: weights `N(0, 1/fan_in)` (fan-in of a
/// conv kernel `[out, in, kh, kw]` is `in·kh·kw`), biases and BN shifts 0, BN
/// gains 1, the gate at `c₀`. EMA target parameters copy the online ones.
pub fn init(f: Func, cfg: &WorldModelConfig, seed: u64) -> Func {
    let mut rng = Rng::new(seed);
    let c0 = cfg.objective.gated_residual.unwrap_or(DEFAULT_GATE_INIT);
    // The output layer of the encoder, zero under a residual anchor.
    let output = match cfg.encoder {
        Net::Linear => "enc_w",
        Net::Mlp { .. } => "enc_w1",
        _ => "enc_wo",
    };
    let zero = cfg.anchor_residual.then_some(output);
    let f = f.init_params(move |name, dims| {
        let n: usize = dims.iter().product();
        if name == "pred_gate" {
            vec![c0; n]
        } else if name == "proj_bn_g" || name.ends_with("_ln_g") {
            vec![1.0; n]
        } else if dims.len() == 1 || zero == Some(name) {
            vec![0.0; n]
        } else {
            let fan_in: usize = if dims.len() == 4 {
                dims[1] * dims[2] * dims[3]
            } else {
                dims[0]
            };
            let std = 1.0 / (fan_in as f64).sqrt();
            (0..n).map(|_| (rng.normal() * std) as f32).collect()
        }
    });
    sync_target(f)
}

/// Copy every online encoder parameter into its `tgt_` twin.
pub fn sync_target(mut f: Func) -> Func {
    for n in f.param_names() {
        if let Some(online) = n.strip_prefix("tgt_") {
            let v = f.param_binding(online).map(<[f32]>::to_vec);
            if let Some(v) = v {
                f = f.with_param(n.clone(), v);
            }
        }
    }
    f
}

/// A trained world model: its configuration and parameters, with host-side
/// helpers to encode observations and roll the predictor.
#[derive(Clone, Debug)]
pub struct WorldModel {
    pub cfg: WorldModelConfig,
    pub params: Vec<(String, Vec<f32>)>,
    pub device: Device,
}

impl WorldModel {
    /// Take the online parameters out of a training `Func` (EMA target and
    /// projector parameters are training-only and dropped).
    pub fn from_func(cfg: WorldModelConfig, f: &Func, device: Device) -> Self {
        let params = f
            .param_names()
            .into_iter()
            .filter(|n| !n.starts_with("tgt_") && !n.starts_with("proj_"))
            .map(|n| {
                let v = f.param_binding(&n).unwrap_or_default().to_vec();
                (n, v)
            })
            .collect();
        Self {
            cfg,
            params,
            device,
        }
    }

    /// Set the whitening map of a [`WorldModelConfig::hard_whiten`] model
    /// from the observations `obs [n, obs_dim]`.
    pub fn calibrate(&mut self, obs: &[f32]) {
        let mut raw = self.clone();
        raw.cfg.hard_whiten = false;
        let z: Vec<f64> = raw.encode(obs).iter().map(|v| f64::from(*v)).collect();
        let r = self.cfg.latent;
        let (mu, w) = loss::reference::whitening_map(&z, z.len() / r, r);
        let f32s = |x: &[f64]| x.iter().map(|v| *v as f32).collect::<Vec<f32>>();
        self.params.retain(|(n, _)| n != "norm_mu" && n != "norm_w");
        self.params.push(("norm_mu".into(), f32s(&mu)));
        self.params.push(("norm_w".into(), f32s(&w)));
    }

    /// Bind this model's parameters into `f` (names `f` does not declare are
    /// skipped).
    pub fn bind(&self, mut f: Func) -> Func {
        let names = f.param_names();
        for (n, v) in &self.params {
            if names.iter().any(|x| x == n) {
                f = f.with_param(n.clone(), v.clone());
            }
        }
        f
    }

    /// Parameter by name.
    pub fn param(&self, name: &str) -> Option<&[f32]> {
        self.params
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }

    /// Encode `n` observations (`obs [n, obs_dim]`) → `[n, latent]`, in
    /// chunks of at most 1024 rows.
    pub fn encode(&self, obs: &[f32]) -> Vec<f32> {
        let d = self.cfg.obs_dim;
        let n = obs.len() / d;
        assert_eq!(n * d, obs.len(), "obs is not [n, obs_dim]");
        let mut out = Vec::with_capacity(n * self.cfg.latent);
        for chunk in obs.chunks(1024 * d) {
            let f = self.bind(encoder_graph(&self.cfg, chunk.len() / d));
            out.extend(f.run_on(self.device, &[("obs", chunk)]).swap_remove(0));
        }
        out
    }

    /// A reusable encoder for exactly `n` rows (avoids rebuilding the graph
    /// on every call in a control loop).
    pub fn encoder(&self, n: usize) -> Func {
        self.bind(encoder_graph(&self.cfg, n))
    }

    /// One predictor step for `n` rows: `z [n, history·latent]`, `act [n,
    /// history·act_dim]`, oldest frame first.
    pub fn predict(&self, z: &[f32], act: &[f32]) -> Vec<f32> {
        let h = self.cfg.history;
        let n = z.len() / (h * self.cfg.latent);
        let f = self.bind(predictor_graph(&self.cfg, n));
        let mut feed: Vec<(&str, &[f32])> = vec![("z", z)];
        if self.cfg.act_dim > 0 {
            assert_eq!(
                act.len(),
                n * h * self.cfg.act_dim,
                "act is not [n, history·act_dim]"
            );
            feed.push(("act", act));
        }
        f.run_on(self.device, &feed).swap_remove(0)
    }

    /// Save to `path`: a JSON header (config + tensor names and lengths)
    /// followed by the f32 data, little-endian.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let header = serde_json::json!({
            "config": self.cfg,
            "params": self.params.iter().map(|(n, v)| serde_json::json!([n, v.len()])).collect::<Vec<_>>(),
        });
        let h = serde_json::to_vec(&header)?;
        let mut out = Vec::with_capacity(16 + h.len());
        out.extend_from_slice(CHECKPOINT_MAGIC);
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        for (_, v) in &self.params {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(path, out)?;
        Ok(())
    }

    /// Load a model written by [`WorldModel::save`].
    pub fn load(path: impl AsRef<std::path::Path>, device: Device) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let m = CHECKPOINT_MAGIC.len();
        if bytes.len() < m + 8 || &bytes[..m] != CHECKPOINT_MAGIC {
            bail!("not an rlx-svreg checkpoint");
        }
        let hl = u64::from_le_bytes(bytes[m..m + 8].try_into()?) as usize;
        let body = m + 8 + hl;
        if bytes.len() < body {
            bail!("truncated checkpoint header");
        }
        let header: serde_json::Value = serde_json::from_slice(&bytes[m + 8..body])?;
        let cfg: WorldModelConfig = serde_json::from_value(header["config"].clone())?;
        let specs: Vec<(String, usize)> = serde_json::from_value(header["params"].clone())?;
        let mut at = body;
        let mut params = Vec::with_capacity(specs.len());
        for (name, len) in specs {
            let end = at + 4 * len;
            if end > bytes.len() {
                bail!("truncated checkpoint data at {name}");
            }
            let v = bytes[at..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            params.push((name, v));
            at = end;
        }
        Ok(Self {
            cfg,
            params,
            device,
        })
    }
}

const CHECKPOINT_MAGIC: &[u8] = b"RLXSVREG1\n";
