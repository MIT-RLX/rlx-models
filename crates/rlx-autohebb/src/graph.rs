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

//! The AutoHebb episode graph.
//!
//! One graph covers a whole batch of episodes, unrolled trial by trial. Per
//! trial (`B` episodes, `L` plastic hidden layers, `h_0 = x`):
//!
//! ```text
//! h_l = tanh(h_{l-1}·W_l + b_l + (A_l ⊙ P_l)·h_{l-1})   # plastic hidden layers
//! z   = h_L·Wo + bo + (Ao ⊙ Po)·h_L                     # plastic readout (logit)
//! φ   = 1 if sign(z) matches the target else 0          # external feedback
//! m   = tanh(tanh([h_L, φ]·Wc1 + bc1)·Wc2 + bc2)        # control network
//! P_l ← λ_l·P_l + η_l·m·h_l·h_{l-1}ᵀ                    # 3-factor Hebbian rule
//! Po  ← λo·Po + ηo·m·post(z)·h_Lᵀ
//! ```
//!
//! `post(z)` is the readout's post-synaptic activity — the logit itself (the
//! paper's reverse-engineered TI network) or the binary response `sign(z)`;
//! see [`ReadoutPost`].
//!
//! The update runs only on training trials, so test trials see the plastic
//! weights frozen at the end of training — the paper's zero-shot protocol.
//! `φ` goes through `sign`, whose gradient is zero, so feedback carries no
//! gradient (it is a reward, not a target). The paper fixes `λ = 1`; with
//! [`AutoHebbConfig::decay`] set, `λ = σ(λ_raw)` is meta-learned in `(0, 1)`.
//!
//! The fixed weights are graph `Input`s, not `Param`s, so the meta-training
//! loop can feed new values every step; `rlx_autodiff::grad_with_loss` takes
//! gradients with respect to them through every Hebbian update.

use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::{DType, Dim, Graph, NodeId, Op, Shape};

use crate::task::{Rng, TiTask};

const F: DType = DType::F32;

/// Post-synaptic factor of the readout's Hebbian update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadoutPost {
    /// The logit `z` — graded, so updates scale with the current response
    /// (the paper's minimal TI network: `P ← P − η·y·xᵀ` on errors). Stays at
    /// chance here: updates vanish near the decision boundary, where errors
    /// happen.
    Logit,
    /// The binary response `sign(z)` — full-size updates even near the
    /// decision boundary. The default.
    Response,
}

/// AutoHebb architecture.
#[derive(Debug, Clone, Copy)]
pub struct AutoHebbConfig {
    pub hidden: usize,
    /// Number of plastic hidden layers.
    pub layers: usize,
    /// Width of the control network's hidden layer.
    pub ctrl_hidden: usize,
    /// `1` (AH-1NM: one neuromodulator drives every plastic layer) or `2`
    /// (AH-2NM: one for the hidden layers, one for the readout).
    pub n_mod: usize,
    pub post: ReadoutPost,
    /// Meta-learn a per-layer decay `λ`; the paper fixes `λ = 1`.
    pub decay: bool,
}

impl AutoHebbConfig {
    pub fn ah1() -> Self {
        Self {
            hidden: 100,
            layers: 1,
            ctrl_hidden: 32,
            n_mod: 1,
            post: ReadoutPost::Response,
            decay: false,
        }
    }

    pub fn ah2() -> Self {
        Self {
            n_mod: 2,
            ..Self::ah1()
        }
    }
}

/// One fixed (meta-learned) tensor.
#[derive(Debug, Clone)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

/// Fixed-parameter layout for `(cfg, task)`, in feed and gradient order.
pub fn param_specs(cfg: &AutoHebbConfig, task: &TiTask) -> Vec<ParamSpec> {
    let (k, h, c, m) = (task.input_dim(), cfg.hidden, cfg.ctrl_hidden, cfg.n_mod);
    let mut out = Vec::new();
    let mut p = |name: String, shape: &[usize]| {
        out.push(ParamSpec {
            name,
            shape: shape.to_vec(),
        })
    };
    for l in 0..cfg.layers {
        let fan_in = if l == 0 { k } else { h };
        p(format!("w{l}"), &[fan_in, h]);
        p(format!("b{l}"), &[1, h]);
        p(format!("a{l}"), &[h, fan_in]);
        p(format!("eta{l}"), &[1]);
        if cfg.decay {
            p(format!("lam{l}"), &[1]);
        }
    }
    p("wo".into(), &[h, 1]);
    p("bo".into(), &[1, 1]);
    p("ao".into(), &[1, h]);
    p("etao".into(), &[1]);
    if cfg.decay {
        p("lamo".into(), &[1]);
    }
    p("wc1".into(), &[h + 1, c]);
    p("bc1".into(), &[1, c]);
    p("wc2".into(), &[c, m]);
    p("bc2".into(), &[1, m]);
    out
}

/// Initial fixed parameters: uniform `±1/√fan_in` weights (Kaiming-uniform
/// scale for tanh), zero biases, `A = 1/fan_in` so one Hebbian update of
/// size `m` moves a pre-activation by about `m`, `η = 1`, `λ_raw = 4`
/// (`σ(4) ≈ 0.98`).
pub fn init_params(cfg: &AutoHebbConfig, task: &TiTask, rng: &mut Rng) -> Vec<Vec<f32>> {
    param_specs(cfg, task)
        .iter()
        .map(|s| {
            let n: usize = s.shape.iter().product();
            let name = s.name.as_str();
            let kind = name.trim_end_matches(|c: char| c.is_ascii_digit());
            match kind {
                "w" | "wo" | "wc" => {
                    let bound = (s.shape[0] as f32).sqrt().recip();
                    (0..n).map(|_| (2.0 * rng.unit() - 1.0) * bound).collect()
                }
                "a" | "ao" => vec![1.0 / s.shape[1] as f32; n],
                "eta" | "etao" => vec![1.0; n],
                "lam" | "lamo" => vec![4.0; n],
                _ => vec![0.0; n],
            }
        })
        .collect()
}

/// What the graph outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphOutput {
    /// Mean binary cross-entropy over every trial and episode, shape `[1]`.
    Loss,
    /// Per-trial logits, shape `[n_trials, batch]`.
    Logits,
}

/// Feed names (besides the fixed parameters).
pub const FEED_X: &str = "x";
pub const FEED_Y: &str = "y";

struct Builder {
    g: Graph,
}

impl Builder {
    fn shape(&self, id: NodeId) -> Vec<usize> {
        self.g
            .shape(id)
            .dims()
            .iter()
            .map(|d| match d {
                Dim::Static(n) => *n,
                Dim::Dynamic(_) => unreachable!("episode graphs are fully static"),
            })
            .collect()
    }

    fn scalar(&mut self, v: f32) -> NodeId {
        self.g.add_node(
            Op::Constant {
                data: v.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], F),
        )
    }

    fn bin(&mut self, op: BinaryOp, a: NodeId, b: NodeId) -> NodeId {
        let (sa, sb) = (self.shape(a), self.shape(b));
        let rank = sa.len().max(sb.len());
        let dim = |s: &[usize], i: usize| {
            let pad = rank - s.len();
            if i < pad { 1 } else { s[i - pad] }
        };
        let out: Vec<usize> = (0..rank)
            .map(|i| {
                let (x, y) = (dim(&sa, i), dim(&sb, i));
                assert!(x == y || x == 1 || y == 1, "broadcast {sa:?} vs {sb:?}");
                x.max(y)
            })
            .collect();
        self.g.binary(op, a, b, Shape::new(&out, F))
    }

    fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.bin(BinaryOp::Add, a, b)
    }

    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.bin(BinaryOp::Sub, a, b)
    }

    fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.bin(BinaryOp::Mul, a, b)
    }

    fn act(&mut self, act: Activation, x: NodeId) -> NodeId {
        let s = self.g.shape(x).clone();
        self.g.activation(act, x, s)
    }

    fn mm(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let (sa, sb) = (self.shape(a), self.shape(b));
        assert_eq!(sa[sa.len() - 1], sb[sb.len() - 2], "matmul {sa:?} @ {sb:?}");
        let mut out = sa.clone();
        *out.last_mut().unwrap() = sb[sb.len() - 1];
        self.g.matmul(a, b, Shape::new(&out, F))
    }

    fn reshape(&mut self, x: NodeId, dims: &[usize]) -> NodeId {
        let new_shape = dims.iter().map(|&d| d as i64).collect();
        self.g.reshape(x, new_shape, Shape::new(dims, F))
    }

    fn narrow(&mut self, x: NodeId, axis: usize, start: usize, len: usize) -> NodeId {
        let mut out = self.shape(x);
        out[axis] = len;
        self.g.add_node(
            Op::Narrow { axis, start, len },
            vec![x],
            Shape::new(&out, F),
        )
    }

    /// `pre + (A ⊙ P)·v` for `P: [B, out, in]`, `v: [B, in]`.
    fn plastic_term(&mut self, pre: NodeId, a: NodeId, p: Option<NodeId>, v: NodeId) -> NodeId {
        let Some(p) = p else { return pre };
        let (bsz, n_in) = {
            let s = self.shape(v);
            (s[0], s[1])
        };
        let n_out = self.shape(pre)[1];
        let ap = self.mul(a, p);
        let v3 = self.reshape(v, &[bsz, n_in, 1]);
        let t = self.mm(ap, v3);
        let t = self.reshape(t, &[bsz, n_out]);
        self.add(pre, t)
    }

    /// `P ← λ·P + η·m·post·preᵀ` for `post: [B, out]`, `pre: [B, in]`,
    /// `m: [B, 1, 1]`; `lam: None` means `λ = 1`.
    fn hebbian(
        &mut self,
        p: Option<NodeId>,
        post: NodeId,
        pre: NodeId,
        m: NodeId,
        eta: NodeId,
        lam: Option<NodeId>,
    ) -> NodeId {
        let (bsz, n_out) = {
            let s = self.shape(post);
            (s[0], s[1])
        };
        let n_in = self.shape(pre)[1];
        let post3 = self.reshape(post, &[bsz, n_out, 1]);
        let pre3 = self.reshape(pre, &[bsz, 1, n_in]);
        let outer = self.mm(post3, pre3);
        let gain = self.mul(m, eta);
        let dp = self.mul(outer, gain);
        match p {
            Some(prev) => {
                let kept = match lam {
                    Some(lam) => self.mul(prev, lam),
                    None => prev,
                };
                self.add(kept, dp)
            }
            None => dp,
        }
    }
}

/// Build the episode graph for `batch` episodes.
///
/// Inputs: every [`param_specs`] entry by name, plus [`FEED_X`]
/// `[n_trials, batch, 2·item_dim]` and [`FEED_Y`] `[n_trials, batch, 1]`.
pub fn build_episode_graph(
    cfg: &AutoHebbConfig,
    task: &TiTask,
    batch: usize,
    output: GraphOutput,
) -> Graph {
    assert!(matches!(cfg.n_mod, 1 | 2), "n_mod must be 1 or 2");
    assert!(cfg.layers >= 1, "need at least one hidden layer");
    let (bsz, k, h) = (batch, task.input_dim(), cfg.hidden);
    let t_all = task.n_trials();
    let mut b = Builder {
        g: Graph::new("autohebb_episode"),
    };

    let specs = param_specs(cfg, task);
    let ids: Vec<NodeId> = specs
        .iter()
        .map(|s| b.g.input(s.name.as_str(), Shape::new(&s.shape, F)))
        .collect();
    let p = |name: &str| ids[specs.iter().position(|s| s.name == name).unwrap()];
    struct Layer {
        w: NodeId,
        b: NodeId,
        a: NodeId,
        eta: NodeId,
        lam: Option<NodeId>,
        plastic: Option<NodeId>,
    }
    let mut layers: Vec<Layer> = (0..cfg.layers)
        .map(|l| Layer {
            w: p(&format!("w{l}")),
            b: p(&format!("b{l}")),
            a: p(&format!("a{l}")),
            eta: p(&format!("eta{l}")),
            lam: cfg.decay.then(|| p(&format!("lam{l}"))),
            plastic: None,
        })
        .collect();
    for layer in &mut layers {
        layer.lam = layer.lam.map(|raw| b.act(Activation::Sigmoid, raw));
    }
    let (wo, bo, ao, etao) = (p("wo"), p("bo"), p("ao"), p("etao"));
    let lamo = cfg
        .decay
        .then(|| p("lamo"))
        .map(|raw| b.act(Activation::Sigmoid, raw));
    let (wc1, bc1, wc2, bc2) = (p("wc1"), p("bc1"), p("wc2"), p("bc2"));

    let xs = b.g.input(FEED_X, Shape::new(&[t_all, bsz, k], F));
    let ys = b.g.input(FEED_Y, Shape::new(&[t_all, bsz, 1], F));
    let half = b.scalar(0.5);
    let one = b.scalar(1.0);
    let two = b.scalar(2.0);

    // Plastic weights start at zero each episode; `None` = still zero, which
    // skips the plastic terms until the first update.
    let mut po: Option<NodeId> = None; // [B, 1, H]
    let mut losses = Vec::with_capacity(t_all);
    let mut logits = Vec::with_capacity(t_all);

    for trial in 0..t_all {
        let x = b.narrow(xs, 0, trial, 1);
        let x = b.reshape(x, &[bsz, k]);
        let y = b.narrow(ys, 0, trial, 1);
        let y = b.reshape(y, &[bsz, 1]);

        // Hidden layers; keep every layer's input and output for the update.
        let mut acts = vec![x];
        for layer in &layers {
            let input = *acts.last().unwrap();
            let pre = b.mm(input, layer.w);
            let pre = b.add(pre, layer.b);
            let pre = b.plastic_term(pre, layer.a, layer.plastic, input);
            acts.push(b.act(Activation::Tanh, pre));
        }
        let hid = *acts.last().unwrap();

        // Readout logit.
        let z = b.mm(hid, wo);
        let z = b.add(z, bo);
        let z = b.plastic_term(z, ao, po, hid);
        logits.push(z);

        // BCE with logits: softplus(z) − y·z.
        let sp = b.act(Activation::Softplus, z);
        let yz = b.mul(y, z);
        losses.push(b.sub(sp, yz));

        if trial >= task.n_train {
            continue;
        }

        // Feedback φ = (1 + sign(z)·(2y − 1)) / 2 ∈ {0, 1}; no gradient.
        let s = b.act(Activation::Sign, z);
        let y2 = b.mul(y, two);
        let ypm = b.sub(y2, one);
        let agree = b.mul(s, ypm);
        let phi = b.mul(agree, half);
        let phi = b.add(phi, half);

        // Control network → neuromodulator(s) m [B, n_mod].
        let c_in = b.g.concat(vec![hid, phi], 1, Shape::new(&[bsz, h + 1], F));
        let c = b.mm(c_in, wc1);
        let c = b.add(c, bc1);
        let c = b.act(Activation::Tanh, c);
        let m = b.mm(c, wc2);
        let m = b.add(m, bc2);
        let m = b.act(Activation::Tanh, m);
        let m_hidden = b.narrow(m, 1, 0, 1);
        let m_out = if cfg.n_mod == 2 {
            b.narrow(m, 1, 1, 1)
        } else {
            m_hidden
        };
        let m_hidden = b.reshape(m_hidden, &[bsz, 1, 1]);
        let m_out = b.reshape(m_out, &[bsz, 1, 1]);

        for (l, layer) in layers.iter_mut().enumerate() {
            layer.plastic = Some(b.hebbian(
                layer.plastic,
                acts[l + 1],
                acts[l],
                m_hidden,
                layer.eta,
                layer.lam,
            ));
        }
        let post = match cfg.post {
            ReadoutPost::Logit => z,
            ReadoutPost::Response => s,
        };
        po = Some(b.hebbian(po, post, hid, m_out, etao, lamo));
    }

    let out = match output {
        GraphOutput::Loss => {
            let all = b.g.concat(losses, 0, Shape::new(&[t_all * bsz, 1], F));
            let all = b.reshape(all, &[t_all * bsz]);
            let sum =
                b.g.reduce(all, ReduceOp::Sum, vec![0], false, Shape::new(&[1], F));
            let inv = b.scalar(1.0 / (t_all * bsz) as f32);
            b.mul(sum, inv)
        }
        GraphOutput::Logits => {
            let all = b.g.concat(logits, 0, Shape::new(&[t_all * bsz, 1], F));
            b.reshape(all, &[t_all, bsz])
        }
    };
    b.g.set_outputs(vec![out]);
    b.g
}
