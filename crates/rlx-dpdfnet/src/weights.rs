// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! DPDFNet weights, read straight out of Ceva's ONNX exports (`onnx/*.onnx` on the Hub) with
//! the protobuf reader — no ONNX Runtime.
//!
//! The export names most tensors after their PyTorch module (`model.enc.erb_conv1.0.weight`),
//! but the convolutions that carried a folded batch norm come out anonymous
//! (`onnx::Conv_1015`). Those are named from the `Conv` node that reads them: the node
//! `/model/enc/erb_conv0/erb_conv0.1/Conv` gives `enc.erb_conv0.1`. Every tensor in
//! [`Arch::manifest`] must be present with its shape, and every float tensor in the file
//! must be in the manifest, so a re-export with another layout is refused rather than
//! misread.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use protobuf::Message;
use rlx_onnx_proto::onnx::{ModelProto, TensorProto, tensor_proto::DataType};

use crate::layout::{ErbPath, Layout};

/// The `state_size` of the 16 kHz baseline.
pub const BASELINE_STATE_SIZE: usize = 38256;

/// Every non-DPRNN tensor a `layout` network reads, with its shape, as named in the export.
pub fn base_manifest(l: &Layout) -> Vec<(String, Vec<usize>)> {
    let mut v: Vec<(String, Vec<usize>)> = Vec::new();
    let mut add = |n: &str, s: &[usize]| v.push((n.to_string(), s.to_vec()));
    let dw = [64, 1, 1, 3];
    let pw = [64, 64, 1, 1];
    let learned = l.erb_path == ErbPath::Learned;
    if !learned {
        add("erb_fb", &[l.freqs, l.erb_bins]);
        add("erb_inv_fb", &[l.erb_bins, l.freqs]);
    }
    // Encoder.
    add("enc.erb_conv0.1.weight", &[64, 1, 3, 3]);
    add("enc.erb_conv0.1.bias", &[64]);
    for c in [
        "enc.erb_conv1",
        "enc.erb_conv2",
        "enc.erb_conv3",
        "enc.df_conv1",
    ] {
        add(&format!("{c}.0.weight"), &dw);
        add(&format!("{c}.1.weight"), &pw);
        add(&format!("{c}.1.bias"), &[64]);
    }
    add("enc.df_conv0.1.convs.0.weight", &[32, 1, 3, 3]);
    add("enc.df_conv0.1.convs.1.weight", &[32, 1, 3, 3]);
    add("enc.df_conv0.2.weight", &pw);
    add("enc.df_conv0.2.bias", &[64]);
    // 64 channels × c1 bins, 32 groups.
    add("enc.df_fc_emb.0.weight", &[32, 2 * l.c1_bins(), 16]);
    add("enc.df_fc_emb.0.bias", &[512]);
    if learned {
        add("enc.erb_fc_emb.0.weight", &[32, 2 * l.e3_bins(), 16]);
        add("enc.erb_fc_emb.0.bias", &[512]);
    }
    let gru = |v: &mut Vec<(String, Vec<usize>)>, g: &str| {
        for (k, s) in [
            ("weight_ih", vec![768, 256]),
            ("weight_hh", vec![768, 256]),
            ("bias_ih", vec![768]),
            ("bias_hh", vec![768]),
        ] {
            v.push((format!("{g}.grucell.{k}"), s));
        }
    };
    let mut v2 = std::mem::take(&mut v);
    v2.push(("enc.emb_gru.linear_in.0.weight".into(), vec![16, 64, 16]));
    v2.push(("enc.emb_gru.linear_in.0.bias".into(), vec![256]));
    gru(&mut v2, "enc.emb_gru.gru.0");
    v2.push(("enc.emb_gru.linear_out.0.weight".into(), vec![16, 16, 32]));
    v2.push(("enc.emb_gru.linear_out.0.bias".into(), vec![512]));
    // ERB decoder.
    v2.push((
        "erb_dec.emb_gru.linear_in.0.weight".into(),
        vec![16, 32, 16],
    ));
    v2.push(("erb_dec.emb_gru.linear_in.0.bias".into(), vec![256]));
    gru(&mut v2, "erb_dec.emb_gru.gru.0");
    gru(&mut v2, "erb_dec.emb_gru.gru.1");
    v2.push((
        "erb_dec.emb_gru.linear_out.0.weight".into(),
        vec![16, 16, 32],
    ));
    v2.push(("erb_dec.emb_gru.linear_out.0.bias".into(), vec![512]));
    if learned {
        v2.push((
            "erb_dec.erb_fc_emb.0.weight".into(),
            vec![32, 16, 2 * l.e3_bins()],
        ));
        v2.push(("erb_dec.erb_fc_emb.0.bias".into(), vec![64 * l.e3_bins()]));
    }
    for (i, (convt, p)) in [
        ("convt3", "conv3p"),
        ("convt2", "conv2p"),
        ("convt1", "conv1p"),
    ]
    .into_iter()
    .enumerate()
    {
        v2.push((format!("erb_dec.{p}.0.weight"), vec![64, 1, 1, 1]));
        v2.push((format!("erb_dec.{p}.0.bias"), vec![64]));
        if l.up[i] == 1 {
            v2.push((format!("erb_dec.{convt}.0.weight"), dw.to_vec()));
        } else {
            for k in 0..l.up[i] {
                v2.push((format!("erb_dec.{convt}.0.convs.{k}.weight"), dw.to_vec()));
            }
        }
        v2.push((format!("erb_dec.{convt}.1.weight"), pw.to_vec()));
        v2.push((format!("erb_dec.{convt}.1.bias"), vec![64]));
    }
    v2.push(("erb_dec.conv0p.0.weight".into(), vec![64, 1, 1, 1]));
    v2.push(("erb_dec.conv0p.0.bias".into(), vec![64]));
    v2.push(("erb_dec.conv0_out.0.weight".into(), vec![1, 64, 1, 3]));
    v2.push(("erb_dec.conv0_out.0.bias".into(), vec![1]));
    // Deep-filter decoder.
    v2.push(("df_dec.df_gru.linear_in.0.weight".into(), vec![8, 64, 32]));
    v2.push(("df_dec.df_gru.linear_in.0.bias".into(), vec![256]));
    gru(&mut v2, "df_dec.df_gru.gru.0");
    gru(&mut v2, "df_dec.df_gru.gru.1");
    v2.push(("df_dec.df_skip.weight".into(), vec![16, 32, 16]));
    v2.push(("df_dec.df_skip.bias".into(), vec![256]));
    // 5 taps × re/im per bin, 16 groups.
    v2.push((
        "df_dec.df_out.0.weight".into(),
        vec![16, 16, 10 * l.df_bins / 16],
    ));
    v2.push(("df_dec.df_out.0.bias".into(), vec![10 * l.df_bins]));
    v2.push(("df_dec.df_convp.1.convs.0.weight".into(), vec![5, 32, 5, 1]));
    v2.push(("df_dec.df_convp.1.convs.1.weight".into(), vec![5, 32, 5, 1]));
    v2.push(("df_dec.df_convp.2.weight".into(), vec![10, 10, 1, 1]));
    v2.push(("df_dec.df_convp.2.bias".into(), vec![10]));
    v2
}

/// DPRNN hidden width (the encoder's channels).
pub const DPRNN_HIDDEN: usize = 64;

/// Which DPDFNet a checkpoint is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arch {
    pub layout: Layout,
    /// DPRNN blocks per stack (0 for the baseline, 2 / 4 / 8 for `dpdfnetN`).
    pub dprnn: usize,
}

impl Arch {
    /// The dual-path RNN stacks: one after the ERB encoder (its deepest map's bins), one
    /// after the deep-filter encoder (`df_bins / 2`), `dprnn` blocks each.
    pub fn stacks(&self) -> [(&'static str, usize); 2] {
        [
            ("enc.dprnn_erb", self.layout.e3_bins()),
            ("enc.dprnn_df", self.layout.c1_bins()),
        ]
    }

    /// Every DPRNN block's module name and bins, ERB stack first.
    pub fn dprnn_blocks(&self) -> Vec<(String, usize)> {
        let n = self.dprnn;
        self.stacks()
            .into_iter()
            .flat_map(|(p, f)| (0..n).map(move |i| (format!("{p}.blocks.{i}"), f)))
            .collect()
    }

    /// [`base_manifest`] plus each DPRNN block's tensors.
    pub fn manifest(&self) -> Vec<(String, Vec<usize>)> {
        let h = DPRNN_HIDDEN;
        let mut out = base_manifest(&self.layout);
        for (b, _) in self.dprnn_blocks() {
            for (k, s) in [
                ("intra_gru.W", vec![2, 3 * h, h]),
                ("intra_gru.R", vec![2, 3 * h, h]),
                ("intra_gru.B", vec![2, 6 * h]),
                ("fc_intra.weight_t", vec![2 * h, h]),
                ("fc_intra.bias", vec![h]),
                ("ln_intra.weight", vec![h]),
                ("ln_intra.bias", vec![h]),
                ("inter_gru.grucell.weight_ih", vec![3 * h, h]),
                ("inter_gru.grucell.weight_hh", vec![3 * h, h]),
                ("inter_gru.grucell.bias_ih", vec![3 * h]),
                ("inter_gru.grucell.bias_hh", vec![3 * h]),
                ("fc_inter.weight", vec![h, h]),
                ("fc_inter.bias", vec![h]),
                ("ln_inter.weight", vec![h]),
                ("ln_inter.bias", vec![h]),
            ] {
                out.push((format!("{b}.{k}"), s));
            }
        }
        out
    }
}

/// The GRU layers, in the order their hidden states are carried.
pub const GRUS: [&str; 5] = [
    "enc.emb_gru.gru.0",
    "erb_dec.emb_gru.gru.0",
    "erb_dec.emb_gru.gru.1",
    "df_dec.df_gru.gru.0",
    "df_dec.df_gru.gru.1",
];

/// A named f32 tensor.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The checkpoint: [`Arch::manifest`] tensors plus the two normalizer initial states.
#[derive(Debug, Clone)]
pub struct Weights {
    pub arch: Arch,
    pub tensors: HashMap<String, Tensor>,
    /// Initial ERB-feature running mean (`erb_norm_init`, `erb_bins` values, dB).
    pub erb_norm_init: Vec<f32>,
    /// Initial spectral magnitude running mean (`spec_norm_init`, `df_bins` values).
    pub spec_norm_init: Vec<f32>,
}

fn floats(t: &TensorProto) -> Result<Vec<f32>> {
    ensure!(
        t.data_type.map(|d| d.enum_value_or_default()) == Some(DataType::FLOAT),
        "{}: not f32",
        t.name()
    );
    Ok(match &t.raw_data {
        Some(raw) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        None => t.float_data.clone(),
    })
}

fn csv_floats(meta: &HashMap<&str, &str>, key: &str, n: usize) -> Result<Vec<f32>> {
    let s = meta
        .get(key)
        .ok_or_else(|| anyhow!("metadata `{key}` missing"))?;
    let v = s
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("metadata `{key}`"))?;
    ensure!(
        v.len() == n,
        "metadata `{key}`: {} values, want {n}",
        v.len()
    );
    Ok(v)
}

/// The module an export node belongs to, from its path: `/model/enc/erb_conv0/erb_conv0.1/Conv`
/// → `enc.erb_conv0.1` (a scope repeated as its child's prefix is dropped),
/// `/model/enc/dprnn_erb/blocks.0/intra_gru/GRU` → `enc.dprnn_erb.blocks.0.intra_gru`.
fn module_of(node: &str, op: &str) -> Option<String> {
    let parts: Vec<&str> = node.strip_prefix("/model/")?.split('/').collect();
    let (last, rest) = parts.split_last()?;
    if *last != op || rest.is_empty() {
        return None;
    }
    let kept: Vec<&str> = rest
        .iter()
        .enumerate()
        .filter(|&(i, p)| {
            rest.get(i + 1)
                .is_none_or(|next| !next.starts_with(&format!("{p}.")))
        })
        .map(|(_, p)| *p)
        .collect();
    Some(kept.join("."))
}

impl Weights {
    /// Read `baseline.onnx`.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_onnx(&bytes).with_context(|| format!("{}", path.display()))
    }

    /// Parse an ONNX file's bytes.
    pub fn from_onnx(bytes: &[u8]) -> Result<Self> {
        let model = ModelProto::parse_from_bytes(bytes).context("parse ONNX")?;
        let meta: HashMap<&str, &str> = model
            .metadata_props
            .iter()
            .map(|p| (p.key(), p.value()))
            .collect();
        let profile = meta.get("profile").copied().unwrap_or("");
        let layout = Layout::from_profile(profile)?;
        let g = model
            .graph
            .as_ref()
            .ok_or_else(|| anyhow!("ONNX model without a graph"))?;
        let dprnn = g
            .initializer
            .iter()
            .filter_map(|t| {
                let rest = t.name().strip_prefix("model.enc.dprnn_erb.blocks.")?;
                rest.split('.').next()?.parse::<usize>().ok()
            })
            .max()
            .map_or(0, |i| i + 1);
        let arch = Arch { layout, dprnn };
        for (key, want) in [
            ("n_fft", layout.n_fft),
            ("hop_length", layout.hop),
            ("freq_bins", layout.freqs),
            ("spec_bins", layout.df_bins),
            ("sample_rate", layout.sample_rate as usize),
            ("state_size", layout.export_state_size(dprnn)),
        ] {
            let got: usize = meta.get(key).and_then(|v| v.parse().ok()).unwrap_or(0);
            ensure!(
                got == want,
                "metadata `{key}` = {got}, the {profile} layout with {dprnn} DPRNN blocks wants {want}"
            );
        }

        // Anonymous initializers take the name of the module that reads them: a Conv's
        // weight and bias, the intra-chunk GRU's W / R / B, `fc_intra`'s matrix (stored
        // `[in, out]`, as its MatMul reads it).
        let mut alias: HashMap<&str, String> = HashMap::new();
        for n in &g.node {
            let suffixes: &[&str] = match n.op_type() {
                "Conv" => &["", "weight", "bias"],
                "GRU" => &["", "W", "R", "B"],
                "MatMul" => &["", "weight_t"],
                _ => continue,
            };
            let Some(module) = module_of(n.name(), n.op_type()) else {
                continue;
            };
            for (i, input) in n.input.iter().enumerate().skip(1) {
                if input.starts_with("onnx::")
                    && let Some(sfx) = suffixes.get(i)
                {
                    alias.insert(input.as_str(), format!("{module}.{sfx}"));
                }
            }
        }

        let manifest_list = arch.manifest();
        let manifest: HashMap<&str, &[usize]> = manifest_list
            .iter()
            .map(|(n, s)| (n.as_str(), s.as_slice()))
            .collect();
        let mut tensors = HashMap::new();
        for t in &g.initializer {
            let raw = t.name();
            let name = if let Some(a) = alias.get(raw) {
                a.clone()
            } else if let Some(s) = raw.strip_prefix("model.") {
                s.to_string()
            } else {
                // Shape constants, axes and the two STFT scale scalars.
                continue;
            };
            let shape: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
            let want = manifest
                .get(name.as_str())
                .ok_or_else(|| anyhow!("unexpected tensor `{raw}` ({name}) {shape:?}"))?;
            ensure!(shape == *want, "`{name}`: shape {shape:?}, want {want:?}");
            let data = floats(t)?;
            ensure!(
                data.len() == shape.iter().product::<usize>(),
                "`{name}`: {} values for {shape:?}",
                data.len()
            );
            tensors.insert(name, Tensor { shape, data });
        }
        for (name, _) in &manifest_list {
            ensure!(tensors.contains_key(name), "tensor `{name}` missing");
        }
        Ok(Self {
            arch,
            tensors,
            erb_norm_init: csv_floats(&meta, "erb_norm_init", layout.erb_bins)?,
            spec_norm_init: csv_floats(&meta, "spec_norm_init", layout.df_bins)?,
        })
    }

    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// The graph's parameters for `precision` — name, shape, values — derived from the
    /// checkpoint:
    ///
    /// - `df_conv0`'s two single-channel 3×3 convs and the 1×1 conv after them are linear
    ///   with nothing in between, so they fold into one `[64, 2, 3, 3]` conv (4× fewer MACs).
    /// - `df_convp`'s two grouped halves concatenate into one `groups = 2` conv.
    /// - GRUCell and `fc_inter` matrices are transposed to `[in, out]` for a plain `x · W`;
    ///   with [`Precision::Int8`] they are int8 with one scale per output channel
    ///   ([`quantize_per_channel`]), as fast-dpdfnet quantizes them.
    /// - Each DPRNN block's bidirectional intra-chunk GRU goes from ONNX's gate order
    ///   (z, r, h) to PyTorch's (r, z, n), packed forward then backward, for `Op::Gru`.
    pub fn graph_params(&self, precision: Precision) -> Vec<(String, Vec<usize>, Param)> {
        let mut out: Vec<(String, Vec<usize>, Param)> = Vec::new();
        let f32p =
            |out: &mut Vec<(String, Vec<usize>, Param)>, n: String, s: Vec<usize>, v: Vec<f32>| {
                out.push((n, s, Param::F32(v)));
            };
        let dprnn_blocks: Vec<String> = self
            .arch
            .dprnn_blocks()
            .into_iter()
            .map(|(b, _)| b)
            .collect();
        let skip = |n: &str| {
            n.starts_with("enc.df_conv0.")
                || n.starts_with("df_dec.df_convp.1.")
                || n.contains(".grucell.weight_")
                || n == "erb_fb"
                || dprnn_blocks.iter().any(|b| n.starts_with(&format!("{b}.")))
        };
        for (name, shape) in base_manifest(&self.arch.layout) {
            if !skip(&name) {
                let v = self.get(&name).data.clone();
                f32p(&mut out, name, shape, v);
            }
        }

        // df_conv0: W[o, i, kh, kw] = Σ_c Wpw[o, c] · Wblock[c, i, kh, kw], where the block
        // conv maps input channel 0 → channels 0..32 and input 1 → 32..64.
        let w0 = &self.get("enc.df_conv0.1.convs.0.weight").data;
        let w1 = &self.get("enc.df_conv0.1.convs.1.weight").data;
        let pw = &self.get("enc.df_conv0.2.weight").data;
        let mut fused = vec![0f32; 64 * 2 * 9];
        for o in 0..64 {
            for c in 0..64 {
                let (i, src, cc) = if c < 32 { (0, w0, c) } else { (1, w1, c - 32) };
                let p = pw[o * 64 + c];
                for k in 0..9 {
                    fused[(o * 2 + i) * 9 + k] += p * src[cc * 9 + k];
                }
            }
        }
        f32p(
            &mut out,
            "enc.df_conv0.weight".into(),
            vec![64, 2, 3, 3],
            fused,
        );
        f32p(
            &mut out,
            "enc.df_conv0.bias".into(),
            vec![64],
            self.get("enc.df_conv0.2.bias").data.clone(),
        );

        let mut convp = self.get("df_dec.df_convp.1.convs.0.weight").data.clone();
        convp.extend_from_slice(&self.get("df_dec.df_convp.1.convs.1.weight").data);
        f32p(
            &mut out,
            "df_dec.df_convp.1.weight".into(),
            vec![10, 32, 5, 1],
            convp,
        );

        // `[out, in]` → `[in, out]`, int8 per output channel when asked.
        let linear = |out: &mut Vec<(String, Vec<usize>, Param)>, name: &str, src: &str| {
            let t = self.get(src);
            let (o, i) = (t.shape[0], t.shape[1]);
            let mut tr = vec![0f32; o * i];
            for r in 0..o {
                for c in 0..i {
                    tr[c * o + r] = t.data[r * i + c];
                }
            }
            match precision {
                Precision::F32 => out.push((name.to_string(), vec![i, o], Param::F32(tr))),
                Precision::Int8 => {
                    let (q, scale) = quantize_per_channel(&tr, o);
                    // Levels row per output (`[out, in]`), as `Op::DynQuantMatMul` reads them.
                    let mut q_t = vec![0i8; o * i];
                    for c in 0..i {
                        for r in 0..o {
                            q_t[r * i + c] = q[c * o + r];
                        }
                    }
                    out.push((format!("{name}.q"), vec![o, i], Param::I8(q_t)));
                    out.push((format!("{name}.scale"), vec![o], Param::F32(scale)));
                }
            }
        };
        for g in GRUS {
            for m in ["weight_ih", "weight_hh"] {
                linear(
                    &mut out,
                    &format!("{g}.grucell.{m}_t"),
                    &format!("{g}.grucell.{m}"),
                );
            }
        }

        let h = DPRNN_HIDDEN;
        // ONNX GRU rows z, r, h → PyTorch r, z, n.
        let rzn = |rows: &[f32], width: usize| -> Vec<f32> {
            let gate = h * width;
            let mut v = rows[gate..2 * gate].to_vec();
            v.extend_from_slice(&rows[..gate]);
            v.extend_from_slice(&rows[2 * gate..3 * gate]);
            v
        };
        for b in &dprnn_blocks {
            let w = &self.get(&format!("{b}.intra_gru.W")).data;
            let r = &self.get(&format!("{b}.intra_gru.R")).data;
            let bias = &self.get(&format!("{b}.intra_gru.B")).data;
            let per = 3 * h * h;
            let (mut wi, mut wh, mut bi, mut bh) = (vec![], vec![], vec![], vec![]);
            for d in 0..2 {
                wi.extend(rzn(&w[d * per..(d + 1) * per], h));
                wh.extend(rzn(&r[d * per..(d + 1) * per], h));
                let bd = &bias[d * 6 * h..(d + 1) * 6 * h];
                bi.extend(rzn(&bd[..3 * h], 1));
                bh.extend(rzn(&bd[3 * h..], 1));
            }
            f32p(&mut out, format!("{b}.intra_gru.w_ih"), vec![2 * per], wi);
            f32p(&mut out, format!("{b}.intra_gru.w_hh"), vec![2 * per], wh);
            f32p(&mut out, format!("{b}.intra_gru.b_ih"), vec![6 * h], bi);
            f32p(&mut out, format!("{b}.intra_gru.b_hh"), vec![6 * h], bh);
            for k in [
                "fc_intra.weight_t",
                "fc_intra.bias",
                "ln_intra.weight",
                "ln_intra.bias",
                "inter_gru.grucell.bias_ih",
                "inter_gru.grucell.bias_hh",
                "fc_inter.bias",
                "ln_inter.weight",
                "ln_inter.bias",
            ] {
                let t = self.get(&format!("{b}.{k}"));
                f32p(
                    &mut out,
                    format!("{b}.{k}"),
                    t.shape.clone(),
                    t.data.clone(),
                );
            }
            for m in ["weight_ih", "weight_hh"] {
                linear(
                    &mut out,
                    &format!("{b}.inter_gru.grucell.{m}_t"),
                    &format!("{b}.inter_gru.grucell.{m}"),
                );
            }
            linear(
                &mut out,
                &format!("{b}.fc_inter.weight_t"),
                &format!("{b}.fc_inter.weight"),
            );
        }
        out
    }

    /// What the graph needs to know about this checkpoint at `precision`.
    pub fn net_spec(&self, precision: Precision) -> crate::graph::NetSpec {
        crate::graph::NetSpec {
            precision,
            dprnn: self.arch.dprnn,
            layout: self.arch.layout,
            shapes: self
                .graph_params(precision)
                .into_iter()
                .map(|(n, s, _)| (n, s))
                .collect(),
        }
    }
}

/// Weight precision of the GRU matrices (everything else stays f32, as in fast-dpdfnet's
/// INT8 models: the filterbanks, normalizers, convolutions and deep filter are untouched).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    #[default]
    F32,
    /// fast-dpdfnet's `qint8`: the ten GRU matrices int8 per output channel (symmetric),
    /// their inputs quantized to uint8 per row at run time (`DynamicQuantizeLinear`), integer
    /// products, one f32 rescale. 2.16 M → 0.20 M f32 weights plus 1.97 M int8.
    Int8,
}

impl std::str::FromStr for Precision {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "f32" | "fp32" => Ok(Self::F32),
            "int8" | "qint8" | "i8" => Ok(Self::Int8),
            _ => bail!("precision `{s}`: want f32 or int8"),
        }
    }
}

/// A graph parameter's values.
#[derive(Debug, Clone, PartialEq)]
pub enum Param {
    F32(Vec<f32>),
    I8(Vec<i8>),
}

impl Param {
    /// The dtype a graph param named `name` has: int8 for quantized levels (`*.q`).
    pub fn dtype_of(name: &str) -> rlx_ir::DType {
        if name.ends_with(".q") {
            rlx_ir::DType::I8
        } else {
            rlx_ir::DType::F32
        }
    }

    /// The values as f32 (int8 levels exactly).
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Param::F32(v) => v.clone(),
            Param::I8(v) => v.iter().map(|&x| f32::from(x)).collect(),
        }
    }

    /// Little-endian bytes and dtype, for a typed upload.
    pub fn bytes(&self) -> (Vec<u8>, rlx_ir::DType) {
        match self {
            Param::F32(v) => (
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                rlx_ir::DType::F32,
            ),
            Param::I8(v) => (v.iter().map(|&x| x as u8).collect(), rlx_ir::DType::I8),
        }
    }
}

/// ONNX Runtime's per-channel symmetric int8 weight quantization (`quantize_dynamic`,
/// `per_channel=True`, `QInt8`) of a row-major `[rows, channels]` matrix, one channel per
/// column: `scale = f32(2·absmax / 254)` (range `[-127, 127]`, computed in f64), then
/// `round_half_even(w / scale)` in f32, clipped to `[-128, 127]`. An all-zero channel gets
/// scale 1.
pub fn quantize_per_channel(w: &[f32], channels: usize) -> (Vec<i8>, Vec<f32>) {
    let rows = w.len() / channels;
    let scale: Vec<f32> = (0..channels)
        .map(|c| {
            let absmax = (0..rows)
                .map(|r| w[r * channels + c].abs())
                .fold(0f32, f32::max);
            let s = (2.0 * f64::from(absmax) / 254.0) as f32;
            if s < f32::MIN_POSITIVE { 1.0 } else { s }
        })
        .collect();
    let q = w
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            (x / scale[i % channels])
                .round_ties_even()
                .clamp(-128.0, 127.0) as i8
        })
        .collect();
    (q, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_node_names_map_to_modules() {
        assert_eq!(
            module_of("/model/enc/erb_conv0/erb_conv0.1/Conv", "Conv").as_deref(),
            Some("enc.erb_conv0.1")
        );
        assert_eq!(
            module_of("/model/erb_dec/conv0_out/conv0_out.0/Conv", "Conv").as_deref(),
            Some("erb_dec.conv0_out.0")
        );
        assert_eq!(
            module_of("/model/df_dec/df_convp/df_convp.2/Conv", "Conv").as_deref(),
            Some("df_dec.df_convp.2")
        );
        assert_eq!(
            module_of("/model/enc/dprnn_erb/blocks.0/intra_gru/GRU", "GRU").as_deref(),
            Some("enc.dprnn_erb.blocks.0.intra_gru")
        );
        assert_eq!(
            module_of("/model/enc/dprnn_df/blocks.1/fc_intra/MatMul", "MatMul").as_deref(),
            Some("enc.dprnn_df.blocks.1.fc_intra")
        );
        assert_eq!(module_of("/model/enc/Transpose", "Conv"), None);
    }
}
