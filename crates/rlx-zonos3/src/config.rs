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

//! `config.json` of the transformers package, checked against what this crate implements.
//!
//! The GGUF files carry only a part of it; the rest is the release's, in [`RELEASE`].

use anyhow::{Context, Result, anyhow, bail};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::Value;

use crate::weights::Cuts;

/// The longest context of a codec stage, in rows. The release's is 480.
const MAX_CONTEXT: usize = 8192;

#[derive(Debug, Clone)]
pub struct Config {
    pub sample_rate: usize,
    pub lm: LmConfig,
    pub codec: CodecConfig,
    pub speaker: SpeakerConfig,
    pub generation: Generation,
}

/// A property of the voice's recording that the prompt can state.
#[derive(Debug, Clone)]
pub struct Condition {
    pub name: String,
    /// Known values; the one after them is "unknown".
    pub buckets: usize,
    /// Upper ends of the buckets but the last.
    pub edges: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LmConfig {
    pub n_layers: usize,
    pub dim: usize,
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Every this many layers there is one with attention.
    pub gdn_period: usize,
    pub gdn_heads: usize,
    pub gdn_head_dim: usize,
    pub gdn_kernel: usize,
    pub ffn_hidden: usize,
    pub moe_hidden: usize,
    pub moe_routed_dim: usize,
    pub n_experts: usize,
    pub moe_topk: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub max_seqlen: usize,
    pub loss_softcap: f32,
    pub n_codebooks: usize,
    pub codebook_size: usize,
    pub eoa_id: usize,
    pub audio_pad_id: usize,
    pub text_vocab: usize,
    pub text_rows: usize,
    pub speaker_embedding_dim: usize,
    pub reference_max_frames: usize,
    pub conditions: Vec<Condition>,
}

impl LmConfig {
    pub fn audio_vocab(&self) -> usize {
        self.codebook_size + 2
    }

    pub fn uses_gdn(&self, layer: usize) -> bool {
        !(layer + 1).is_multiple_of(self.gdn_period)
    }

    pub fn gdn_inner(&self) -> usize {
        self.gdn_heads * self.gdn_head_dim
    }
}

#[derive(Debug, Clone)]
pub struct Stage {
    pub input: usize,
    pub d_model: usize,
    pub heads: usize,
    pub ffn: usize,
    pub context: usize,
    pub layers: usize,
    pub output: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CodecConfig {
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub latent_dim: usize,
    pub residual_codebooks: usize,
    pub semantic_width: usize,
    pub semantic_hidden: usize,
    pub semantic_depth: usize,
    pub stages: Vec<Stage>,
    pub head_depth: usize,
    pub head_hidden: usize,
    pub head_hop: usize,
    pub n_ffts: Vec<usize>,
    pub fir_kernel: usize,
    pub resample_orig: usize,
    pub resample_new: usize,
    pub resample_width: usize,
    /// Samples a frame of codes.
    pub hop: usize,
}

impl CodecConfig {
    /// Spectrogram frames a frame of codes.
    pub fn head_frames(&self) -> usize {
        1 << (self.stages.len() - 1)
    }
}

/// A block of the speaker encoder.
#[derive(Debug, Clone, Copy)]
pub struct SpeakerBlock {
    pub convs: usize,
    pub channels: usize,
    pub stride_f: usize,
    pub stride_t: usize,
    pub expansion: usize,
}

#[derive(Debug, Clone)]
pub struct SpeakerConfig {
    pub embed_dim: usize,
    pub sample_rate: usize,
    pub max_seconds: f32,
    pub waveform_scale: f32,
    pub num_mel_bins: usize,
    pub frame_length_ms: f32,
    pub frame_shift_ms: f32,
    pub in_channels: usize,
    pub feat_dim: usize,
    pub hidden_dim: usize,
    pub num_experts: usize,
    pub bottleneck_dim: usize,
    pub stages: Vec<Vec<SpeakerBlock>>,
}

/// The release's request defaults.
#[derive(Debug, Clone)]
pub struct Generation {
    pub silence_frame: Vec<i32>,
    pub silence_prefill_frames: usize,
    pub silence_prefill_max_frames: usize,
    pub decode_context_frames: usize,
    pub overlap_frames: usize,
    pub headroom_db: f32,
    pub output_limit_dbfs: f32,
    pub temperature: f32,
    pub topk: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub repetition_codebooks: usize,
    /// Language codes and, for some, the text normalization grammar.
    pub languages: Vec<(String, Option<String>)>,
    pub markup_tags: Vec<String>,
}

fn at<'v>(v: &'v Value, key: &str) -> Result<&'v Value> {
    v.get(key).ok_or_else(|| anyhow!("config: no {key}"))
}

/// A count: positive, and small enough that products of a few do not overflow.
fn count(v: &Value, key: &str) -> Result<usize> {
    match at(v, key)?.as_u64() {
        Some(n @ 1..=0xff_ffff) => Ok(n as usize),
        _ => bail!("config: {key} is {}", v[key]),
    }
}

/// [`count`], or zero.
fn count0(v: &Value, key: &str) -> Result<usize> {
    match v.get(key).and_then(Value::as_u64) {
        Some(0) => Ok(0),
        _ => count(v, key),
    }
}

fn float(v: &Value, key: &str) -> Result<f32> {
    (at(v, key)?.as_f64())
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
        .with_context(|| format!("config: {key} is {}", v[key]))
}

fn list<T>(v: &Value, key: &str, f: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>> {
    (at(v, key)?.as_array())
        .and_then(|a| a.iter().map(f).collect())
        .with_context(|| format!("config: {key} is {}", v[key]))
}

fn whole(v: &Value) -> Option<usize> {
    v.as_u64().filter(|n| *n <= 0xff_ffff).map(|n| n as usize)
}

fn string(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(json).context("config.json")?;
        let model = v.get("model_type").and_then(Value::as_str);
        if model != Some("zonos3_mini") {
            bail!("config: model_type is {model:?}, not zonos3_mini");
        }
        let out = Self {
            sample_rate: count(&v, "sampling_rate")?,
            lm: lm(at(&v, "lm")?).context("lm")?,
            codec: codec(at(&v, "codec")?).context("codec")?,
            speaker: speaker(at(&v, "speaker_encoder")?).context("speaker_encoder")?,
            generation: generation(at(&v, "generation")?).context("generation")?,
        };
        out.check()?;
        Ok(out)
    }

    /// The release's, with what the header of a language model's GGUF file says instead.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let mut out = Self::parse(RELEASE)?;
        // The two publishers name some of the sizes differently.
        let number = |keys: &str| {
            keys.split('|')
                .find_map(|key| file.metadata.get(&format!("zonos3.{key}"))?.as_u64())
                .map(|n| n as usize)
        };
        let lm = &mut out.lm;
        for (key, field) in [
            ("block_count", &mut lm.n_layers),
            ("context_length", &mut lm.max_seqlen),
            ("embedding_length", &mut lm.dim),
            ("feed_forward_length", &mut lm.ffn_hidden),
            ("attention.head_count", &mut lm.n_heads),
            ("attention.head_count_kv", &mut lm.n_kv_heads),
            ("attention.key_length|head_dim", &mut lm.head_dim),
            ("full_attention_interval", &mut lm.gdn_period),
            ("ssm.conv_kernel|gdn.conv_kernel", &mut lm.gdn_kernel),
            ("ssm.state_size|gdn.head_dim", &mut lm.gdn_head_dim),
            ("ssm.group_count|gdn.head_count", &mut lm.gdn_heads),
            ("expert_count", &mut lm.n_experts),
            ("expert_used_count", &mut lm.moe_topk),
            ("expert_feed_forward_length", &mut lm.moe_hidden),
            ("moe_latent_size", &mut lm.moe_routed_dim),
            ("n_codebooks", &mut lm.n_codebooks),
            ("codebook_size", &mut lm.codebook_size),
            ("eoa_id", &mut lm.eoa_id),
            ("audio_pad_id", &mut lm.audio_pad_id),
            ("text_vocab", &mut lm.text_vocab),
            ("speaker.embedding_length", &mut lm.speaker_embedding_dim),
        ] {
            match number(key) {
                Some(n @ 1..=0xff_ffff) => *field = n,
                Some(n) => bail!("zonos3.{key} is {n}"),
                None => {}
            }
        }
        if number("leading_dense_block_count").is_some_and(|n| n != 1) {
            bail!("only the first layer may be without experts");
        }
        for (key, want) in [
            ("attention.pattern", "gdn3_global1"),
            ("residual.type", "full_attnres"),
        ] {
            let is = (file.metadata.get(&format!("zonos3.{key}"))).and_then(MetaValue::as_str);
            if is.is_some_and(|is| is != want) {
                bail!("{key} is {is:?}, only {want} is supported");
            }
        }
        if let Some(MetaValue::F32(theta)) = file.metadata.get("zonos3.rope.freq_base") {
            lm.rope_theta = *theta;
        }
        out.check()?;
        Ok(out)
    }

    fn check(&self) -> Result<()> {
        let (lm, codec) = (&self.lm, &self.codec);
        if !lm.n_heads.is_multiple_of(lm.n_kv_heads) || !lm.head_dim.is_multiple_of(2) {
            bail!(
                "config: {} heads of {} over {} key heads",
                lm.n_heads,
                lm.head_dim,
                lm.n_kv_heads
            );
        }
        if lm.moe_topk > lm.n_experts || lm.gdn_kernel < 2 || lm.gdn_period < 2 {
            bail!("config: the language model's experts, kernel or period");
        }
        // The state's fixed scratch space in the kernels.
        if lm.gdn_head_dim > 256 {
            bail!("config: gdn_head_dim is {}, at most 256", lm.gdn_head_dim);
        }
        let ids = [lm.eoa_id, lm.audio_pad_id];
        if ids != [lm.codebook_size, lm.codebook_size + 1] || lm.text_vocab >= lm.text_rows {
            bail!("config: the special ids are not after the codebook's or the text's");
        }
        if self.generation.silence_frame.len() != lm.n_codebooks
            || codec.residual_codebooks + 1 != lm.n_codebooks
            || codec.codebook_size != lm.codebook_size
        {
            bail!("config: the language model, codec and silence differ in codebooks");
        }
        let silence = &self.generation.silence_frame;
        if (silence.iter()).any(|&c| c < 0 || c as usize >= lm.codebook_size) {
            bail!("config: silence_frame has a value that is not a code");
        }
        let internal = codec.head_hop * codec.head_frames();
        if internal * codec.resample_new != codec.hop * codec.resample_orig {
            bail!("config: hop {} does not follow from the head", codec.hop);
        }
        let mut width = codec.latent_dim;
        for (i, s) in codec.stages.iter().enumerate() {
            let last = i + 1 == codec.stages.len();
            if s.input != width
                || !s.d_model.is_multiple_of(2 * s.heads)
                || last != s.output.is_none()
                || s.output.is_some_and(|o| !o.is_multiple_of(2))
            {
                bail!("config: codec stage {i} does not fit the ones around it");
            }
            // No weight has this size, and the decoder keeps as many rows for each layer.
            if s.context > MAX_CONTEXT {
                bail!(
                    "config: codec stage {i} has context_frames {}, at most {MAX_CONTEXT}",
                    s.context
                );
            }
            width = s.output.unwrap_or(s.d_model) / 2;
        }
        if !codec.fir_kernel.is_multiple_of(2) && codec.n_ffts.iter().all(|n| n.is_multiple_of(2)) {
            let shortest = codec.n_ffts.iter().min().copied().unwrap_or(0);
            if shortest >= 2 * codec.head_hop {
                return Ok(());
            }
        }
        bail!("config: the codec head's transform or filter sizes")
    }

    pub fn cuts(&self) -> Cuts {
        Cuts {
            gdn_inner: self.lm.gdn_inner(),
            gdn_heads: self.lm.gdn_heads,
            text_rows: self.lm.text_rows,
            conditions: self.lm.conditions.iter().map(|c| c.buckets + 1).collect(),
            codebooks: self.lm.n_codebooks,
            head_outs: self.codec.n_ffts.iter().map(|n| n + 2).collect(),
        }
    }
}

fn lm(v: &Value) -> Result<LmConfig> {
    let names = list(v, "condition_names", string)?;
    let buckets = list(v, "condition_bucket_counts", whole)?;
    if names.len() != buckets.len() {
        bail!("{} condition names, {} counts", names.len(), buckets.len());
    }
    let mut conditions = Vec::new();
    for (name, buckets) in names.into_iter().zip(buckets) {
        let edges = match v.get("condition_edges").and_then(|e| e.get(&name)) {
            Some(_) => list(&v["condition_edges"], &name, |x| {
                x.as_f64().map(|x| x as f32)
            })?,
            None => Vec::new(),
        };
        if !edges.is_empty() && edges.len() + 1 != buckets {
            bail!("{name}: {} edges for {buckets} buckets", edges.len());
        }
        conditions.push(Condition {
            name,
            buckets,
            edges,
        });
    }
    Ok(LmConfig {
        n_layers: count(v, "n_layers")?,
        dim: count(v, "dim")?,
        head_dim: count(v, "head_dim")?,
        n_heads: count(v, "n_heads")?,
        n_kv_heads: count(v, "n_kv_heads")?,
        gdn_period: count(v, "gdn_period")?,
        gdn_heads: count(v, "gdn_heads")?,
        gdn_head_dim: count(v, "gdn_head_dim")?,
        gdn_kernel: count(v, "gdn_kernel")?,
        ffn_hidden: count(v, "ffn_hidden")?,
        moe_hidden: count(v, "moe_hidden")?,
        moe_routed_dim: count(v, "moe_routed_dim")?,
        n_experts: count(v, "n_experts")?,
        moe_topk: count(v, "moe_topk")?,
        norm_eps: float(v, "norm_eps")?,
        rope_theta: float(v, "rope_theta")?,
        max_seqlen: count(v, "max_seqlen")?,
        loss_softcap: float(v, "loss_softcap")?,
        n_codebooks: count(v, "n_codebooks")?,
        codebook_size: count(v, "codebook_size")?,
        eoa_id: count(v, "eoa_id")?,
        audio_pad_id: count(v, "audio_pad_id")?,
        text_vocab: count(v, "text_vocab")?,
        text_rows: count(v, "text_rows")?,
        speaker_embedding_dim: count(v, "speaker_embedding_dim")?,
        reference_max_frames: count(v, "reference_max_frames")?,
        conditions,
    })
}

fn codec(v: &Value) -> Result<CodecConfig> {
    let stages = (at(v, "stages")?
        .as_array()
        .context("config: stages")?
        .iter())
    .map(|s| {
        Ok(Stage {
            input: count(s, "input_dimension")?,
            d_model: count(s, "d_model")?,
            heads: count(s, "num_heads")?,
            ffn: count(s, "dim_feedforward")?,
            context: count(s, "context_frames")?,
            layers: count(s, "num_layers")?,
            output: match at(s, "output_dimension")? {
                Value::Null => None,
                _ => Some(count(s, "output_dimension")?),
            },
        })
    })
    .collect::<Result<Vec<_>>>()?;
    if stages.is_empty() || stages.len() > 16 {
        bail!("config: {} codec stages", stages.len());
    }
    Ok(CodecConfig {
        codebook_size: count(v, "codebook_size")?,
        codebook_dim: count(v, "codebook_dim")?,
        latent_dim: count(v, "latent_dim")?,
        residual_codebooks: count(v, "residual_codebooks")?,
        semantic_width: count(v, "semantic_width")?,
        semantic_hidden: count(v, "semantic_hidden")?,
        semantic_depth: count(v, "semantic_depth")?,
        stages,
        head_depth: count(v, "head_depth")?,
        head_hidden: count(v, "head_hidden")?,
        head_hop: count(v, "head_hop")?,
        n_ffts: list(v, "n_ffts", whole)?,
        fir_kernel: count(v, "fir_kernel")?,
        resample_orig: count(v, "resample_orig")?,
        resample_new: count(v, "resample_new")?,
        resample_width: count(v, "resample_width")?,
        hop: count(v, "hop")?,
    })
}

fn speaker(v: &Value) -> Result<SpeakerConfig> {
    let block = |b: &Value| -> Option<SpeakerBlock> {
        let n: Vec<usize> = b.as_array()?.iter().map(whole).collect::<Option<_>>()?;
        let [convs, channels, stride_f, stride_t, expansion] = n[..] else {
            return None;
        };
        n.iter().all(|&n| n > 0).then_some(SpeakerBlock {
            convs,
            channels,
            stride_f,
            stride_t,
            expansion,
        })
    };
    Ok(SpeakerConfig {
        embed_dim: count(v, "embed_dim")?,
        sample_rate: count(v, "sample_rate")?,
        max_seconds: float(v, "max_seconds")?,
        waveform_scale: float(v, "waveform_scale")?,
        num_mel_bins: count(v, "num_mel_bins")?,
        frame_length_ms: float(v, "frame_length_ms")?,
        frame_shift_ms: float(v, "frame_shift_ms")?,
        in_channels: count(v, "in_channels")?,
        feat_dim: count(v, "feat_dim")?,
        hidden_dim: count(v, "hidden_dim")?,
        num_experts: count(v, "num_experts")?,
        bottleneck_dim: count(v, "bottleneck_dim")?,
        stages: list(v, "stages", |s| s.as_array()?.iter().map(block).collect())?,
    })
}

fn generation(v: &Value) -> Result<Generation> {
    let languages = at(v, "languages")?
        .as_object()
        .context("config: languages")?;
    Ok(Generation {
        silence_frame: list(v, "silence_frame", |x| whole(x).map(|n| n as i32))?,
        silence_prefill_frames: count0(v, "silence_prefill_frames")?,
        silence_prefill_max_frames: count0(v, "silence_prefill_max_frames")?,
        decode_context_frames: count0(v, "decode_context_frames")?,
        overlap_frames: count0(v, "overlap_frames")?,
        headroom_db: float(v, "headroom_db")?,
        output_limit_dbfs: float(v, "output_limit_dbfs")?,
        temperature: float(v, "temperature")?,
        topk: count0(v, "topk")?,
        top_p: float(v, "top_p")?,
        min_p: float(v, "min_p")?,
        repetition_penalty: float(v, "repetition_penalty")?,
        repetition_window: count0(v, "repetition_window")?,
        repetition_codebooks: count0(v, "repetition_codebooks")?,
        languages: (languages.iter())
            .map(|(code, grammar)| (code.clone(), string(grammar)))
            .collect(),
        markup_tags: list(v, "markup_tags", string)?,
    })
}

/// `config.json` of Zyphra/ZONOS3-Mini-hf at e39d30df560125d9c434acd5cb0e83e4c2d64e0d
/// (Apache-2.0), without the entries transformers uses.
pub const RELEASE: &str = r#"{"model_type":"zonos3_mini","sampling_rate":44100,
"lm":{"audio_pad_id":4097,"codebook_size":4096,"condition_bucket_counts":[10,10,30],
"condition_edges":{"fmax":[8437.5,10242.2,11507.8,13359.4,15164.1,15585.9,15750,17765.6,
19945.3],"loudness":[-29.778,-26.947,-25.047,-23.3,-21.743,-20.386,-19.186,-17.851,-15.967],
"speaking_rate":[6.546,8.182,9.273,10.31,11.054,11.667,12.193,12.656,13.083,13.476,13.846,
14.196,14.53,14.887,15.193,15.517,15.865,16.208,16.579,16.972,17.411,17.898,18.434,19.069,
19.818,20.816,22.286,24.722,29.25]},"condition_names":["loudness","fmax","speaking_rate"],
"dim":1024,"eoa_id":4096,"ffn_hidden":2048,"gdn_head_dim":128,"gdn_heads":4,"gdn_kernel":4,
"gdn_period":4,"head_dim":32,"loss_softcap":15,"max_seqlen":32768,"moe_hidden":1536,
"moe_routed_dim":256,"moe_topk":2,"n_codebooks":10,"n_experts":64,"n_heads":16,"n_kv_heads":4,
"n_layers":11,"norm_eps":0.00001,"reference_max_frames":900,"rope_theta":10000,
"speaker_embedding_dim":192,"text_rows":8197,"text_vocab":8196},
"codec":{"codebook_dim":8,"codebook_size":4096,"fir_kernel":127,"head_depth":8,
"head_hidden":2048,"head_hop":184,"hop":2940,"latent_dim":1024,"n_ffts":[736,2208],
"resample_new":735,"resample_orig":736,"resample_width":17,"residual_codebooks":9,
"semantic_depth":4,"semantic_hidden":2048,"semantic_width":768,"stages":[{"context_frames":150,
"d_model":1280,"dim_feedforward":5120,"input_dimension":1024,"num_heads":20,"num_layers":2,
"output_dimension":1280},{"context_frames":300,"d_model":768,"dim_feedforward":3072,
"input_dimension":640,"num_heads":12,"num_layers":2,"output_dimension":768},
{"context_frames":480,"d_model":768,"dim_feedforward":3072,"input_dimension":384,"num_heads":12,
"num_layers":2,"output_dimension":768},{"context_frames":480,"d_model":768,
"dim_feedforward":3072,"input_dimension":384,"num_heads":12,"num_layers":2,
"output_dimension":768},{"context_frames":480,"d_model":768,"dim_feedforward":3072,
"input_dimension":384,"num_heads":12,"num_layers":2,"output_dimension":null}]},
"speaker_encoder":{"bottleneck_dim":128,"embed_dim":192,"feat_dim":80,"frame_length_ms":25,
"frame_shift_ms":10,"hidden_dim":64,"in_channels":32,"max_seconds":60,"num_experts":4,
"num_mel_bins":80,"sample_rate":16000,"stages":[[[3,32,1,1,4],[3,32,1,1,4]],[[3,64,2,1,2],[3,64,
1,2,2],[3,64,1,2,2],[3,64,1,2,2]],[[3,128,2,1,2],[3,128,1,2,2],[3,128,1,2,2],[3,128,1,2,2],[3,
128,1,2,2]],[[3,256,2,1,1],[2,256,1,2,1],[2,256,1,2,1]]],"waveform_scale":32768},
"generation":{"decode_context_frames":30,"headroom_db":3,"languages":{"ar":null,"bg":null,
"bn":null,"cmn":"zh","cs":null,"da":null,"de":"de","el":null,"en_gb":"en","en_us":"en",
"es":"es","fi":null,"fr_fr":"fr","gu":null,"he":null,"hi":null,"hu":null,"id":null,"it":"it",
"ja":"ja","ka":null,"kn":null,"ko":"ko","ml":null,"mr":null,"ms":null,"nl":null,"no":null,
"or":null,"pa":null,"pl":null,"pt_br":"pt","ro":null,"ru":null,"sk":null,"sv":null,"ta":null,
"te":null,"th":null,"tl":null,"tr":null,"uk":null,"ur":null,"vi":null},"markup_tags":["laugh",
"breath","sigh","cough","panting","shouting","crying"],"min_p":0,"output_limit_dbfs":-1,
"overlap_frames":4,"repetition_codebooks":6,"repetition_penalty":2.4,"repetition_window":96,
"silence_frame":[1918,746,3544,234,1267,2914,3944,2849,326,1337],"silence_prefill_frames":3,
"silence_prefill_max_frames":30,"temperature":0.75,"top_p":0.69,"topk":80}}"#;
