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

//! Tensor names as `model.safetensors` stores them — NeMo's, which
//! transformers renames on load (`conversion_mapping.py`, `cohere_asr_v2`).

pub const PRE_ENCODE_OUT: &str = "encoder.pre_encode.out";
pub const ENC_FINAL_NORM: &str = "encoder.final_norm.weight";

pub const DEC: &str = "transf_decoder._decoder";
pub const DEC_EMBED: &str = "transf_decoder._decoder.embedding.token_embedding.weight";
pub const DEC_BRIDGE: &str = "transf_decoder._decoder.encoder_bridge";
pub const DEC_FINAL_NORM: &str = "transf_decoder._decoder.final_norm.weight";

pub const WB_ENC_PROJ: &str = "aux_ctc.boundary_head.enc_proj";
pub const WB_SUB: &str = "aux_ctc.boundary_head.sub";
pub const WB_MEL_PROJ: &str = "aux_ctc.boundary_head.mel_proj";
pub const WB_OUT: &str = "aux_ctc.boundary_head.out";

/// Tensors in the checkpoint no graph reads: NeMo's own featurizer (the
/// frontend is computed, as transformers does) and BatchNorm step counters.
pub fn is_unused(key: &str) -> bool {
    key.starts_with("preprocessor.featurizer.") || key.ends_with(".num_batches_tracked")
}

/// `encoder.pre_encode.conv.{idx}.{leaf}`.
pub fn pre_encode_conv(idx: usize, leaf: &str) -> String {
    format!("encoder.pre_encode.conv.{idx}.{leaf}")
}

pub fn enc_layer(layer: usize, rest: &str) -> String {
    format!("encoder.layers.{layer}.{rest}")
}

pub fn dec_layer(layer: usize, rest: &str) -> String {
    format!("{DEC}.layers.{layer}.{rest}")
}

/// The word timestamp head reading encoder block `layer`.
pub fn ctc_head(layer: usize) -> String {
    format!("aux_ctc.heads.{layer}.net.1")
}

pub fn wb_block(block: usize, rest: &str) -> String {
    format!("aux_ctc.boundary_head.blocks.{block}.{rest}")
}
