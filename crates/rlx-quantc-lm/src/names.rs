// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Layer and role of an HF-style param name
//! (`model.layers.3.self_attn.v_proj.weight`).

/// The decoder layer a param belongs to, if any.
pub fn layer(name: &str) -> Option<usize> {
    let rest = &name[name.find("layers.")? + "layers.".len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// What a param does, as llama.cpp's mixes distinguish it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Embedding,
    Output,
    AttnQ,
    AttnK,
    AttnV,
    AttnOut,
    FfnGate,
    FfnUp,
    FfnDown,
    Other,
}

pub fn role(name: &str) -> Role {
    let has = |s: &str| name.contains(s);
    if has("embed_tokens") {
        Role::Embedding
    } else if has("lm_head") {
        Role::Output
    } else if has("q_proj") {
        Role::AttnQ
    } else if has("k_proj") {
        Role::AttnK
    } else if has("v_proj") {
        Role::AttnV
    } else if has("o_proj") {
        Role::AttnOut
    } else if has("gate_proj") {
        Role::FfnGate
    } else if has("up_proj") {
        Role::FfnUp
    } else if has("down_proj") {
        Role::FfnDown
    } else {
        Role::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_names() {
        let n = "model.layers.17.self_attn.v_proj.weight";
        assert_eq!(layer(n), Some(17));
        assert_eq!(role(n), Role::AttnV);
        assert_eq!(layer("model.embed_tokens.weight"), None);
        assert_eq!(role("lm_head.weight"), Role::Output);
    }
}
