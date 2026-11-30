// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! llama.cpp's stock K-quant mixes as per-item rules, following
//! `llama_tensor_get_type` (llama-quant.cpp) for a dense decoder without an
//! importance matrix. A tied embedding takes the output head's rule, as
//! llama.cpp does when there is no separate `output.weight`.

use rlx_quantc::{Code, Item};

use crate::names::{Role, layer, role};

/// A stock mix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mix {
    Q3KM,
    Q4KM,
    Q5KM,
}

impl Mix {
    pub const ALL: [Mix; 3] = [Mix::Q3KM, Mix::Q4KM, Mix::Q5KM];

    pub fn name(self) -> &'static str {
        match self {
            Mix::Q3KM => "Q3_K_M",
            Mix::Q4KM => "Q4_K_M",
            Mix::Q5KM => "Q5_K_M",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|m| m.name().eq_ignore_ascii_case(s))
    }

    /// The code this mix gives `item`, in a model of `n_layers` layers whose
    /// embedding is `tied` to the output head.
    pub fn code(self, item: &Item, n_layers: usize, tied: bool) -> Code {
        let c = |s: &str| s.parse::<Code>().expect("GGUF type name");
        let r = role(&item.param);
        let i = layer(&item.param).unwrap_or(0);
        if r == Role::Output || (tied && r == Role::Embedding) {
            return c("Q6_K");
        }
        let more = use_more_bits(i, n_layers);
        match (self, r) {
            (Mix::Q3KM, Role::AttnV) => c(if i < 2 { "Q5_K" } else { "Q4_K" }),
            (Mix::Q3KM, Role::FfnDown) => c(if i < n_layers / 16 {
                "Q5_K"
            } else if more {
                "Q4_K"
            } else {
                "Q3_K"
            }),
            (Mix::Q3KM, Role::AttnOut) => c("Q4_K"),
            (Mix::Q3KM, _) => c("Q3_K"),
            (Mix::Q4KM, Role::AttnV | Role::FfnDown) if more => c("Q6_K"),
            (Mix::Q4KM, _) => c("Q4_K"),
            (Mix::Q5KM, Role::AttnV | Role::FfnDown) if more => c("Q6_K"),
            (Mix::Q5KM, _) => c("Q5_K"),
        }
    }
}

/// llama.cpp's `use_more_bits`: the first and last eighth of the layers,
/// and every third layer between.
pub fn use_more_bits(i: usize, n: usize) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i >= n / 8 && (i - n / 8) % 3 == 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_quantc::Layout;

    #[test]
    fn q4_k_m_protects_v_and_down_in_more_bits_layers() {
        let it = |n: &str| Item::whole(n, [1024, 1024], Layout::Transposed);
        let v0 = it("model.layers.0.self_attn.v_proj.weight");
        let v5 = it("model.layers.5.self_attn.v_proj.weight");
        let q5 = it("model.layers.5.self_attn.q_proj.weight");
        // 28 layers: n/8 = 3, so layer 5 is (5-3)%3 == 2 → more bits.
        assert_eq!(Mix::Q4KM.code(&v0, 28, true).name(), "Q6_K");
        assert_eq!(Mix::Q4KM.code(&v5, 28, true).name(), "Q6_K");
        assert_eq!(Mix::Q4KM.code(&q5, 28, true).name(), "Q4_K");
        let v6 = it("model.layers.6.self_attn.v_proj.weight");
        assert_eq!(Mix::Q4KM.code(&v6, 28, true).name(), "Q4_K");
        let emb = Item::whole("model.embed_tokens.weight", [151936, 1024], Layout::Rows);
        assert_eq!(Mix::Q4KM.code(&emb, 28, true).name(), "Q6_K");
        assert_eq!(Mix::Q4KM.code(&emb, 28, false).name(), "Q4_K");
    }
}
