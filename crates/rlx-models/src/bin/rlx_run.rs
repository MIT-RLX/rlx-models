// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Optional multiplexer over per-model binaries (`rlx-qwen3`, `rlx-flux2`, …).
// Prefer the per-crate binary when you only need one family — faster to build.

use rlx_cli::{dispatch, register_cli, run_inspect};
use std::process::ExitCode;

fn register_builtins() {
    #[cfg(feature = "train")]
    register_cli(
        "qat",
        "Fine-tune / quantization-aware-train an LM checkpoint on a text file",
        rlx_models::lm_train::cli,
    );
    register_cli(
        "qwen3",
        "Run a Qwen3 LM (safetensors or gguf)",
        rlx_qwen3::cli::run,
    );
    register_cli(
        "llama32",
        "Run a LLaMA-3.2 / Llama 3.x LM (safetensors or gguf)",
        rlx_llama32::cli::run,
    );
    register_cli(
        "minicpm5",
        "Run MiniCPM5 (Llama-shaped; openbmb/MiniCPM5-1B)",
        rlx_minicpm5::cli_run,
    );
    #[cfg(feature = "nanbeige")]
    register_cli(
        "nanbeige",
        "Run Nanbeige4.2 Looped Transformer (Nanbeige/Nanbeige4.2-3B)",
        rlx_nanbeige::cli_run,
    );
    #[cfg(feature = "tinyllama")]
    register_cli(
        "tinyllama",
        "Run TinyLlama-1.1B (Llama-shaped; TinyLlama/TinyLlama-1.1B-Chat-v1.0)",
        rlx_tinyllama::cli_run,
    );
    #[cfg(feature = "deberta")]
    register_cli(
        "deberta",
        "Run a DeBERTa / DeBERTa-v2 / v3 encoder: features, classification, token tags, RTD, fine-tuning",
        rlx_deberta::cli::run,
    );
    register_cli(
        "gemma",
        "Run Gemma / Gemma 2 / Gemma 3 / Gemma 4 LM (safetensors or gguf)",
        rlx_gemma::cli::run,
    );
    #[cfg(feature = "phi")]
    register_cli("phi", "Run Phi 3 / Phi 4 LM (gguf)", rlx_phi::cli_run);
    #[cfg(feature = "bonsai")]
    register_cli(
        "bonsai",
        "Run Bonsai — llama-arch 1.7B–8B or prism-ml Bonsai/Ternary-Bonsai-27B (qwen35 Q1_0/Q2_0); auto-dispatches by arch",
        rlx_bonsai::cli_run,
    );
    #[cfg(feature = "neutrino")]
    register_cli(
        "neutrino",
        "Run Neutrino-8B (FermionResearch; Qwen3 topology + FV5 five-value ternary weights)",
        rlx_neutrino::cli_run,
    );
    register_cli(
        "qwen35",
        "Run a Qwen3.5 / Qwen3.6 GGUF (hybrid gated-DeltaNet + attention)",
        rlx_qwen35::cli::run,
    );
    #[cfg(feature = "minimax")]
    register_cli(
        "minimax-m3",
        "Run MiniMax-M3 (MSA block-sparse MoE; text prefill runner + vision tower)",
        rlx_minimax::m3::cli_run,
    );
    #[cfg(feature = "fara")]
    register_cli(
        "fara",
        "Run Microsoft Fara1.5 computer-use agent (Qwen3.5 multimodal)",
        rlx_fara::cli::run,
    );
    #[cfg(feature = "inkling")]
    register_cli(
        "inkling",
        "Inspect Inkling HF config / run synth text forward (thinkingmachines/Inkling)",
        rlx_inkling::cli::run,
    );
    #[cfg(feature = "laguna")]
    register_cli(
        "laguna",
        "Inspect Laguna HF/GGUF config / run synth text forward (poolside Laguna)",
        rlx_laguna::cli::run,
    );
    register_cli("sam1", "Segment Anything v1", rlx_sam::cli::run_sam1);
    register_cli("sam2", "Segment Anything v2", rlx_sam2::cli::run);
    register_cli(
        "sam3",
        "Segment Anything v3 (text-conditioned)",
        rlx_sam3::cli::run,
    );
    register_cli(
        "dinov2",
        "DINOv2 ViT encoder / classifier",
        rlx_dinov2::cli::run,
    );
    #[cfg(feature = "uni2")]
    register_cli(
        "uni2",
        "UNI2-h pathology ViT-H/14 encoder (packed SwiGLU + registers)",
        rlx_uni2::cli::run,
    );
    #[cfg(feature = "dinov3")]
    register_cli(
        "dinov3",
        "DINOv3 ViT encoder (2D-axial RoPE, registers, LayerScale)",
        rlx_dinov3::cli::run,
    );
    #[cfg(feature = "trellis2")]
    register_cli(
        "trellis2",
        "TRELLIS.2-4B image-to-3D (host DiT/VAE path)",
        rlx_trellis2::cli::run,
    );
    register_cli(
        "vjepa2",
        "V-JEPA2 video ViT encoder (ViT-G)",
        rlx_vjepa2::cli::run,
    );
    register_cli(
        "wav2vec2-bert",
        "W2v-BERT 2.0 Conformer speech encoder",
        rlx_wav2vec2_bert::cli::run,
    );
    register_cli("flux2", "FLUX.2 denoiser transformer", rlx_flux2::cli::run);
    #[cfg(feature = "hoct")]
    register_cli(
        "hoct",
        "HOCT cell tracking (Higher-Order Cell Tracking Transformer)",
        rlx_hoct::cli::run,
    );
    register_cli(
        "flux2-serve",
        "FLUX.2 persistent server (JSON-lines on stdin)",
        rlx_flux2::cli::run_serve,
    );
    register_cli(
        "inspect",
        "Dump tensor list / format / MTP keys",
        run_inspect,
    );
}

fn main() -> ExitCode {
    register_builtins();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rlx-run: {e:#}");
            ExitCode::FAILURE
        }
    }
}
