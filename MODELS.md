# Models

Every model family in this workspace, one crate per architecture. This catalog is generated from each crate's `Cargo.toml` (`description` + backend feature set).

**278 model families** across 17 categories, plus 6 training crates and 1 interpretability crate. Shared infrastructure, servers, and benchmark crates are not listed here.

## Backends

The **Backends** column lists the build features each crate exposes. **CPU is always available**; the labels below name the accelerator backends a crate wires up:

- **All 7** = CPU · Metal · MLX · CUDA · ROCm · wgpu · Vulkan — RLX's full standard backend set.
- A comma list (e.g. `CPU, Metal, MLX, CUDA`) means only those backends are feature-gated.
- `(+CoreML)` / `(+ONNX)` mark optional ANE (CoreML) or ONNX-Runtime paths.
- Rows showing only **CPU** are CPU-native pipelines or crates whose GPU backends are not yet feature-gated (typically newer config/scaffolding stages).

Enable GPU backends at build time with matching features, e.g. `cargo build -p rlx-qwen3 --features all-backends` (or `metal` / `mlx` / `cuda` / `rocm` / `gpu` / `vulkan`). See the main [README](README.md) for routing details and per-family runbooks.

## Categories

| Category | Count |
|---|--:|
| [Language models (text LLMs & reasoning)](#language-models-text-llms--reasoning) | 55 |
| [Vision-language & multimodal (VLM / omni)](#vision-language--multimodal-vlm--omni) | 17 |
| [Vision encoders, detection & segmentation](#vision-encoders-detection--segmentation) | 20 |
| [Biomedical & scientific](#biomedical--scientific) | 5 |
| [Time series & forecasting](#time-series--forecasting) | 5 |
| [Text & vision embeddings](#text--vision-embeddings) | 10 |
| [Text processing (NLP)](#text-processing-nlp) | 1 |
| [Image, video & 3D generation](#image-video--3d-generation) | 18 |
| [OCR & document understanding](#ocr--document-understanding) | 12 |
| [Speech recognition (ASR)](#speech-recognition-asr) | 22 |
| [Text-to-speech & speech LMs](#text-to-speech--speech-lms) | 53 |
| [Voice conversion](#voice-conversion) | 3 |
| [Music & audio generation](#music--audio-generation) | 4 |
| [Audio source separation](#audio-source-separation) | 2 |
| [Neural audio codecs](#neural-audio-codecs) | 13 |
| [Speech front-end, wake-word & DSP](#speech-front-end-wake-word--dsp) | 37 |
| [Robotics (vision-language-action)](#robotics-vision-language-action) | 1 |
| **Total** | **278** |

## Language models (text LLMs & reasoning)

Decoder LMs, MoE, hybrid SSM/attention, ternary, diffusion LMs, and speculative decoding.

| Crate | Description | Backends |
|---|---|---|
| `rlx-bonsai` | Bonsai small-reasoning runner — STUB (PLAN.md M4) | **All 7** |
| `rlx-cohere` | Cohere Command-R runner — STUB (PLAN.md M4) | **All 7** |
| `rlx-deepseek` | DeepSeek-V3 / V3.1 (MLA + fine-grained MoE), incl. Kimi-K2, for RLX | **All 7** (+CoreML) |
| `rlx-dflash` | DFlash speculative-decoding drafter for RLX (Eagle-style multi-layer-tap draft head) | **All 7** |
| `rlx-diffusiongemma` | DiffusionGemma 26B-A4B (Google) — block-diffusion Gemma 4 MoE encoder/decoder, vision tower, image processor, chat template, entropy-bounded sampler | CPU (torch parity, text + vision) |
| `rlx-dsv41` | DeepSeek-V4.1-Flash (and the -1017 weights update) — CSA2 attention, Engram n-gram memory, hyper-connections, paged MoE | CPU, Metal, MLX, CUDA, ROCm, wgpu |
| `rlx-eagle3` | EAGLE3 speculative-decoding draft + scheduler primitives for RLX | CPU, Metal, MLX, CUDA |
| `rlx-flint` | Recursive Flint (40B-A2.5B coding MoE): 35 sliding (513) + 14 full-attention NoPE layers with learned per-head sinks, sigmoid top-6-of-256 router + ungated shared expert; routed experts paged from the bf16 safetensors | CPU / Metal / MLX / Vulkan / wgpu verified — parity with a torch transcription of Recursive's SGLang model on the full 80 GB checkpoint (max abs(Δlogit) 3e-4 on logits up to ~100, top-1 identical at every position, decode and chunked prefill); ~1.5 tok/s CPU decode, ~14 GB peak RSS (experts stay on disk) |
| `rlx-voltron` | Voltron Mini (`Akahsizrr/voltron-1.2-mini`): LFM3-1.7B text model + six-module domain-gated conditional n-gram memory (3.0 B table parameters read a row at a time from the release's `.pt` files) | CPU — vs a torch transcription of `Lfm3ForCausalLM` + `VoltronNgramPLE` on the full release: logits within 5e-6 relative (one position at a time and chunked prefill; the memory itself moves them by 0.35); tiny random model 2e-6 |
| `rlx-flung` | FLUNG (`black-forest-labs/flung-8b`, `flung`): flow-map text diffusion — a FLUX-style DiT over normalized token embeddings (gated adaLN, QK-RMSNorm, adjacent-pair RoPE, SwiGLU, self-conditioning, reference-time embedding) with a semi-autoregressive 128-token block sampler (K/V-cached clean prefix, SDE backtrack, top-p clean estimates, stable-stop) | CPU — vs a torch transcription of the release code (tiny model): denoiser 3e-7, whole generation token-identical replaying the reference's noise; real 287-tensor manifest contract; real 8B on Metal answers correctly (bf16, 14.7 GB) |
| `rlx-zaya` | ZAYA (`Zyphra/ZAYA1-8B`, `ZAYA1.5-8B-Diffusion`, `zaya`): compressed convolutional attention (causal depthwise + grouped convs over q‖k, residual q/k paths, delayed half-values, ℓ₂ QK-norm with key temperature, partial RoPE), residual scaling, top-1 MoE of 16 experts + skip with a chained MLP router. Autoregressive decoding (the release's diffusion drafting samples the same distribution; draft heads not read) | **All 7** — verified on CPU and Metal: vs transformers' `ZayaForCausalLM` (tiny): logits 2.8e-7 / 1.8e-7, prompt + cached steps, greedy identical; real 1286-tensor manifest contract. Real weights not run (f32 expert banks ≈ 35 GB) |
| `rlx-gemini-nano` | Gemini Nano (Chrome's on-device model, `OptGuideOnDeviceModel/*/weights.bin`) — TFLite container reader, metadata decode and manifest inspection; transformer graph not wired yet | CPU (container only) |
| `rlx-gemma` | Gemma / Gemma 2 / 3 / 4 causal LMs for RLX (incl. `gemma4_unified` flagship checkpoints such as [jialinyyzz/humanizer](https://huggingface.co/jialinyyzz/humanizer) — `attention_k_eq_v`, per-kind RoPE bases, wider global head) | **All 7** (+CoreML) |
| `rlx-glm` | GLM 5.1 runner (delegates to rlx-llama32; GLM-specific RoPE/RMSNorm pending) | CPU |
| `rlx-glm4moe` | GLM-4.5 / GLM-4.6 (glm4_moe: partial-RoPE attention + DeepSeek-style MoE) for RLX | **All 7** (+CoreML) |
| `rlx-glm5next` | GLM-5.3-Flash (glm5next: hybrid KDA + NoPE-MLA/DSA, mHC residual streams, 288-expert clamped-SwiGLU MoE) | CPU (prefill + decode; real-weight block tests) |
| `rlx-gpt-oss` | gpt-oss-20b runner (delegates to rlx-llama32) | CPU |
| `rlx-gpt2` | GPT-2, DistilGPT2 and OPT with a K/V cache — real gpt2, distilgpt2, opt-125m and opt-350m vs transformers in float64: logits within 8.1e-6, 128 greedy tokens identical | **All 7** wired; run on CPU only |
| `rlx-granite` | Granite (IBM) Llama-shaped runner — STUB (PLAN.md M4) | **All 7** |
| `rlx-hy-mt` | Tencent HY-MT1.5 on-device translation (Hunyuan dense / Qwen3-shaped) | **All 7** (+CoreML) |
| `rlx-jamba` | Jamba (Mamba-1 + attention + MoE hybrid) for RLX | **All 7** (+CoreML) |
| `rlx-kev` | Kev / Jev-style System One decision models (Qwen3.5 backbone + merged rank-16 LoRA + pointer head) — typed questions in, calibrated probabilities out, no generation | CPU / Metal / MLX — end-to-end parity with the reference impl on real weights (max abs(Δp) 1.4e-5); CoreML refused up front (MPSGraph miscompiles the GDN narrow-then-reshape; rlx-coreml now errors instead of aborting); state-prefix cache 5.5x warm; LoRA + pointer-head training (`train` feature) |
| `rlx-laguna` | Laguna MoE (poolside Laguna S/XS) for RLX — packed GGUF generate + synth reference | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-lastkv` | LastKV ([Last Layer KV Cache is All You Need](https://github.com/Zefan-Cai/LastKV)): LLM-8B-Base, a Llama-3 trunk whose KV cache is a 1024-token chunk recurrence over one shared final-layer K/V history; the NVS-DL3DV/Objaverse view transformers with a last-block K/V history; and block-causal Wan 2.1 text-to-video (UMT5-XXL, VAE, UniPC) whose history reuses the final layer's K/V. Against the PyTorch reference: 8B argmax 100% over 2200 tokens with identical greedy tokens; NVS 512² within 3.8e-5; UMT5-XXL within 3.8e-6; VAE 99.994% identical 8-bit pixels | CPU + Metal validated; CUDA, MLX, ROCm, Vulkan, wgpu build (untested) |
| `rlx-marlin` | Marlin ([simeronAI/marlin](https://github.com/simeronAI/marlin)): `Marlin-4B-Dory`, NVIDIA's Dory 2.0 (`dory2`) — 52 layers of gated delta products (3 updates per token), position-free GQA and ReLU² MLPs, the middle 24 looped with loop conditioning — with the `marlin-kv` operations, slots committed after BOS and bounded silent reasoning. Released weights within 1.5e-5 relative of a float64 PyTorch reference for 1, 2 and 4 loops, argmax identical at every position. `Marlin-4B` / `-9B` are Qwen3.5: `rlx-qwen35` | CPU, Metal, MLX on the released weights; wgpu on the tiny fixture; CUDA, ROCm, Vulkan untested |
| `rlx-lfm` | LiquidAI LFM2.5 runner (text) — LFM SSM LM (decode-step + state wiring) | **All 7** |
| `rlx-ling` | Ling 3.0 / BailingMoeV3 (inclusionAI) — hybrid KDA + MLA attention, fine-grained MoE, MXFP4 — for RLX | **All 7** (CPU/Metal/MLX/CoreML/wgpu/CUDA/ROCm parity-checked); real weights on CPU/Metal/MLX/CUDA. `--mxfp4` on all but CoreML |
| `rlx-llada2` | LLaDA2 MoE diffusion LM + TIDE offload for RLX | **All 7** |
| `rlx-llama32` | LLaMA 3.2 for RLX | **All 7** (+CoreML) |
| `rlx-mamba` | Mamba1 selective-SSM block and multi-backend driver; SSM core via rlx-ssm flow (SelectiveScan / mamba1_step) | CPU, Metal, MLX, CUDA, ROCm |
| `rlx-minicpm-sala` | OpenBMB MiniCPM-SALA 9B: InfLLM-v2 sparse attention + Lightning linear attention hybrid, muP (block-sparse past 8192 keys, matched block-for-block to OpenBMB's CUDA kernels) | CPU, Metal, MLX, wgpu, Vulkan, CUDA — exact vs OpenBMB's code: tiny random model ≤ 3.6e-7 at every chunk size on all six; full 32-layer real weights ≤ 1.0e-4 with 16/16 greedy tokens identical (CPU, Metal), first 4 layers ≤ 2.0e-5 elsewhere (CUDA strict f32); ROCm not run |
| `rlx-minicpm5` | MiniCPM5 causal LM runner (Llama-shaped; openbmb/MiniCPM5-1B) | **All 7** (+CoreML) |
| `rlx-minimax` | MiniMax runners for RLX — M2.5/M2.7 Lightning Attention LM, and M3 (MSA block-sparse MoE + vision tower) | **All 7** |
| `rlx-minimax-h3` | MiniMax-H3 (Hailuo 3.0) omni-modal video+audio generation — joint 33B flow-matching DiT, 3D video VAE, BigVGAN audio VAE | **All 7** |
| `rlx-mistral` | Mistral 3+ / Ministral runner — STUB (PLAN.md M4) | **All 7** (+CoreML) |
| `rlx-mistral-large4` | Mistral Large 4 (1T-A52B; mistral-large4: no-Q-LoRA MLA with SSMax queries, DSA indexer with shared layers, cross-layer KV sharing, NoPE every 4th layer, LeRoPE, 128-expert softmax MoE, logit softcap) | CPU (torch parity on a tiny checkpoint incl. sparse DSA, decode == prefill; real-weight block tests on a range-fetched subset); whole model via disk-paged experts (~26 GB resident; paged == resident, not run on the 233 GB checkpoint here); `LmRunner` registered (`auto_runner`) |
| `rlx-motif` | Motif-3 (Motif Technologies) — GDLA differential latent attention, MHC hyper-connections, PolyNorm MoE — for RLX | **All 7** (+CoreML) — parity-checked on every one; Linux wgpu needs `RLX_ARENA_NO_REUSE=1` (rlx-wgpu slot-reuse bug) |
| `rlx-muse` | Meta Muse: Glimmer 30B (1.0, 1.5; dense, 3:1 sliding / position-free global attention, gated attention output) and Spark Open 816B-A42B (256-expert latent MoE, residual gates) — BF16, INT4, NVFP4 safetensors and GGUF, images, video, audio (Spark), experts paged from disk, DFlash drafting. Within 1.5e-4 of transformers on small random checkpoints; four released INT4 layers: argmax identical at every position. The complete Glimmer 1.5 INT4 answers text and image prompts on CPU; Spark's released weights not run | CPU, Metal, MLX, wgpu, CUDA, ROCm, Vulkan |
| `rlx-nanbeige` | Nanbeige4.2 Looped Transformer LM (Nanbeige/Nanbeige4.2-3B) | **All 7** (+CoreML) |
| `rlx-nemotron` | NVIDIA Nemotron 3 Nano runner — text + hybrid Mamba2/attention LM | **All 7** |
| `rlx-neutrino` | Neutrino-8B (Fermion Research) — Qwen3 topology with FV5 ternary weights for RLX | **All 7** (+CoreML) |
| `rlx-nllb` | Meta NLLB-200 / M2M100 encoder–decoder MT (`pytorch_model.bin` or safetensors, FLORES-200; HF parity CPU/Metal/MLX) | **All 7** (+CoreML) |
| `rlx-omnicoder` | OmniCoder Qwen3-coder-shaped runner — STUB (PLAN.md M4) | **All 7** |
| `rlx-phi` | Phi 3 / Phi 4 runner on rlx-llama32 (partial RoPE, NeoX GGUF) | **All 7** (+CoreML) |
| `rlx-pplx-decider` | Perplexity pplx-decider classifiers (Qwen3.5 trunk, non-causal full attention, protocol v3) — typed questions over a state, answered in one forward pass | **All 7** wired; CPU / Metal / MLX verified — parity with Perplexity's own code on the Q8_0 GGUF (max abs(Δlogit) 4.5e-4, abs(Δp) 2.5e-5 vs the dequantized reference; abs(Δp) 4.7e-3 vs bf16), prompt byte-identical, tokens exact; images via the F16 mmproj (pixels bit-exact vs torchvision, JPEG too with `libjpeg-turbo`; logits 2-3e-4); peak 6 GB Metal / 15 GB MLX / 5 GB CPU on text |
| `rlx-qwen3` | Qwen3 decoder LM for RLX | **All 7** (+CoreML) |
| `rlx-dory` | NVIDIA Nemotron Labs Dory 2.0 and 1.0 looped language models on RLX: 1 to 4 loops per request, gated delta product linear attention, safetensors and packed GGUF, self-speculative decoding | **All 7** wired; run on CPU only |
| `rlx-qwen35` | Qwen3.5 / Qwen3.6 / Qwen3.8 hybrid trunk for RLX (+ Pestle-27B-Ternary factorized ternary GGUF, + Ternary-Bonsai-2-27B `PTQ1_0`/`PQ2_0` in a `prism.hadamard` rotated basis; reads HF `qwen3_5` dirs incl. [Cloudflare/clef](https://huggingface.co/Cloudflare/clef) and [DeepSeek-V4-Pro-Qwen3.5-9B-heretic](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic)) | **All 7** (+CoreML) |
| `rlx-qwen4exp` | Qwen3.8-Flash-Next and Qwen4-35B-A3B (qwen4exp; Unsloth and Ora GGUFs): PLE n-gram embeddings, GatedDeltaNet, QSA-indexed GQA, hyper-connections, 512/256-expert MoE, MTP draft block and a native Qwen3-VL vision tower; Qwen4-35B-A3B logits at parity with transformers (≤1.7e-5, Metal + CPU) | **All 7** (+CoreML); CPU validated |
| `rlx-s1` | S1-mini by Superwhisper — ASR transcript text normalization (Qwen3-0.6B topology) for RLX | **All 7** (+CoreML) |
| `rlx-t5` | T5 / Flan-T5 / mT5 / UMT5 text-to-text (`T5ForConditionalGeneration`): cached greedy and beam search, encoder alone for diffusion models — the four small checkpoints vs transformers: logits within 3.0e-5, generated tokens identical | **All 7** wired; run on CPU only |
| `rlx-bart` | BART and mBART: summarisation, translation, zero-shot MNLI classification, beam search — nine real checkpoints vs transformers: generated tokens identical, BART logits within 3.4e-6 (mBART 2.3e-5, as noisy in torch) | **All 7** wired; run on CPU only |
| `rlx-tinyllama` | TinyLlama-1.1B causal LM runner (Llama-shaped; TinyLlama/TinyLlama-1.1B-Chat-v1.0) | **All 7** (+CoreML) |
| `rlx-translate` | On-device system machine translation — Quasar pipeline: SentencePiece + NMT | CPU |
| `rlx-translategemma` | Google TranslateGemma (Gemma 3 MT-tuned) for RLX | **All 7** (+CoreML) |

## Vision-language & multimodal (VLM / omni)

Image/video (and audio) understanding, grounding, and computer-use agents.

| Crate | Description | Backends |
|---|---|---|
| `rlx-d1` | LiquidAI d1 System One decision models (LFM2.5-VL backbone) for RLX — typed questions over text, JSON and images, answered in one forward pass | CPU, Metal — end-to-end parity with LiquidAI's code on real weights (max abs(Δp) 2.8e-6 CPU / 2.3e-6 Metal; vision features cos 1.0000000); official GGUF Q4_K_M / Q8_0 + mmproj run packed (5e-6 vs the dequantized reference, picks = llama.cpp, 6.4 GB peak) |
| `rlx-fara` | Microsoft Fara1.5 computer-use agent (Qwen3.5 multimodal) for RLX | **All 7** (+CoreML) |
| `rlx-florence2` | Microsoft Florence-2 (DaViT + BART) vision-language model for RLX | **All 7** |
| `rlx-inkling` | Inkling / Inkling-Small multimodal MoE and Inkling 2 Mini (looped MoE, text + images; HF safetensors + both Unsloth GGUF layouts + mmproj) (thinkingmachines) for RLX | Inkling 2: CPU, Metal, MLX, CoreML on tiny checkpoints (text and vision) vs a torch reference (≤ 6e-5 rel.); real first-6-layer + vision-tower parity CPU/Metal/MLX (≤ 5.3e-6); full Q4_K_M on Metal ~8–9 tok/s. Inkling 1: CPU |
| `rlx-kimi-k3` | Kimi-K3 (Moonshot AI) — hybrid KDA + MLA linear attention, LatentMoE, multimodal — for RLX | **All 7** (+CoreML) |
| `rlx-lfm3-audio` | LiquidAI LFM3-Audio-2B GGUF — LFM3 LM + LFM2 speech encoder + MaskGIT depth decoder + Liquid codec: ASR, TTS, interleaved spoken chat | **All 7** wired; CPU (arm64 + x86) / Metal / MLX / ROCm / CUDA / Vulkan / wgpu / CoreML / WebGL verified (all but CPU-arm64, Metal, MLX, ROCm on Q8_0); TPU builds, not run — every stage vs a torch port of the released code on the F16 LM: encoder and LM hidden cos 1.000000, top-5 logits within 5e-5, greedy ASR token-identical (JFK), depth logits within 8e-5, 18/18 greedy TTS frames identical, codec audio within 7e-9; Q4_K_M round-trips TTS → ASR exactly |
| `rlx-lfm-vl` | LFM2.5-VL runner (vision + LFM2.5 LM) | CPU |
| `rlx-llama4` | Llama-4 (MoE text + iRoPE, early-fusion vision) for RLX | **All 7** (+CoreML) |
| `rlx-locateanything` | NVIDIA LocateAnything-3B VLM (MoonViT + Qwen2.5-3B) for RLX | **All 7** |
| `rlx-muse-glimmer` | Muse Glimmer 1.0 and 1.5 30B (Meta) for RLX: text, pictures and videos in, reasoning, text and function calls out; HF safetensors, text GGUF and mmproj GGUF | **All 7** wired; run on CPU only, the whole 1.5 with 2-bit weights (IQ2_XXS) |
| `rlx-minicpm-v` | OpenBMB MiniCPM-V 4.6 / 4.7 (SigLIP + window merger, canvas M-RoPE, Qwen3.5 trunk; images, video, GGUF) and the resampler generation 2.5 / 2.6 / 4.0 / 4.5 (perceiver resampler, Llama-3 / Qwen2 / Llama / Qwen3 trunk; 4.5 packed video) for RLX | CPU, Metal, MLX, CUDA — parity vs HF / OpenBMB code on real weights: 4.7-1B image + video + GGUF F16, MiniCPM-V-4, 4.5 (image + packed video), 2.6, Llama3-V-2.5 (vision cos 1.0000000, logits ≤ 1.1e-3, greedy identical; CUDA in strict f32, 4.5 / 2.5 not on the 16 GB card); wgpu / Vulkan blocked by `rlx-qwen35` for 4.6 / 4.7; ROCm not run |
| `rlx-mistral-vl` | Ministral / Mistral Medium VL runner (Pixtral mmproj + mistral3/4 LM) | **All 7** (+CoreML) |
| `rlx-mllama` | Llama-3.2-Vision (mllama) cross-attention vision-language model for RLX | **All 7** (+CoreML) |
| `rlx-nemotron-omni` | Nemotron-3 Nano Omni runner (text + vision + audio) | CPU |
| `rlx-qwen25-vl` | Qwen2.5-VL vision-language model for RLX (AIF / VLMEvalKit target) | **All 7** |
| `rlx-qwen3-vl` | Qwen3-VL runner — **text path works** (dense or MoE LM via `rlx-qwen3`, incl. the [microsoft/AesCode](https://huggingface.co/microsoft/AesCode-8B) HTML/CSS infographic fine-tunes, 8B and 32B, and their [GGUF](https://huggingface.co/bartowski/AesCode-8B-GGUF) conversions); **vision path incomplete** — the graph emits one embedding per patch from the final layer, so a real Qwen3-VL tower (2×2 merge + deepstack `[8,16,24]`) is refused rather than mis-run. Port from `rlx-qwen35`'s `vision/`. | CPU, Metal — text path verified |
| `rlx-molmo3` | Molmo3 (`allenai/Molmo3-4B` / `-8B`, `molmo3`): Qwen3 LM stored in OLMo's layout (fused `att_proj` / `ff_proj`, split embedding table), served to rlx-qwen3 under Qwen3 names. **Text prompts only**; ViT, pooling adapter, multi-crop processor and pointing heads not wired | CPU — vs transformers' `Molmo3ForConditionalGeneration` (tiny, release layout): logits 4.4e-7 prefill and cached decode, greedy identical; real 8B config + 733-tensor manifest contract. Real weights not run (f32 only) |

## Vision encoders, detection & segmentation

ViT encoders, video encoders, open-vocabulary detection, and Segment Anything.

| Crate | Description | Backends |
|---|---|---|
| `rlx-birefnet` | BiRefNet (MIT) dichotomous image segmentation / background removal for RLX — Swin backbone, deformable-conv decoder | **All 7** |
| `rlx-dinov2` | DINOv2 ViT encoder for RLX | **All 7** |
| `rlx-depth-pro2` | Apple Depth Pro 2 metric monocular depth (DINOv3 multi-view encoder + DPT decoder + focal-length estimator) for RLX | **All 7** |
| `rlx-depth-anything` | Depth Anything V1, V2 and V2 metric: depth map from one photo — four real checkpoints within 6.9e-6 of transformers | **All 7** wired; run on CPU only |
| `rlx-loopmap` | LoopMap structure-from-motion (looped VGGT-Ω) with adaptive stopping and random-depth detached training for RLX | CPU, Metal, MLX, wgpu (parity, random model) |
| `rlx-orthoslam` | OrthoSLAM ([arXiv:2612.04261](https://arxiv.org/abs/2612.04261)): georeferenced camera poses and sparse 3D landmarks from drone video, onboard IMU, relative altitude and a digital orthophoto, without a surface model — FlexGlue image-to-orthophoto matching on RLX + a sliding-window visual-inertial estimator | **All 7** |
| `rlx-dinov3` | DINOv3 ViT (2D-axial RoPE, register tokens, LayerScale, optional gated MLP) encoder for RLX | **All 7** |
| `rlx-grounding-dino` | Grounding DINO (IDEA-Research/grounding-dino-base) for RLX | **All 7** |
| `rlx-neuralhash` | NeuralHash perceptual image hashing (360x360 CNN + 96x128 seed projection) for RLX | **All 7** |
| `rlx-sam` | Segment Anything Model (SAM v1) for RLX | **All 7** |
| `rlx-sam2` | SAM 2 (Hiera) for RLX | **All 7** |
| `rlx-sam3` | SAM 3 for RLX | **All 7** |
| `rlx-segformer` | SegFormer semantic segmentation and image classification (B0 to B5) — four real checkpoints within 1.7e-6 of transformers | **All 7** wired; run on CPU only |
| `rlx-openclip` | OpenCLIP ViT-H/14 image encoder (`CLIPVisionModelWithProjection` layout, IP-Adapter's) with hidden states; run on CPU only | **All 7** |
| `rlx-timm` | Image classifiers: ViT, ResNet, EfficientNetV2 from Hugging Face and timm checkpoints, each with its own preprocessing; top-k labels and features — nine real checkpoints vs transformers / timm: logits within 2.4e-6 | **All 7** wired; run on CPU only |
| `rlx-siglip2` | SigLIP 2 (fixed-resolution + NaFlex) image + text encoder for RLX | **All 7** |
| `rlx-subject-lift` | Vision-framework subject lifting (foreground saliency) run natively by RLX from the model macOS ships | **All 7** |
| `rlx-vit-elastic` | SnapViT elastic structured pruning + GLARE continual SSL pre-training for ViTs on RLX | CPU, Metal, MLX, CUDA, wgpu, Vulkan |
| `rlx-vjepa2` | V-JEPA 2 video encoder for RLX | **All 7** |
| `rlx-yunet` | YuNet face detection (boxes + 5 landmarks) on RLX | CPU, Metal |

## Biomedical & scientific

Pathology / microscopy / clinical models.

| Crate | Description | Backends |
|---|---|---|
| `rlx-bioclip2` | BioCLIP-2 (OpenCLIP ViT-L-14) image + text encoder for RLX | **All 7** |
| `rlx-carbon` | Carbon (HuggingFaceBio) — Llama-shaped autoregressive DNA models with a hybrid Qwen3-BPE + DNA 6-mer tokenizer for RLX | **All 7** (+CoreML) |
| `rlx-clinicalbert` | ClinicalBERT encoder runner (Huang / Bio_ClinicalBERT) on top of rlx-bert | **All 7** |
| `rlx-hoct` | Higher-Order Cell Tracking Transformer (HOCT) for RLX | **All 7** |
| `rlx-uni2` | UNI2-h pathology ViT-H/14 (packed SwiGLU + registers) encoder for RLX | **All 7** |

## Time series & forecasting

Forecasting foundation models and reservoir-computing baselines.

| Crate | Description | Backends |
|---|---|---|
| `rlx-narma10` | NARMA-10 reference generator and echo-state-network predictors, used for RLX backend parity | **All 7** |
| `rlx-timesfm3` | Google TimesFM-3 multivariate time-series foundation model on RLX | **All 7** (+CoreML) |
| `rlx-kronos` | Kronos-mini, -small and -base candlestick (OHLCV) forecasting with their tokenizers: CSV in and out, batches, sampling and averaging, exact KV cache until the window slides; same tokens as the published code, greedy and sampled (torch 2.16 CPU). Not financial advice | CPU (GPU features untested) |
| `rlx-timestral` | Mistral Timestral time-series foundation models (5M-209M) on RLX | **All 7** (+CoreML) |
| `rlx-chronos` | Amazon Chronos-Bolt and Chronos-2 zero-shot forecasting: quantiles, missing values, long horizons; Chronos-2 adds multivariate series and past / known-future covariates — real bolt-tiny, bolt-small and chronos-2 within 6.9e-6 of chronos-forecasting | **All 7** wired; run on CPU only |

## Text & vision embeddings

BERT-family and Nomic encoders behind `RlxEmbed`, plus decoder-trunk embedders run bidirectionally.

| Crate | Description | Backends |
|---|---|---|
| `rlx-bert` | BERT graph builder for RLX | **All 7** |
| `rlx-nomic` | NomicBERT graph builder for RLX | **All 7** |
| `rlx-text-encoders` | MPNet, DistilBERT, ModernBERT and GTE encoders with masked-LM and classification heads, behind `rlx-embed` — eleven real checkpoints vs transformers: worst token within 6.8e-5 | **All 7** wired; run on CPU only |
| `rlx-clip` | CLIP image + text encoders in the Hugging Face `CLIPModel` layout, zero-shot classification — OpenAI B/32, B/16, L/14, L/14-336 and LAION B/32 vs transformers: embeddings and logits within 3.2e-6 | **All 7** wired; run on CPU only |
| `rlx-clap` | CLAP audio + text embeddings, zero-shot audio classification — unfused, fused and larger_clap_general within 2.3e-6 of transformers | **All 7** wired; run on CPU only |
| `rlx-vision` | NomicVision encoder graphs for RLX | **All 7** |
| `rlx-embeddinggemma` | Google EmbeddingGemma-300M text embeddings on RLX (bidirectional Gemma 3 trunk + mean pool + dense head) | **All 7** (+CoreML) |
| `rlx-jina-v5` | Jina jina-embeddings-v5-text-nano on RLX (bidirectional EuroBERT trunk + task LoRA + last-token pooling) | **All 7** (+CoreML) |
| `rlx-wemm` | WeMM-Embedding-Omni dense checkpoints (`tencent/WeMM-Embedding-Omni-0.9B` / 3B / 5B / 9B, `qwen3_5`): embedding = final-norm Qwen3.5 hidden state at the `<embedding>` token, bf16 pooling + Matryoshka widths. Text inputs only; image, video and audio rows are not wired | **All 7** — verified on CPU and Metal: vs transformers' `Qwen3_5TextModel` (f32) on the real 0.9B: hidden 1.7–3.1e-5 relative, pooled cosine > 0.9999 at every width, ids identical |
| `rlx-deberta` | DeBERTa v1 and DeBERTa-v2/v3 encoders on RLX (disentangled relative attention; EdgeCoder-31M / -Multilingual-61M, sequence / token classifiers, RTD head), fine-tuning, `.rlxp` export | CPU, Metal, MLX, wgpu, CUDA verified |

## Text processing (NLP)

Classic NLP pipelines: tokenization, tagging, parsing.

| Crate | Description | Backends |
|---|---|---|
| `rlx-spacy` | spaCy 3.8 English pipeline inference in pure Rust (tokenizer, tok2vec, dependency parser / sentence boundaries) | CPU |

## Image, video & 3D generation

Rectified-flow / diffusion image and image-to-3D, plus flow reward alignment.

| Crate | Description | Backends |
|---|---|---|
| `rlx-denoise` | Monte-Carlo render denoiser for RLX — guided U-Net over colour, albedo and normal, trainable end to end | **All 7** |
| `rlx-deepdream` | DeepDream on GoogLeNet (Inception v1), DINOv2 (± registers), DINOv3, SigLIP / SigLIP 2, CLIP vision and ViT: octave pyramid, jitter, tiled image gradients from `rlx-autodiff`; objective + gradient at parity with torchvision / transformers autograd; browser version (`rlx-deepdream-web`) | CPU, Metal, MLX, wgpu (parity verified) |
| `rlx-diamond` | Diamond Maps reward alignment — flow matching value functions and GLASS sampling (arXiv:2602.05993) | CPU |
| `rlx-fgd` | Functional gradient descent with adaptive representations (arXiv:2606.16926) — Algorithm 1, convergence theory, and all four experiments: L² fitting, RKHS regression over decision trees, the wave equation in Sobolev/frequency space, and radiance fields (DDA volumetric renderer with NeRF cameras + SH colour) | **All 7** |
| `rlx-svreg` | SVReg and Slow SVReg JEPA world models (Ren et al. 2026, the content–geometry tradeoff): sliced variance floor, slow channels, gated residual and multi-frame predictors; SG / EMA / VICReg / SIGReg-BN / straightening / two-stage baselines; readout + geometry metrics; CEM planning; circle, arm/object and walled-maze worlds (place cells, top-down and first-person images, CNN encoder) with the paper's sweep-and-select protocol | CPU, Metal, MLX (training parity vs CPU, MLP and CNN) |
| `rlx-flux1` | FLUX.1 [dev]/[schnell] text-to-image (T5-XXL + CLIP-L + MMDiT + VAE, diffusers LoRAs) for RLX | **All 7** |
| `rlx-flux3` | FLUX 3 Image Klein base + distilled (Qwen3-VL-4B text encoder + per-mode DiT + FLUX.2 AE, editing with up to 10 references) + Qwen3.5-9B prompt upsampler for RLX | **All 7** — parity verified on CPU, Metal |
| `rlx-flux2` | FLUX.2 rectified-flow image model for RLX | **All 7** |
| `rlx-z-image` | Z-Image-Turbo text-to-image and image-to-image in 8 steps (6B diffusion transformer, Qwen3-4B text encoder, FLUX.1 autoencoder); diffusers, GGUF and ComfyUI files | **All 7** wired; run on CPU only |
| `rlx-moss-image` | MOSS-Image Base/SFT text-to-image (42-block diffusion transformer, Qwen3.5-9B text encoder, FLUX.2 autoencoder), with the edit LoRA and the colour and depth control LoRA; original, GGUF and ComfyUI files | **All 7** wired; run on CPU only, with SFT weights |
| `rlx-sdxl` | Stable Diffusion XL text-to-image and image-to-image (base, refiner, Lightning / LCM / Turbo few-step use, LoRA merging, four schedulers); diffusers layout and single files, f16 kept in memory | **All 7** wired; run on CPU only, with base weights |
| `rlx-krea2` | Krea 2 Turbo and Raw text-to-image (Qwen3-VL-4B text encoder, Qwen-Image autoencoder), LoRAs, and the style-reference LoRA with reference pictures; diffusers, GGUF and ComfyUI files | **All 7** wired; run on CPU only, with Turbo weights |
| `rlx-qwen-image` | Qwen-Image 2.1 and 2.1-Turbo text-to-image and picture editing with transparency (diffusion transformer, Qwen3-VL-8B text and vision encoder, RGBA autoencoder); diffusers, GGUF and ComfyUI files | **All 7** wired; run on CPU only |
| `rlx-wan` | Wan 2.1 and 2.2 text-to-video and image-to-video (UMT5-XXL, video diffusion transformer, causal 3D autoencoders); diffusers, GGUF and ComfyUI files; the 1.3B model run on real weights, the 14B files checked by name and shape only | **All 7** wired; run on CPU only |
| `rlx-genmoji` | Open Genmoji for RLX: local-LM prompt rewrite + FLUX.1 [dev] emoji LoRA + transparent sticker output | **All 7** |
| `rlx-trellis2` | Microsoft TRELLIS.2-4B image-to-3D (flow-matching DiTs + sparse-3D-conv VAEs + dual-grid mesh extraction) native port for RLX | **All 7** |
| `rlx-upscale` | Single-image super-resolution — ESRGAN / Compact / SPAN / SPANV2 / PLKSR / RealPLKSR / SAFMN / RealCUGAN efficient CNNs and OmniSR / SwinIR / Swin2SR / HAT / DRCT / DAT / MambaIRv2 transformers, with tiled low-memory inference | **All 7** (+CoreML) |
| `rlx-taa` | Learned temporal anti-aliasing: a small U-Net that steers a TAA resolve per pixel (3×3 reconstruction filter, history clip width, blend), trained on rendered sequences and exported as a WGSL shader through `rlx-bake` | CPU, Metal, wgpu |

## OCR & document understanding

Text detection + recognition, handwritten text recognition (lines and pages), VLM OCR, and terminal-screen extraction.

| Crate | Description | Backends |
|---|---|---|
| `rlx-dan` | DAN (Document Attention Network) full-page handwritten text recognition for RLX | **All 7** — parity verified on CPU, Metal, MLX, wgpu |
| `rlx-indra` | Indra OCR (datalab-to/indra) — native RLX graphs + Rust page pipeline (no runtime ONNX) | **All 7** wired; releases 1.1.0 and 1.2.0; parity vs ONNX Runtime per graph |
| `rlx-jina-ocr` | jinaai/jina-ocr-v1 — DeepSeek-OCR DeepEncoder + MoE LM + FastMTP | **All 7** |
| `rlx-kraken` | Kraken VGSL text recognition models (Core ML .mlmodel, CTC) for RLX | **All 7** — parity verified on CPU, Metal, MLX, wgpu |
| `rlx-ocr` | OCR engine for RLX — text detection + recognition | **All 7** |
| `rlx-ocr2` | Native RLX OCR: CRAFT-style text detector + CRNN/CTC recognizer + n-gram/lexicon correction | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-ppocrv6` | PP-OCRv6 tiny/small OCR — native RLX HIR + safetensors (no runtime ONNX) | **All 7** (+CoreML) |
| `rlx-pylaia` | PyLaia CRNN handwritten text recognition (conv blocks + BiLSTM + CTC) for RLX | **All 7** — parity verified on CPU, Metal, MLX, wgpu |
| `rlx-termclean` | Fast TUI text extraction: strip chrome from terminal screens, classify line types, and reconstruct scrolled documents (pure-std, batched, multicore; optional Metal tagger) | CPU |
| `rlx-trocr` | TrOCR transformer text recognition (ViT/DeiT encoder + autoregressive decoder) for RLX | **All 7** — parity verified on CPU, Metal, MLX, wgpu |
| `rlx-unlimited-ocr` | baidu/Unlimited-OCR (SAM + CLIP DeepEncoder + MoE LM) for RLX | **All 7** |
| `rlx-unlimited-svg` | baidu/Unlimited-SVG (DeepSeek-OCR DeepEncoder + MoE LM, image -> SVG) for RLX | **All 7** — full-length token parity vs PyTorch on CPU (f32); Metal and CUDA identical to each other at q8_0 |

## Speech recognition (ASR)

Whisper, transducers, CTC, Conformers, and speech LMs.

| Crate | Description | Backends |
|---|---|---|
| `rlx-moonshine` | Useful Sensors Moonshine English ASR (enc–dec, raw 16 kHz PCM) — runnable | **All 7** (+CoreML) |
| `rlx-moonshine-streaming` | Moonshine v2 streaming ASR (tiny / small / medium) on RLX — sliding-window encoder, Moonshine decoder | **All 7** (+CoreML) |
| `rlx-earlybird` | Earlybird-29M predictive streaming English ASR: per-word confidence, next-word guesses, 17 MB 4-bit checkpoint; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-tinyasr` | TinyASR (Zapformer transducer) recordings and live, 75 languages in 38 packs of ~30 MB, punctuation and word times; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-kirinki` | Kirinki-110M (FastConformer TDT+CTC) English dictation, recordings and live, with Kirinki-Edit-14M removing fillers and self-corrections and rules for numbers; 84 MB, punctuation and word times | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-miskal` | miskal (looped Conformer transducer, ternary and 3/4-bit weights) recordings and live, English in 5.9 MB (+1.9 MB optional language model), Turkish weights under their own licence; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-cohere-asr` | Cohere Transcribe 2 (`cohere_asr_v2`: cohere-transcribe-2.0-nano 450M, cohere-transcribe-2.0 2.1B) — Conformer encoder + Transformer decoder, 14 languages, word-timestamp heads | CPU, Metal, MLX (parity) |
| `rlx-odesa` | Odesa-1 Pro (`SperoAI/odesa-1-pro`, `sovereignai_transcribe`): Whisper-large-v3 encoder on whole 30 s windows + 2-layer projector (4 frames → 1 row) + Gemma-4-26B-A4B MoE LM over the spliced audio rows | **All 7** — verified on CPU and Metal: vs transformers' `WhisperEncoder` / `Gemma4TextModel` / `WhisperFeatureExtractor` on a tiny random checkpoint (MoE, k_eq_v, proportional RoPE, sliding + full layers, two windows): audio rows 1e-5, logits 1.3e-5, greedy decode identical. Real weights not run (~110 GB as f32) |
| `rlx-asr` | Native RLX streaming Conformer ASR (GGUF weights: encoder, AED, CTC, FSTs) | **All 7** (+CoreML) |
| `rlx-citrinet` | NeMo Citrinet 1D-conv CTC ASR on RLX — config + CTC greedy decode | CPU |
| `rlx-conformer-ctc` | NVIDIA NeMo Conformer-CTC ASR (e.g. stt_en_conformer_ctc_small) on RLX, loaded natively from .nemo | **All 7** (+CoreML) |
| `rlx-funasr` | FunASR (Paraformer, SenseVoiceSmall, FSMN-VAD, CT-Transformer punctuation, CAM++ speaker) ported to Rust on RLX — all backends | **All 7** (+CoreML) |
| `rlx-hviske` | Hviske Danish ASR on RLX — a Whisper-large-v3 finetune preset over rlx-whisper | **All 7** (+CoreML) |
| `rlx-kroko` | Kroko streaming ASR (Zipformer2 stateless transducer) on RLX — config + greedy decode | CPU |
| `rlx-nemotron-asr` | NVIDIA Nemotron 3.5 ASR Streaming (cache-aware FastConformer + RNN-T) runner for RLX, loaded natively from .nemo | **All 7** (+CoreML) |
| `rlx-parakeet` | NVIDIA Parakeet-TDT FastConformer transducer on RLX (Token-and-Duration Transducer) | CPU |
| `rlx-qwen3-asr` | Qwen3-ASR speech recognition for RLX (Qwen3-Omni audio encoder + Qwen3 decoder) | **All 7** (+CoreML) |
| `rlx-vibevoice-asr` | VibeVoice-ASR (BitNet GGUF + Streaming-7B safetensors): dual ConvNeXt VAE encoders + Qwen2 LM, chunked streaming generate | **All 7** (+CoreML) |
| `rlx-voxtral` | Mistral Voxtral speech LM for RLX (Whisper encoder + Llama decoder) | **All 7** (+CoreML) |
| `rlx-wav2vec2-asr` | Wav2Vec2 CTC forced alignment for WhisperX-style word timestamps | CPU (Metal, CUDA, wgpu wired, untested) |
| `rlx-wav2vec2-bert` | Wav2Vec2-BERT speech encoder for RLX | **All 7** |
| `rlx-whisper` | OpenAI Whisper ASR for RLX | **All 7** (+CoreML) |

## Text-to-speech & speech LMs

Voice cloning, expressive/controllable TTS, and speech-to-speech LMs.

| Crate | Description | Backends |
|---|---|---|
| `rlx-chatterbox` | ChatterBox (Resemble AI 0.5B Llama + S3Gen) zero-shot voice-cloning TTS for RLX (MIT) | **All 7** (+CoreML) |
| `rlx-confucius` | Confucius4-TTS multilingual voice-cloning TTS on RLX — config + clone-prompt planner | CPU |
| `rlx-dramabox` | DramaBox expressive TTS + voice cloning on RLX — config + inline expressive-tag parser | CPU |
| `rlx-f5tts` | F5-TTS (flow-matching DiT voice cloning) for RLX | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-fireredaudio` | FireRedAudio unified audio LM on RLX — Qwen3.5 backbone + Whisper-style encoder + RedAE/DiT; ASR/understand E2E | **All 7** (+CoreML) |
| `rlx-fish` | Fish Audio S2-Pro (dual-AR Qwen3 backbone), Drama 3 (Qwen3.5-MoE hybrid + codebook tower, FP8 experts on the host) and Audio8-TTS-Realistic-Air (0.6 B dual-AR, 23 languages) TTS + voice cloning, with the fish 44.1 kHz codec; parity vs the official PyTorch | CPU, Metal, MLX, wgpu verified; Audio8 also on CUDA, ROCm and Vulkan |
| `rlx-gemma-inflect-nano` | Gemma 3 270M + Inflect-Nano TTS pairing demo (unpublished) | **All 7** (+CoreML) |
| `rlx-gepard` | Gepard (~556M) autoregressive decoder-only TTS — Qwen3.5 backbone + NanoCodec FSQ | **All 7** (+CoreML) |
| `rlx-glm-tts` | GLM-TTS / GLM-4-Voice (GLM backbone + streaming speech tokens + flow token2mel) on RLX | CPU |
| `rlx-higgs` | Higgs-Audio v2 (Llama-3.2 backbone + RVQ audio tokenizer) on RLX — TTS + STT config and codebook delay | CPU |
| `rlx-index-tts` | IndexTTS-2 (GPT AR + flow-matching S2A + BigVGAN) on RLX — config, duration control, emotion blend | CPU |
| `rlx-inflect-nano` | Inflect-Nano-v1 English text-to-speech (FastSpeech-style + Snake HiFi-GAN) for RLX | **All 7** |
| `rlx-inflect-v2` | Inflect v2 (VITS-style end-to-end flow TTS) on RLX — config, generation options, and flow prior | CPU |
| `rlx-irodori` | Irodori-TTS Japanese voice-design TTS on RLX — config + mora-based Japanese frontend | CPU |
| `rlx-kittentts` | KittenTTS native RLX text-to-speech | **All 7** (+CoreML) |
| `rlx-kittentts2` | KittenTTS 2 (1.7B ternary Qwen3 speech LM + chatterbox-turbo S3Gen) text-to-speech (123 built-in voices + cloning) for RLX | LM at parity vs PyTorch on CPU, Metal, MLX, wgpu (macOS + NVIDIA), CUDA, Vulkan; S3Gen on CPU/Metal/MLX/wgpu; ROCm untested |
| `rlx-kokoro` | Kokoro-82M (StyleTTS2 + ISTFTNet) text-to-speech for RLX | **All 7** (+CoreML) |
| `rlx-kyutai-tts` | Kyutai TTS (1.6B en/fr) — depth-multiplexed Helium-style TTS + Mimi codec for RLX | **All 7** |
| `rlx-luxtts` | LuxTTS (ZipVoice-distill flow-matching voice cloning) for RLX | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-maya1` | Maya1 (Llama-3B + SNAC expressive voice-design TTS, Apache-2.0) for RLX | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-melotts` | MeloTTS (~52M) multi-lingual VITS2 text-to-speech for RLX | **All 7** (+CoreML) |
| `rlx-metavoice` | MetaVoice-1B (1.2B) zero-shot voice cloning TTS for RLX | **All 7** (+CoreML) |
| `rlx-miotts` | MioTTS-0.6B (Qwen3 + MioCodec 25Hz/24kHz, Apache-2.0) for RLX | **All 7** (+CoreML) |
| `rlx-miratts` | MiraTTS (0.5B, Qwen2-based LLM + 48kHz neural codec, CC-BY-NC-SA-4.0) for RLX | **All 7** (+CoreML) |
| `rlx-moshi` | Kyutai Moshi speech-to-speech LM (Helium + depth transformer) for RLX | **All 7** (+CoreML) |
| `rlx-moss-nano` | MOSS-TTS-Nano (OpenMOSS hierarchical AR codec-LM TTS, 48 kHz, Apache-2.0) for RLX | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-neutts` | NeuTTS voice-cloning TTS — GGUF backbone + NeuCodec decoder for RLX | **All 7** (+CoreML) |
| `rlx-omnivoice` | OmniVoice massively-multilingual voice-design TTS on RLX — config + ISO-639-3 language handling | CPU |
| `rlx-openvoice` | OpenVoice v2 (~100M) zero-shot voice-cloning TTS for RLX (MIT) — native on all RLX backends | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-orpheus` | Orpheus TTS — Llama-3B speech LM + SNAC decoder for RLX | **All 7** (+CoreML) |
| `rlx-outetts` | OuteTTS (Llama-3 backbone + DAC 2-codebook) on RLX — config, prompt format, and audio-code mapping | CPU |
| `rlx-paradee` | Paradee (7.9M, distilled from Kokoro) text-to-speech: English, Hindi, French, Spanish, 8 voices, 24 kHz, 8–30 MB; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-parlertts` | Parler-TTS Mini v1 (878M) voice description controlled TTS for RLX | **All 7** (+CoreML) |
| `rlx-phonon` | Phonon-31M streaming English text-to-speech (flow-matching LM + Mimi decoder), 65 MB; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-piper` | Piper VITS text-to-speech for RLX | CPU, Metal, MLX, CUDA, wgpu, Vulkan (+CoreML) |
| `rlx-pocket-tts` | Kyutai Pocket TTS — every released checkpoint (English 100M / 24-layer / drifting / 18M / 7M / 2M; French, German, Italian, Portuguese, Spanish, Dutch), released voices + voice cloning; FlowLM step + streaming Mimi decoder as rlx graphs | **All 7** (+CoreML) — parity vs upstream `pocket_tts` on CPU, Metal, MLX, wgpu |
| `rlx-qwen3-tts` | Qwen3-TTS for RLX — talker (Qwen3-shaped) + code predictor + 12Hz codec path | **All 7** (+CoreML) |
| `rlx-sanotts` | sanoTTS Root-A student stack (~1.5M-param Piper VITS distillation) for RLX | CPU, Metal, MLX, CoreML verified; CUDA/ROCm/wgpu/Vulkan wired |
| `rlx-sesame` | Sesame CSM-1B (Llama-3.2-1B backbone + depth decoder → Mimi) for RLX | **All 7** (+CoreML) |
| `rlx-tada` | HumeAI TADA (Text-Acoustic Dual Alignment) zero-shot voice cloning — Llama-3.2 backbone + flow-matching acoustic/duration head + DAC codec | CPU/Metal/MLX/wgpu/Vulkan/CoreML verified (cosine 1.000 vs CPU); CUDA/ROCm build but untested |
| `rlx-soprano` | Soprano 1.1 (80M Qwen3 AR TTS + 32 kHz vocoder, Apache-2.0) for RLX | **All 7** (+CoreML) |
| `rlx-styletts2` | StyleTTS2-family TTS for RLX (native Kokoro-82M over RLX backends) | **All 7** (+CoreML) |
| `rlx-supertonic` | Supertonic-3 (flow-matching latent TTS) for RLX | **All 7** (+CoreML, ONNX) |
| `rlx-tiny-tts` | TinyTTS English text-to-speech (VITS2/MeloTTS, 44.1 kHz) for RLX — all backends | **All 7** (+CoreML) |
| `rlx-tiny-voca` | tiny-voca (4.5M) English text-to-speech, 2 voices, 24 kHz, 8 MB; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-chibi-tts` | chibi-tts (4.5M) Japanese text-to-speech with the chibi-yomi reading model, 2 voices, 24 kHz, int4/int8 GGUF or safetensors, 10 MB; browsers and phones first | **All 7** wired; run on CPU only (native and wasm) |
| `rlx-caramel` | Caramel-2 (1.1B) English text-to-speech, 48 kHz, 2 voices, 6 tones, pauses, streaming; weights quantized to Q8 or Q4_K, 1.4 or 0.9 GB | **All 7** wired; run on CPU only, slower than real time so far |
| `rlx-zonos3` | ZONOS3-Mini streaming text-to-speech, 43 languages (Gated DeltaNet + attention, 64-expert MoE, inverse-STFT codec), 1.1 or 2.0 GB; text normalization for English only | **All 7** wired; run on CPU only, slower than real time so far |
| `rlx-tts` | RLX FastSpeech2 + WaveRNN text-to-speech (local GGUF or directory bundle) | **All 7** (+CoreML) |
| `rlx-voxcpm` | VoxCPM tokenizer-free TTS (MiniCPM backbone + local flow-matching acoustic head) on RLX | CPU |
| `rlx-voxtral-tts` | Mistral Voxtral-4B-TTS for RLX — codec decoder + acoustic head (vLLM-Omni port) | **All 7** |
| `rlx-zipvoice` | ZipVoice (k2-fsa flow-matching voice cloning) for RLX | CPU, Metal, MLX, CUDA, wgpu |
| `rlx-zonos` | Zonos v0.1 (1.6B transformer + DAC 44kHz, Apache-2.0) for RLX | **All 7** (+CoreML) |

## Voice conversion

Zero-shot and retrieval-based voice conversion.

| Crate | Description | Backends |
|---|---|---|
| `rlx-rvc` | RVC retrieval-based voice conversion on RLX — config + retrieval feature blend + F0 pitch-shift | CPU |
| `rlx-seed-vc` | Seed-VC zero-shot voice conversion on RLX — config + conditional-flow-matching sampler with CFG | CPU |
| `rlx-vevo` | Vevo2 (Amphion) controllable VC/TTS/style imitation on RLX — config, unit RLE, disentangled control | CPU |

## Music & audio generation

Flow/diffusion music and general audio generation.

| Crate | Description | Backends |
|---|---|---|
| `rlx-ace-step` | ACE-Step music generation (flow-matching DiT) on RLX — config + SD3-shift flow scheduler | CPU |
| `rlx-magenta-rt` | Magenta RealTime 3 (`google/magenta-realtime-3`, live accompaniment, 48 kHz stereo): MusicCoCa style model (text / audio → 12 tokens, read from the release's TFLite files), SpectroStream codec, 2.3 B depthformer streamed per 40 ms frame with K/V caches; text → music and role-conditioned accompaniment of an input track | **All 7** — verified on CPU and Metal: vs the release's MLX / LiteRT code in f32: MusicCoCa ≤ 3.4e-6 (tokens equal), codec codes 480/480, depthformer whole-clip ≤ 2e-6 and streaming ≤ 2.5e-6 over 70 frames |
| `rlx-heartmula` | HeartMula music generation on RLX — codec-token LM config + RVQ delay pattern + duration control | CPU |
| `rlx-stable-audio` | Stable Audio Open (rectified-flow DiT) on RLX — config + RF timestep-shift sampler schedule | CPU |

## Audio source separation

Music stem separation.

| Crate | Description | Backends |
|---|---|---|
| `rlx-demucs` | Hybrid-Transformer Demucs (htdemucs) music source separation on RLX — config, U-Net channels, overlap-add | CPU |
| `rlx-roformer-sep` | BS-RoFormer / Mel-Band-RoFormer music source separation on RLX — config, band-split, complex masking | CPU |

## Neural audio codecs

RVQ / FSQ / VAE codecs and speech tokenizers.

| Crate | Description | Backends |
|---|---|---|
| `rlx-dac` | Descript Audio Codec (DAC) neural audio codec for RLX | **All 7** |
| `rlx-encodec` | Meta EnCodec neural audio codec (facebook/encodec_24khz) for RLX — multi-backend | **All 7** |
| `rlx-facodec` | FACodec (amphion/naturalspeech3_facodec) factorized codec for RLX — multi-backend HiFi-GAN/BigVGAN decoder | **All 7** |
| `rlx-liquid-codec` | LiquidAI LiquidCodec (Liquid-Codec): 24 kHz speech ↔ 12 × 12.5 Hz GFSQ tokens — STFT front end, causal LFM3 encoder and decoder as rlx graphs, streaming encode and decode | **All 7** + CoreML verified (CPU arm64/x86, Metal, MLX, wgpu, Vulkan, CUDA, ROCm) — vs LiquidAI's own modeling code: codes identical (600/600, also chunked and streamed), decoded audio within 8e-6 (CUDA with TF32 off), streaming = whole-clip; streaming per 80 ms frame (encode / decode): 1.6 / 1.5 ms CUDA, 2.3 / 3.1 ms Mac CPU, 3.1 / 4.9 ms Metal, 7.4 / 5.8 ms x86 CPU; 10-min stream at RTF 0.09, 0.72 GB |
| `rlx-mimi` | Kyutai Mimi neural audio codec (12.5 Hz, 24 kHz) for RLX | **All 7** |
| `rlx-nanocodec` | NVIDIA NanoCodec (nvidia/nemo-nano-codec) FSQ codec for RLX — multi-backend causal HiFi-GAN decoder | **All 7** |
| `rlx-qwen-svg` | Qwen-SVG CodeAudio for RLX: the reference MDCT decoder, sample for sample, and an encoder | Host (no runtime); LM not released |
| `rlx-snac` | SNAC multi-scale neural audio codec (hubertsiuzdak/snac) for RLX — multi-backend | **All 7** |
| `rlx-speechtokenizer` | SpeechTokenizer (fnlp/SpeechTokenizer) RVQ speech codec for RLX — multi-backend | **All 7** |
| `rlx-tsac` | Fabrice Bellard TSAC very-low-bitrate audio codec (44.1 kHz) for RLX | **All 7** |
| `rlx-vibevoice` | VibeVoice (microsoft/VibeVoice) acoustic σ-VAE codec for RLX — multi-backend ConvNeXt decoder | **All 7** |
| `rlx-wavtokenizer` | WavTokenizer (novateur/WavTokenizer) single-token codec for RLX — multi-backend Vocos decoder | **All 7** |
| `rlx-xcodec` | XCodec2 (HKUSTAudio/xcodec2) decoder for RLX — multi-backend RoFormer-Vocos decoder | **All 7** |

## Speech front-end, wake-word & DSP

VAD, echo cancellation, diarization, forced alignment, wake-word, learned FFT.

| Crate | Description | Backends |
|---|---|---|
| `rlx-aec` | Acoustic echo cancellation (FDAF-NLMS + RLX residual suppression) at 16 kHz | **All 7** |
| `rlx-dpdfnet` | DPDFNet speech enhancement (Ceva, all 8 exports at 8/16/48 kHz), fast-dpdfnet multi-stream `[B, T]`, f32 + INT8 (`Op::DynQuantMatMul`), Ceva's ONNX read natively, `.rlxp` packages | **All 7** wired; CPU, Metal, MLX, wgpu, CUDA, ROCm verified (f32 within 1e-5 of ONNX Runtime) |
| `rlx-dpdfnet-core` | DPDFNet (baseline, dpdfnet2_8khz) in integers, `no_std`, no allocator, no floating point; ~53 dB from f32 | *(bare metal)* |
| `rlx-dpdfnet-mcu` | rlx-dpdfnet-core as bare-metal firmware (QEMU rv32imc / rv32imafc / Cortex-M55), bit-identical to host; 13.4 M instructions per 10 ms frame on Cortex-M55 | *(bare metal)* |
| `rlx-dpdfnet-fpga` | Verilog row engine + tanh/sigmoid unit for rlx-dpdfnet-core, bit-identical in iverilog, yosys ECP5 synthesis | *(FPGA)* |
| `rlx-diarize` | Native RLX speaker diarization (embedding + clustering) | CPU, Metal, MLX, CUDA, wgpu (+CoreML) |
| `rlx-f0` | Autocorrelation F0 / pitch estimate (no neural weights; iOS voice gender) | CPU |
| `rlx-fft` | Learned FFT via butterfly networks — train for reference precision, run compiled on RLX backends | **All 7** (+CoreML) |
| `rlx-nanowakeword` | Native nanowakeword CNN wake-word detection on RLX (ONNX parity optional) | **All 7** (+ONNX) |
| `rlx-nmfp` | NMFP neural music fingerprinting (ISMIR 2025): essentia-exact mel frontend + conv fingerprinter in one graph, TF checkpoints read natively, sequence search | **All 7** (+CoreML) |
| `rlx-openwakeword` | Native openWakeWord wake-word pipeline on RLX (ONNX parity optional) | **All 7** (+ONNX) |
| `rlx-porcupine` | Porcupine-style wake-word CNN on RLX | **All 7** |
| `rlx-qwen3-aligner` | Qwen3 forced aligner on RLX — config + monotonic Viterbi forced alignment | CPU |
| `rlx-ten-vad` | TEN-VAD (TEN Framework) voice activity detection on RLX | **All 7** (+CoreML) |
| `rlx-conformer-ctc-core` | int8 Conformer-CTC ASR `no_std`, no allocator — the Oído recipe (arXiv:2610.13447) for ESP32-class MCUs; 13.9 MB `.rcc` from `rlx-conformer-ctc export-mcu` | *(bare metal)* |
| `rlx-moonshine-core` | Moonshine v2 streaming tiny with no OS: streamed frontend, windowed int8 encoder, KV-cached decoder; 37 MB `.rms`, token-identical to f32 on JFK | *(bare metal)* |
| `rlx-citrinet-core` | NeMo Citrinet-256 CTC with no OS: separable convs + SE, int8 pointwise, convs in place (0.86 MB scratch / 5.2 s); 13.3 MB `.rct`, matches f32 on JFK; pipeline stages across chips (`run_stage`, `mcu_split`) | *(bare metal)* |
| `rlx-citrinet-mcu` | rlx-citrinet-core as bare-metal RISC-V firmware (QEMU rv32imafc), bit-identical to host; 6.1 G instructions / 5.2 s | *(bare metal)* |
| `rlx-citrinet-nrf54h` | rlx-citrinet-core on the nRF54H20 app core (Cortex-M33 + DSP, QEMU MPS2 AN505) in 768 KB RAM, bit-identical to host; 2.59 G instructions / 5.2 s, ~1.3 G per chip as a 2-chip UART pipeline | *(bare metal)* |
| `rlx-kroko-core` | Kroko-L streaming Zipformer2 transducer with no OS, layers paged from external NAND (2.3 MB resident, 10–16 MB page); token-identical to Kroko's ONNX on JFK | *(bare metal)* |
| `rlx-kroko-mcu` | rlx-kroko-core as bare-metal RISC-V firmware with paged layers (QEMU, 256 MiB), bit-identical to host | *(bare metal)* |
| `rlx-moonshine-mcu` | rlx-moonshine-core as bare-metal RISC-V firmware (QEMU rv32imafc), bit-identical to host | *(bare metal)* |
| `rlx-ast` | Audio Spectrogram Transformer: sound and spoken-command classification — AudioSet and speech-commands checkpoints within 1.5e-6 of transformers | **All 7** wired; run on CPU only |
| `rlx-conformer-ctc-mcu` | rlx-conformer-ctc-core as bare-metal RISC-V firmware (QEMU rv32imafc = ESP32-P4 ISA), bit-identical to host | *(bare metal)* |
| `rlx-voice-link` | BLE voice link: nRF52840 PDM mic → IMA-ADPCM → iPhone/Mac (`rlx-voice-link-host` CLI, `rlx-voice-link-ffi` Swift package) → int8 ASR + LM; `no_std` protocol core with a voice gate (device energy gate + phone TEN-VAD confirm/reject; `wearable_sim`, `energy_model`), Embassy firmware in `rlx-voice-link-nrf` | *(bare metal + host)* |
| `rlx-voice-link-bench` | Cortex-M4F instruction counts per 16 ms frame for the link's device side (voice gate 1.2 k, ADPCM 16 k, TEN-VAD 1.02 M), QEMU | *(bare metal)* |
| `rlx-ten-vad-core` | TEN-VAD `no_std` core — f32 scalar and integer-only nets for MCUs | *(bare metal)* |
| `rlx-ten-vad-fpga` | TEN-VAD as SystemVerilog, exported from the rlx-ir graph | *(FPGA)* |
| `rlx-ten-vad-mcu` | TEN-VAD as bare-metal RISC-V firmware over rlx-ten-vad-core | *(bare metal)* |
| `rlx-vad` | Voice activity detection (Earshot + Silero) on RLX | **All 7** |
| `rlx-voice-gender` | Speech gender: ACF F0 bands + optional ECAPA ONNX via TinyModel | **All 7** (+CoreML, ONNX) |
| `rlx-voxrt` | VoxRT-style wake-word CNN on RLX | **All 7** |
| `rlx-wake` | Shared wake-word streaming API, mel frontend, and CNN primitives for RLX | **All 7** |
| `rlx-wakeword` | First-party RLX wakeword: event session, multi-phrase train/pack, ternary, optional VAD/speaker-id | **All 7** |
| `rlx-wakeword-core` | no_std-ready mel + WakeCnn for RLX wakeword (f32 + optional ternary fused kernels) | CPU |
| `rlx-wakeword-wasm` | WASM wakeword for Node, browser, and Web Workers (wasm-bindgen) | CPU |
| `rlx-wespeaker` | WeSpeaker ResNet34-LM speaker embeddings (fbank + native graph) | **All 7** (+CoreML) |

DPDFNet's integer core, firmware and RTL — accuracy, instruction counts, cycles and
resources — are in [`docs/dpdfnet-embedded.md`](docs/dpdfnet-embedded.md).

Measured performance and accuracy for every TEN-VAD deployment target — MCU,
FPGA, and what each costs in precision — is in
[`docs/ten-vad-embedded.md`](docs/ten-vad-embedded.md).

## Robotics (vision-language-action)

Flow-matching manipulation policies.

| Crate | Description | Backends |
|---|---|---|
| `rlx-vlash` | VLASH π₀ / π₀.₅ Vision-Language-Action policies (PaliGemma + Gemma-300M flow matching) for RLX | **All 7** |

## Training crates

Fine-tuning / from-scratch training harnesses (not counted in the model total above).

| Crate | Description | Backends |
|---|---|---|
| `rlx-autohebb` | AutoHebb ([arXiv:2610.40757](https://arxiv.org/abs/2610.40757)) — meta-learned neuromodulated 3-factor Hebbian networks that learn inside an episode; transitive inference at the paper's accuracy (AH-2NM 0.986 critical pairs) (unpublished) | **All 7** — verified on CPU |
| `rlx-qwen3-tts-train` | RLX MLX/Metal LoRA training for Qwen3-TTS talker (JFK custom voice) | CPU, Metal, MLX, CUDA |
| `rlx-tiny` | Train a small nanoGPT-style LLM from scratch on TinyStories — a showcase of the RLX rlx! DSL + autodiff training flow (unpublished) | CPU, Metal |
| `rlx-tinystories` | Train a small nanoGPT-style LLM from scratch on TinyStories — a showcase of the RLX rlx! DSL + autodiff training flow (unpublished) | CPU, Metal, CUDA (ROCm, Vulkan wired; `examples/device_parity.rs`) |
| `rlx-tune` | Generic LoRA / DoRA fine-tuning harness for RLX models — adapters, datasets, fuse to weights | CPU, Metal, CUDA, wgpu |
| `rlx-voxtral-tts-train` | RLX autodiff training for Voxtral voice cloning — codec encoder + LoRA | **All 7** |
| `rlx-zipformer-distill` | Distil a small streaming Zipformer2 from a larger teacher with RLX autodiff (Metal / CPU), targeting `rlx-kroko-core` on MCUs | CPU, Metal, CUDA, ROCm, Vulkan |

## Interpretability crates

Analysis tooling that runs *against* the models above rather than being one (not
counted in the model total).

| Crate | Description | Backends |
|---|---|---|
| `rlx-jlens` | **Jacobian lens** — `lens_l(h) = unembed(J_l·h)`, `J_l = E[∂h_final/∂h_l]`: what an activation is disposed to make the model *say*, transported rather than decoded as-is. Native port of the *Global Workspace* reference, validated to 1.3–2.8e-6. Model-agnostic via one `LensModel` trait (Qwen3.5, Qwen3, DINOv3, Qwen2.5-VL) | Fit: CPU, Metal, MLX, CUDA, ROCm · Apply: **all 7** |

---

_Generated from workspace `Cargo.toml` metadata. To regenerate after adding a crate, re-run the catalog script and update the counts in [README.md](README.md)._
